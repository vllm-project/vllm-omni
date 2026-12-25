# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.platforms.npu.layers.moe import mindiesd_moe
from vllm_omni.platforms.npu.layers.moe.mindiesd_moe import (
    MindIESDExpertMethod,
    MindIESDFusedMoE,
    MindIESDRoutedExperts,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("prefix, image_tokens", [(3, 5), (1, 1), (0, 5)])
@pytest.mark.parametrize("sp_rank", [0, 1])
def test_sp_with_independent_ep_inputs(monkeypatch, prefix, image_tokens, sp_rank):
    parallel = SimpleNamespace(enable_eplb=False, enable_expert_parallel=True, expert_placement_strategy="linear")
    ep = SimpleNamespace(world_size=4, rank_in_group=sp_rank, cpu_group=object(), device_group=object())
    sp = SimpleNamespace(world_size=2, rank_in_group=sp_rank)
    monkeypatch.setattr(mindiesd_moe, "get_current_vllm_config", lambda: SimpleNamespace(parallel_config=parallel))
    monkeypatch.setattr(mindiesd_moe, "get_tp_group", lambda: None)
    monkeypatch.setattr(mindiesd_moe, "get_ep_group", lambda: ep)
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: sp)
    runner = MindIESDFusedMoE(prefix="layers.0.experts", num_experts=4, top_k=1, hidden_size=3, intermediate_size=8)

    image_width = (image_tokens + 1) // 2
    valid = prefix + image_width - sp_rank
    layout = runner.make_token_layout(prefix_tokens=prefix, valid_tokens=valid, padded_tokens=prefix + image_width)
    x = torch.arange(2 * layout.padded_tokens * 3, dtype=torch.float32).reshape(2, -1, 3) + 1
    x[:, prefix:] += 100 * sp_rank
    scores = torch.cat((x.flip(-1), x[:, :, :1]), dim=-1)
    reference = x * 2 + scores[:, :, :3]
    reference[:, valid:] = 0
    prefix_shards = torch.tensor_split(reference[:, :prefix], 2, dim=1)
    local = prefix_shards[sp_rank]
    expected_rows = torch.cat((local, reference[:, prefix:valid]), dim=1).flatten(0, 1)

    def align(count, op, group):
        assert group is ep.cpu_group and op == torch.distributed.ReduceOp.MAX
        assert count.item() == len(expected_rows)
        count.fill_(12)

    def dispatch(layer, hidden_states, router_logits, **kwargs):
        assert kwargs["inputs_sharded"] and kwargs["ep_group"] is ep.device_group
        assert hidden_states.shape == (12, 3) and router_logits.shape == (12, 4)
        assert not hidden_states[len(expected_rows) :].count_nonzero()
        assert not router_logits[len(expected_rows) :].count_nonzero()
        result = hidden_states * 2 + router_logits[:, :3]
        torch.testing.assert_close(result[: len(expected_rows)], expected_rows)
        return result

    def gather(shard, dim):
        assert dim == 1 and prefix > 0
        width = prefix_shards[0].shape[1]
        shards = [torch.nn.functional.pad(part, (0, 0, 0, width - part.shape[1])) for part in prefix_shards]
        torch.testing.assert_close(shard, shards[sp_rank])
        shards[sp_rank] = shard
        return torch.cat(shards, dim=dim)

    sp.all_gather = gather
    monkeypatch.setattr(torch.distributed, "all_reduce", align)
    monkeypatch.setattr(runner.routed_experts.quant_method, "apply", dispatch)
    out = runner(x.flatten(0, 1), scores.flatten(0, 1), layout=layout)
    torch.testing.assert_close(out.view_as(x), reference)


def test_tp_loader_preserves_checkpoint_and_kernel_layout():
    group = SimpleNamespace(world_size=2, rank_in_group=1)
    experts = MindIESDRoutedExperts(2, 3, 4, group, None, MindIESDExpertMethod(None, ""), torch.float32)
    src = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    for shard, offset in (("w1", 0), ("w3", 2)):
        experts.weight_loader(experts.w13_weight, src, "weight", shard_id=shard, expert_id=0)
        torch.testing.assert_close(experts.w13_weight[0, offset : offset + 2], src[2:])
    experts.weight_loader(experts.w2_weight, src.T, "weight", shard_id="w2", expert_id=0)
    torch.testing.assert_close(experts.w2_weight[0], src.T[:, 2:])
    assert experts.w13_weight.transpose(1, 2).is_contiguous()


def test_offline_mxfp8_loads_ep_local_weights_and_scale_bytes():
    group = SimpleNamespace(world_size=2, rank_in_group=1)
    method = MindIESDExpertMethod(None, "")
    method.mode, method.offline = "mxfp8", True
    experts = MindIESDRoutedExperts(2, 64, 128, None, group, method, torch.bfloat16)
    for shard in ("w2", "w3", "w1"):
        down = shard == "w2"
        weight = experts.w2_weight if down else experts.w13_weight
        scale = experts.w2_weight_scale if down else experts.w13_weight_scale
        n, k = (64, 128) if down else (128, 64)
        values = torch.ones(n, k).to(torch.float8_e4m3fn)
        scales = torch.arange(n * k // 32, dtype=torch.uint8).reshape(n, -1)
        assert not experts.weight_loader(weight, values, "weight", shard_id=shard, expert_id=0, return_success=True)
        experts.weight_loader(weight, values, "weight", shard_id=shard, expert_id=1)
        with pytest.raises(ValueError, match="Incomplete offline"):
            method.process_weights_after_loading(experts)
        experts.weight_loader(scale, scales, "scale", shard_id=shard, expert_id=1)
        offset = 128 if shard == "w3" else 0
        torch.testing.assert_close(scale[0, :, offset : offset + n], scales.reshape(n, -1, 2).transpose(0, 1))
    method.process_weights_after_loading(experts)
    method.process_weights_after_loading(experts)


@pytest.mark.parametrize("ep", [False, True])
def test_sp_layout_keeps_batch_order_and_replicated_prefix(ep):
    runner = MindIESDFusedMoE.__new__(MindIESDFusedMoE)
    torch.nn.Module.__init__(runner)
    runner.inputs_sharded = ep
    runner.independent_inputs = False
    calls = []

    def compute(rows, scores, sharded):
        calls.append((rows.shape[0], sharded))
        return rows + scores

    runner._forward_rows = compute
    x = torch.arange(24).reshape(8, 3)
    layout = runner.make_token_layout(prefix_tokens=1, valid_tokens=3, padded_tokens=4)
    out = runner(x, x, layout=layout)
    torch.testing.assert_close(out.view(2, 4, 3)[:, :3], 2 * x.view(2, 4, 3)[:, :3])
    assert calls == ([(2, False), (6, True)] if ep else [(6, False)])


@pytest.mark.parametrize("activation", ["silu", "gelu_no_mul"])
def test_activation_controls_projection_count_and_kernel(monkeypatch, activation):
    parallel = SimpleNamespace(enable_eplb=False, enable_expert_parallel=False)
    monkeypatch.setattr(mindiesd_moe, "get_current_vllm_config", lambda: SimpleNamespace(parallel_config=parallel))
    monkeypatch.setattr(mindiesd_moe, "get_tp_group", lambda: None)
    calls = []

    def fused_moe(*, activation=None, **kwargs):
        calls.append((activation, kwargs))
        return kwargs["hidden_states"]

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_moe=fused_moe))
    runner = MindIESDFusedMoE(
        prefix="experts", num_experts=2, top_k=1, hidden_size=4, intermediate_size=8, activation=activation
    )
    layer = runner.routed_experts
    gated = activation == "silu"
    assert layer.w13_weight.shape == (2, 16 if gated else 8, 4)
    weight = torch.arange(32).reshape(8, 4).float()
    layer.weight_loader(layer.w13_weight, weight, "weight", shard_id="w1", expert_id=0)
    torch.testing.assert_close(layer.w13_weight[0, :8], weight)
    if not gated:
        with pytest.raises(ValueError, match="w3"):
            layer.weight_loader(layer.w13_weight, weight, "weight", shard_id="w3", expert_id=0)
    runner(torch.ones(1, 4), torch.zeros(1, 2))
    name, kwargs = calls[0]
    assert name == (None if gated else "gelu")
    assert kwargs.get("use_fused_op", True) is gated
    assert kwargs["w13_weight"].shape == (2, 4, 16 if gated else 8)


def test_online_non_gated_mxfp8_handles_480_local_width():
    method = MindIESDExpertMethod(None, "")
    method.mode = "mxfp8"
    tp = SimpleNamespace(world_size=4, rank_in_group=0)
    layer = MindIESDRoutedExperts(2, 64, 1920, tp, None, method, torch.bfloat16, is_gated=False)
    assert layer.w2_weight.shape == (2, 64, 480)
    assert layer.w2_weight_scale.shape == (2, 8, 64, 2)
    with pytest.raises(ValueError, match="divisible by 64"):
        MindIESDRoutedExperts(2, 64, 1920, tp, None, method, torch.bfloat16)
