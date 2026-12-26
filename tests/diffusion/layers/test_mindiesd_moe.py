# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.layers.fused_moe import LocalExpertWeights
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


def test_accepts_silu_enum(monkeypatch):
    config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=False, enable_expert_parallel=False))
    monkeypatch.setattr(mindiesd_moe, "get_current_vllm_config", lambda: config)
    MindIESDFusedMoE(
        prefix="", num_experts=2, top_k=1, hidden_size=4, intermediate_size=8, tp_size=1, activation=MoEActivation.SILU
    )


@pytest.mark.parametrize("activation", ["gelu_no_mul", MoEActivation.GELU_NO_MUL])
def test_gelu_no_mul_requires_local_weights(activation):
    with pytest.raises(ValueError, match="without local_weights"):
        MindIESDFusedMoE(
            prefix="experts", num_experts=2, top_k=1, hidden_size=4, intermediate_size=8, activation=activation
        )


def test_local_weights_reject_gated_activation():
    local = LocalExpertWeights(
        torch.nn.Identity(), torch.nn.Identity(), Mock(spec=torch.distributed.ProcessGroup), False
    )
    with pytest.raises(ValueError, match="require activation='gelu_no_mul'"):
        MindIESDFusedMoE(
            prefix="experts",
            num_experts=2,
            top_k=1,
            hidden_size=4,
            intermediate_size=8,
            local_weights=local,
            reduce_results=False,
        )
