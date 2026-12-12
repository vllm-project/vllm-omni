# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.platforms.npu.layers.moe.mindiesd_moe import (
    MindIESDExpertMethod,
    MindIESDFusedMoE,
    MindIESDRoutedExperts,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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
