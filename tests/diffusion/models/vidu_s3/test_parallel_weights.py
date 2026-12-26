# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoE
from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("rank", range(4))
def test_merge_bf16_experts_along_ffn_dimension(tmp_path, monkeypatch, rank):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    monkeypatch.setattr("vllm_omni.diffusion.layers.fused_moe.FusedMoE", lambda **kwargs: nn.Identity())
    model = nn.Module()
    model.experts = MoE(4, 8, 8, 2, object(), quantized=False, parallel_mode="ep").experts
    fc1 = torch.arange(256).reshape(4, 8, 4, 2).bfloat16()
    fc2 = -torch.arange(256).reshape(4, 8, 2, 4).bfloat16()
    checkpoint = tmp_path / "weights.safetensors"
    save_file({"experts.linear_fc1.weight": fc1, "experts.linear_fc2.weight": fc2}, checkpoint)
    load_weights(model, checkpoint, tp_rank=rank, tp_size=4)
    for owner_index, expert in enumerate((2 * rank, 2 * rank + 1)):
        expected_fc1 = fc1[:, expert].transpose(0, 1).reshape(4, 8)
        torch.testing.assert_close(model.experts.linear_fc1.weight[owner_index], expected_fc1)
        torch.testing.assert_close(model.experts.linear_fc2.weight[owner_index], fc2[:, expert].reshape(8, 4))
