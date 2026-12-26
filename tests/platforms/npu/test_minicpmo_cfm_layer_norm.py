# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o Code2Wav FP32 residual LayerNorm on Ascend 950."""

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


@pytest.mark.parametrize("gated", [False, True])
@torch.inference_mode()
def test_large_cfm_residual_layer_norm(gated):
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models.minicpmo_cfm_layer_norm import fused_residual_layer_norm

    generator = torch.Generator().manual_seed(0)
    x, branch = torch.randn(2, 8, 201, 512, generator=generator, dtype=torch.float32).unbind()
    weight, bias, gate = torch.randn(3, 512, generator=generator, dtype=torch.float32).unbind()
    expected = x + (branch * gate if gated else branch)
    normalized = F.layer_norm(expected, (512,), weight, bias, 1e-5)

    residual, output = fused_residual_layer_norm(
        x.to("npu"), branch.to("npu"), weight.to("npu"), bias.to("npu"), 1e-5, gate=gate.to("npu") if gated else None
    )
    torch.testing.assert_close(residual.cpu(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(output.cpu(), normalized, atol=2e-5, rtol=2e-5)
