# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import ComfyFP8LinearMethod
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu import is_a5

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A5"}, num_cards=1)
def test_comfy_fp8_matmul_matches_dequantized_projection() -> None:
    if not current_omni_platform.is_npu() or not is_a5():
        pytest.skip("requires an Ascend A5")
    device = current_omni_platform.get_torch_device()
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(2, 32, 128, generator=generator).bfloat16()
    weight = torch.randn(256, 128, generator=generator).to(torch.float8_e4m3fn)
    layer = nn.Module()
    layer.register_buffer("weight", weight.view(torch.uint8).to(device))
    layer.register_buffer("comfy_input_scale", torch.tensor([0.25], device=device))
    layer.register_buffer("comfy_weight_scale", torch.tensor([0.5], device=device))

    actual = ComfyFP8LinearMethod().apply(layer, inputs.to(device))
    quantized = (inputs.float() / 0.25).to(torch.float8_e4m3fn)
    expected = nn.functional.linear(quantized.float() * 0.25, weight.float() * 0.5)
    torch.testing.assert_close(actual.cpu(), expected.bfloat16(), rtol=0.01, atol=0.01)
