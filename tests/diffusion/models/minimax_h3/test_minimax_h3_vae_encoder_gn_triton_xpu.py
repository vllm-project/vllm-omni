# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3 import vae_encoder_gn_triton as gn_triton
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _device() -> torch.device:
    if not current_omni_platform.is_xpu() or not gn_triton.available():
        pytest.skip("needs an XPU with Triton")
    return current_omni_platform.get_torch_device()


def _reference(x, norm, per_frame, pads, reflect):
    batch, channels, depth, height, width = x.shape
    if per_frame:
        merged = x.permute(0, 2, 1, 3, 4).reshape(batch * depth, channels, height, width)
        y = F.group_norm(merged, norm.num_groups, norm.weight, norm.bias, norm.eps)
        y = y.view(batch, depth, channels, height, width).permute(0, 2, 1, 3, 4)
    else:
        y = F.group_norm(x, norm.num_groups, norm.weight, norm.bias, norm.eps)
    y = F.silu(y)
    if any(pads):
        y = F.pad(y, (*pads, 0, 0), mode="reflect" if reflect else "constant")
    return y


@hardware_test(res={"xpu": "B60"})
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("per_frame", [False, True])
@pytest.mark.parametrize(
    "shape, pads, reflect",
    [
        ((1, 128, 1, 40, 56), (0, 0, 0, 0), False),
        ((1, 128, 3, 33, 47), (1, 1, 1, 1), True),
        ((2, 256, 1, 24, 32), (1, 1, 1, 1), False),
        ((1, 512, 2, 16, 20), (0, 1, 0, 1), True),
    ],
)
def test_fused_group_norm_silu_matches_torch(shape, pads, reflect, per_frame, channels_last):
    device = _device()
    generator = torch.Generator(device="cpu").manual_seed(0)
    channels = shape[1]
    norm = nn.GroupNorm(32, channels, eps=1e-6).to(device)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(channels, generator=generator) * 0.5 + 1)
        norm.bias.copy_(torch.randn(channels, generator=generator) * 0.1)
    x = (torch.randn(shape, generator=generator) * 2 + 0.5).to(device)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    assert gn_triton.supports(x, norm)
    left, right, top, bottom = pads
    batch, _, depth, height, width = shape
    # Write into the interior of a larger buffer, as the fast path does with the padded conv input.
    buffer = torch.full((batch, channels, depth + 2, height + top + bottom, width + left + right), float("nan"))
    buffer = buffer.to(device)
    if channels_last:
        buffer = buffer.contiguous(memory_format=torch.channels_last_3d)
    out = buffer[:, :, 2:]

    gn_triton.fused_group_norm_silu(x, norm, out, per_frame=per_frame, pads=pads, reflect=reflect)

    expected = _reference(x, norm, per_frame, pads, reflect)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
    assert torch.isnan(buffer[:, :, :2]).all()


@hardware_test(res={"xpu": "B60"})
@pytest.mark.parametrize("per_frame", [False, True])
def test_fused_group_norm_silu_large_mean(per_frame):
    device = _device()
    generator = torch.Generator(device="cpu").manual_seed(1)
    norm = nn.GroupNorm(32, 128, eps=1e-6)
    x = torch.randn(1, 128, 2, 64, 64, generator=generator) * 1e-2 + 300.0
    out = torch.empty_like(x, device=device)

    gn_triton.fused_group_norm_silu(x.to(device), norm.to(device), out, per_frame=per_frame)

    # float64 on CPU: an fp32 GroupNorm loses the variance at this mean-to-spread ratio.
    expected = _reference(x.double(), norm.cpu().double(), per_frame, (0, 0, 0, 0), False).float()
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-2, atol=1e-2)


@hardware_test(res={"xpu": "B60"})
def test_fused_group_norm_silu_bf16_output():
    device = _device()
    generator = torch.Generator(device="cpu").manual_seed(2)
    norm = nn.GroupNorm(32, 256, eps=1e-6).to(device)
    x = torch.randn(1, 256, 1, 32, 48, generator=generator).to(device, torch.bfloat16)
    out = torch.empty(1, 256, 1, 34, 50, device=device, dtype=torch.bfloat16)

    gn_triton.fused_group_norm_silu(x, norm, out, per_frame=True, pads=(1, 1, 1, 1), reflect=True)

    expected = _reference(x.float(), norm, True, (1, 1, 1, 1), True)
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)
