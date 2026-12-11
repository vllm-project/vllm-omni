# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bit-exactness and guard tests for the single-pass fused 5D NCDHW VAE RMSNorm kernel."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.layers import vae_norm_epilogue as rn
from vllm_omni.diffusion.layers import vae_rms_norm as vrn
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="CUDA platform required"),
]


class _ChannelFirstRMSNorm(nn.Module):
    """Minimal WanRMS_norm-compatible module for isolated layer tests."""

    def __init__(self, channels: int, dtype: torch.dtype, device: torch.device, *, images: bool = False) -> None:
        super().__init__()
        self.channel_first = True
        self.scale = float(channels**0.5)
        self.bias = 0.0
        shape = (channels, 1, 1) if images else (channels, 1, 1, 1)
        self.gamma = nn.Parameter(torch.empty(shape, dtype=dtype, device=device))

    def reference(self, x: torch.Tensor, *, silu: bool = False, upcast: bool = True) -> torch.Tensor:
        if upcast:
            denom = x.float().norm(2, 1, keepdim=True).clamp_min(1e-12)
        else:
            denom = torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32).clamp_min(1e-12)
        out = (x.float() / denom).to(x.dtype) * self.scale * self.gamma + self.bias
        return F.silu(out) if silu else out


def _bits_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    int_dtype = torch.int16 if actual.element_size() == 2 else torch.int32
    same_bits = actual.view(int_dtype) == expected.view(int_dtype)
    both_nan = torch.isnan(actual) & torch.isnan(expected)
    return bool((same_bits | both_nan).all().item())


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("channels", [64, 96, 160, 192, 256])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("probe_upcast", [False, True])
@pytest.mark.parametrize("spatial_shard", [False, True])
def test_rms_norm_fused_is_bitwise_exact(
    dtype: torch.dtype,
    channels: int,
    silu: bool,
    probe_upcast: bool,
    spatial_shard: bool,
) -> None:
    device = torch.device(current_omni_platform.device_type)
    torch.manual_seed(0)
    x = torch.randn(2, channels, 4096, device=device, dtype=dtype)
    # Cover signed zeros, all-zero column (1e-12 clamp), single-channel NaN propagation, and Inf.
    x[:, :, 0] = 0.0
    x[:, :, 1] = -0.0
    x[0, 0, 2] = float("nan")
    x[0, 1:, 2] = 1.0
    x[:, :, 3] = float("inf")
    x[0, 0, 4] = -0.0
    x[0, 1:, 4] = 0.0
    gamma = torch.randn(channels, device=device, dtype=dtype)
    scale = float(channels**0.5)

    if probe_upcast:
        denom = x.float().norm(2, 1, keepdim=True).clamp_min(1e-12)
    else:
        denom = torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32).clamp_min(1e-12)
    expected = (x.float() / denom).to(dtype) * scale * gamma.view(1, channels, 1) + 0.0
    if silu:
        expected = F.silu(expected)

    actual = rn.rms_norm_fused(
        x,
        gamma,
        scale,
        silu=silu,
        probe_upcast=probe_upcast,
        spatial_shard=spatial_shard,
        check_l2_threshold=False,
    )
    assert actual is not None
    assert _bits_equal(actual, expected)
    # Verify exact single-channel NaN propagation across sibling channels in column 2.
    assert torch.isnan(actual[0, :, 2]).all()
    # Verify signed zeros are canonicalized identically to ``+ 0.0`` (and SiLU of +0.0).
    assert torch.equal(actual[:, :, 0:2].view(torch.int16), expected[:, :, 0:2].view(torch.int16))
    assert torch.equal(actual[:, :, 4:].view(torch.int16), expected[:, :, 4:].view(torch.int16))


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["contiguous", "frame_major"])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_rms_norm_fastpath_dispatches_single_pass_when_spilling_l2(
    monkeypatch,
    dtype: torch.dtype,
    layout: str,
    silu: bool,
    autocast: bool,
) -> None:
    device = torch.device(current_omni_platform.device_type)
    torch.manual_seed(3)
    norm = _ChannelFirstRMSNorm(96, dtype, device)
    norm.gamma.normal_()
    x = torch.randn(1, 96, 2, 64, 64, device=device, dtype=dtype)
    if layout == "frame_major":
        x = x.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4)
    bias = torch.randn(96, device=device, dtype=dtype) * 0.1

    # Lower the L2 threshold so this compact test exercises the single-pass dispatch path
    # without allocating a >100 MB activation.
    monkeypatch.setattr(rn, "_device_l2_bytes", lambda _dev: 1024)
    # Fail if the fallback 2-pass path runs instead of the single-pass fused kernel.
    monkeypatch.setattr(vrn, "fp32_channel_norm", lambda *args, **kwargs: pytest.fail("fallback norm should not run"))

    with torch.autocast(device.type, dtype=dtype, enabled=autocast):
        expected = norm.reference(x + bias.view(1, -1, 1, 1, 1), silu=silu, upcast=True)
        actual = vrn.rms_norm_fastpath(norm, x, silu=silu, bias=bias, probe_reduction=True)

    assert actual is not None
    assert actual.dtype == expected.dtype
    assert actual.stride() == expected.stride()
    assert _bits_equal(actual, expected)


@torch.no_grad()
def test_rms_norm_fused_declines_ineligible_inputs_and_capture(monkeypatch) -> None:
    device = torch.device(current_omni_platform.device_type)
    gamma96 = torch.ones(96, device=device, dtype=torch.bfloat16)

    # Small tensor stays within L2 cache when threshold checking is active.
    small = torch.randn(1, 96, 1024, device=device, dtype=torch.bfloat16)
    assert rn.rms_norm_fused(small, gamma96, 1.0, check_l2_threshold=True) is None
    assert rn.rms_norm_fused(small, gamma96, 1.0, check_l2_threshold=False) is not None

    # CPU, fp32, mismatched dtypes, non-contiguous, unsupported channel counts, odd spatial, and unaligned pointers.
    assert rn.rms_norm_fused(small.cpu(), gamma96.cpu(), 1.0, check_l2_threshold=False) is None
    assert rn.rms_norm_fused(small.float(), gamma96.float(), 1.0, check_l2_threshold=False) is None
    assert rn.rms_norm_fused(small, gamma96.half(), 1.0, check_l2_threshold=False) is None
    assert rn.rms_norm_fused(small.transpose(1, 2), gamma96, 1.0, check_l2_threshold=False) is None
    for bad_c in (16, 32, 48, 88, 320, 512):
        x_bad_c = torch.randn(1, bad_c, 1024, device=device, dtype=torch.bfloat16)
        g_bad_c = torch.ones(bad_c, device=device, dtype=torch.bfloat16)
        assert rn.rms_norm_fused(x_bad_c, g_bad_c, 1.0, check_l2_threshold=False) is None
    for bad_s in (1025, 1026, 1027):
        x_bad_s = torch.randn(1, 96, bad_s, device=device, dtype=torch.bfloat16)
        assert rn.rms_norm_fused(x_bad_s, gamma96, 1.0, check_l2_threshold=False) is None

    # Unaligned base pointer (2-byte offset breaks 8-byte vectorized output_vec_size=4 alignment).
    storage = torch.randn(96 * 1024 + 8, device=device, dtype=torch.bfloat16)
    unaligned = storage[1 : 1 + 96 * 1024].view(1, 96, 1024)
    assert rn.rms_norm_fused(unaligned, gamma96, 1.0, check_l2_threshold=False) is None

    # During CUDA graph capture on a cold cache entry, probe declines without poisoning the cache.
    monkeypatch.setattr(rn, "_FUSED_NORM_EXACT_CACHE", {})
    device_module = torch.get_device_module(device)
    monkeypatch.setattr(device_module, "is_current_stream_capturing", lambda: True)
    assert rn.fused_rms_norm_is_exact(device, torch.bfloat16, 96) is False
    assert not rn._FUSED_NORM_EXACT_CACHE
    monkeypatch.setattr(device_module, "is_current_stream_capturing", lambda: False)
    assert rn.fused_rms_norm_is_exact(device, torch.bfloat16, 96) is True
    assert rn._FUSED_NORM_EXACT_CACHE
