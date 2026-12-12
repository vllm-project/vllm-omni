# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qualification, live-shape probe, and bit-exactness tests for single-pass fused 5D VAE RMSNorm."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers import vae_norm_epilogue as rn
from vllm_omni.diffusion.layers import vae_rms_norm as vrn
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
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


@pytest.mark.cpu
@pytest.mark.parametrize(
    "version,cuda_ver,hip_ver,device,capability,expected",
    [
        ("2.13.0+cu130", "13.0", None, "cuda:0", (12, 0), True),
        ("2.13.1+cu130", "13.0", None, "cuda:1", (12, 0), True),
        ("2.13.0+cu130", "13.0", None, "cuda:0", (8, 0), False),
        ("2.13.0+cu130", "13.0", None, "cuda:0", (8, 9), False),
        ("2.13.0+cu130", "13.0", None, "cuda:0", (9, 0), False),
        ("2.13.0+cu130", "13.0", None, "cuda:0", (10, 0), False),
        ("2.13.0+cu130", "13.0", None, "cuda:0", (10, 3), False),
        ("2.12.0+cu128", "12.8", None, "cuda:0", (12, 0), False),
        ("2.13.0", None, None, "cuda:0", (12, 0), False),
        ("2.13.0", "13.0", "7.0", "cuda:0", (12, 0), False),
        ("2.13.0+cu130", "13.0", None, "cpu", (12, 0), False),
    ],
)
def test_supports_fused_rms_norm_stack_and_capability(
    monkeypatch,
    version: str,
    cuda_ver: str | None,
    hip_ver: str | None,
    device: str,
    capability: tuple[int, int],
    expected: bool,
) -> None:
    backend = Mock()
    backend.get_device_capability.return_value = capability
    monkeypatch.setattr(rn, "HAS_TRITON", True)
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=backend))
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.version, "cuda", cuda_ver)
    monkeypatch.setattr(torch.version, "hip", hip_ver)
    assert rn.supports_fused_rms_norm(torch.device(device)) is expected


@pytest.mark.cpu
@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0), (10, 0), (10, 3)])
@torch.no_grad()
def test_unqualified_device_declines_before_probe_or_launch(monkeypatch, capability: tuple[int, int]) -> None:
    device = torch.device("cuda", 0)
    backend = Mock()
    backend.get_device_capability.return_value = capability
    monkeypatch.setattr(rn, "HAS_TRITON", True)
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=backend))
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(rn, "_FUSED_NORM_EXACT_CACHE", {})
    monkeypatch.setattr(
        rn,
        "_launch_rms_norm_fused",
        Mock(side_effect=AssertionError("unqualified device must not launch fused kernel")),
    )

    x = Mock(device=device, dtype=torch.bfloat16, shape=(1, 96, 4096), nbytes=1024**3)
    x.dim.return_value = 3
    x.is_contiguous.return_value = True
    x.stride.return_value = (96 * 4096, 4096, 1)
    x.data_ptr.return_value = 256
    x.element_size.return_value = 2
    gamma = Mock(device=device, dtype=torch.bfloat16, shape=(96,))
    gamma.is_contiguous.return_value = True

    assert rn.rms_norm_fused(x, gamma, 1.0, check_l2_threshold=False) is None
    assert not rn._FUSED_NORM_EXACT_CACHE


@pytest.mark.cpu
def test_as_norm_rows_handles_dense_layouts_with_and_without_denom() -> None:
    x3 = torch.randn(2, 64, 16)
    res3 = rn.as_norm_rows(x3)
    assert res3 is not None
    x3_rows, d3_rows, restore3 = res3
    assert x3_rows.shape == (2, 64, 16) and d3_rows is None
    assert restore3(x3_rows).shape == x3.shape
    assert rn.as_norm_rows(x3, torch.ones(2, 1, 16)) is None

    x4 = torch.randn(2, 64, 4, 8)
    d4 = torch.ones(2, 1, 4, 8)
    res4 = rn.as_norm_rows(x4, d4)
    assert res4 is not None
    x4_rows, d4_rows, restore4 = res4
    assert x4_rows.shape == (2, 64, 32) and d4_rows is not None and d4_rows.shape == (2, 1, 32)
    assert restore4(x4_rows).stride() == x4.stride()

    x5_fm = torch.randn(1, 2, 64, 4, 8).permute(0, 2, 1, 3, 4)
    d5_fm = torch.ones(1, 2, 1, 4, 8).permute(0, 2, 1, 3, 4)
    res5 = rn.as_norm_rows(x5_fm, d5_fm)
    assert res5 is not None
    x5_rows, d5_rows, restore5 = res5
    assert x5_rows.shape == (2, 64, 32) and d5_rows is not None and d5_rows.shape == (2, 1, 32)
    assert restore5(x5_rows).stride() == x5_fm.stride()
    assert rn.as_norm_rows(x5_fm, torch.ones(1, 1, 2, 8, 4).transpose(3, 4)) is None


@pytest.mark.cpu
@torch.no_grad()
def test_probe_oom_and_mismatch_cache_decline_and_fall_back(monkeypatch) -> None:
    x = torch.randn(1, 64, 1, 4, 8, dtype=torch.bfloat16)
    backend = Mock()
    backend.is_current_stream_capturing.return_value = False
    backend.mem_get_info.return_value = (10**12, 10**12)
    backend.memory_reserved.return_value = 0
    backend.memory_allocated.return_value = 0
    monkeypatch.setattr(rn, "supports_fused_rms_norm", lambda _dev: True)
    monkeypatch.setattr(rn, "in_multi_gpu_spatial_decode", lambda: False)
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=backend))

    cache: dict = {}
    monkeypatch.setattr(rn, "_FUSED_NORM_EXACT_CACHE", cache)
    oom_launch = Mock(side_effect=torch.OutOfMemoryError("simulated OOM"))
    monkeypatch.setattr(rn, "_launch_rms_norm_fused", oom_launch)
    assert rn.fused_rms_norm_is_exact(x, silu=True, probe_upcast=True) is False
    assert oom_launch.call_count == 1
    assert cache[(str(x.device), x.dtype, tuple(x.shape), x.stride(), True, True)] is False
    assert rn.fused_rms_norm_is_exact(x, silu=True, probe_upcast=True) is False
    assert oom_launch.call_count == 1

    cache.clear()
    mismatch_launch = Mock(side_effect=lambda rows, *_a, **_kw: torch.zeros_like(rows))
    monkeypatch.setattr(rn, "_launch_rms_norm_fused", mismatch_launch)
    assert rn.fused_rms_norm_is_exact(x, silu=True, probe_upcast=True) is False
    assert mismatch_launch.call_count == 1
    assert cache[(str(x.device), x.dtype, tuple(x.shape), x.stride(), True, True)] is False

    norm = _ChannelFirstRMSNorm(64, torch.bfloat16, torch.device("cpu"))
    norm.gamma.normal_()
    monkeypatch.setattr(rn, "on_kernel_device", lambda _t: True)
    monkeypatch.setattr(rn, "_device_l2_bytes", lambda _dev: 1)
    monkeypatch.setattr(rn, "rms_norm_scale", lambda *_a, **_kw: None)
    out = vrn.rms_norm_fastpath(norm, x, silu=True, probe_reduction=True)
    assert out is not None
    assert mismatch_launch.call_count == 1
    assert _bits_equal(out, norm.reference(x, silu=True, upcast=True))


@hardware_test(res={"cuda": "RTX5090"}, num_cards=1)
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("channels", [64, 96, 160, 192, 256])
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("probe_upcast", [False, True])
def test_rms_norm_fused_is_bitwise_exact_on_qualified_stack(
    dtype: torch.dtype,
    channels: int,
    silu: bool,
    probe_upcast: bool,
) -> None:
    if not current_omni_platform.is_cuda():
        pytest.skip("CUDA platform required")
    device = torch.device(current_omni_platform.device_type)
    if not rn.supports_fused_rms_norm(device):
        pytest.skip("Qualified CUDA stack (SM120 + PyTorch 2.13) required")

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
        check_l2_threshold=False,
    )
    assert actual is not None
    assert _bits_equal(actual, expected)
    # Verify exact single-channel NaN propagation across sibling channels in column 2.
    assert torch.isnan(actual[0, :, 2]).all()
    # Verify signed zeros are canonicalized identically to ``+ 0.0`` (and SiLU of +0.0).
    assert torch.equal(actual[:, :, 0:2].view(torch.int16), expected[:, :, 0:2].view(torch.int16))
    assert torch.equal(actual[:, :, 4:].view(torch.int16), expected[:, :, 4:].view(torch.int16))


@hardware_test(res={"cuda": "RTX5090"}, num_cards=1)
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
    if not current_omni_platform.is_cuda():
        pytest.skip("CUDA platform required")
    device = torch.device(current_omni_platform.device_type)
    if not rn.supports_fused_rms_norm(device):
        pytest.skip("Qualified CUDA stack (SM120 + PyTorch 2.13) required")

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


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.no_grad()
def test_unqualified_and_spatial_decode_fall_back_to_two_pass(monkeypatch) -> None:
    if not current_omni_platform.is_cuda():
        pytest.skip("CUDA platform required")
    device = torch.device(current_omni_platform.device_type)
    torch.manual_seed(7)
    norm = _ChannelFirstRMSNorm(96, torch.bfloat16, device)
    norm.gamma.normal_()
    x = torch.randn(1, 96, 2, 64, 64, device=device, dtype=torch.bfloat16)
    expected = norm.reference(x, silu=True, upcast=True)

    monkeypatch.setattr(rn, "_device_l2_bytes", lambda _dev: 1024)
    monkeypatch.setattr(
        rn,
        "_launch_rms_norm_fused",
        Mock(side_effect=AssertionError("fallback path must not launch fused kernel")),
    )

    # Unqualified capability must keep the existing two-pass lossless path.
    monkeypatch.setattr(rn, "supports_fused_rms_norm", lambda _dev: False)
    fallback_unqualified = vrn.rms_norm_fastpath(norm, x, silu=True, probe_reduction=True)
    assert fallback_unqualified is not None
    assert _bits_equal(fallback_unqualified, expected)

    # Multi-rank spatial decode must also decline the single-pass kernel and fall back cleanly.
    monkeypatch.setattr(rn, "supports_fused_rms_norm", lambda _dev: True)
    monkeypatch.setattr(rn, "in_multi_gpu_spatial_decode", lambda: True)
    fallback_spatial = vrn.rms_norm_fastpath(norm, x, silu=True, probe_reduction=True)
    assert fallback_spatial is not None
    assert _bits_equal(fallback_spatial, expected)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.no_grad()
def test_rms_norm_fused_input_guards(monkeypatch) -> None:
    if not current_omni_platform.is_cuda():
        pytest.skip("CUDA platform required")
    device = torch.device(current_omni_platform.device_type)
    gamma96 = torch.ones(96, device=device, dtype=torch.bfloat16)
    small = torch.randn(1, 96, 1024, device=device, dtype=torch.bfloat16)

    # CPU tensors are always declined by qualification before shape/alignment checks.
    assert rn.rms_norm_fused(small.cpu(), gamma96.cpu(), 1.0, check_l2_threshold=False) is None

    # Exercise all input, alignment, and L2-threshold guards directly on any CUDA GPU
    # (including L4) without requiring an SM120 probe or kernel launch.
    monkeypatch.setattr(rn, "supports_fused_rms_norm", lambda dev: dev.type == "cuda")
    monkeypatch.setattr(rn, "in_multi_gpu_spatial_decode", lambda: False)
    monkeypatch.setattr(
        rn,
        "fused_rms_norm_is_exact",
        Mock(side_effect=AssertionError("guarded input must decline before live probe")),
    )
    monkeypatch.setattr(
        rn,
        "_launch_rms_norm_fused",
        Mock(side_effect=AssertionError("guarded input must not launch fused kernel")),
    )

    assert rn.rms_norm_fused(small, gamma96, 1.0, check_l2_threshold=True) is None

    # fp32, mismatched dtypes, non-contiguous, unsupported channel counts, odd spatial, and unaligned pointers.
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


@hardware_test(res={"cuda": "RTX5090"}, num_cards=1)
@torch.no_grad()
def test_rms_norm_fused_live_probe_cache_and_capture(monkeypatch) -> None:
    if not current_omni_platform.is_cuda():
        pytest.skip("CUDA platform required")
    device = torch.device(current_omni_platform.device_type)
    if not rn.supports_fused_rms_norm(device):
        pytest.skip("Qualified CUDA stack (SM120 + PyTorch 2.13) required")

    gamma96 = torch.ones(96, device=device, dtype=torch.bfloat16)
    small = torch.randn(1, 96, 1024, device=device, dtype=torch.bfloat16)
    assert rn.rms_norm_fused(small, gamma96, 1.0, check_l2_threshold=False) is not None

    # During CUDA graph capture or insufficient free memory, probe declines without poisoning the cache.
    cache: dict = {}
    monkeypatch.setattr(rn, "_FUSED_NORM_EXACT_CACHE", cache)
    device_module = torch.get_device_module(device)
    monkeypatch.setattr(device_module, "is_current_stream_capturing", lambda: True)
    assert rn.fused_rms_norm_is_exact(small) is False
    assert not cache
    monkeypatch.setattr(device_module, "is_current_stream_capturing", lambda: False)

    monkeypatch.setattr(device_module, "mem_get_info", lambda _dev: (0, 1))
    monkeypatch.setattr(device_module, "memory_reserved", lambda _dev: 0)
    monkeypatch.setattr(device_module, "memory_allocated", lambda _dev: 0)
    assert rn.fused_rms_norm_is_exact(small) is False
    assert not cache
    monkeypatch.undo()

    # Probe cache keys include live shape and layout (contiguous vs frame-major 5D do not alias).
    cache = {}
    monkeypatch.setattr(rn, "_FUSED_NORM_EXACT_CACHE", cache)
    x_cont = torch.randn(1, 96, 2, 32, 32, device=device, dtype=torch.bfloat16)
    x_fm = x_cont.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4)
    x_other = torch.randn(1, 96, 2, 32, 64, device=device, dtype=torch.bfloat16)
    assert rn.fused_rms_norm_is_exact(x_cont, silu=True, probe_upcast=True) is True
    assert rn.fused_rms_norm_is_exact(x_fm, silu=True, probe_upcast=True) is True
    assert rn.fused_rms_norm_is_exact(x_other, silu=True, probe_upcast=True) is True
    assert len(cache) == 3
    assert (str(x_cont.device), torch.bfloat16, tuple(x_cont.shape), x_cont.stride(), True, True) in cache
    assert (str(x_fm.device), torch.bfloat16, tuple(x_fm.shape), x_fm.stride(), True, True) in cache
    assert (str(x_other.device), torch.bfloat16, tuple(x_other.shape), x_other.stride(), True, True) in cache
