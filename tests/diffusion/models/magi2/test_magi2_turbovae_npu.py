# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU parity and memory-bound tests for MAGI-2 TurboVAED upsampling and RMSNorm fallback."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2 import turbo_vae

pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.core_model,
    *hardware_marks(res={"npu": "A2"}, num_cards=1),
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]


@pytest.fixture(autouse=True)
def _npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an NPU")
    torch.manual_seed(42)


@pytest.mark.parametrize("mode", ["nearest", "nearest-exact"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 64, 13, 19), (2, 128, 32, 48)])
@pytest.mark.parametrize("non_contiguous", [False, True])
@torch.inference_mode()
def test_wan_upsample_npu_bit_exact(mode, dtype, shape, non_contiguous):
    up = turbo_vae._WanUpsample(scale_factor=(2.0, 2.0), mode=mode)
    x = torch.randn(shape, device="npu", dtype=dtype)
    if non_contiguous:
        x = x.transpose(-1, -2)
    actual = up(x)
    expected = nn.Upsample.forward(up, x.float()).type_as(x)
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    view_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(actual.contiguous().view(view_dtype), expected.contiguous().view(view_dtype))


@torch.inference_mode()
def test_wan_upsample_npu_guards_keep_fp32_path(monkeypatch):
    from vllm_omni.platforms import npu as npu_platform

    seen_dtypes: list[torch.dtype] = []
    orig_forward = nn.Upsample.forward

    def spy_forward(self, tensor):
        seen_dtypes.append(tensor.dtype)
        return orig_forward(self, tensor)

    monkeypatch.setattr(nn.Upsample, "forward", spy_forward)
    x = torch.randn((2, 16, 8, 8), device="npu", dtype=torch.bfloat16)

    up_nearest = turbo_vae._WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact")
    up_bilinear = turbo_vae._WanUpsample(scale_factor=(2.0, 2.0), mode="bilinear")
    _ = up_nearest(x)
    _ = up_bilinear(x)
    with monkeypatch.context() as patch:
        patch.setattr(npu_platform, "is_a5", lambda *_a, **_kw: False)
        _ = up_nearest(x)
    with monkeypatch.context() as patch:
        patch.setattr(torch.compiler, "is_compiling", lambda: True)
        _ = up_nearest(x)
    with torch.enable_grad():
        _ = up_nearest(x)

    expected_first = torch.bfloat16 if npu_platform.is_a5(x.device) else torch.float32
    assert seen_dtypes == [expected_first, torch.float32, torch.float32, torch.float32, torch.float32]


@torch.inference_mode()
def test_wan_upsample_npu_bounds_peak_memory():
    from vllm_omni.platforms.npu import is_a5

    if not is_a5():
        pytest.skip("Direct BF16 nearest-exact upsampling is scoped to Ascend A5")
    up = turbo_vae._WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact")
    x = torch.randn((16, 128, 180, 320), device="npu", dtype=torch.bfloat16)

    def measure(fn) -> tuple[torch.Tensor, int]:
        torch.npu.synchronize()
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
        base = torch.npu.memory_allocated()
        out = fn()
        torch.npu.synchronize()
        return out, torch.npu.max_memory_allocated() - base

    expected, peak_fp32 = measure(lambda: nn.Upsample.forward(up, x.float()).type_as(x))
    actual, peak_direct = measure(lambda: up(x))
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert peak_fp32 - peak_direct > (1400 << 20)


@pytest.mark.parametrize("activation", [None, nn.SiLU(), nn.ReLU()])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cap_bytes", [1, 300_000, 256 << 20, 0])
@pytest.mark.parametrize("non_contiguous", [False, True])
@torch.inference_mode()
def test_turbo_rmsnorm_npu_frame_chunk_bit_exact(monkeypatch, activation, dtype, cap_bytes, non_contiguous):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    monkeypatch.setattr(turbo_vae_norm, "try_rmsnorm_activation", lambda *_a, **_kw: None)
    norm = turbo_vae._RMSNorm(1e-8)
    x = torch.randn((2, 64, 5, 13, 19), device="npu", dtype=dtype)
    if non_contiguous:
        x = x.transpose(-1, -2)
    x_orig = x.clone()

    with monkeypatch.context() as patch:
        patch.setattr(turbo_vae, "_NPU_RMS_NORM_WORKSPACE_BYTES", 0)
        expected = norm(x, activation)

    monkeypatch.setattr(turbo_vae, "_NPU_RMS_NORM_WORKSPACE_BYTES", cap_bytes)
    actual = norm(x, activation)

    view_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(x.contiguous().view(view_dtype), x_orig.contiguous().view(view_dtype))
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    if dtype == torch.bfloat16:
        assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@torch.inference_mode()
def test_turbo_rmsnorm_npu_mindiesd_precedence_and_bypass_guards(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    norm = turbo_vae._RMSNorm(1e-8)
    x_multi = torch.randn((1, 64, 4, 8, 8), device="npu", dtype=torch.bfloat16)

    sentinel = torch.empty_like(x_multi)
    with monkeypatch.context() as patch:
        patch.setattr(turbo_vae_norm, "try_rmsnorm_activation", lambda *_a, **_kw: sentinel)
        patch.setattr(
            turbo_vae,
            "_rms_norm_frame_chunk",
            lambda *_a, **_kw: pytest.fail("unexpected fallback when MindIE-SD handles norm"),
        )
        assert norm(x_multi, nn.SiLU()) is sentinel

    monkeypatch.setattr(turbo_vae_norm, "try_rmsnorm_activation", lambda *_a, **_kw: None)
    monkeypatch.setattr(turbo_vae, "_NPU_RMS_NORM_WORKSPACE_BYTES", 1)

    x_one = torch.randn((1, 64, 1, 8, 8), device="npu", dtype=torch.bfloat16)
    expected_one = (x_one * torch.rsqrt(x_one.float().pow(2).mean(1, keepdim=True) + 1e-8)).to(x_one.dtype)
    assert torch.equal(norm(x_one).view(torch.int16), expected_one.view(torch.int16))

    x_batch_one_frame = torch.randn((2, 64, 1, 8, 8), device="npu", dtype=torch.bfloat16)
    expected_b2 = (x_batch_one_frame * torch.rsqrt(x_batch_one_frame.float().pow(2).mean(1, keepdim=True) + 1e-8)).to(
        x_batch_one_frame.dtype
    )
    assert torch.equal(norm(x_batch_one_frame).view(torch.int16), expected_b2.view(torch.int16))

    monkeypatch.setattr(
        turbo_vae,
        "_rms_norm_frame_chunk",
        lambda *_a, **_kw: pytest.fail("unexpected NPU frame chunking under torch.compile"),
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    actual = norm(x_multi, nn.SiLU())
    expected = nn.SiLU()((x_multi * torch.rsqrt(x_multi.float().pow(2).mean(1, keepdim=True) + 1e-8)).to(x_multi.dtype))
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("activation", [None, nn.SiLU(), nn.ReLU()])
@torch.inference_mode()
def test_turbo_rmsnorm_npu_fallback_bounds_peak_memory(monkeypatch, activation):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    monkeypatch.setattr(turbo_vae_norm, "try_rmsnorm_activation", lambda *_a, **_kw: None)
    norm = turbo_vae._RMSNorm(1e-8)
    x = torch.randn((1, 128, 16, 360, 640), device="npu", dtype=torch.bfloat16)

    def measure(cap: int) -> tuple[torch.Tensor, int]:
        with monkeypatch.context() as patch:
            patch.setattr(turbo_vae, "_NPU_RMS_NORM_WORKSPACE_BYTES", cap)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()
            base = torch.npu.memory_allocated()
            out = norm(x, activation)
            torch.npu.synchronize()
            return out, torch.npu.max_memory_allocated() - base

    expected, peak_unchunked = measure(0)
    actual, peak_chunked = measure(turbo_vae._NPU_RMS_NORM_WORKSPACE_BYTES)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    out_bytes = x.numel() * x.element_size()
    assert peak_chunked - out_bytes <= turbo_vae._NPU_RMS_NORM_WORKSPACE_BYTES + (16 << 20)
    assert peak_unchunked - peak_chunked > (2000 << 20)
