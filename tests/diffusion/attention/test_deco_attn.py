# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.attention.backends.deco_attn import (
    DeCoAttentionBackend,
    DeCoAttentionImpl,
    deco_attention,
    deco_kernel_attention,
    fake_quant_e2m1,
    hadamard_128,
)
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _synthetic(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    b, sq, skv, hq, hkv, d = 1, 1536, 2048, 8, 2, 128

    def make(s, h, outlier_value):
        low = torch.randn(b, s, h, 16, generator=g) * 3
        out = low @ basis.T + 0.2 * torch.randn(b, s, h, d, generator=g)
        out[..., outlier_channels] = outlier_value + 0.1 * torch.randn(b, s, h, 4, generator=g)
        return out

    basis = torch.linalg.qr(torch.randn(d, 16, generator=g))[0]
    outlier_channels = torch.tensor([5, 37, 70, 101])
    q = make(sq, hq, 4.0) * 2
    k = make(skv, hkv, 6.0)
    v = torch.randn(b, skv, hkv, d, generator=g)
    return q, k, v


def _reference(q, k, v):
    rep = q.shape[2] // k.shape[2]
    out = torch.nn.functional.scaled_dot_product_attention(
        q.permute(0, 2, 1, 3),
        k.permute(0, 2, 1, 3).repeat_interleave(rep, dim=1),
        v.permute(0, 2, 1, 3).repeat_interleave(rep, dim=1),
    )
    return out.permute(0, 2, 1, 3)


def _rel_err(a, ref):
    return ((a - ref).norm() / ref.norm()).item()


def test_hadamard_128_is_orthonormal():
    h = hadamard_128("cpu")
    assert h.shape == (128, 128) and h.dtype == torch.float32
    torch.testing.assert_close(h @ h.T, torch.eye(128), atol=1e-5, rtol=0)


def test_fake_quant_e2m1_values():
    x = torch.tensor([0.26, 2.4, 2.6, 5.1, 7.0, -1.3])
    expected = torch.tensor([0.5, 2.0, 3.0, 6.0, 6.0, -1.5])
    torch.testing.assert_close(fake_quant_e2m1(x), expected)


def test_deco_error_is_below_half_of_nvfp4_error():
    q, k, v = _synthetic()
    ref = _reference(q, k, v)
    err_bf16 = _rel_err(deco_attention(q, k, v, mode="bf16"), ref)
    err_nvfp4 = _rel_err(deco_attention(q, k, v, mode="nvfp4"), ref)
    err_deco = _rel_err(deco_attention(q, k, v, mode="deco"), ref)
    assert err_bf16 < 0.01
    assert err_deco < 0.5 * err_nvfp4, (err_deco, err_nvfp4)


@pytest.mark.parametrize("mode", ["bf16", "fp8", "nvfp4", "deco"])
@pytest.mark.parametrize("v_format", ["fp8", "bf16"])
def test_output_shape_and_dtype(mode, v_format):
    g = torch.Generator().manual_seed(1)
    q = torch.randn(1, 300, 4, 128, generator=g, dtype=torch.bfloat16)
    k = torch.randn(1, 333, 2, 128, generator=g, dtype=torch.bfloat16)
    v = torch.randn(1, 333, 2, 128, generator=g, dtype=torch.bfloat16)
    out = deco_attention(q, k, v, mode=mode, v_format=v_format)
    assert out.shape == q.shape
    assert out.dtype == q.dtype


def test_registry_and_impl_match_function():
    assert DiffusionAttentionBackendEnum["DECO_ATTN"].get_class() is DeCoAttentionBackend
    assert DeCoAttentionBackend.get_impl_cls() is DeCoAttentionImpl
    assert DeCoAttentionBackend.supports_cross_head_geometry(8, 2)
    assert not DeCoAttentionBackend.supports_cross_head_geometry(8, 3)

    q, k, v = _synthetic()
    impl = DeCoAttentionImpl(num_heads=8, head_size=128, softmax_scale=128**-0.5, num_kv_heads=2)
    torch.testing.assert_close(impl.forward_native(q, k, v), deco_attention(q, k, v))


def test_impl_falls_back_to_sdpa_for_short_keys():
    g = torch.Generator().manual_seed(2)
    q = torch.randn(1, 64, 4, 128, generator=g)
    k = torch.randn(1, 64, 2, 128, generator=g)
    v = torch.randn(1, 64, 2, 128, generator=g)
    impl = DeCoAttentionImpl(num_heads=4, head_size=128, softmax_scale=128**-0.5, num_kv_heads=2)
    torch.testing.assert_close(impl.forward_native(q, k, v), _reference(q, k, v))


_needs_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="DeCo kernels need a CUDA device with compute capability 10.x",
)


@_needs_sm100
def test_kernel_shape_and_dtype():
    g = torch.Generator(device="cuda").manual_seed(3)
    q = torch.randn(1, 3000, 8, 128, generator=g, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 3200, 2, 128, generator=g, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 3200, 2, 128, generator=g, device="cuda", dtype=torch.bfloat16)
    out = deco_kernel_attention(q, k, v)
    assert out.shape == q.shape
    assert out.dtype == torch.bfloat16


@_needs_sm100
def test_kernel_error_against_emulations():
    q, k, v = (x.to("cuda", torch.bfloat16) for x in _synthetic())
    ref = _reference(q.float(), k.float(), v.float())
    err_kernel = _rel_err(deco_kernel_attention(q, k, v).float(), ref)
    err_nvfp4 = _rel_err(deco_attention(q, k, v, mode="nvfp4").float(), ref)
    err_deco = _rel_err(deco_attention(q, k, v, mode="deco").float(), ref)
    assert err_kernel < 0.6 * err_nvfp4, (err_kernel, err_nvfp4)
    assert err_kernel < 2 * err_deco, (err_kernel, err_deco)


@_needs_sm100
def test_kernel_is_deterministic():
    q, k, v = (x.to("cuda", torch.bfloat16) for x in _synthetic())
    assert torch.equal(deco_kernel_attention(q, k, v), deco_kernel_attention(q, k, v))
