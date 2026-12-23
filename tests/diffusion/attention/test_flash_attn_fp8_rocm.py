# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU dispatch tests for the dense, per-tensor ROCm FP8 path."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention import layer
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.utils import fa, rocm_fp8

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def impl(monkeypatch):
    monkeypatch.setattr(fa, "IS_AITER", True)
    monkeypatch.setattr(fa, "IS_FLASH_ATTN_4", False)
    return FlashAttentionImpl(num_heads=4, num_kv_heads=2, head_size=128, softmax_scale=0.125)


def _fp8(**kwargs):
    return AttentionMetadata(extra={"kv_cache_dtype": "fp8"}, **kwargs)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_hip_fp8_rotation_descales_and_projection_dtype(impl, monkeypatch, dtype):
    query = torch.full((2, 4, 3, 128), 1.0, dtype=dtype).transpose(1, 2)
    kv = torch.empty(2, 5, 2, 2, 128, dtype=dtype)
    key, value = kv.unbind(2)
    key.fill_(2)
    value.fill_(4)
    original = kv.clone()

    def rotate(dst, src):
        assert src.is_contiguous() and dst.is_contiguous()
        dst.copy_(-src)

    def quantize(x):
        assert x.is_contiguous()
        scale = x.float().abs().amax().view(1)
        return (x.float() / scale).to(torch.float8_e4m3fn), scale

    def attend(q, k, v, q_scale, k_scale, v_scale, *, causal, softmax_scale):
        assert not causal and softmax_scale == 0.125
        assert q.shape == query.shape and k.shape == v.shape == key.shape
        assert q.dtype == k.dtype == v.dtype == torch.float8_e4m3fn
        assert torch.all(q.float() == -1) and torch.all(k.float() == -1) and torch.all(v.float() == 1)
        torch.testing.assert_close(torch.cat((q_scale, k_scale, v_scale)), torch.tensor([1.0, 2.0, 4.0]))
        return torch.ones_like(q, dtype=torch.float32)

    monkeypatch.setattr(torch.accelerator, "device_index", nullcontext)
    monkeypatch.setattr(rocm_fp8, "_load_ops", lambda device, head_dim: (rotate, quantize, attend))
    output = impl.forward_hip(query, key, value, _fp8())
    assert output.shape == query.shape and output.is_contiguous()
    assert output.dtype == dtype and torch.all(output == 1)
    torch.testing.assert_close(kv, original, rtol=0, atol=0)
    assert torch.all(query == 1)


def test_hip_fp8_fake_returns_contiguous_projection_input():
    query = torch.empty(1, 4, 3, 128, device="meta", dtype=torch.float16).transpose(1, 2)
    kv = torch.empty(1, 5, 2, 128, device="meta", dtype=query.dtype)
    output = rocm_fp8.dense_fp8_attention(query, kv, kv, 0.125, False)
    assert output.is_contiguous() and output.shape == query.shape and output.dtype == query.dtype


@pytest.mark.parametrize("policy", [None, "auto", "float"])
def test_unquantized_hip_preserves_existing_dispatch(impl, monkeypatch, policy):
    regular = Mock()
    monkeypatch.setattr(impl, "forward_cuda", regular)
    q = torch.ones(1, 1, 4, 128)
    metadata = None if policy is None else AttentionMetadata(extra={"kv_cache_dtype": policy})
    impl.forward_hip(q, q, q, metadata)
    regular.assert_called_once_with(q, q, q, metadata)


def test_hip_fp8_requires_aiter(monkeypatch):
    monkeypatch.setattr(fa, "IS_AITER", False)
    impl = FlashAttentionImpl(4, 128, 0.125)
    q = torch.ones(1, 1, 4, 128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="requires AITER"):
        impl.forward_hip(q, q, q, _fp8())


def test_hip_fp8_rejects_empty_causal_prefix(impl):
    impl.causal = True
    q = torch.ones(1, 2, 4, 128, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="query length"):
        impl.forward_hip(q, q[:, :1], q[:, :1], _fp8())


@pytest.mark.parametrize(
    "metadata",
    [
        _fp8(attn_mask=torch.ones(1, 1, dtype=torch.bool)),
        _fp8(full_attn_spans=[[(0, 1)]]),
        AttentionMetadata(extra={"kv_cache_dtype": "fp8", "cu_seqlens_q": torch.tensor([0, 1])}),
        AttentionMetadata(extra={"kv_cache_dtype": "fp8", "valid_kv_length": 1}),
    ],
)
def test_hip_fp8_rejects_non_dense_metadata(impl, metadata):
    q = torch.ones(1, 1, 4, 128, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="dense, unmasked"):
        impl.forward_hip(q, q, q, metadata)


def test_hip_fp8_rejects_invalid_shapes_and_mixed_dtypes(impl):
    q = torch.ones(1, 3, 4, 128, dtype=torch.bfloat16)
    k = torch.ones(1, 5, 3, 128, dtype=q.dtype)
    with pytest.raises(ValueError, match="head ratio"):
        impl.forward_hip(q, k, k, _fp8())
    with pytest.raises(ValueError, match="matching Q/K/V head dimensions"):
        impl.forward_hip(q[..., :96], k, k, _fp8())
    with pytest.raises(ValueError, match="matching Q/K/V head dimensions"):
        impl.forward_hip(q[..., :80], k[..., :80], k[..., :80], _fp8())
    with pytest.raises(ValueError, match="identical K/V"):
        impl.forward_hip(q, k, k[:, :4], _fp8())
    with pytest.raises(ValueError, match="matching bfloat16 or float16"):
        impl.forward_hip(q, k, k.half(), _fp8())


def test_rocm_fp8_cannot_fall_back_to_sdpa_for_dense_mask(impl, monkeypatch):
    monkeypatch.setattr(layer, "current_omni_platform", SimpleNamespace(is_rocm=lambda: True))
    attention = SimpleNamespace(
        _has_custom_attention=False,
        attention=impl,
        effective_attention=lambda: (impl, FlashAttentionBackend, None),
        backend_explicit=False,
        sdpa_fallback=Mock(),
        is_paged_kv_active=lambda: False,
    )
    q = torch.ones(1, 1, 4, 128, dtype=torch.float16)
    with pytest.raises(NotImplementedError, match="4D attn_mask"):
        layer.Attention._run_local_attention(
            cast(layer.Attention, attention), q, q, q, _fp8(attn_mask=torch.ones(1, 1, 1, 1))
        )
    attention.sdpa_fallback.forward.assert_not_called()


@pytest.mark.parametrize("dim", [96, 192, 256])
def test_hip_fp8_head_geometry(impl, monkeypatch, dim):
    """Check the quantizer boundary with an independent Sylvester matrix."""
    torch.manual_seed(23)
    impl.head_size = dim
    q = torch.randn(2, 4, 3, dim).to(torch.float16).transpose(1, 2)
    k, v = torch.randn(2, 5, 2, 2, dim).to(q.dtype).unbind(dim=2)
    width = dim & -dim
    matrix = torch.ones(1, 1)
    while matrix.shape[0] < width:
        matrix = torch.kron(matrix, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))

    operands = []

    def quantize(x):
        assert x.is_contiguous()
        operands.append(x)
        return x, torch.ones(1)

    def attend(q8, k8, v8, *, q_descale, k_descale, v_descale, causal, softmax_scale):
        assert softmax_scale == 0.125
        assert q8.shape[-1] == k8.shape[-1] == v8.shape[-1] == dim
        for scale in (q_descale, k_descale, v_descale):
            assert scale.shape == (k.shape[0], k.shape[2]) and scale.is_contiguous()
            assert torch.all(scale == scale[0, 0])
        return torch.ones_like(q8)

    monkeypatch.setattr(torch.accelerator, "device_index", nullcontext)
    monkeypatch.setattr(rocm_fp8, "_load_ops", lambda device, head_dim: (None, quantize, attend))
    out = impl.forward_hip(q, k, v, _fp8())
    assert out.shape == q.shape and out.dtype == q.dtype and out.is_contiguous()
    assert len(operands) == 3
    for x, actual in zip((q, k), operands[:2], strict=True):
        ref = (x.float().reshape(-1, width) @ matrix) * width**-0.5
        torch.testing.assert_close(actual, ref.reshape_as(x).to(q.dtype))
    torch.testing.assert_close(operands[2], v)
