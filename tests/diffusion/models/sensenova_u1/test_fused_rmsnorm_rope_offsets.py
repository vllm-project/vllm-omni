# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Regression tests for int64 pointer-offset indexing in SenseNova-U1 qk_norm_rope_kernel."""

from __future__ import annotations

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_EPS = 1e-6


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf.to(x.dtype) * weight


def _reference_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    q_norm_hw_weight: torch.Tensor,
    k_norm_hw_weight: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_t, q_hw = q.chunk(2, dim=-1)
    k_t, k_hw = k.chunk(2, dim=-1)

    q_t = _rmsnorm(q_t, q_norm_weight).transpose(1, 2)
    k_t = _rmsnorm(k_t, k_norm_weight).transpose(1, 2)
    q_hw = _rmsnorm(q_hw, q_norm_hw_weight).transpose(1, 2)
    k_hw = _rmsnorm(k_hw, k_norm_hw_weight).transpose(1, 2)

    q_h, q_w = q_hw.chunk(2, dim=-1)
    k_h, k_w = k_hw.chunk(2, dim=-1)

    q_t, k_t = _apply_rope(q_t, k_t, cos_t, sin_t)
    q_h, k_h = _apply_rope(q_h, k_h, cos_h, sin_h)
    q_w, k_w = _apply_rope(q_w, k_w, cos_w, sin_w)

    return torch.cat([q_t, q_h, q_w], dim=-1), torch.cat([k_t, k_h, k_w], dim=-1)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
def test_sensenova_qk_norm_rope_normal_shape_parity() -> None:
    from vllm_omni.diffusion.models.sensenova_u1.fused_rmsnorm_rope import triton_qk_norm_rope

    gen = torch.Generator(device="cuda").manual_seed(7)
    batch, seq_len, head_q, head_k, head_dim = 2, 37, 8, 2, 128
    q = torch.randn((batch, seq_len, head_q, head_dim), device="cuda", dtype=torch.bfloat16, generator=gen)
    k = torch.randn((batch, seq_len, head_k, head_dim), device="cuda", dtype=torch.bfloat16, generator=gen)
    qw = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=gen)
    kw = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=gen)
    qhw = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=gen)
    khw = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=gen)
    cos_t = torch.randn((batch, seq_len, 64), device="cuda", dtype=torch.bfloat16, generator=gen)
    sin_t = torch.randn((batch, seq_len, 64), device="cuda", dtype=torch.bfloat16, generator=gen)
    cos_h = torch.randn((batch, seq_len, 32), device="cuda", dtype=torch.bfloat16, generator=gen)
    sin_h = torch.randn((batch, seq_len, 32), device="cuda", dtype=torch.bfloat16, generator=gen)
    cos_w = torch.randn((batch, seq_len, 32), device="cuda", dtype=torch.bfloat16, generator=gen)
    sin_w = torch.randn((batch, seq_len, 32), device="cuda", dtype=torch.bfloat16, generator=gen)

    ref_q, ref_k = _reference_qk_norm_rope(q, k, qw, kw, qhw, khw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w)
    out_q, out_k = triton_qk_norm_rope(q, k, qw, kw, qhw, khw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, _EPS)
    torch.accelerator.synchronize()

    torch.testing.assert_close(out_q, ref_q, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(out_k, ref_k, atol=3e-2, rtol=3e-2)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
@pytest.mark.parametrize(
    ("batch", "seq_len"),
    [
        (5, 87_382),
        (1, 349_527),
    ],
)
def test_sensenova_qk_norm_rope_large_offsets_int64(batch: int, seq_len: int) -> None:
    from vllm_omni.diffusion.models.sensenova_u1.fused_rmsnorm_rope import triton_qk_norm_rope

    torch.accelerator.empty_cache()
    free_bytes, _ = torch.accelerator.get_memory_info()
    if free_bytes < 16 * 1024**3:
        pytest.skip("Large qk_norm_rope_kernel offset test requires at least 16 GiB free VRAM")

    head_q, head_k, head_dim = 32, 8, 128
    qkv_dim = (head_q + 2 * head_k) * head_dim
    gen = torch.Generator(device="cuda").manual_seed(batch * 100 + seq_len)
    qkv = torch.ones((batch, seq_len, qkv_dim), device="cuda", dtype=torch.bfloat16)
    q, k, _v = qkv.split([head_q * head_dim, head_k * head_dim, head_k * head_dim], dim=-1)
    q = q.view(batch, seq_len, head_q, head_dim)
    k = k.view(batch, seq_len, head_k, head_dim)
    assert q.stride(1) == k.stride(1) == qkv_dim
    assert (batch - 1) * k.stride(0) + (seq_len - 1) * k.stride(1) > 2**31 - 1

    q[-1:, -1:] = torch.randn((1, 1, head_q, head_dim), device="cuda", dtype=torch.bfloat16, generator=gen)
    k[-1:, -1:] = torch.randn((1, 1, head_k, head_dim), device="cuda", dtype=torch.bfloat16, generator=gen)
    qw = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=gen)
    kw = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=gen)
    qhw = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=gen)
    khw = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=gen)
    cos_t = torch.ones((batch, seq_len, 64), device="cuda", dtype=torch.bfloat16)
    sin_t = torch.zeros((batch, seq_len, 64), device="cuda", dtype=torch.bfloat16)
    cos_h = torch.ones((batch, seq_len, 32), device="cuda", dtype=torch.bfloat16)
    sin_h = torch.zeros((batch, seq_len, 32), device="cuda", dtype=torch.bfloat16)
    cos_w = torch.ones((batch, seq_len, 32), device="cuda", dtype=torch.bfloat16)
    sin_w = torch.zeros((batch, seq_len, 32), device="cuda", dtype=torch.bfloat16)
    cos_t[-1:, -1:] = torch.randn((1, 1, 64), device="cuda", dtype=torch.bfloat16, generator=gen)
    sin_t[-1:, -1:] = torch.randn((1, 1, 64), device="cuda", dtype=torch.bfloat16, generator=gen)
    cos_h[-1:, -1:] = torch.randn((1, 1, 32), device="cuda", dtype=torch.bfloat16, generator=gen)
    sin_h[-1:, -1:] = torch.randn((1, 1, 32), device="cuda", dtype=torch.bfloat16, generator=gen)
    cos_w[-1:, -1:] = torch.randn((1, 1, 32), device="cuda", dtype=torch.bfloat16, generator=gen)
    sin_w[-1:, -1:] = torch.randn((1, 1, 32), device="cuda", dtype=torch.bfloat16, generator=gen)

    out_q, out_k = triton_qk_norm_rope(q, k, qw, kw, qhw, khw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, _EPS)
    torch.accelerator.synchronize()

    ref_q, ref_k = _reference_qk_norm_rope(
        q[-1:, -1:],
        k[-1:, -1:],
        qw,
        kw,
        qhw,
        khw,
        cos_t[-1:, -1:],
        sin_t[-1:, -1:],
        cos_h[-1:, -1:],
        sin_h[-1:, -1:],
        cos_w[-1:, -1:],
        sin_w[-1:, -1:],
    )
    torch.testing.assert_close(out_q[-1:, :, -1:], ref_q, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(out_k[-1:, :, -1:], ref_k, atol=3e-2, rtol=3e-2)
