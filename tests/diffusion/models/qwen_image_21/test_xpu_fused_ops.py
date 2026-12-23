# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Image-2.1 XPU Triton kernels against the reference PyTorch arithmetic they replace."""

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.qwen_image_21 import xpu_fused_ops as ops
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    _apply_qwen_image21_rotary_emb_native,
    _select_modulation_rows,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

if not hasattr(torch, "xpu") or not torch.xpu.is_available():
    pytest.skip("XPU is unavailable", allow_module_level=True)

DEVICE = "xpu"
BF16 = torch.bfloat16


def _modulation(rows: int, dim: int) -> torch.Tensor:
    return (torch.randn(rows, 4 * dim, device=DEVICE) * 0.5).to(BF16)


def _mask(seq_len: int) -> torch.Tensor:
    mask = torch.zeros(seq_len, dtype=torch.bool, device=DEVICE)
    mask[seq_len // 3 :] = True
    return mask


def _cols(modulation: torch.Tensor, start: int, dim: int, mask) -> torch.Tensor:
    return _select_modulation_rows(modulation[:, start : start + dim], mask).float()


def _ln_reference(x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    return (F.layer_norm(x, x.shape[-1:], eps=eps) * (1 + scale)).to(BF16)


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@pytest.mark.parametrize("masked", [False, True], ids=["no-mask", "token-mask"])
@pytest.mark.parametrize("with_residual", [False, True], ids=["norm1", "norm2"])
@torch.no_grad()
def test_ln_modulate(masked, with_residual):
    torch.manual_seed(0)
    batch, seq_len, dim = 1, 96, 1024
    hidden = torch.randn(batch, seq_len, dim, device=DEVICE).to(BF16)
    update = torch.randn_like(hidden) if with_residual else None
    mask = _mask(seq_len) if masked else None
    modulation = _modulation(batch + 1 if masked else batch, dim)

    out = ops.ln_modulate(hidden, update, modulation, mask, dim, 2 * dim, 1e-6)

    x = hidden.float()
    if with_residual:
        x = x + _cols(modulation, dim, dim, mask) * update.float()
    expected = _ln_reference(x, _cols(modulation, 2 * dim, dim, mask), 1e-6)
    # Two-pass mean / variance instead of a Welford reduction: at most one BF16 ulp apart.
    torch.testing.assert_close(out.float(), expected.float(), rtol=2**-7, atol=2**-7)
    assert (out != expected).float().mean() < 1e-3


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@pytest.mark.parametrize("masked", [False, True], ids=["no-mask", "token-mask"])
@torch.no_grad()
def test_gated_residual_and_next_norm(masked):
    torch.manual_seed(1)
    batch, seq_len, dim = 1, 64, 2048
    hidden, attn, mlp = (torch.randn(batch, seq_len, dim, device=DEVICE).to(BF16) for _ in range(3))
    mask = _mask(seq_len) if masked else None
    modulation = _modulation(batch + 1 if masked else batch, dim)

    out = ops.gated_residual(hidden, attn, mlp, modulation, mask, dim, 3 * dim, True)
    expected = (
        hidden.float()
        + _cols(modulation, dim, dim, mask) * attn.float()
        + torch.tanh(_cols(modulation, 3 * dim, dim, mask)) * mlp.float()
    ).to(BF16)
    torch.testing.assert_close(out, expected, rtol=0, atol=2**-6)

    chained, next_modulated = ops.gated_residual_ln(hidden, attn, mlp, modulation, mask, dim, 3 * dim, 0, True, 1e-6)
    assert torch.equal(chained, out)
    torch.testing.assert_close(
        next_modulated.float(),
        ops.ln_modulate(out, None, modulation, mask, 0, 0, 1e-6).float(),
        rtol=2**-7,
        atol=2**-7,
    )


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@torch.no_grad()
def test_silu_mul():
    torch.manual_seed(2)
    gate = torch.randn(2, 40, 3072, device=DEVICE).to(BF16)
    up = torch.randn(2, 40, 3072, device=DEVICE).to(BF16)
    expected = (F.silu(gate.float()) * up.float()).to(BF16)

    assert ops.silu_mul_eligible(gate, up)
    torch.testing.assert_close(ops.silu_mul(gate, up), expected, rtol=0, atol=2**-6)


@hardware_test(res={"xpu": "B60"}, num_cards=1)
def test_tanh_bf16():
    x = torch.randn(4096, device=DEVICE).to(BF16)
    torch.testing.assert_close(ops.tanh_bf16(x), x.tanh(), rtol=0, atol=2**-7)


def _qkv_reference(qkv, weight_q, weight_k, freqs, cached_key, cached_value, heads, head_dim, eps):
    query, key, value = (t.unflatten(-1, (heads, head_dim)) for t in qkv.split(heads * head_dim, dim=-1))

    def norm_rope(x, weight):
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        return _apply_qwen_image21_rotary_emb_native(x, freqs).to(BF16)

    return (
        norm_rope(query, weight_q),
        torch.cat([cached_key, norm_rope(key, weight_k)], dim=1),
        torch.cat([cached_value, value], dim=1),
    )


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@torch.no_grad()
def test_decode_qkv_kernels():
    torch.manual_seed(3)
    heads, head_dim, hidden_dim, prefix, seq_len, eps = 4, 128, 256, 24, 40, 1e-6
    hidden = torch.randn(1, seq_len, hidden_dim, device=DEVICE).to(BF16)
    weight = (torch.randn(3 * heads * head_dim, hidden_dim, device=DEVICE) * hidden_dim**-0.5).to(BF16)
    weight_q, weight_k = (
        (1 + 0.1 * torch.randn(head_dim, device=DEVICE)).to(BF16),
        torch.ones(head_dim, device=DEVICE, dtype=BF16),
    )
    angles = torch.randn(seq_len, head_dim // 2, device=DEVICE)
    freqs = torch.polar(torch.ones_like(angles), angles)
    cached_key, cached_value = (torch.randn(1, prefix, heads, head_dim, device=DEVICE).to(BF16) for _ in range(2))
    qkv = F.linear(hidden, weight)

    assert ops.qkv_norm_rope_cat_eligible(qkv, cached_key, cached_value, freqs, heads, heads, head_dim)
    query, key, value = ops.qkv_norm_rope_cat(
        qkv, weight_q, weight_k, torch.view_as_real(freqs), cached_key, cached_value, heads, head_dim, eps
    )
    ref_query, ref_key, ref_value = _qkv_reference(
        qkv, weight_q, weight_k, freqs, cached_key, cached_value, heads, head_dim, eps
    )
    assert torch.equal(value, ref_value)
    assert torch.equal(key[:, :prefix], cached_key)
    torch.testing.assert_close(query, ref_query, rtol=0, atol=2**-6)
    torch.testing.assert_close(key, ref_key, rtol=0, atol=2**-6)

    # In place: rows [P, P + S) of the request's full buffers; the cached prefix rows stay untouched.
    key_buf = torch.cat([cached_key, torch.full_like(key[:, prefix:], 7.0)], dim=1)
    value_buf = torch.cat([cached_value, torch.full_like(value[:, prefix:], 7.0)], dim=1)
    assert ops.qkv_decode_into_eligible(hidden, weight, key_buf, value_buf, freqs, prefix, heads, head_dim)
    assert not ops.qkv_decode_into_eligible(hidden, weight, key_buf, value_buf, freqs, prefix + 1, heads, head_dim)
    query_into = ops.qkv_decode_into(
        hidden, weight, weight_q, weight_k, torch.view_as_real(freqs), key_buf, value_buf, heads, head_dim, eps
    )
    torch.testing.assert_close(query_into, query, rtol=0, atol=2**-6)
    torch.testing.assert_close(key_buf, key, rtol=0, atol=2**-6)
    torch.testing.assert_close(value_buf, value, rtol=0, atol=2**-6)
    assert torch.equal(key_buf[:, :prefix], cached_key) and torch.equal(value_buf[:, :prefix], cached_value)
