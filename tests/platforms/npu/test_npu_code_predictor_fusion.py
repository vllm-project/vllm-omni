# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"npu": ["A3"]}),
    pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU"),
]


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half].float(), x[..., half:].float()
    c, s = cos.float(), sin.float()
    return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).to(x.dtype)


def test_fused_qknorm_rope_kv_gqa_s2_and_s1_match_reference():
    from vllm_omni.platforms.npu.layers.predictor_rope_cache import (
        fused_qknorm_rope_kv_gqa_s1,
        fused_qknorm_rope_kv_gqa_s2,
        short_kv_gqa,
    )

    device = torch.device("npu:0")
    dtype = torch.bfloat16
    torch.manual_seed(0)
    batch, hq, hk, dim, cap = 4, 16, 8, 128, 17
    q_size, kv_size = hq * dim, hk * dim
    eps = 1e-6

    qw = torch.randn(dim, device=device, dtype=dtype)
    kw = torch.randn(dim, device=device, dtype=dtype)
    qw_scaled = (qw.float() * (1.0 / math.sqrt(dim))).to(dtype)
    cos_all = torch.randn(cap, dim // 2, device=device, dtype=dtype)
    sin_all = torch.randn(cap, dim // 2, device=device, dtype=dtype)

    k_cache = torch.zeros(batch, hk, cap, dim, device=device, dtype=dtype)
    v_cache = torch.zeros(batch, hk, cap, dim, device=device, dtype=dtype)
    k_ref = torch.zeros_like(k_cache)
    v_ref = torch.zeros_like(v_cache)

    qkv2 = torch.randn(batch, 2, q_size + 2 * kv_size, device=device, dtype=dtype)
    out2 = fused_qknorm_rope_kv_gqa_s2(
        qkv2, qw_scaled, kw, cos_all[:2], sin_all[:2], k_cache, v_cache, eps, hq, hk, q_size, kv_size
    )
    q2 = qkv2[:, :, :q_size].view(batch, 2, hq, dim)
    k2 = qkv2[:, :, q_size : q_size + kv_size].view(batch, 2, hk, dim)
    v2 = qkv2[:, :, q_size + kv_size :].view(batch, 2, hk, dim)
    q2 = _apply_rope(_rms_norm(q2, qw, eps), cos_all[:2].view(1, 2, 1, -1), sin_all[:2].view(1, 2, 1, -1))
    k2 = _apply_rope(_rms_norm(k2, kw, eps), cos_all[:2].view(1, 2, 1, -1), sin_all[:2].view(1, 2, 1, -1))
    k_ref[:, :, :2, :] = k2.transpose(1, 2)
    v_ref[:, :, :2, :] = v2.transpose(1, 2)
    ref2 = short_kv_gqa(q2.transpose(1, 2).contiguous(), k_ref, v_ref, torch.tensor([0, 1], device=device))
    assert torch.allclose(out2.float(), ref2.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(k_cache[:, :, :2, :].float(), k_ref[:, :, :2, :].float(), atol=2e-2, rtol=2e-2)

    qkv1 = torch.randn(batch, q_size + 2 * kv_size, device=device, dtype=dtype)
    out1 = fused_qknorm_rope_kv_gqa_s1(
        qkv1, qw_scaled, kw, cos_all[2], sin_all[2], k_cache, v_cache, 2, eps, hq, hk, q_size, kv_size
    )
    q1 = qkv1[:, :q_size].view(batch, 1, hq, dim)
    k1 = qkv1[:, q_size : q_size + kv_size].view(batch, 1, hk, dim)
    v1 = qkv1[:, q_size + kv_size :].view(batch, 1, hk, dim)
    q1 = _apply_rope(_rms_norm(q1, qw, eps), cos_all[2].view(1, 1, 1, -1), sin_all[2].view(1, 1, 1, -1))
    k1 = _apply_rope(_rms_norm(k1, kw, eps), cos_all[2].view(1, 1, 1, -1), sin_all[2].view(1, 1, 1, -1))
    k_ref[:, :, 2:3, :] = k1.transpose(1, 2)
    v_ref[:, :, 2:3, :] = v1.transpose(1, 2)
    ref1 = short_kv_gqa(q1.transpose(1, 2).contiguous(), k_ref, v_ref, torch.tensor([2], device=device))
    assert torch.allclose(out1.float(), ref1.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(k_cache[:, :, 2:3, :].float(), k_ref[:, :, 2:3, :].float(), atol=2e-2, rtol=2e-2)
