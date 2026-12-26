# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Predictor RoPE and frame-local KV stores with eager rounding semantics."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _rope_store(
    q,
    k,
    v,
    cos,
    sin,
    positions,
    out,
    kc,
    vc,
    hq: tl.constexpr,
    hk: tl.constexpr,
    steps: tl.constexpr,
    dim: tl.constexpr,
    cap: tl.constexpr,
    qb: tl.constexpr,
    qh: tl.constexpr,
    qs: tl.constexpr,
    kb: tl.constexpr,
    kh: tl.constexpr,
    ks: tl.constexpr,
    vb: tl.constexpr,
    vh: tl.constexpr,
    vs: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    batch = row // ((hq + hk) * steps)
    head = row // steps % (hq + hk)
    step = row % steps
    d = tl.arange(0, block)
    other = (d + dim // 2) % dim
    sign = tl.where(d < dim // 2, -1.0, 1.0)
    c = tl.load(cos + (batch * steps + step) * dim + d, d < dim, other=0).to(tl.float32)
    sin_value = tl.load(sin + (batch * steps + step) * dim + d, d < dim, other=0).to(tl.float32)
    if head < hq:
        base = batch * qb + head * qh + step * qs
        x = tl.load(q + base + d, d < dim, other=0)
        y = tl.load(q + base + other, d < dim, other=0).to(tl.float32) * sign
        # Eager multiplies round to the input dtype before the addition.
        a = (x.to(tl.float32) * c).to(x.dtype).to(tl.float32)
        b = (y * sin_value).to(x.dtype).to(tl.float32)
        tl.store(out + ((batch * hq + head) * steps + step) * dim + d, a + b, d < dim)
    else:
        head = head - hq
        base = batch * kb + head * kh + step * ks
        x = tl.load(k + base + d, d < dim, other=0)
        y = tl.load(k + base + other, d < dim, other=0).to(tl.float32) * sign
        # Eager multiplies round to the input dtype before the addition.
        a = (x.to(tl.float32) * c).to(x.dtype).to(tl.float32)
        b = (y * sin_value).to(x.dtype).to(tl.float32)
        pos = tl.load(positions + step)
        target = ((batch * hk + head) * cap + pos) * dim + d
        tl.store(kc + target, a + b, d < dim)
        value = tl.load(v + batch * vb + head * vh + step * vs + d, d < dim, other=0)
        tl.store(vc + target, value, d < dim)


def rope_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> torch.Tensor:
    """Inputs use BNSD; only selected cache positions are modified."""
    batch, heads, steps, dim = q.shape
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    _rope_store[(batch * (heads + k.shape[1]) * steps,)](
        q,
        k,
        v,
        cos,
        sin,
        positions,
        out,
        k_cache,
        v_cache,
        heads,
        k.shape[1],
        steps,
        dim,
        k_cache.shape[2],
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        triton.next_power_of_2(dim),
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _short_kv_gqa_kernel(
    q_ptr,
    kc_ptr,
    vc_ptr,
    out_ptr,
    pos_ptr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    S: tl.constexpr,
    CAP: tl.constexpr,
    CAP_PAD: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % S
    tmp = pid // S
    hq = tmp % HQ
    b = tmp // HQ
    hk = hq // (HQ // HK)

    d = tl.arange(0, D)
    c = tl.arange(0, CAP_PAD)
    p = tl.load(pos_ptr + s)
    c_valid = c < CAP
    km = (c <= p) & c_valid

    q = tl.load(q_ptr + ((b * HQ + hq) * S + s) * D + d).to(tl.float32)
    kbase = (b * HK + hk) * CAP * D
    k = tl.load(kc_ptr + kbase + c[:, None] * D + d[None, :], mask=c_valid[:, None], other=0.0).to(tl.float32)
    scores = tl.sum(k * q[None, :], axis=1)
    scores = tl.where(km, scores, -float("inf"))
    m = tl.max(scores, axis=0)
    e = tl.where(km, tl.exp(scores - m), 0.0)
    w = e / tl.sum(e, axis=0)
    v = tl.load(vc_ptr + kbase + c[:, None] * D + d[None, :], mask=c_valid[:, None], other=0.0).to(tl.float32)
    out = tl.sum(v * w[:, None], axis=0)
    tl.store(out_ptr + ((b * S + s) * HQ + hq) * D + d, out.to(out_ptr.dtype.element_ty))


def short_kv_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Short-KV causal GQA returning BSND flattened to [B, S, HQ * D]."""
    batch, hq, steps, dim = q.shape
    hk = k_cache.shape[1]
    cap = k_cache.shape[2]
    out = torch.empty((batch, steps, hq, dim), device=q.device, dtype=q.dtype)
    _short_kv_gqa_kernel[(batch * hq * steps,)](
        q,
        k_cache,
        v_cache,
        out,
        positions,
        HQ=hq,
        HK=hk,
        S=steps,
        CAP=cap,
        CAP_PAD=triton.next_power_of_2(cap),
        D=dim,
    )
    return out.reshape(batch, steps, hq * dim)


@triton.jit
def _fused_qknorm_rope_kv_gqa_s1_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    kc_ptr,
    vc_ptr,
    out_ptr,
    pos,
    EPS: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    CAP: tl.constexpr,
    CAP_PAD: tl.constexpr,
    D: tl.constexpr,
    D2: tl.constexpr,
    Q_OFF: tl.constexpr,
    K_OFF: tl.constexpr,
    V_OFF: tl.constexpr,
    QKV_STRIDE_B: tl.constexpr,
):
    # Half-split D2 = D // 2: 100% contiguous vector loads on Ascend AI Core,
    # zero non-contiguous gather, and 2x fewer qkv_proj HBM reads.
    pid = tl.program_id(0)
    hk = pid % HK
    b = pid // HK

    d2 = tl.arange(0, D2)
    c_idx = tl.arange(0, CAP_PAD)
    c_valid = c_idx < CAP

    cos0 = tl.load(cos_ptr + d2).to(tl.float32)
    cos1 = tl.load(cos_ptr + D2 + d2).to(tl.float32)
    sin0 = tl.load(sin_ptr + d2).to(tl.float32)
    sin1 = tl.load(sin_ptr + D2 + d2).to(tl.float32)
    qw0 = tl.load(qw_ptr + d2).to(tl.float32)
    qw1 = tl.load(qw_ptr + D2 + d2).to(tl.float32)
    kw0 = tl.load(kw_ptr + d2).to(tl.float32)
    kw1 = tl.load(kw_ptr + D2 + d2).to(tl.float32)

    row_base = b * QKV_STRIDE_B
    dtype = qkv_ptr.dtype.element_ty

    # 1. Load k_raw, RMSNorm, RoPE (eager rounding), store to kc[b, hk, pos, :]
    k_base = row_base + K_OFF + hk * D
    kr0 = tl.load(qkv_ptr + k_base + d2).to(tl.float32)
    kr1 = tl.load(qkv_ptr + k_base + D2 + d2).to(tl.float32)
    k_rstd = tl.rsqrt((tl.sum(kr0 * kr0, axis=0) + tl.sum(kr1 * kr1, axis=0)) / D + EPS)
    kx0 = (kr0 * k_rstd * kw0).to(dtype).to(tl.float32)
    kx1 = (kr1 * k_rstd * kw1).to(dtype).to(tl.float32)
    k_rot0 = ((kx0 * cos0).to(dtype).to(tl.float32) - (kx1 * sin0).to(dtype).to(tl.float32)).to(dtype)
    k_rot1 = ((kx1 * cos1).to(dtype).to(tl.float32) + (kx0 * sin1).to(dtype).to(tl.float32)).to(dtype)
    kbase = (b * HK + hk) * CAP * D
    tl.store(kc_ptr + kbase + pos * D + d2, k_rot0)
    tl.store(kc_ptr + kbase + pos * D + D2 + d2, k_rot1)

    v_base = row_base + V_OFF + hk * D
    v0 = tl.load(qkv_ptr + v_base + d2)
    v1 = tl.load(qkv_ptr + v_base + D2 + d2)
    tl.store(vc_ptr + kbase + pos * D + d2, v0)
    tl.store(vc_ptr + kbase + pos * D + D2 + d2, v1)

    k_all0 = tl.load(kc_ptr + kbase + c_idx[:, None] * D + d2[None, :], mask=c_valid[:, None], other=0.0)
    k_all1 = tl.load(kc_ptr + kbase + c_idx[:, None] * D + D2 + d2[None, :], mask=c_valid[:, None], other=0.0)
    k_all0 = tl.where(c_idx[:, None] == pos, k_rot0[None, :], k_all0).to(tl.float32)
    k_all1 = tl.where(c_idx[:, None] == pos, k_rot1[None, :], k_all1).to(tl.float32)
    v_all0 = tl.load(vc_ptr + kbase + c_idx[:, None] * D + d2[None, :], mask=c_valid[:, None], other=0.0)
    v_all1 = tl.load(vc_ptr + kbase + c_idx[:, None] * D + D2 + d2[None, :], mask=c_valid[:, None], other=0.0)
    v_all0 = tl.where(c_idx[:, None] == pos, v0[None, :], v_all0).to(tl.float32)
    v_all1 = tl.where(c_idx[:, None] == pos, v1[None, :], v_all1).to(tl.float32)
    km = (c_idx <= pos) & c_valid

    hq0 = 2 * hk
    q0_base = row_base + Q_OFF + hq0 * D
    q0r0 = tl.load(qkv_ptr + q0_base + d2).to(tl.float32)
    q0r1 = tl.load(qkv_ptr + q0_base + D2 + d2).to(tl.float32)
    q0_rstd = tl.rsqrt((tl.sum(q0r0 * q0r0, axis=0) + tl.sum(q0r1 * q0r1, axis=0)) / D + EPS)
    q0x0 = (q0r0 * q0_rstd * qw0).to(dtype).to(tl.float32)
    q0x1 = (q0r1 * q0_rstd * qw1).to(dtype).to(tl.float32)
    q0_rot0 = ((q0x0 * cos0).to(dtype).to(tl.float32) - (q0x1 * sin0).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    q0_rot1 = ((q0x1 * cos1).to(dtype).to(tl.float32) + (q0x0 * sin1).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    s0 = tl.sum(k_all0 * q0_rot0[None, :] + k_all1 * q0_rot1[None, :], axis=1)
    s0 = tl.where(km, s0, -float("inf"))
    e0 = tl.where(km, tl.exp(s0 - tl.max(s0, axis=0)), 0.0)
    w0 = e0 / tl.sum(e0, axis=0)
    o0_0 = tl.sum(v_all0 * w0[:, None], axis=0)
    o0_1 = tl.sum(v_all1 * w0[:, None], axis=0)
    out_base0 = (b * HQ + hq0) * D
    tl.store(out_ptr + out_base0 + d2, o0_0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + out_base0 + D2 + d2, o0_1.to(out_ptr.dtype.element_ty))

    hq1 = 2 * hk + 1
    q1_base = row_base + Q_OFF + hq1 * D
    q1r0 = tl.load(qkv_ptr + q1_base + d2).to(tl.float32)
    q1r1 = tl.load(qkv_ptr + q1_base + D2 + d2).to(tl.float32)
    q1_rstd = tl.rsqrt((tl.sum(q1r0 * q1r0, axis=0) + tl.sum(q1r1 * q1r1, axis=0)) / D + EPS)
    q1x0 = (q1r0 * q1_rstd * qw0).to(dtype).to(tl.float32)
    q1x1 = (q1r1 * q1_rstd * qw1).to(dtype).to(tl.float32)
    q1_rot0 = ((q1x0 * cos0).to(dtype).to(tl.float32) - (q1x1 * sin0).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    q1_rot1 = ((q1x1 * cos1).to(dtype).to(tl.float32) + (q1x0 * sin1).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    s1 = tl.sum(k_all0 * q1_rot0[None, :] + k_all1 * q1_rot1[None, :], axis=1)
    s1 = tl.where(km, s1, -float("inf"))
    e1 = tl.where(km, tl.exp(s1 - tl.max(s1, axis=0)), 0.0)
    w1 = e1 / tl.sum(e1, axis=0)
    o1_0 = tl.sum(v_all0 * w1[:, None], axis=0)
    o1_1 = tl.sum(v_all1 * w1[:, None], axis=0)
    out_base1 = (b * HQ + hq1) * D
    tl.store(out_ptr + out_base1 + d2, o1_0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + out_base1 + D2 + d2, o1_1.to(out_ptr.dtype.element_ty))


def fused_qknorm_rope_kv_gqa_s1(
    qkv: torch.Tensor,
    qw_scaled: torch.Tensor,
    kw: torch.Tensor,
    cos_1d: torch.Tensor,
    sin_1d: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos: int,
    eps: float,
    num_heads: int,
    num_kv_heads: int,
    q_size: int,
    kv_size: int,
) -> torch.Tensor:
    """Single-kernel QKNorm + RoPE + KV-store + Short-KV GQA for S=1, G=2."""
    batch = qkv.shape[0]
    cap = k_cache.shape[2]
    dim = k_cache.shape[3]
    out = torch.empty((batch, 1, num_heads, dim), device=qkv.device, dtype=qkv.dtype)
    _fused_qknorm_rope_kv_gqa_s1_kernel[(batch * num_kv_heads,)](
        qkv,
        qw_scaled,
        kw,
        cos_1d,
        sin_1d,
        k_cache,
        v_cache,
        out,
        int(pos),
        EPS=float(eps),
        HQ=num_heads,
        HK=num_kv_heads,
        CAP=cap,
        CAP_PAD=triton.next_power_of_2(cap),
        D=dim,
        D2=dim // 2,
        Q_OFF=0,
        K_OFF=q_size,
        V_OFF=q_size + kv_size,
        QKV_STRIDE_B=qkv.stride(0),
        enable_fp_fusion=False,
    )
    return out.reshape(batch, 1, num_heads * dim)


@triton.jit
def _fused_qknorm_rope_kv_gqa_s2_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    kc_ptr,
    vc_ptr,
    out_ptr,
    EPS: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    CAP: tl.constexpr,
    CAP_PAD: tl.constexpr,
    D: tl.constexpr,
    D2: tl.constexpr,
    Q_OFF: tl.constexpr,
    K_OFF: tl.constexpr,
    V_OFF: tl.constexpr,
    QKV_STRIDE_B: tl.constexpr,
    QKV_STRIDE_S: tl.constexpr,
):
    pid = tl.program_id(0)
    hk = pid % HK
    b = pid // HK
    d2 = tl.arange(0, D2)
    dtype = qkv_ptr.dtype.element_ty

    qw0 = tl.load(qw_ptr + d2).to(tl.float32)
    qw1 = tl.load(qw_ptr + D2 + d2).to(tl.float32)
    kw0 = tl.load(kw_ptr + d2).to(tl.float32)
    kw1 = tl.load(kw_ptr + D2 + d2).to(tl.float32)

    # pos=0: k0, v0
    c0_0 = tl.load(cos_ptr + d2).to(tl.float32)
    c0_1 = tl.load(cos_ptr + D2 + d2).to(tl.float32)
    s0_0 = tl.load(sin_ptr + d2).to(tl.float32)
    s0_1 = tl.load(sin_ptr + D2 + d2).to(tl.float32)
    row0 = b * QKV_STRIDE_B
    k0_base = row0 + K_OFF + hk * D
    k0r0 = tl.load(qkv_ptr + k0_base + d2).to(tl.float32)
    k0r1 = tl.load(qkv_ptr + k0_base + D2 + d2).to(tl.float32)
    k0_rstd = tl.rsqrt((tl.sum(k0r0 * k0r0, axis=0) + tl.sum(k0r1 * k0r1, axis=0)) / D + EPS)
    k0x0 = (k0r0 * k0_rstd * kw0).to(dtype).to(tl.float32)
    k0x1 = (k0r1 * k0_rstd * kw1).to(dtype).to(tl.float32)
    k0_rot0 = ((k0x0 * c0_0).to(dtype).to(tl.float32) - (k0x1 * s0_0).to(dtype).to(tl.float32)).to(dtype)
    k0_rot1 = ((k0x1 * c0_1).to(dtype).to(tl.float32) + (k0x0 * s0_1).to(dtype).to(tl.float32)).to(dtype)
    v0_base = row0 + V_OFF + hk * D
    v0_0 = tl.load(qkv_ptr + v0_base + d2)
    v0_1 = tl.load(qkv_ptr + v0_base + D2 + d2)
    kbase = (b * HK + hk) * CAP * D
    tl.store(kc_ptr + kbase + d2, k0_rot0)
    tl.store(kc_ptr + kbase + D2 + d2, k0_rot1)
    tl.store(vc_ptr + kbase + d2, v0_0)
    tl.store(vc_ptr + kbase + D2 + d2, v0_1)

    # pos=0 causal attention: attends only to pos=0 -> out = v0 for both hq0 and hq1
    hq0 = 2 * hk
    hq1 = 2 * hk + 1
    out0_base0 = ((b * 2) * HQ + hq0) * D
    out0_base1 = ((b * 2) * HQ + hq1) * D
    tl.store(out_ptr + out0_base0 + d2, v0_0)
    tl.store(out_ptr + out0_base0 + D2 + d2, v0_1)
    tl.store(out_ptr + out0_base1 + d2, v0_0)
    tl.store(out_ptr + out0_base1 + D2 + d2, v0_1)

    # pos=1: k1, v1
    c1_0 = tl.load(cos_ptr + D + d2).to(tl.float32)
    c1_1 = tl.load(cos_ptr + D + D2 + d2).to(tl.float32)
    s1_0 = tl.load(sin_ptr + D + d2).to(tl.float32)
    s1_1 = tl.load(sin_ptr + D + D2 + d2).to(tl.float32)
    row1 = b * QKV_STRIDE_B + QKV_STRIDE_S
    k1_base = row1 + K_OFF + hk * D
    k1r0 = tl.load(qkv_ptr + k1_base + d2).to(tl.float32)
    k1r1 = tl.load(qkv_ptr + k1_base + D2 + d2).to(tl.float32)
    k1_rstd = tl.rsqrt((tl.sum(k1r0 * k1r0, axis=0) + tl.sum(k1r1 * k1r1, axis=0)) / D + EPS)
    k1x0 = (k1r0 * k1_rstd * kw0).to(dtype).to(tl.float32)
    k1x1 = (k1r1 * k1_rstd * kw1).to(dtype).to(tl.float32)
    k1_rot0 = ((k1x0 * c1_0).to(dtype).to(tl.float32) - (k1x1 * s1_0).to(dtype).to(tl.float32)).to(dtype)
    k1_rot1 = ((k1x1 * c1_1).to(dtype).to(tl.float32) + (k1x0 * s1_1).to(dtype).to(tl.float32)).to(dtype)
    v1_base = row1 + V_OFF + hk * D
    v1_0 = tl.load(qkv_ptr + v1_base + d2)
    v1_1 = tl.load(qkv_ptr + v1_base + D2 + d2)
    tl.store(kc_ptr + kbase + D + d2, k1_rot0)
    tl.store(kc_ptr + kbase + D + D2 + d2, k1_rot1)
    tl.store(vc_ptr + kbase + D + d2, v1_0)
    tl.store(vc_ptr + kbase + D + D2 + d2, v1_1)

    k0f0 = k0_rot0.to(tl.float32)
    k0f1 = k0_rot1.to(tl.float32)
    k1f0 = k1_rot0.to(tl.float32)
    k1f1 = k1_rot1.to(tl.float32)
    v0f0 = v0_0.to(tl.float32)
    v0f1 = v0_1.to(tl.float32)
    v1f0 = v1_0.to(tl.float32)
    v1f1 = v1_1.to(tl.float32)

    # pos=1, hq0
    q0_base = row1 + Q_OFF + hq0 * D
    q0r0 = tl.load(qkv_ptr + q0_base + d2).to(tl.float32)
    q0r1 = tl.load(qkv_ptr + q0_base + D2 + d2).to(tl.float32)
    q0_rstd = tl.rsqrt((tl.sum(q0r0 * q0r0, axis=0) + tl.sum(q0r1 * q0r1, axis=0)) / D + EPS)
    q0x0 = (q0r0 * q0_rstd * qw0).to(dtype).to(tl.float32)
    q0x1 = (q0r1 * q0_rstd * qw1).to(dtype).to(tl.float32)
    q0_rot0 = ((q0x0 * c1_0).to(dtype).to(tl.float32) - (q0x1 * s1_0).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    q0_rot1 = ((q0x1 * c1_1).to(dtype).to(tl.float32) + (q0x0 * s1_1).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    sc0_0 = tl.sum(k0f0 * q0_rot0 + k0f1 * q0_rot1, axis=0)
    sc0_1 = tl.sum(k1f0 * q0_rot0 + k1f1 * q0_rot1, axis=0)
    w0_1 = 1.0 / (1.0 + tl.exp(sc0_0 - sc0_1))
    w0_0 = 1.0 - w0_1
    out1_base0 = ((b * 2 + 1) * HQ + hq0) * D
    tl.store(out_ptr + out1_base0 + d2, (w0_0 * v0f0 + w0_1 * v1f0).to(dtype))
    tl.store(out_ptr + out1_base0 + D2 + d2, (w0_0 * v0f1 + w0_1 * v1f1).to(dtype))

    # pos=1, hq1
    q1_base = row1 + Q_OFF + hq1 * D
    q1r0 = tl.load(qkv_ptr + q1_base + d2).to(tl.float32)
    q1r1 = tl.load(qkv_ptr + q1_base + D2 + d2).to(tl.float32)
    q1_rstd = tl.rsqrt((tl.sum(q1r0 * q1r0, axis=0) + tl.sum(q1r1 * q1r1, axis=0)) / D + EPS)
    q1x0 = (q1r0 * q1_rstd * qw0).to(dtype).to(tl.float32)
    q1x1 = (q1r1 * q1_rstd * qw1).to(dtype).to(tl.float32)
    q1_rot0 = ((q1x0 * c1_0).to(dtype).to(tl.float32) - (q1x1 * s1_0).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    q1_rot1 = ((q1x1 * c1_1).to(dtype).to(tl.float32) + (q1x0 * s1_1).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    sc1_0 = tl.sum(k0f0 * q1_rot0 + k0f1 * q1_rot1, axis=0)
    sc1_1 = tl.sum(k1f0 * q1_rot0 + k1f1 * q1_rot1, axis=0)
    w1_1 = 1.0 / (1.0 + tl.exp(sc1_0 - sc1_1))
    w1_0 = 1.0 - w1_1
    out1_base1 = ((b * 2 + 1) * HQ + hq1) * D
    tl.store(out_ptr + out1_base1 + d2, (w1_0 * v0f0 + w1_1 * v1f0).to(dtype))
    tl.store(out_ptr + out1_base1 + D2 + d2, (w1_0 * v0f1 + w1_1 * v1f1).to(dtype))


def fused_qknorm_rope_kv_gqa_s2(
    qkv: torch.Tensor,
    qw_scaled: torch.Tensor,
    kw: torch.Tensor,
    cos_2d: torch.Tensor,
    sin_2d: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    eps: float,
    num_heads: int,
    num_kv_heads: int,
    q_size: int,
    kv_size: int,
) -> torch.Tensor:
    """Single-kernel QKNorm + RoPE + KV-store + 2-token causal GQA for S=2 (step=1), G=2."""
    batch = qkv.shape[0]
    cap = k_cache.shape[2]
    dim = k_cache.shape[3]
    out = torch.empty((batch, 2, num_heads, dim), device=qkv.device, dtype=qkv.dtype)
    _fused_qknorm_rope_kv_gqa_s2_kernel[(batch * num_kv_heads,)](
        qkv,
        qw_scaled,
        kw,
        cos_2d.contiguous(),
        sin_2d.contiguous(),
        k_cache,
        v_cache,
        out,
        EPS=float(eps),
        HQ=num_heads,
        HK=num_kv_heads,
        CAP=cap,
        CAP_PAD=triton.next_power_of_2(cap),
        D=dim,
        D2=dim // 2,
        Q_OFF=0,
        K_OFF=q_size,
        V_OFF=q_size + kv_size,
        QKV_STRIDE_B=qkv.stride(0),
        QKV_STRIDE_S=qkv.stride(1),
        enable_fp_fusion=False,
    )
    return out.reshape(batch, 2, num_heads * dim)
