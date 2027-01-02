# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Fused Ascend NPU single-graph 15x5 CodePredictor with RowRMS Triton megakernels.

Captures the entire Qwen3-TTS residual CodePredictor (initial talker/layer-0
projection plus all 15 autoregressive steps across 5 transformer layers) into
one bucketed NPUGraph with persistent device buffers. RMSNorm weights are
folded into FRACTAL_NZ BF16 projection weights so each layer runs 4 FRACTAL_NZ
matmuls, 2 in-place residual adds, and 2 coarse-grained Ascend Triton
megakernels (RowRMS+QKNorm+RoPE+KV+GQA and RowRMS+SwiGLU), followed by 1
FRACTAL_NZ lm_head matmul and 1 fused RowRMS+bisection-top-k+Gumbel+embed
kernel per step.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def fused_rowrms_qknorm_rope_kv_gqa_s1_kernel(
    qkv_ptr,
    x_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    kc_ptr,
    vc_ptr,
    out_ptr,
    pos,
    EPS: tl.constexpr,
    ROW_EPS: tl.constexpr,
    HID: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    CAP: tl.constexpr,
    STEP_CAP: tl.constexpr,
    D: tl.constexpr,
    D2: tl.constexpr,
    Q_OFF: tl.constexpr,
    K_OFF: tl.constexpr,
    V_OFF: tl.constexpr,
    QKV_STRIDE_B: tl.constexpr,
):
    pid = tl.program_id(0)
    hk = pid % HK
    b = pid // HK

    h = tl.arange(0, HID)
    xv = tl.load(x_ptr + b * HID + h).to(tl.float32)
    row_rstd = tl.rsqrt(tl.sum(xv * xv, axis=0) / HID + ROW_EPS)

    d2 = tl.arange(0, D2)
    c_idx = tl.arange(0, STEP_CAP)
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

    k_base = row_base + K_OFF + hk * D
    kr0 = tl.load(qkv_ptr + k_base + d2).to(tl.float32) * row_rstd
    kr1 = tl.load(qkv_ptr + k_base + D2 + d2).to(tl.float32) * row_rstd
    k_rstd = tl.rsqrt((tl.sum(kr0 * kr0, axis=0) + tl.sum(kr1 * kr1, axis=0)) / D + EPS)
    kx0 = (kr0 * k_rstd * kw0).to(dtype).to(tl.float32)
    kx1 = (kr1 * k_rstd * kw1).to(dtype).to(tl.float32)
    k_rot0 = ((kx0 * cos0).to(dtype).to(tl.float32) - (kx1 * sin0).to(dtype).to(tl.float32)).to(dtype)
    k_rot1 = ((kx1 * cos1).to(dtype).to(tl.float32) + (kx0 * sin1).to(dtype).to(tl.float32)).to(dtype)
    kbase = (b * HK + hk) * CAP * D
    tl.store(kc_ptr + kbase + pos * D + d2, k_rot0)
    tl.store(kc_ptr + kbase + pos * D + D2 + d2, k_rot1)

    v_base = row_base + V_OFF + hk * D
    v0 = (tl.load(qkv_ptr + v_base + d2).to(tl.float32) * row_rstd).to(dtype)
    v1 = (tl.load(qkv_ptr + v_base + D2 + d2).to(tl.float32) * row_rstd).to(dtype)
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
    q0r0 = tl.load(qkv_ptr + q0_base + d2).to(tl.float32) * row_rstd
    q0r1 = tl.load(qkv_ptr + q0_base + D2 + d2).to(tl.float32) * row_rstd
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
    tl.store(out_ptr + out_base0 + d2, o0_0.to(dtype))
    tl.store(out_ptr + out_base0 + D2 + d2, o0_1.to(dtype))

    hq1 = 2 * hk + 1
    q1_base = row_base + Q_OFF + hq1 * D
    q1r0 = tl.load(qkv_ptr + q1_base + d2).to(tl.float32) * row_rstd
    q1r1 = tl.load(qkv_ptr + q1_base + D2 + d2).to(tl.float32) * row_rstd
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
    tl.store(out_ptr + out_base1 + d2, o1_0.to(dtype))
    tl.store(out_ptr + out_base1 + D2 + d2, o1_1.to(dtype))


@triton.jit
def fused_rowrms_qknorm_rope_kv_gqa_s2_kernel(
    qkv_ptr,
    x_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    kc_ptr,
    vc_ptr,
    out_ptr,
    EPS: tl.constexpr,
    ROW_EPS: tl.constexpr,
    HID: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    CAP: tl.constexpr,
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
    h = tl.arange(0, HID)
    dtype = qkv_ptr.dtype.element_ty

    x0v = tl.load(x_ptr + (b * 2) * HID + h).to(tl.float32)
    rstd0 = tl.rsqrt(tl.sum(x0v * x0v, axis=0) / HID + ROW_EPS)
    x1v = tl.load(x_ptr + (b * 2 + 1) * HID + h).to(tl.float32)
    rstd1 = tl.rsqrt(tl.sum(x1v * x1v, axis=0) / HID + ROW_EPS)

    qw0 = tl.load(qw_ptr + d2).to(tl.float32)
    qw1 = tl.load(qw_ptr + D2 + d2).to(tl.float32)
    kw0 = tl.load(kw_ptr + d2).to(tl.float32)
    kw1 = tl.load(kw_ptr + D2 + d2).to(tl.float32)

    c0_0 = tl.load(cos_ptr + d2).to(tl.float32)
    c0_1 = tl.load(cos_ptr + D2 + d2).to(tl.float32)
    s0_0 = tl.load(sin_ptr + d2).to(tl.float32)
    s0_1 = tl.load(sin_ptr + D2 + d2).to(tl.float32)
    row0 = b * QKV_STRIDE_B
    k0_base = row0 + K_OFF + hk * D
    k0r0 = tl.load(qkv_ptr + k0_base + d2).to(tl.float32) * rstd0
    k0r1 = tl.load(qkv_ptr + k0_base + D2 + d2).to(tl.float32) * rstd0
    k0_rstd = tl.rsqrt((tl.sum(k0r0 * k0r0, axis=0) + tl.sum(k0r1 * k0r1, axis=0)) / D + EPS)
    k0x0 = (k0r0 * k0_rstd * kw0).to(dtype).to(tl.float32)
    k0x1 = (k0r1 * k0_rstd * kw1).to(dtype).to(tl.float32)
    k0_rot0 = ((k0x0 * c0_0).to(dtype).to(tl.float32) - (k0x1 * s0_0).to(dtype).to(tl.float32)).to(dtype)
    k0_rot1 = ((k0x1 * c0_1).to(dtype).to(tl.float32) + (k0x0 * s0_1).to(dtype).to(tl.float32)).to(dtype)
    v0_base = row0 + V_OFF + hk * D
    v0_0 = (tl.load(qkv_ptr + v0_base + d2).to(tl.float32) * rstd0).to(dtype)
    v0_1 = (tl.load(qkv_ptr + v0_base + D2 + d2).to(tl.float32) * rstd0).to(dtype)
    kbase = (b * HK + hk) * CAP * D
    tl.store(kc_ptr + kbase + d2, k0_rot0)
    tl.store(kc_ptr + kbase + D2 + d2, k0_rot1)
    tl.store(vc_ptr + kbase + d2, v0_0)
    tl.store(vc_ptr + kbase + D2 + d2, v0_1)

    hq0 = 2 * hk
    hq1 = 2 * hk + 1
    out0_base0 = ((b * 2) * HQ + hq0) * D
    out0_base1 = ((b * 2) * HQ + hq1) * D
    tl.store(out_ptr + out0_base0 + d2, v0_0)
    tl.store(out_ptr + out0_base0 + D2 + d2, v0_1)
    tl.store(out_ptr + out0_base1 + d2, v0_0)
    tl.store(out_ptr + out0_base1 + D2 + d2, v0_1)

    c1_0 = tl.load(cos_ptr + D + d2).to(tl.float32)
    c1_1 = tl.load(cos_ptr + D + D2 + d2).to(tl.float32)
    s1_0 = tl.load(sin_ptr + D + d2).to(tl.float32)
    s1_1 = tl.load(sin_ptr + D + D2 + d2).to(tl.float32)
    row1 = b * QKV_STRIDE_B + QKV_STRIDE_S
    k1_base = row1 + K_OFF + hk * D
    k1r0 = tl.load(qkv_ptr + k1_base + d2).to(tl.float32) * rstd1
    k1r1 = tl.load(qkv_ptr + k1_base + D2 + d2).to(tl.float32) * rstd1
    k1_rstd = tl.rsqrt((tl.sum(k1r0 * k1r0, axis=0) + tl.sum(k1r1 * k1r1, axis=0)) / D + EPS)
    k1x0 = (k1r0 * k1_rstd * kw0).to(dtype).to(tl.float32)
    k1x1 = (k1r1 * k1_rstd * kw1).to(dtype).to(tl.float32)
    k1_rot0 = ((k1x0 * c1_0).to(dtype).to(tl.float32) - (k1x1 * s1_0).to(dtype).to(tl.float32)).to(dtype)
    k1_rot1 = ((k1x1 * c1_1).to(dtype).to(tl.float32) + (k1x0 * s1_1).to(dtype).to(tl.float32)).to(dtype)
    v1_base = row1 + V_OFF + hk * D
    v1_0 = (tl.load(qkv_ptr + v1_base + d2).to(tl.float32) * rstd1).to(dtype)
    v1_1 = (tl.load(qkv_ptr + v1_base + D2 + d2).to(tl.float32) * rstd1).to(dtype)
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

    q0_base = row1 + Q_OFF + hq0 * D
    q0r0 = tl.load(qkv_ptr + q0_base + d2).to(tl.float32) * rstd1
    q0r1 = tl.load(qkv_ptr + q0_base + D2 + d2).to(tl.float32) * rstd1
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

    q1_base = row1 + Q_OFF + hq1 * D
    q1r0 = tl.load(qkv_ptr + q1_base + d2).to(tl.float32) * rstd1
    q1r1 = tl.load(qkv_ptr + q1_base + D2 + d2).to(tl.float32) * rstd1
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


@triton.jit
def fused_rowrms_swiglu_kernel(
    gu_ptr,
    x_ptr,
    out_ptr,
    eps,
    INTER: tl.constexpr,
    HID: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_i = tl.program_id(1)
    h = tl.arange(0, HID)
    x = tl.load(x_ptr + row * HID + h).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HID + eps)

    offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = offs < INTER
    base = row * (2 * INTER)
    g = tl.load(gu_ptr + base + offs, mask=mask, other=0.0).to(tl.float32) * rstd
    u = tl.load(gu_ptr + base + INTER + offs, mask=mask, other=0.0).to(tl.float32) * rstd
    y = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + row * INTER + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def fused_rowrms_bisect_topk_gumbel_embed_kernel(
    logits_ptr,
    x_ptr,
    uniforms_ptr,
    codes_ptr,
    emb_ptr,
    next_x_ptr,
    inv_temp,
    eps,
    step,
    S_steps,
    G_groups,
    K: tl.constexpr,
    V: tl.constexpr,
    H: tl.constexpr,
    HAS_EMBED: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, H)
    xv = tl.load(x_ptr + b * H + h).to(tl.float32)
    scale = tl.rsqrt(tl.sum(xv * xv, axis=0) / H + eps) * inv_temp

    offs = tl.arange(0, V)
    raw = tl.load(logits_ptr + b * V + offs).to(tl.float32)
    scaled_bf = (raw * scale).to(tl.bfloat16)
    scaled = scaled_bf.to(tl.float32)

    if K > 0 and K < V:
        bits = scaled_bf.to(tl.uint16, bitcast=True).to(tl.int32)
        sign = (bits >> 15) & 1
        key = tl.where(sign != 0, (~bits) & 0xFFFF, bits | 0x8000)
        lo = 0
        hi = 65536
        for _ in tl.static_range(16):
            mid = (lo + hi) >> 1
            cnt = tl.sum((key >= mid).to(tl.int32), axis=0)
            lo = tl.where(cnt >= K, mid, lo)
            hi = tl.where(cnt >= K, hi, mid)
        scaled = tl.where(key >= lo, scaled, -float("inf"))

    u = tl.load(uniforms_ptr + (b * S_steps + (step - 1)) * V + offs).to(tl.float32)
    gumbel = tl.log(-tl.log(u))
    score = scaled - gumbel
    best_s = tl.max(score, axis=0)
    code = tl.min(tl.where(score == best_s, offs, V), axis=0).to(tl.int64)
    tl.store(codes_ptr + b * G_groups + step, code)
    if HAS_EMBED:
        e = tl.load(emb_ptr + code * H + h)
        tl.store(next_x_ptr + b * H + h, e)


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def can_use_fused_predictor_graph(predictor) -> bool:
    """Return True when the predictor matches the BF16 Ascend megakernel contract."""
    if not HAS_TRITON or not predictor._kv_requested:
        return False
    weight = next(predictor.model.parameters())
    if weight.device.type != "npu" or weight.dtype != torch.bfloat16:
        return False
    cfg = predictor.config
    hidden_size = int(cfg.hidden_size)
    vocab_size = int(cfg.vocab_size)
    steps = int(predictor._num_groups) - 1
    if not (is_power_of_two(hidden_size) and is_power_of_two(vocab_size) and 0 < vocab_size <= 4096):
        return False
    if steps <= 0 or steps > 15:
        return False
    layers = predictor.model.layers
    if len(layers) == 0:
        return False
    eps = float(predictor.model.norm.variance_epsilon)
    for layer in layers:
        attn = layer.self_attn
        if attn.num_queries_per_kv != 2 or not is_power_of_two(int(attn.head_dim)):
            return False
        if attn.qkv_proj.bias is not None:
            return False
        if (
            float(layer.input_layernorm.variance_epsilon) != eps
            or float(layer.post_attention_layernorm.variance_epsilon) != eps
            or float(attn.q_norm.variance_epsilon) != eps
            or float(attn.k_norm.variance_epsilon) != eps
        ):
            return False
    return True


def cast_fractal_nz(weight_2d: torch.Tensor) -> torch.Tensor:
    contiguous = weight_2d.contiguous()
    if contiguous.shape[0] % 16 == 0 and contiguous.shape[1] % 16 == 0:
        return torch_npu.npu_format_cast(contiguous, 29)
    return contiguous


class PackedPredictorWeights:
    """RMSNorm-folded FRACTAL_NZ BF16 weights shared across all batch buckets."""

    def __init__(self, predictor) -> None:
        weight = next(predictor.model.parameters())
        self.device = weight.device
        self.dtype = weight.dtype
        cfg = predictor.config
        self.hidden_size = int(cfg.hidden_size)
        self.intermediate_size = int(cfg.intermediate_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(predictor.model.layers[0].self_attn.head_dim)
        self.vocab_size = int(cfg.vocab_size)
        self.num_groups = int(predictor._num_groups)
        self.steps = self.num_groups - 1
        self.capacity = triton.next_power_of_2(self.steps + 1)
        self.eps = float(predictor.model.norm.variance_epsilon)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_size = self.q_size + 2 * self.kv_size

        try:
            prev_internal_format = torch.npu.config.allow_internal_format
        except AttributeError:
            prev_internal_format = False
        torch.npu.config.allow_internal_format = True
        try:
            self.layers: list[
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ] = []
            for layer in predictor.model.layers:
                w_in = layer.input_layernorm.weight.float()
                w_qkv = (layer.self_attn.qkv_proj.weight.float() * w_in[None, :]).to(self.dtype).t()
                w_o = layer.self_attn.o_proj.weight.to(self.dtype).t()
                w_post = layer.post_attention_layernorm.weight.float()
                w_gu = (layer.mlp.gate_up_proj.weight.float() * w_post[None, :]).to(self.dtype).t()
                w_down = layer.mlp.down_proj.weight.to(self.dtype).t()
                qw_scaled = (
                    (layer.self_attn.q_norm.weight.float() * float(layer.self_attn.scaling)).to(self.dtype).contiguous()
                )
                kw = layer.self_attn.k_norm.weight.to(self.dtype).contiguous()
                self.layers.append(
                    (
                        cast_fractal_nz(w_qkv),
                        cast_fractal_nz(w_o),
                        cast_fractal_nz(w_gu),
                        cast_fractal_nz(w_down),
                        qw_scaled,
                        kw,
                    )
                )

            w_final = predictor.model.norm.weight.float()
            self.lm_heads_nz = [
                cast_fractal_nz((head.weight.float() * w_final[None, :]).to(self.dtype).t())
                for head in predictor._lm_heads_list
            ]

            proj_mod = predictor.small_to_mtp_projection
            if isinstance(proj_mod, nn.Linear):
                self.talker_hidden_size = int(proj_mod.in_features)
                self.input_proj_w_nz: torch.Tensor | None = cast_fractal_nz(proj_mod.weight.to(self.dtype).t())
                self.input_proj_b: torch.Tensor | None = (
                    proj_mod.bias.to(self.dtype).contiguous() if proj_mod.bias is not None else None
                )
            else:
                self.talker_hidden_size = self.hidden_size
                self.input_proj_w_nz = None
                self.input_proj_b = None

            self.proj_embeds = [
                proj_mod(emb.weight.to(self.dtype)).contiguous() for emb in predictor._codec_embeds_list
            ]
        finally:
            torch.npu.config.allow_internal_format = prev_internal_format

        cos_all = predictor.model.rotary_emb.cos_cached.to(device=self.device, dtype=self.dtype)
        sin_all = predictor.model.rotary_emb.sin_cached.to(device=self.device, dtype=self.dtype)
        self.cos_s2 = cos_all[:2].contiguous()
        self.sin_s2 = sin_all[:2].contiguous()
        self.cos_s1 = [cos_all[step].contiguous() for step in range(self.steps + 1)]
        self.sin_s1 = [sin_all[step].contiguous() for step in range(self.steps + 1)]


class FusedPredictorFrameGraph:
    """Single-NPUGraph 15x5 CodePredictor with persistent device buffers.

    Must be captured and replayed on the owning thread (CANN deadlocks on
    cross-thread NPUGraph.replay()).
    """

    def __init__(
        self,
        packed: PackedPredictorWeights,
        batch: int,
        top_k: int,
        inv_temperature: float,
    ) -> None:
        self.packed = packed
        self.batch = batch
        self.top_k = int(top_k)
        self.inv_temperature = float(inv_temperature)
        self.device = packed.device
        self.dtype = packed.dtype

        self.in_pair = torch.zeros(batch, 2, packed.talker_hidden_size, device=self.device, dtype=self.dtype)
        self.in_layer0_code = torch.zeros(batch, device=self.device, dtype=torch.long)
        self.uniforms = torch.full(
            (batch, packed.steps, packed.vocab_size),
            0.5,
            device=self.device,
            dtype=torch.float32,
        )
        self.codes = torch.zeros(batch, packed.num_groups, device=self.device, dtype=torch.long)
        self.kv_caches = [
            (
                torch.zeros(
                    batch,
                    packed.num_kv_heads,
                    packed.capacity,
                    packed.head_dim,
                    device=self.device,
                    dtype=self.dtype,
                ),
                torch.zeros(
                    batch,
                    packed.num_kv_heads,
                    packed.capacity,
                    packed.head_dim,
                    device=self.device,
                    dtype=self.dtype,
                ),
            )
            for _ in range(len(packed.layers))
        ]
        self.attn_out_s2 = torch.empty(batch, 2, packed.q_size, device=self.device, dtype=self.dtype)
        self.attn_out_s1 = torch.empty(batch, packed.q_size, device=self.device, dtype=self.dtype)
        self.swiglu_s2 = torch.empty(batch * 2, packed.intermediate_size, device=self.device, dtype=self.dtype)
        self.swiglu_s1 = torch.empty(batch, packed.intermediate_size, device=self.device, dtype=self.dtype)
        self.x_step = torch.empty(batch, packed.hidden_size, device=self.device, dtype=self.dtype)
        self.graph: torch.npu.NPUGraph | None = None

    def compute(self) -> torch.Tensor:
        packed = self.packed
        batch = self.batch
        hidden_size = packed.hidden_size
        inter_size = packed.intermediate_size
        num_heads = packed.num_heads
        num_kv_heads = packed.num_kv_heads
        head_dim = packed.head_dim
        cap = packed.capacity
        eps = packed.eps
        num_layers = len(packed.layers)
        swiglu_blocks = triton.cdiv(inter_size, 1024)

        self.codes[:, 0] = self.in_layer0_code
        flat_in = self.in_pair.reshape(batch * 2, packed.talker_hidden_size)
        if packed.input_proj_w_nz is not None:
            x = torch.mm(flat_in, packed.input_proj_w_nz)
            if packed.input_proj_b is not None:
                x.add_(packed.input_proj_b)
        else:
            x = flat_in.clone()

        for layer_idx in range(num_layers):
            w_qkv_nz, w_o_nz, w_gu_nz, w_down_nz, qw_scaled, kw = packed.layers[layer_idx]
            k_cache, v_cache = self.kv_caches[layer_idx]
            qkv = torch.mm(x, w_qkv_nz)
            fused_rowrms_qknorm_rope_kv_gqa_s2_kernel[(batch * num_kv_heads,)](
                qkv,
                x,
                qw_scaled,
                kw,
                packed.cos_s2,
                packed.sin_s2,
                k_cache,
                v_cache,
                self.attn_out_s2,
                EPS=eps,
                ROW_EPS=eps,
                HID=hidden_size,
                HQ=num_heads,
                HK=num_kv_heads,
                CAP=cap,
                D=head_dim,
                D2=head_dim // 2,
                Q_OFF=0,
                K_OFF=packed.q_size,
                V_OFF=packed.q_size + packed.kv_size,
                QKV_STRIDE_B=2 * packed.qkv_size,
                QKV_STRIDE_S=packed.qkv_size,
                enable_fp_fusion=False,
            )
            if layer_idx == num_layers - 1:
                attn_last = self.attn_out_s2[:, 1, :].contiguous()
                x_last = x.view(batch, 2, hidden_size)[:, 1, :].contiguous()
                x_last.add_(torch.mm(attn_last, w_o_nz))
                gate_up = torch.mm(x_last, w_gu_nz)
                fused_rowrms_swiglu_kernel[(batch, swiglu_blocks)](
                    gate_up,
                    x_last,
                    self.swiglu_s1,
                    eps,
                    INTER=inter_size,
                    HID=hidden_size,
                    BLOCK_I=1024,
                )
                x_last.add_(torch.mm(self.swiglu_s1, w_down_nz))
                logits = torch.mm(x_last, packed.lm_heads_nz[0])
                fused_rowrms_bisect_topk_gumbel_embed_kernel[(batch,)](
                    logits,
                    x_last,
                    self.uniforms,
                    self.codes,
                    packed.proj_embeds[0],
                    self.x_step,
                    self.inv_temperature,
                    eps,
                    1,
                    packed.steps,
                    packed.num_groups,
                    K=self.top_k,
                    V=packed.vocab_size,
                    H=hidden_size,
                    HAS_EMBED=(packed.steps > 1),
                )
            else:
                x.add_(torch.mm(self.attn_out_s2.view(batch * 2, packed.q_size), w_o_nz))
                gate_up = torch.mm(x, w_gu_nz)
                fused_rowrms_swiglu_kernel[(batch * 2, swiglu_blocks)](
                    gate_up,
                    x,
                    self.swiglu_s2,
                    eps,
                    INTER=inter_size,
                    HID=hidden_size,
                    BLOCK_I=1024,
                )
                x.add_(torch.mm(self.swiglu_s2, w_down_nz))

        for step in range(2, packed.steps + 1):
            x = self.x_step
            step_cap = triton.next_power_of_2(step + 1)
            cos_step = packed.cos_s1[step]
            sin_step = packed.sin_s1[step]
            for layer_idx in range(num_layers):
                w_qkv_nz, w_o_nz, w_gu_nz, w_down_nz, qw_scaled, kw = packed.layers[layer_idx]
                k_cache, v_cache = self.kv_caches[layer_idx]
                qkv = torch.mm(x, w_qkv_nz)
                fused_rowrms_qknorm_rope_kv_gqa_s1_kernel[(batch * num_kv_heads,)](
                    qkv,
                    x,
                    qw_scaled,
                    kw,
                    cos_step,
                    sin_step,
                    k_cache,
                    v_cache,
                    self.attn_out_s1,
                    step,
                    EPS=eps,
                    ROW_EPS=eps,
                    HID=hidden_size,
                    HQ=num_heads,
                    HK=num_kv_heads,
                    CAP=cap,
                    STEP_CAP=step_cap,
                    D=head_dim,
                    D2=head_dim // 2,
                    Q_OFF=0,
                    K_OFF=packed.q_size,
                    V_OFF=packed.q_size + packed.kv_size,
                    QKV_STRIDE_B=packed.qkv_size,
                    enable_fp_fusion=False,
                )
                x.add_(torch.mm(self.attn_out_s1, w_o_nz))
                gate_up = torch.mm(x, w_gu_nz)
                fused_rowrms_swiglu_kernel[(batch, swiglu_blocks)](
                    gate_up,
                    x,
                    self.swiglu_s1,
                    eps,
                    INTER=inter_size,
                    HID=hidden_size,
                    BLOCK_I=1024,
                )
                x.add_(torch.mm(self.swiglu_s1, w_down_nz))
            logits = torch.mm(x, packed.lm_heads_nz[step - 1])
            has_embed = step < packed.steps
            embed_table = packed.proj_embeds[step - 1] if has_embed else packed.proj_embeds[0]
            fused_rowrms_bisect_topk_gumbel_embed_kernel[(batch,)](
                logits,
                x,
                self.uniforms,
                self.codes,
                embed_table,
                self.x_step,
                self.inv_temperature,
                eps,
                step,
                packed.steps,
                packed.num_groups,
                K=self.top_k,
                V=packed.vocab_size,
                H=hidden_size,
                HAS_EMBED=has_embed,
            )
        return self.codes

    @torch.inference_mode()
    def capture(self) -> None:
        try:
            prev_internal_format = torch.npu.config.allow_internal_format
        except AttributeError:
            prev_internal_format = False
        torch.npu.config.allow_internal_format = True
        try:
            stream = torch.npu.Stream(device=self.device)
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(2):
                    self.compute()
            torch.npu.current_stream().wait_stream(stream)
            torch.npu.synchronize()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, stream=stream):
                self.compute()
        finally:
            torch.npu.config.allow_internal_format = prev_internal_format

    @torch.inference_mode()
    def run_frame(
        self,
        layer0_code: torch.Tensor,
        layer0_embed: torch.Tensor,
        last_talker_hidden: torch.Tensor,
        uniforms: torch.Tensor,
    ) -> torch.Tensor:
        bsz = int(layer0_code.shape[0])
        self.in_pair[:bsz, 0, :].copy_(last_talker_hidden.reshape(bsz, -1))
        self.in_pair[:bsz, 1, :].copy_(layer0_embed.reshape(bsz, -1))
        self.in_layer0_code[:bsz].copy_(layer0_code.reshape(bsz))
        self.uniforms[:bsz].copy_(uniforms)
        assert self.graph is not None
        self.graph.replay()
        return self.codes[:bsz].clone()
