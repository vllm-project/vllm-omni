# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Lossless BF16 fused decode backbone for MiniCPM-o Talker CUDA framewise graphs.

Replaces the per-layer ``rotary_embedding`` + ``reshape_and_cache_flash`` +
``flash_attn_varlen_func`` sequence (and small-batch ``B <= 4`` QKV / O /
GateUp+SiLU projections) with Triton kernels operating directly on vLLM's
4D paged FlashAttention KV cache ``[num_blocks, num_kv_heads, block_size, 2*D]``.

Design invariants:
- Strictly fail-closed: any unsupported model/layer/attention/quant/hook/dtype
  configuration returns ``None`` and falls back to stock ``model.tts_model``.
- Leaves singleton ``B == 1`` on stock ``model.tts_model`` to preserve literal
  0-ULP single-request audio parity while accelerating concurrent ``B >= 2``
  batches across all sequence lengths via 4-way Split-K paged decode attention.
- Uses ``int64`` KV pointer arithmetic so large KV pools (> 2 GiB) never
  overflow 32-bit offsets.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_DEFAULT_SPLIT_K = 4
_GEMV_MAX_BATCH = 4
_SMALLM_DOT_MAX_BATCH = 32
_SMALLM_DOT_MAX_HIDDEN = 2048


@triton.jit
def _smallm_dot_bf16_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    m_dim,
    n_dim,
    k_dim: tl.constexpr,
    stride_xm,
    stride_ym,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Multi-row coalesced BF16 small-M GEMM loading each weight tile once across B rows."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mm = offs_m < m_dim
    nm = offs_n < n_dim
    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    m_i64 = offs_m[:, None].to(tl.int64)
    n_i64 = offs_n[:, None].to(tl.int64)
    for k0 in range(0, k_dim, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        x = tl.load(x_ptr + m_i64 * stride_xm + offs_k[None, :], mask=mm[:, None], other=0.0)
        w = tl.load(w_ptr + n_i64 * k_dim + offs_k[None, :], mask=nm[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        y_ptr + m_i64 * stride_ym + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=mm[:, None] & nm[None, :],
    )


@triton.jit
def _smallm_dot_f32_out_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    m_dim,
    n_dim,
    k_dim: tl.constexpr,
    stride_xm,
    stride_ym,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Multi-row coalesced BF16->FP32 projection (e.g. Talker head_code without cast kernel)."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mm = offs_m < m_dim
    nm = offs_n < n_dim
    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    m_i64 = offs_m[:, None].to(tl.int64)
    n_i64 = offs_n[:, None].to(tl.int64)
    for k0 in range(0, k_dim, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        x = tl.load(x_ptr + m_i64 * stride_xm + offs_k[None, :], mask=mm[:, None], other=0.0)
        w = tl.load(w_ptr + n_i64 * k_dim + offs_k[None, :], mask=nm[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        y_ptr + m_i64 * stride_ym + offs_n[None, :],
        acc,
        mask=mm[:, None] & nm[None, :],
    )


@triton.jit
def _smallm_dot_splitk_s1(
    x_ptr,
    w_ptr,
    part_ptr,
    m_dim,
    n_dim,
    k_dim: tl.constexpr,
    stride_xm,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    split_k: tl.constexpr,
):
    """Split-K coalesced BF16 small-M GEMM stage 1 for narrow-N projections (o_proj/down_proj)."""
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mm = offs_m < m_dim
    nm = offs_n < n_dim
    k_per_split: tl.constexpr = k_dim // split_k
    k_start = pid_s * k_per_split
    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    m_i64 = offs_m[:, None].to(tl.int64)
    n_i64 = offs_n[:, None].to(tl.int64)
    for k0 in range(0, k_per_split, block_k):
        offs_k = k_start + k0 + tl.arange(0, block_k)
        x = tl.load(x_ptr + m_i64 * stride_xm + offs_k[None, :], mask=mm[:, None], other=0.0)
        w = tl.load(w_ptr + n_i64 * k_dim + offs_k[None, :], mask=nm[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    base = pid_s.to(tl.int64) * m_dim * n_dim + m_i64 * n_dim + offs_n[None, :]
    tl.store(part_ptr + base, acc, mask=mm[:, None] & nm[None, :])


@triton.jit
def _splitk_red_add_rmsnorm(
    part_ptr,
    res_ptr,
    norm_w_ptr,
    norm_out_ptr,
    m_dim,
    n_dim: tl.constexpr,
    eps,
    split_k: tl.constexpr,
    block_n: tl.constexpr,
):
    """Fuse split-K reduction, residual add (BF16 in-place), and next RMSNorm."""
    b = tl.program_id(0)
    offs_n = tl.arange(0, block_n)
    nm = offs_n < n_dim
    acc = tl.zeros((block_n,), dtype=tl.float32)
    for s in tl.static_range(split_k):
        acc += tl.load(part_ptr + (s * m_dim + b).to(tl.int64) * n_dim + offs_n, mask=nm, other=0.0)
    res_row = res_ptr + b.to(tl.int64) * n_dim
    r = tl.load(res_row + offs_n, mask=nm, other=0.0).to(tl.float32) + acc.to(tl.bfloat16).to(tl.float32)
    r_bf16 = r.to(tl.bfloat16)
    tl.store(res_row + offs_n, r_bf16, mask=nm)
    r_f = r_bf16.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(r_f * r_f, axis=0) / n_dim + eps)
    nw = tl.load(norm_w_ptr + offs_n, mask=nm, other=0.0).to(tl.float32)
    tl.store(norm_out_ptr + b.to(tl.int64) * n_dim + offs_n, (r_f * inv_rms * nw).to(tl.bfloat16), mask=nm)


@triton.jit
def _smallm_gate_up_silu_dot_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    m_dim,
    inter_dim: tl.constexpr,
    k_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Multi-row coalesced BF16 gate_up + SiLU*Mul loading each weight tile once across B rows."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    mm = offs_m < m_dim
    nm = offs_n < inter_dim
    acc_g = tl.zeros((block_m, block_n), dtype=tl.float32)
    acc_u = tl.zeros((block_m, block_n), dtype=tl.float32)
    m_i64 = offs_m[:, None].to(tl.int64)
    n_i64 = offs_n[:, None].to(tl.int64)
    for k0 in range(0, k_dim, block_k):
        offs_k = k0 + tl.arange(0, block_k)
        x = tl.load(x_ptr + m_i64 * k_dim + offs_k[None, :], mask=mm[:, None], other=0.0)
        wg = tl.load(w_ptr + n_i64 * k_dim + offs_k[None, :], mask=nm[:, None], other=0.0)
        wu = tl.load(w_ptr + (n_i64 + inter_dim) * k_dim + offs_k[None, :], mask=nm[:, None], other=0.0)
        acc_g = tl.dot(x, tl.trans(wg), acc_g)
        acc_u = tl.dot(x, tl.trans(wu), acc_u)
    out = (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.bfloat16)
    tl.store(y_ptr + m_i64 * inter_dim + offs_n[None, :], out, mask=mm[:, None] & nm[None, :])


@triton.jit
def _gemv_bf16_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    n_dim,
    y_stride_b,
    k_dim: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    n_offs = pid_n * block_n + tl.arange(0, block_n)
    nm = n_offs < n_dim
    acc = tl.zeros((block_n,), dtype=tl.float32)
    x_row = x_ptr + b.to(tl.int64) * k_dim
    n_i64 = n_offs.to(tl.int64)
    for k0 in range(0, k_dim, block_k):
        k_offs = k0 + tl.arange(0, block_k)
        km = k_offs < k_dim
        xv = tl.load(x_row + k_offs, mask=km, other=0.0).to(tl.float32)
        wv = tl.load(
            w_ptr + n_i64[:, None] * k_dim + k_offs[None, :],
            mask=nm[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(y_ptr + b.to(tl.int64) * y_stride_b.to(tl.int64) + n_i64, acc.to(tl.bfloat16), mask=nm)


@triton.jit
def _gemv_gate_up_silu_bf16_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    inter_dim: tl.constexpr,
    k_dim: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    n_offs = pid_n * block_n + tl.arange(0, block_n)
    nm = n_offs < inter_dim
    acc_g = tl.zeros((block_n,), dtype=tl.float32)
    acc_u = tl.zeros((block_n,), dtype=tl.float32)
    x_row = x_ptr + b.to(tl.int64) * k_dim
    n_i64 = n_offs.to(tl.int64)
    for k0 in range(0, k_dim, block_k):
        k_offs = k0 + tl.arange(0, block_k)
        km = k_offs < k_dim
        xv = tl.load(x_row + k_offs, mask=km, other=0.0).to(tl.float32)
        wg = tl.load(
            w_ptr + n_i64[:, None] * k_dim + k_offs[None, :],
            mask=nm[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        wu = tl.load(
            w_ptr + (n_i64[:, None] + inter_dim) * k_dim + k_offs[None, :],
            mask=nm[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_g += tl.sum(wg * xv[None, :], axis=1)
        acc_u += tl.sum(wu * xv[None, :], axis=1)
    silu_g = acc_g * tl.sigmoid(acc_g)
    tl.store(
        y_ptr + b.to(tl.int64) * inter_dim + n_i64,
        (silu_g * acc_u).to(tl.bfloat16),
        mask=nm,
    )


@triton.jit
def _fused_rope_kv_paged_attn_splitk_s1(
    qkv_ptr,
    cos_sin_ptr,
    pos_ptr,
    slot_ptr,
    kv_cache_ptr,
    block_table_ptr,
    seqlens_ptr,
    part_out_ptr,
    part_m_ptr,
    part_l_ptr,
    scale,
    max_pos,
    max_kv_slots,
    max_kv_blocks,
    max_blocks_per_seq,
    qkv_stride_b,
    bt_stride_b,
    kv_stride_blk,
    kv_stride_h,
    kv_stride_pos,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    group_size: tl.constexpr,
    head_dim: tl.constexpr,
    half_hd: tl.constexpr,
    block_size: tl.constexpr,
    block_n: tl.constexpr,
    num_splits: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    kv_h = h // group_size
    half_offs = tl.arange(0, half_hd)
    d_offs = tl.arange(0, head_dim)

    pos = tl.load(pos_ptr + b).to(tl.int64)
    pos_safe = tl.where((pos >= 0) & (pos < max_pos), pos, 0)
    cos = tl.load(cos_sin_ptr + pos_safe * head_dim + half_offs).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos_safe * head_dim + half_hd + half_offs).to(tl.float32)

    q_base = qkv_ptr + b.to(tl.int64) * qkv_stride_b + h.to(tl.int64) * head_dim
    q0 = tl.load(q_base + half_offs).to(tl.float32)
    q1 = tl.load(q_base + half_hd + half_offs).to(tl.float32)
    qs0 = (q0 * cos - q1 * sin).to(tl.bfloat16).to(tl.float32) * scale
    qs1 = (q1 * cos + q0 * sin).to(tl.bfloat16).to(tl.float32) * scale

    seq_len = tl.load(seqlens_ptr + b).to(tl.int32)
    past_len = tl.maximum(seq_len - 1, 0)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((head_dim,), dtype=tl.float32)

    slot = tl.load(slot_ptr + b).to(tl.int64)
    slot_valid = (slot >= 0) & (slot < max_kv_slots)
    if s == 0:
        k_base = qkv_ptr + b.to(tl.int64) * qkv_stride_b + (num_heads + kv_h).to(tl.int64) * head_dim
        v_base = k_base + num_kv_heads * head_dim
        k0 = tl.load(k_base + half_offs).to(tl.float32)
        k1 = tl.load(k_base + half_hd + half_offs).to(tl.float32)
        k_rot0 = (k0 * cos - k1 * sin).to(tl.bfloat16)
        k_rot1 = (k1 * cos + k0 * sin).to(tl.bfloat16)
        v_vec = tl.load(v_base + d_offs)

        # Write rotated K and raw V once per KV head (h % group_size == 0).
        if (h % group_size) == 0:
            wr_slot = tl.where(slot_valid, slot, 0)
            wr_blk = wr_slot // block_size
            wr_off = wr_slot % block_size
            wr_base = (
                wr_blk * kv_stride_blk.to(tl.int64)
                + kv_h.to(tl.int64) * kv_stride_h.to(tl.int64)
                + wr_off * kv_stride_pos.to(tl.int64)
            )
            tl.store(kv_cache_ptr + wr_base + half_offs, k_rot0, mask=slot_valid)
            tl.store(kv_cache_ptr + wr_base + half_hd + half_offs, k_rot1, mask=slot_valid)
            tl.store(kv_cache_ptr + wr_base + head_dim + d_offs, v_vec, mask=slot_valid)

        if seq_len > 0:
            m_i = tl.sum(k_rot0.to(tl.float32) * qs0, axis=0) + tl.sum(k_rot1.to(tl.float32) * qs1, axis=0)
            l_i = 1.0
            acc = v_vec.to(tl.float32)

    n_offs = tl.arange(0, block_n)
    kv_h_off = kv_h.to(tl.int64) * kv_stride_h.to(tl.int64)
    s_blk = kv_stride_blk.to(tl.int64)
    s_pos = kv_stride_pos.to(tl.int64)
    bt_row = block_table_ptr + b.to(tl.int64) * bt_stride_b.to(tl.int64)

    start_n = s * block_n
    while start_n < past_len:
        p_idx = start_n + n_offs
        blk_idx = p_idx // block_size
        valid = (p_idx < past_len) & (blk_idx < max_blocks_per_seq)
        phys_blk = tl.load(bt_row + blk_idx, mask=valid, other=0).to(tl.int64)
        blk_valid = valid & (phys_blk >= 0) & (phys_blk < max_kv_blocks)
        safe_blk = tl.where(blk_valid, phys_blk, 0)
        tok_off = (p_idx % block_size).to(tl.int64)
        kv_base = safe_blk * s_blk + kv_h_off + tok_off * s_pos

        kc0 = tl.load(
            kv_cache_ptr + kv_base[:, None] + half_offs[None, :],
            mask=blk_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        kc1 = tl.load(
            kv_cache_ptr + kv_base[:, None] + half_hd + half_offs[None, :],
            mask=blk_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        vc = tl.load(
            kv_cache_ptr + kv_base[:, None] + head_dim + d_offs[None, :],
            mask=blk_valid[:, None],
            other=0.0,
        ).to(tl.float32)

        qk = tl.sum(kc0 * qs0[None, :], axis=1) + tl.sum(kc1 * qs1[None, :], axis=1)
        qk = tl.where(blk_valid, qk, -float("inf"))
        tile_max = tl.max(qk, axis=0)
        m_ij = tl.maximum(m_i, tile_max)
        p = tl.where(blk_valid, tl.exp(qk - m_ij), 0.0)
        alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_ij), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * vc, axis=0)
        m_i = m_ij
        start_n += num_splits * block_n

    bh = (b * num_heads + h).to(tl.int64)
    slot_out = bh * num_splits + s
    tl.store(part_m_ptr + slot_out, m_i)
    tl.store(part_l_ptr + slot_out, l_i)
    tl.store(part_out_ptr + slot_out * head_dim + d_offs, acc)


@triton.jit
def _fused_rope_kv_paged_attn_splitk_red(
    part_out_ptr,
    part_m_ptr,
    part_l_ptr,
    out_ptr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    num_splits: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    bh = (b * num_heads + h).to(tl.int64)
    s_offs = tl.arange(0, num_splits)
    d_offs = tl.arange(0, head_dim)
    ms = tl.load(part_m_ptr + bh * num_splits + s_offs)
    ls = tl.load(part_l_ptr + bh * num_splits + s_offs)
    active = ls > 0.0
    m_safe = tl.where(active, ms, -float("inf"))
    m_max = tl.max(m_safe, axis=0)
    w = tl.where(active, tl.exp(m_safe - m_max), 0.0)
    l_tot = tl.sum(ls * w, axis=0)
    outs = tl.load(part_out_ptr + (bh * num_splits + s_offs[:, None]) * head_dim + d_offs[None, :])
    acc = tl.sum(outs * w[:, None], axis=0)
    res = tl.where(l_tot > 0.0, acc / tl.where(l_tot > 0.0, l_tot, 1.0), 0.0)
    tl.store(out_ptr + bh * head_dim + d_offs, res.to(tl.bfloat16))


def _has_hooks_or_parametrizations(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "parametrizations", None)
    )


def _is_plain_unquantized_bf16_linear(module: Any, device: torch.device) -> torch.Tensor | None:
    if module is None or _has_hooks_or_parametrizations(module):
        return None
    if getattr(module, "bias", None) is not None:
        return None
    if getattr(module, "tp_size", 1) != 1:
        return None
    qm = getattr(module, "quant_method", None)
    if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
        return None
    w = getattr(module, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.dtype != torch.bfloat16
        or w.device != device
        or not w.is_contiguous()
    ):
        return None
    return w


def _is_plain_rmsnorm(module: Any, hidden_size: int, device: torch.device) -> tuple[torch.Tensor, float] | None:
    if module is None or _has_hooks_or_parametrizations(module):
        return None
    if getattr(module, "has_weight", True) is not True:
        return None
    if getattr(module, "variance_size_override", None) is not None:
        return None
    w = getattr(module, "weight", None)
    eps = getattr(module, "variance_epsilon", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.shape != (hidden_size,)
        or w.dtype != torch.bfloat16
        or w.device != device
        or not w.is_contiguous()
        or eps is None
    ):
        return None
    return w, float(eps)


@dataclass(frozen=True)
class _FusedLayerSpec:
    norm1_w: torch.Tensor
    norm1_eps: float
    qkv_w: torch.Tensor
    o_w: torch.Tensor
    norm2_w: torch.Tensor
    norm2_eps: float
    gate_up_w: torch.Tensor
    down_w: torch.Tensor
    cos_sin_cache: torch.Tensor
    kv_cache: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    scale: float
    num_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int


class TalkerFusedDecodePlan:
    """Validated per-batch fused Talker decode executor for CUDA framewise graphs."""

    def __init__(
        self,
        *,
        rows: int,
        hidden_size: int,
        inter_size: int,
        layers: tuple[_FusedLayerSpec, ...],
        final_norm_w: torch.Tensor,
        final_norm_eps: float,
        device: torch.device,
        num_splits: int = _DEFAULT_SPLIT_K,
    ) -> None:
        self.rows = rows
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.final_norm_eps = final_norm_eps
        self.device = device
        self.num_splits = num_splits
        self.use_gemv = rows <= _GEMV_MAX_BATCH and hidden_size % 256 == 0
        self.use_smallm_dot = (
            rows <= _SMALLM_DOT_MAX_BATCH
            and hidden_size <= _SMALLM_DOT_MAX_HIDDEN
            and hidden_size >= 64
            and hidden_size % 64 == 0
            and inter_size >= 64
            and inter_size % 64 == 0
        )
        self._smallm_bm = 16 if rows <= 16 else 32
        self._smallm_bk_h = 128 if hidden_size % 128 == 0 else 64
        self._smallm_bk_i = 128 if inter_size % 128 == 0 else 64
        self._smallm_sk_o = next((sk for sk in (3, 2, 1) if hidden_size % (sk * self._smallm_bk_h) == 0), 1)
        self._smallm_sk_dn = next((sk for sk in (4, 2, 1) if inter_size % (sk * self._smallm_bk_i) == 0), 1)
        self._smallm_norm_bn = triton.next_power_of_2(hidden_size)
        self._head_f32_bufs: dict[int, torch.Tensor] = {}

        max_qkv = max(int(spec.qkv_w.shape[0]) for spec in layers)
        max_heads = max(spec.num_heads for spec in layers)
        max_hd = max(spec.head_dim for spec in layers)
        max_sk = max(self._smallm_sk_o, self._smallm_sk_dn) if self.use_smallm_dot else 1
        with torch.inference_mode(False):
            self.norm_out = torch.empty((rows, hidden_size), device=device, dtype=torch.bfloat16)
            self.qkv_buf = torch.empty((rows, max_qkv), device=device, dtype=torch.bfloat16)
            self.attn_buf = torch.empty((rows, hidden_size), device=device, dtype=torch.bfloat16)
            self.o_buf = torch.empty((rows, hidden_size), device=device, dtype=torch.bfloat16)
            self.silu_out = torch.empty((rows, inter_size), device=device, dtype=torch.bfloat16)
            self.part_out = torch.empty((rows * max_heads * num_splits, max_hd), device=device, dtype=torch.float32)
            self.part_m = torch.empty((rows * max_heads * num_splits,), device=device, dtype=torch.float32)
            self.part_l = torch.empty((rows * max_heads * num_splits,), device=device, dtype=torch.float32)
            self.splitk_buf = (
                torch.empty((max_sk, rows, hidden_size), device=device, dtype=torch.float32)
                if self.use_smallm_dot
                else None
            )

        self.key = (
            "talker_fused_decode_v2",
            rows,
            hidden_size,
            inter_size,
            num_splits,
            self.use_gemv,
            self.use_smallm_dot,
            self.norm_out.data_ptr(),
            self.qkv_buf.data_ptr(),
            self.attn_buf.data_ptr(),
            self.o_buf.data_ptr(),
            self.silu_out.data_ptr(),
            self.part_out.data_ptr(),
            0 if self.splitk_buf is None else self.splitk_buf.data_ptr(),
            final_norm_w.data_ptr(),
            final_norm_eps,
            tuple(
                (
                    s.norm1_w.data_ptr(),
                    s.qkv_w.data_ptr(),
                    s.o_w.data_ptr(),
                    s.norm2_w.data_ptr(),
                    s.gate_up_w.data_ptr(),
                    s.down_w.data_ptr(),
                    s.cos_sin_cache.data_ptr(),
                    s.kv_cache.data_ptr(),
                    tuple(s.kv_cache.shape),
                    s.kv_cache.stride(),
                    s.slot_mapping.data_ptr(),
                    s.seq_lens.data_ptr(),
                    s.block_table.data_ptr(),
                    tuple(s.block_table.shape),
                    s.block_table.stride(),
                    s.norm1_eps,
                    s.norm2_eps,
                    s.scale,
                    s.num_heads,
                    s.num_kv_heads,
                    s.head_dim,
                    s.block_size,
                )
                for s in layers
            ),
        )

    def project_head_f32(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Project final Talker hidden state directly to FP32 codec logits without cast kernel."""
        if (
            not self.use_smallm_dot
            or not hidden.is_cuda
            or hidden.device != self.device
            or hidden.dtype != torch.bfloat16
            or hidden.ndim != 2
            or hidden.shape != (self.rows, self.hidden_size)
            or not hidden.is_contiguous()
            or not weight.is_cuda
            or weight.device != self.device
            or weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or int(weight.shape[1]) != self.hidden_size
            or not weight.is_contiguous()
        ):
            return F.linear(hidden, weight).float()
        vocab = int(weight.shape[0])
        out = self._head_f32_bufs.get(vocab)
        if out is None:
            if torch.cuda.is_current_stream_capturing():
                return F.linear(hidden, weight).float()
            with torch.inference_mode(False):
                out = torch.empty((self.rows, vocab), device=self.device, dtype=torch.float32)
            self._head_f32_bufs[vocab] = out
        with torch.accelerator.device_index(self.device.index):
            _smallm_dot_f32_out_kernel[(triton.cdiv(vocab, 64),)](
                hidden,
                weight,
                out,
                self.rows,
                vocab,
                self.hidden_size,
                int(hidden.stride(0)),
                vocab,
                block_m=self._smallm_bm,
                block_n=64,
                block_k=self._smallm_bk_h,
                num_warps=4,
                num_stages=3,
            )
        return out

    def forward(self, positions: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        with torch.accelerator.device_index(self.device.index):
            return self._forward_on_device(positions, inputs_embeds)

    def _forward_on_device(self, positions: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        from vllm import _custom_ops as ops

        rows = self.rows
        h_dim = self.hidden_size
        i_dim = self.inter_size
        use_gemv = self.use_gemv
        use_smallm = self.use_smallm_dot
        num_splits = self.num_splits
        num_layers = len(self.layers)

        # Preserve caller's inputs_embeds with guaranteed contiguous layout for split-K kernels.
        r = inputs_embeds.clone(memory_format=torch.contiguous_format)
        ops.rms_norm(self.norm_out, r, self.layers[0].norm1_w, self.layers[0].norm1_eps)
        h = self.norm_out

        if use_smallm:
            bm = self._smallm_bm
            bk_h = self._smallm_bk_h
            bk_i = self._smallm_bk_i
            sk_o = self._smallm_sk_o
            sk_dn = self._smallm_sk_dn
            norm_bn = self._smallm_norm_bn
            splitk_buf = self.splitk_buf
            assert splitk_buf is not None
            for li, spec in enumerate(self.layers):
                qkv_dim = int(spec.qkv_w.shape[0])
                qkv = self.qkv_buf[:, :qkv_dim]
                _smallm_dot_bf16_kernel[(triton.cdiv(qkv_dim, 16),)](
                    self.norm_out,
                    spec.qkv_w,
                    qkv,
                    rows,
                    qkv_dim,
                    h_dim,
                    h_dim,
                    int(qkv.stride(0)),
                    block_m=bm,
                    block_n=16,
                    block_k=bk_h,
                    num_warps=4,
                    num_stages=4,
                )

                kv = spec.kv_cache
                max_kv_slots = int(kv.shape[0]) * spec.block_size
                group_size = spec.num_heads // spec.num_kv_heads
                _fused_rope_kv_paged_attn_splitk_s1[(rows, spec.num_heads, num_splits)](
                    qkv,
                    spec.cos_sin_cache,
                    positions,
                    spec.slot_mapping,
                    kv,
                    spec.block_table,
                    spec.seq_lens,
                    self.part_out,
                    self.part_m,
                    self.part_l,
                    spec.scale,
                    int(spec.cos_sin_cache.shape[0]),
                    max_kv_slots,
                    int(kv.shape[0]),
                    int(spec.block_table.shape[1]),
                    int(qkv.stride(0)),
                    int(spec.block_table.stride(0)),
                    int(kv.stride(0)),
                    int(kv.stride(1)),
                    int(kv.stride(2)),
                    num_heads=spec.num_heads,
                    num_kv_heads=spec.num_kv_heads,
                    group_size=group_size,
                    head_dim=spec.head_dim,
                    half_hd=spec.head_dim // 2,
                    block_size=spec.block_size,
                    block_n=32,
                    num_splits=num_splits,
                    num_warps=4,
                )
                _fused_rope_kv_paged_attn_splitk_red[(rows, spec.num_heads)](
                    self.part_out,
                    self.part_m,
                    self.part_l,
                    self.attn_buf,
                    num_heads=spec.num_heads,
                    head_dim=spec.head_dim,
                    num_splits=num_splits,
                    num_warps=2,
                )

                _smallm_dot_splitk_s1[(triton.cdiv(h_dim, 16), sk_o)](
                    self.attn_buf,
                    spec.o_w,
                    splitk_buf,
                    rows,
                    h_dim,
                    h_dim,
                    h_dim,
                    block_m=bm,
                    block_n=16,
                    block_k=bk_h,
                    split_k=sk_o,
                    num_warps=4,
                    num_stages=3,
                )
                _splitk_red_add_rmsnorm[(rows,)](
                    splitk_buf,
                    r,
                    spec.norm2_w,
                    self.norm_out,
                    rows,
                    h_dim,
                    spec.norm2_eps,
                    split_k=sk_o,
                    block_n=norm_bn,
                    num_warps=4,
                )

                _smallm_gate_up_silu_dot_kernel[(triton.cdiv(i_dim, 32),)](
                    self.norm_out,
                    spec.gate_up_w,
                    self.silu_out,
                    rows,
                    i_dim,
                    h_dim,
                    block_m=bm,
                    block_n=32,
                    block_k=bk_h,
                    num_warps=4,
                    num_stages=3,
                )
                _smallm_dot_splitk_s1[(triton.cdiv(h_dim, 32), sk_dn)](
                    self.silu_out,
                    spec.down_w,
                    splitk_buf,
                    rows,
                    h_dim,
                    i_dim,
                    i_dim,
                    block_m=bm,
                    block_n=32,
                    block_k=bk_i,
                    split_k=sk_dn,
                    num_warps=4,
                    num_stages=3,
                )
                if li + 1 < num_layers:
                    next_norm_w = self.layers[li + 1].norm1_w
                    next_norm_eps = self.layers[li + 1].norm1_eps
                else:
                    next_norm_w = self.final_norm_w
                    next_norm_eps = self.final_norm_eps
                _splitk_red_add_rmsnorm[(rows,)](
                    splitk_buf,
                    r,
                    next_norm_w,
                    self.norm_out,
                    rows,
                    h_dim,
                    next_norm_eps,
                    split_k=sk_dn,
                    block_n=norm_bn,
                    num_warps=4,
                )
            return self.norm_out

        for li, spec in enumerate(self.layers):
            if li > 0:
                ops.fused_add_rms_norm(h, r, spec.norm1_w, spec.norm1_eps)

            qkv_dim = int(spec.qkv_w.shape[0])
            if use_gemv:
                qkv = self.qkv_buf[:, :qkv_dim]
                _gemv_bf16_kernel[(triton.cdiv(qkv_dim, 16), rows)](
                    h,
                    spec.qkv_w,
                    qkv,
                    qkv_dim,
                    int(qkv.stride(0)),
                    h_dim,
                    block_n=16,
                    block_k=256,
                    num_warps=4,
                )
            else:
                qkv = F.linear(h, spec.qkv_w)

            kv = spec.kv_cache
            max_kv_slots = int(kv.shape[0]) * spec.block_size
            group_size = spec.num_heads // spec.num_kv_heads
            _fused_rope_kv_paged_attn_splitk_s1[(rows, spec.num_heads, num_splits)](
                qkv,
                spec.cos_sin_cache,
                positions,
                spec.slot_mapping,
                kv,
                spec.block_table,
                spec.seq_lens,
                self.part_out,
                self.part_m,
                self.part_l,
                spec.scale,
                int(spec.cos_sin_cache.shape[0]),
                max_kv_slots,
                int(kv.shape[0]),
                int(spec.block_table.shape[1]),
                int(qkv.stride(0)),
                int(spec.block_table.stride(0)),
                int(kv.stride(0)),
                int(kv.stride(1)),
                int(kv.stride(2)),
                num_heads=spec.num_heads,
                num_kv_heads=spec.num_kv_heads,
                group_size=group_size,
                head_dim=spec.head_dim,
                half_hd=spec.head_dim // 2,
                block_size=spec.block_size,
                block_n=32,
                num_splits=num_splits,
                num_warps=4,
            )
            _fused_rope_kv_paged_attn_splitk_red[(rows, spec.num_heads)](
                self.part_out,
                self.part_m,
                self.part_l,
                self.attn_buf,
                num_heads=spec.num_heads,
                head_dim=spec.head_dim,
                num_splits=num_splits,
                num_warps=2,
            )

            if use_gemv:
                _gemv_bf16_kernel[(triton.cdiv(h_dim, 8), rows)](
                    self.attn_buf,
                    spec.o_w,
                    self.o_buf,
                    h_dim,
                    int(self.o_buf.stride(0)),
                    h_dim,
                    block_n=8,
                    block_k=256,
                    num_warps=4,
                )
                h = self.o_buf
            else:
                h = F.linear(self.attn_buf, spec.o_w)

            ops.fused_add_rms_norm(h, r, spec.norm2_w, spec.norm2_eps)

            if use_gemv:
                _gemv_gate_up_silu_bf16_kernel[(triton.cdiv(i_dim, 8), rows)](
                    h,
                    spec.gate_up_w,
                    self.silu_out,
                    i_dim,
                    h_dim,
                    block_n=8,
                    block_k=256,
                    num_warps=4,
                )
            else:
                gu = F.linear(h, spec.gate_up_w)
                torch.ops._C.silu_and_mul(self.silu_out, gu)

            h = F.linear(self.silu_out, spec.down_w)

        ops.fused_add_rms_norm(h, r, self.final_norm_w, self.final_norm_eps)
        return h


def build_talker_fused_decode_plan(
    tts_model: Any,
    narrow: Any,
    caches: dict[str, torch.Tensor],
) -> TalkerFusedDecodePlan | None:
    """Validate and return a cached ``TalkerFusedDecodePlan`` for ``B >= 2``, or ``None``."""
    rows = int(getattr(narrow, "rows", 0))
    if rows < 2 or torch.version.hip is not None or torch.is_grad_enabled():
        return None
    embeds = getattr(narrow, "inputs_embeds", None)
    positions = getattr(narrow, "positions", None)
    if (
        not isinstance(embeds, torch.Tensor)
        or not embeds.is_cuda
        or embeds.dtype != torch.bfloat16
        or embeds.ndim != 2
        or embeds.shape[0] != rows
        or not embeds.is_contiguous()
        or not isinstance(positions, torch.Tensor)
        or positions.device != embeds.device
        or positions.ndim != 1
        or positions.shape[0] < rows
        or not positions.is_contiguous()
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        return None
    if tts_model is None or getattr(tts_model, "training", False) or _has_hooks_or_parametrizations(tts_model):
        return None
    if getattr(tts_model, "aux_hidden_state_layers", ()):
        return None

    device = embeds.device
    hidden_size = int(embeds.shape[1])
    metadata_map = getattr(narrow, "metadata", None)
    if not isinstance(metadata_map, dict):
        return None

    # O(1) steady-state fast path: reuse validated plan when narrow identity,
    # all-layer weight/KV/metadata pointers and hooks are unchanged outside capture.
    fast_cache = getattr(tts_model, "_omni_fused_decode_fast", None)
    fast_key = (id(narrow), rows, device, embeds.dtype, hidden_size)
    if fast_cache is not None and fast_key in fast_cache:
        (
            narrow_ref,
            num_caches,
            final_norm_obj,
            final_norm_ptr,
            layer_checks,
            cached_plan,
        ) = fast_cache[fast_key]
        if (
            narrow_ref() is narrow
            and len(caches) == num_caches
            and getattr(final_norm_obj, "weight", None) is not None
            and final_norm_obj.weight.data_ptr() == final_norm_ptr
            and not _has_hooks_or_parametrizations(final_norm_obj)
        ):
            fast_ok = True
            for (
                l_name,
                layer_obj,
                sa_obj,
                mlp_obj,
                impl_obj,
                exp_scale,
                exp_meta,
                exp_kv,
                exp_ptrs,
            ) in layer_checks:
                kv_cur = caches.get(l_name)
                meta_cur = metadata_map.get(l_name)
                if (
                    kv_cur is not exp_kv
                    or meta_cur is not exp_meta
                    or kv_cur.data_ptr() != exp_ptrs[0]
                    or meta_cur.slot_mapping.data_ptr() != exp_ptrs[1]
                    or meta_cur.seq_lens.data_ptr() != exp_ptrs[2]
                    or meta_cur.block_table.data_ptr() != exp_ptrs[3]
                    or sa_obj.qkv_proj.weight.data_ptr() != exp_ptrs[4]
                    or sa_obj.o_proj.weight.data_ptr() != exp_ptrs[5]
                    or mlp_obj.gate_up_proj.weight.data_ptr() != exp_ptrs[6]
                    or mlp_obj.down_proj.weight.data_ptr() != exp_ptrs[7]
                    or getattr(impl_obj, "scale", None) != exp_scale
                    or getattr(impl_obj, "sliding_window", (-1, -1)) not in (None, (-1, -1))
                    or bool(getattr(impl_obj, "logits_soft_cap", 0))
                    or getattr(sa_obj, "q_norm", None) is not None
                    or getattr(sa_obj, "k_norm", None) is not None
                    or getattr(sa_obj.qkv_proj, "bias", None) is not None
                    or getattr(sa_obj.o_proj, "bias", None) is not None
                    or getattr(mlp_obj.gate_up_proj, "bias", None) is not None
                    or getattr(mlp_obj.down_proj, "bias", None) is not None
                    or _has_hooks_or_parametrizations(layer_obj)
                    or _has_hooks_or_parametrizations(sa_obj)
                    or _has_hooks_or_parametrizations(mlp_obj)
                ):
                    fast_ok = False
                    break
            if fast_ok:
                from vllm_omni.platforms import current_omni_platform

                if not current_omni_platform.is_graph_capturing():
                    return cached_plan

    try:
        from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
        from vllm.v1.attention.backend import AttentionType
    except ImportError:
        return None
    if not (get_pp_group().is_first_rank and get_pp_group().is_last_rank):
        return None
    if get_tensor_model_parallel_world_size() != 1:
        return None
    try:
        from vllm.distributed.parallel_state import get_dcp_group

        if get_dcp_group().world_size != 1:
            return None
    except (ImportError, AssertionError, RuntimeError):
        pass

    from vllm_omni.platforms import current_omni_platform

    if current_omni_platform.is_graph_capturing():
        return None
    raw_layers = getattr(tts_model, "layers", None)
    start_layer = int(getattr(tts_model, "start_layer", 0))
    end_layer = int(getattr(tts_model, "end_layer", len(raw_layers) if raw_layers is not None else 0))
    if raw_layers is None or start_layer != 0 or end_layer <= 0 or end_layer > len(raw_layers):
        return None

    final_norm = _is_plain_rmsnorm(getattr(tts_model, "norm", None), hidden_size, device)
    if final_norm is None:
        return None
    final_norm_w, final_norm_eps = final_norm

    specs: list[_FusedLayerSpec] = []
    inter_size: int | None = None
    first_layer_name: str | None = None

    for idx in range(start_layer, end_layer):
        layer = raw_layers[idx]
        if _has_hooks_or_parametrizations(layer):
            return None
        n1 = _is_plain_rmsnorm(getattr(layer, "input_layernorm", None), hidden_size, device)
        n2 = _is_plain_rmsnorm(getattr(layer, "post_attention_layernorm", None), hidden_size, device)
        if n1 is None or n2 is None:
            return None

        self_attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if (
            self_attn is None
            or mlp is None
            or _has_hooks_or_parametrizations(self_attn)
            or _has_hooks_or_parametrizations(mlp)
            or getattr(self_attn, "q_norm", None) is not None
            or getattr(self_attn, "k_norm", None) is not None
        ):
            return None

        qkv_w = _is_plain_unquantized_bf16_linear(getattr(self_attn, "qkv_proj", None), device)
        o_w = _is_plain_unquantized_bf16_linear(getattr(self_attn, "o_proj", None), device)
        gu_w = _is_plain_unquantized_bf16_linear(getattr(mlp, "gate_up_proj", None), device)
        dn_w = _is_plain_unquantized_bf16_linear(getattr(mlp, "down_proj", None), device)
        if qkv_w is None or o_w is None or gu_w is None or dn_w is None:
            return None

        if type(getattr(mlp, "act_fn", None)).__name__ != "SiluAndMul":
            return None
        if gu_w.shape[1] != hidden_size or gu_w.shape[0] % 2 != 0:
            return None
        cur_inter = int(gu_w.shape[0]) // 2
        if inter_size is None:
            inter_size = cur_inter
        elif cur_inter != inter_size:
            return None
        if dn_w.shape != (hidden_size, inter_size) or o_w.shape != (hidden_size, hidden_size):
            return None

        rope = getattr(self_attn, "rotary_emb", None)
        if rope is None or getattr(rope, "is_neox_style", False) is not True:
            return None
        head_dim = int(getattr(self_attn, "head_dim", 0))
        num_heads = int(getattr(self_attn, "num_heads", 0))
        num_kv_heads = int(getattr(self_attn, "num_kv_heads", 0))
        if (
            head_dim <= 0
            or head_dim > 128
            or (head_dim & (head_dim - 1)) != 0
            or head_dim != int(getattr(rope, "head_size", 0))
            or head_dim != int(getattr(rope, "rotary_dim", 0))
            or num_heads <= 0
            or num_kv_heads <= 0
            or num_heads % num_kv_heads != 0
            or num_heads * head_dim != hidden_size
            or qkv_w.shape != ((num_heads + 2 * num_kv_heads) * head_dim, hidden_size)
        ):
            return None

        cos_sin = getattr(rope, "cos_sin_cache", None)
        if (
            not isinstance(cos_sin, torch.Tensor)
            or cos_sin.ndim != 2
            or cos_sin.shape[1] != head_dim
            or cos_sin.device != device
            or not cos_sin.is_contiguous()
            or cos_sin.dtype not in (torch.float32, torch.bfloat16)
        ):
            return None

        attn = getattr(self_attn, "attn", None)
        layer_name = getattr(attn, "layer_name", None)
        impl = getattr(attn, "impl", None)
        if not layer_name or impl is None or layer_name not in metadata_map or layer_name not in caches:
            return None
        backend = getattr(attn, "attn_backend", None)
        if backend is not None and getattr(backend, "get_name", lambda: "")() not in ("FLASH_ATTN", ""):
            return None
        if getattr(impl, "dcp_world_size", 1) != 1:
            return None
        if first_layer_name is None:
            first_layer_name = layer_name
        if (
            getattr(impl, "attn_type", None) != AttentionType.DECODER
            or getattr(impl, "kv_cache_dtype", None) != "auto"
            or getattr(impl, "alibi_slopes", None) is not None
            or getattr(impl, "sinks", None) is not None
            or getattr(impl, "kv_sharing_target_layer_name", None) is not None
            or bool(getattr(impl, "logits_soft_cap", 0))
            or bool(getattr(impl, "batch_invariant_enabled", False))
        ):
            return None
        sw = getattr(impl, "sliding_window", (-1, -1))
        if sw not in (None, (-1, -1)):
            return None
        if getattr(attn, "reduce_results", True) is not True or getattr(impl, "reduce_results", True) is not True:
            return None

        kv = caches[layer_name]
        if (
            not isinstance(kv, torch.Tensor)
            or kv.ndim != 4
            or kv.device != device
            or kv.dtype != torch.bfloat16
            or int(kv.shape[1]) != num_kv_heads
            or int(kv.shape[3]) != 2 * head_dim
            or int(kv.stride(3)) != 1
        ):
            return None
        block_size = int(kv.shape[2])
        if block_size <= 0:
            return None

        meta = metadata_map[layer_name]
        slot_mapping = getattr(meta, "slot_mapping", None)
        seq_lens = getattr(meta, "seq_lens", None)
        block_table = getattr(meta, "block_table", None)
        if (
            not isinstance(slot_mapping, torch.Tensor)
            or not isinstance(seq_lens, torch.Tensor)
            or not isinstance(block_table, torch.Tensor)
            or slot_mapping.device != device
            or seq_lens.device != device
            or block_table.device != device
            or slot_mapping.ndim != 1
            or seq_lens.ndim != 1
            or block_table.ndim != 2
            or slot_mapping.shape[0] < rows
            or seq_lens.shape[0] < rows
            or block_table.shape[0] < rows
            or not slot_mapping.is_contiguous()
            or not seq_lens.is_contiguous()
            or slot_mapping.dtype not in (torch.int32, torch.int64)
            or seq_lens.dtype not in (torch.int32, torch.int64)
            or block_table.dtype not in (torch.int32, torch.int64)
            or block_table.shape[1] <= 0
            or block_table.stride(1) != 1
        ):
            return None

        try:
            scale = float(getattr(impl, "scale", head_dim**-0.5))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(scale) or scale <= 0.0:
            return None

        specs.append(
            _FusedLayerSpec(
                norm1_w=n1[0],
                norm1_eps=n1[1],
                qkv_w=qkv_w,
                o_w=o_w,
                norm2_w=n2[0],
                norm2_eps=n2[1],
                gate_up_w=gu_w,
                down_w=dn_w,
                cos_sin_cache=cos_sin,
                kv_cache=kv,
                slot_mapping=slot_mapping,
                seq_lens=seq_lens,
                block_table=block_table,
                scale=scale,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                block_size=block_size,
            )
        )

    if not specs or inter_size is None:
        return None

    # Cache plan per (narrow, rows, device, layer pointers) so static buffers
    # persist across repeated calls and CUDA graph captures.
    plan_cache = getattr(tts_model, "_omni_fused_decode_plans", None)
    if plan_cache is None:
        plan_cache = tts_model._omni_fused_decode_plans = {}
    sig = (
        id(narrow),
        rows,
        device,
        hidden_size,
        inter_size,
        final_norm_w.data_ptr(),
        final_norm_eps,
        tuple(
            (
                s.norm1_w.data_ptr(),
                s.qkv_w.data_ptr(),
                s.o_w.data_ptr(),
                s.norm2_w.data_ptr(),
                s.gate_up_w.data_ptr(),
                s.down_w.data_ptr(),
                s.cos_sin_cache.data_ptr(),
                s.kv_cache.data_ptr(),
                tuple(s.kv_cache.shape),
                s.kv_cache.stride(),
                s.slot_mapping.data_ptr(),
                s.seq_lens.data_ptr(),
                s.block_table.data_ptr(),
                tuple(s.block_table.shape),
                s.block_table.stride(),
                s.norm1_eps,
                s.norm2_eps,
                s.scale,
                s.num_heads,
                s.num_kv_heads,
                s.head_dim,
                s.block_size,
            )
            for s in specs
        ),
    )
    plan = plan_cache.get(sig)
    if plan is None:
        if len(plan_cache) >= 64:
            plan_cache.pop(next(iter(plan_cache)))
        plan = TalkerFusedDecodePlan(
            rows=rows,
            hidden_size=hidden_size,
            inter_size=inter_size,
            layers=tuple(specs),
            final_norm_w=final_norm_w,
            final_norm_eps=final_norm_eps,
            device=device,
        )
        plan_cache[sig] = plan
        logger.info_once(
            "[talker-fused-decode] Enabled lossless BF16 fused Talker decode backbone "
            "(layers=%d, hidden=%d, inter=%d, split_k=%d, gemv_max_b=%d)",
            len(specs),
            hidden_size,
            inter_size,
            plan.num_splits,
            _GEMV_MAX_BATCH,
        )
    if first_layer_name is not None:
        if fast_cache is None:
            fast_cache = tts_model._omni_fused_decode_fast = {}
        if len(fast_cache) >= 64:
            fast_cache.pop(next(iter(fast_cache)))
        layer_checks = tuple(
            (
                raw_layers[start_layer + idx].self_attn.attn.layer_name,
                raw_layers[start_layer + idx],
                raw_layers[start_layer + idx].self_attn,
                raw_layers[start_layer + idx].mlp,
                raw_layers[start_layer + idx].self_attn.attn.impl,
                spec.scale,
                metadata_map[raw_layers[start_layer + idx].self_attn.attn.layer_name],
                spec.kv_cache,
                (
                    spec.kv_cache.data_ptr(),
                    spec.slot_mapping.data_ptr(),
                    spec.seq_lens.data_ptr(),
                    spec.block_table.data_ptr(),
                    spec.qkv_w.data_ptr(),
                    spec.o_w.data_ptr(),
                    spec.gate_up_w.data_ptr(),
                    spec.down_w.data_ptr(),
                ),
            )
            for idx, spec in enumerate(specs)
        )
        fast_cache[fast_key] = (
            weakref.ref(narrow),
            len(caches),
            tts_model.norm,
            final_norm_w.data_ptr(),
            layer_checks,
            plan,
        )
    return plan
