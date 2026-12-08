# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# ruff: noqa: N803

from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from .config import SparkStreamerConfig

logger = init_logger(__name__)

__all__ = [
    "apply_runtime_config",
    "block_map_to_compact_lut",
    "block_sparse_attention_lut",
    "route_maxk",
    "sparse_call_count",
]

_CALLS = 0
_STAGES_ENV: int | None = None
_STAGES: int = 2
_WARPS_OVERRIDE: int | None = None
_TMA: bool = False
_WS: bool = False


def apply_runtime_config(cfg: SparkStreamerConfig) -> None:
    global _STAGES_ENV, _STAGES, _WARPS_OVERRIDE, _TMA, _WS
    _STAGES_ENV = cfg.bsa_stages
    _STAGES = cfg.bsa_stages if cfg.bsa_stages is not None else 2
    _WARPS_OVERRIDE = cfg.bsa_warps
    _TMA = cfg.bsa_tma
    _WS = cfg.bsa_ws


def sparse_call_count() -> int:
    return _CALLS


@triton.jit(do_not_specialize=["SQ", "SK", "NQ", "MAXK"])
def _bsa_fwd_kernel(
    Q,
    K,
    V,
    LUT,
    OUT,
    SQ,
    SK,
    NQ,
    MAXK,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    QK_SCALE: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
    mmask = offs_m < SQ
    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + pid_bh * SQ * D + offs_m[:, None] * D + offs_d[None, :],
        mask=mmask[:, None],
        other=0.0,
    )
    m_i = tl.full((BLOCK,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK,), tl.float32)
    acc = tl.zeros((BLOCK, D), tl.float32)
    lut_row = LUT + (pid_bh * NQ + pid_m) * MAXK
    offs_b = tl.arange(0, BLOCK)
    for i in tl.range(MAXK, num_stages=STAGES):
        blk = tl.load(lut_row + i)
        if blk >= 0:
            offs_n = blk * BLOCK + offs_b
            nmask = offs_n < SK
            k = tl.load(
                K + pid_bh * SK * D + offs_n[None, :] * D + offs_d[:, None],
                mask=nmask[None, :],
                other=0.0,
            )
            qk = tl.dot(q, k) * QK_SCALE
            qk = tl.where(nmask[None, :], qk, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            no_valid = m_new == -float("inf")
            safe_m = tl.where(no_valid, 0.0, m_new)
            p = tl.where(no_valid[:, None], 0.0, tl.math.exp2(qk - safe_m[:, None]))
            alpha = tl.where(no_valid, 1.0, tl.math.exp2(m_i - safe_m))
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(
                V + pid_bh * SK * D + offs_n[:, None] * D + offs_d[None, :],
                mask=nmask[:, None],
                other=0.0,
            )
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_new
    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    acc = tl.where(l_i[:, None] > 0.0, acc / safe_l[:, None], 0.0)
    tl.store(
        OUT + pid_bh * SQ * D + offs_m[:, None] * D + offs_d[None, :],
        acc.to(OUT.dtype.element_ty),
        mask=mmask[:, None],
    )


@triton.jit(do_not_specialize=["NK", "MAXK"])
def _compact_boolean_map_kernel(
    BLOCK_MAP,
    LUT,
    NK,
    MAXK,
    PAD_K: tl.constexpr,
    PAD_MAXK: tl.constexpr,
):
    row = tl.program_id(0)
    key_blocks = tl.arange(0, PAD_K)
    selected = tl.load(BLOCK_MAP + row * NK + key_blocks, mask=key_blocks < NK, other=0).to(tl.int32)
    ranks = tl.cumsum(selected, axis=0) - 1
    count = tl.sum(selected, axis=0)
    tl.store(LUT + row * MAXK + ranks, key_blocks, mask=(selected != 0) & (ranks < MAXK))
    slots = tl.arange(0, PAD_MAXK)
    tl.store(LUT + row * MAXK + slots, -1, mask=(slots < MAXK) & (slots >= count))


def block_map_to_compact_lut(block_map: torch.Tensor, *, maxk: int) -> torch.Tensor:
    if block_map.ndim != 4 or block_map.dtype != torch.bool:
        raise ValueError("block_map must be a boolean [B,H,NQ,NK] tensor")
    if block_map.device.type != "cuda":
        raise RuntimeError("Triton LUT compaction requires a CUDA block_map")
    batch, heads, nq, nk = block_map.shape
    if min(block_map.shape) <= 0:
        raise ValueError("block_map dimensions must be nonempty")
    if not 1 <= maxk <= nk:
        raise ValueError(f"maxk must be in [1, {nk}], got {maxk}")
    source = block_map.contiguous()
    lut = torch.empty((batch, heads, nq, maxk), dtype=torch.int32, device=block_map.device)
    _compact_boolean_map_kernel[(batch * heads * nq,)](
        source,
        lut,
        nk,
        maxk,
        triton.next_power_of_2(max(nk, 512)),
        triton.next_power_of_2(max(maxk, 64)),
        num_warps=4,
    )
    return lut


def route_maxk(block_map: torch.Tensor, config: object) -> int:
    key_blocks = block_map.shape[-1]
    prefix_blocks = ceil(config.prefix_rows / config.block_size) if hasattr(config, "prefix_rows") else key_blocks
    forced = 2 if getattr(config, "force_current_block", True) else 0
    return max(1, min(key_blocks, prefix_blocks + forced + max(1, int(config.topk_ratio * key_blocks))))


def block_sparse_attention_lut(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lut: torch.Tensor,
    *,
    maxk: int,
    block_size: int = 64,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor:
    global _CALLS
    if num_stages is None:
        num_stages = _STAGES
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query/key/value must be [B,H,S,D]")
    if query.shape[:2] != key.shape[:2] or key.shape != value.shape:
        raise ValueError("query/key/value batch, head, and key/value dimensions must match")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query/key/value head dimensions must match")
    batch, heads, query_rows, dim = query.shape
    key_rows = key.shape[2]
    n_query_blocks = ceil(query_rows / block_size)
    if lut.ndim != 4 or lut.shape[:3] != (batch, heads, n_query_blocks):
        raise ValueError("lut shape must be [B,H,ceil(Sq/block_size),MAXK]")
    if lut.shape[-1] != maxk or lut.dtype != torch.int32 or lut.device != query.device:
        raise ValueError("lut must be int32 on the query device with last dimension maxk")
    q_flat = query.contiguous().view(batch * heads, query_rows, dim)
    k_flat = key.contiguous().view(batch * heads, key_rows, dim)
    v_flat = value.contiguous().view(batch * heads, key_rows, dim)
    lut_flat = lut.contiguous().view(batch * heads, n_query_blocks, maxk)
    if _TMA and block_size in (64, 128) and torch.cuda.get_device_capability(query.device)[0] == 9:
        from .hopper_kernels import block_sparse_attention_tma

        tma_warps = (
            int(_WARPS_OVERRIDE) if _WARPS_OVERRIDE is not None else (num_warps or (8 if block_size >= 128 else 4))
        )
        tma_stages = int(_STAGES_ENV) if _STAGES_ENV is not None else (num_stages if num_stages != _STAGES else 3)
        out = block_sparse_attention_tma(
            q_flat,
            k_flat,
            v_flat,
            lut_flat,
            maxk=maxk,
            block_size=block_size,
            num_warps=tma_warps,
            num_stages=tma_stages,
            warp_specialize=_WS,
        )
        _CALLS += 1
        return out.view(batch, heads, query_rows, dim)
    out = torch.empty_like(q_flat)
    warps = num_warps if num_warps is not None else (8 if block_size >= 128 else 4)
    if _WARPS_OVERRIDE is not None:
        warps = int(_WARPS_OVERRIDE)
    _bsa_fwd_kernel[(n_query_blocks, batch * heads)](
        q_flat,
        k_flat,
        v_flat,
        lut_flat,
        out,
        query_rows,
        key_rows,
        n_query_blocks,
        maxk,
        D=dim,
        BLOCK=block_size,
        QK_SCALE=dim**-0.5 * 1.4426950408889634,
        STAGES=num_stages,
        num_warps=warps,
        num_stages=num_stages,
    )
    _CALLS += 1
    return out.view(batch, heads, query_rows, dim)
