# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Joint half-split Q/K RMSNorm and RoPE with runtime geometry on Ascend."""

from __future__ import annotations

import math

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_ROWS = 32
_INDEX_LIMIT = 2**31
_MAX_TOKENS = 4096
_MAX_PROGRAMS = 1792


def _within_workload_limit(tokens: int, heads: int) -> bool:
    """Restrict the opt-in launch to the measured A3 launch-overhead regime."""
    programs = ((tokens + _ROWS - 1) // _ROWS) * heads
    return 128 <= tokens <= _MAX_TOKENS and 0 < programs <= _MAX_PROGRAMS


def _addressable(x: torch.Tensor, padded_rows: int | None = None) -> bool:
    if any(stride < 0 for stride in x.stride()) or x.storage_offset() < 0:
        return False
    last = sum((size - 1) * stride for size, stride in zip(x.shape, x.stride()))
    available = x.untyped_storage().nbytes() // x.element_size() - x.storage_offset()
    if not 0 <= last < min(available, _INDEX_LIMIT):
        return False
    if padded_rows is not None:
        last += (padded_rows - x.shape[0]) * x.stride(0)
    return last < _INDEX_LIMIT


def supported(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    table: torch.Tensor,
    eps: float,
) -> bool:
    """Decline before allocation or launch when the read/write contract differs."""
    if not HAS_TRITON or not math.isfinite(eps) or eps <= 0:
        return False
    if q.ndim != 3 or k.ndim != 3:
        return False
    tokens = q.shape[0]
    if not _within_workload_limit(tokens, max(q.shape[1], k.shape[1])):
        return False
    padded = ((tokens + _ROWS - 1) // _ROWS) * _ROWS
    for x, weight in ((q, q_weight), (k, k_weight)):
        if not (
            x.device.type == "npu"
            and x.device == q.device
            and x.dtype == torch.bfloat16
            and x.shape[0] == tokens
            and x.shape[1] > 0
            and x.shape[2] == 128
            and x.stride(2) == 1
            and weight.shape == (128,)
            and weight.dtype == torch.bfloat16
            and weight.device == q.device
            and weight.stride(0) == 1
            and _addressable(x, padded)
            and _addressable(weight)
            and padded * x.shape[1] * 128 < _INDEX_LIMIT
        ):
            return False
    return (
        table.shape == (tokens, 96)
        and table.device == q.device
        and table.dtype == torch.bfloat16
        and table.stride(1) == 1
        and _addressable(table, padded)
        and (padded - 1) * table.stride(0) + 111 < _INDEX_LIMIT
    )


if HAS_TRITON:

    @triton.jit
    def _normalize_rotate(x, weight, out, rows, head, heads, row_stride, head_stride, eps, cos, sin, valid):
        dims = tl.arange(0, 128)[None, :]
        source = rows * row_stride + head * head_stride
        values = tl.load(x + source + dims, valid, other=0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(values * values, 1) / 128.0 + eps)[:, None]
        a = tl.arange(0, 64)[None, :]
        tail = tl.arange(0, 32)[None, :]
        first = tl.load(x + source + a, valid & (a < 48), other=0).to(tl.float32)
        second = tl.load(x + source + 48 + a, valid & (a < 48), other=0).to(tl.float32)
        rest = tl.load(x + source + 96 + tail, valid, other=0).to(tl.float32)
        first = ((first * rstd) * tl.load(weight + a, a < 48, other=0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        second = (
            ((second * rstd) * tl.load(weight + 48 + a, a < 48, other=0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        )
        rest = ((rest * rstd) * tl.load(weight + 96 + tail).to(tl.float32)).to(tl.bfloat16)
        target = (rows * heads + head) * 128
        tl.store(out + target + a, first * cos - second * sin, valid & (a < 48))
        tl.store(out + target + 48 + a, second * cos + first * sin, valid & (a < 48))
        tl.store(out + target + 96 + tail, rest, valid)

    @triton.jit(
        do_not_specialize=["tokens", "q_heads", "k_heads", "q_row", "q_head", "k_row", "k_head", "table_row", "eps"]
    )
    def _joint_kernel(
        q,
        k,
        qw,
        kw,
        table,
        oq,
        ok,
        tokens,
        q_heads,
        k_heads,
        q_row,
        q_head,
        k_row,
        k_head,
        table_row,
        eps,
        block: tl.constexpr,
    ):
        head = tl.program_id(1)
        rows = (tl.program_id(0) * block + tl.arange(0, block))[:, None]
        valid = rows < tokens
        a = tl.arange(0, 64)[None, :]
        cos = tl.load(table + rows * table_row + a, valid & (a < 48), other=0).to(tl.bfloat16).to(tl.float32)
        sin = tl.load(table + rows * table_row + 48 + a, valid & (a < 48), other=0).to(tl.bfloat16).to(tl.float32)
        if head < q_heads:
            _normalize_rotate(q, qw, oq, rows, head, q_heads, q_row, q_head, eps, cos, sin, valid)
        if head < k_heads:
            _normalize_rotate(k, kw, ok, rows, head, k_heads, k_row, k_head, eps, cos, sin, valid)


def try_joint(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    table: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return fresh outputs or None before launch; device errors propagate."""
    if not supported(q, k, q_weight, k_weight, table, eps):
        return None
    oq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    ok = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    _joint_kernel[(triton.cdiv(q.shape[0], _ROWS), max(q.shape[1], k.shape[1]))](
        q,
        k,
        q_weight,
        k_weight,
        table,
        oq,
        ok,
        q.shape[0],
        q.shape[1],
        k.shape[1],
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        table.stride(0),
        eps,
        block=_ROWS,
        enable_fp_fusion=False,
    )
    return oq, ok
