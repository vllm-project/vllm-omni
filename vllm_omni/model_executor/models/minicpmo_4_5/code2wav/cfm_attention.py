# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tiled CFM attention with FP32/TF32 or FP16 Tensor Core dots."""

import torch
from vllm.triton_utils import tl, triton


def _summary_tiles(batch: int, queries: int):
    if batch <= 2 and queries <= 128:
        return 16, 64
    return (32, 128) if batch >= 4 and queries <= 64 else (32, 64)


@triton.jit
def _summarize_mask(
    mask,
    out,
    mb: tl.constexpr,
    mt: tl.constexpr,
    mk: tl.constexpr,
    nq: tl.constexpr,
    nk: tl.constexpr,
    bm: tl.constexpr,
    bk: tl.constexpr,
):
    b, tile = tl.program_id(0), tl.program_id(1)
    rows = tile * bm + tl.arange(0, bm)
    keys = tl.arange(0, bk)
    valid = (rows[:, None] < nq) & (keys[None, :] < nk)
    base = mask + b * mb
    first = tl.load(base + keys * mk, keys < nk, 0)
    query_valid = tl.load(base + rows * mt, rows < nq, 0)
    head = tl.sum(((keys < nq) & (first != 0)).to(tl.int32), 0)
    tail = tl.sum(((keys >= nq) & (first != 0)).to(tl.int32), 0)
    allowed = (keys < head) | ((keys >= nq) & (keys < nq + tail))
    expected = (query_valid[:, None] != 0) & allowed[None, :]
    actual = tl.load(base + rows[:, None] * mt + keys[None, :] * mk, valid, 0) != 0
    mismatch = tl.sum(tl.sum((valid & (actual != expected)).to(tl.int32), 1), 0)
    missing = tl.sum(tl.sum((valid & ~actual).to(tl.int32), 1), 0)
    dst = out + (b * tl.cdiv(nq, bm) + tile) * 3
    tl.store(dst, tl.where(missing == 0, 2, tl.where(mismatch == 0, 1, 0)))
    tl.store(dst + 1, head)
    tl.store(dst + 2, tail)


def summarize_cfm_mask(mask):
    """Describe verified all-valid tiles or two prefix intervals; keep arbitrary tiles dense."""
    if mask is None or not mask.is_cuda or mask.dtype != torch.bool or mask.ndim != 3:
        return None
    batch, nq, nk = mask.shape
    if not (0 < nq <= nk <= 512):
        return None
    bm, _ = _summary_tiles(batch, nq)
    tiles = triton.cdiv(nq, bm)
    summary = torch.empty((batch, tiles, 3), device=mask.device, dtype=torch.int32)
    _summarize_mask[(batch, tiles)](mask, summary, *mask.stride(), nq, nk, bm, triton.next_power_of_2(nk))
    return summary


@triton.jit
def _attention(
    q,
    k,
    v,
    mask,
    kv_rows,
    out,
    qb: tl.constexpr,
    qh: tl.constexpr,
    qt: tl.constexpr,
    qd: tl.constexpr,
    kb: tl.constexpr,
    kh: tl.constexpr,
    kt: tl.constexpr,
    kd: tl.constexpr,
    vb: tl.constexpr,
    vh: tl.constexpr,
    vt: tl.constexpr,
    vd: tl.constexpr,
    mb: tl.constexpr,
    mt: tl.constexpr,
    mk: tl.constexpr,
    heads: tl.constexpr,
    nq: tl.constexpr,
    nk: tl.constexpr,
    dim: tl.constexpr,
    has_mask: tl.constexpr,
    has_kv_rows: tl.constexpr,
    scale: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
    summary=None,
    summarized: tl.constexpr = False,
):
    b, h, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    # Keys and values of a pooled cache live in row ``kv_rows[b]`` of the pool.
    kv_b = b
    if has_kv_rows:
        kv_b = tl.load(kv_rows + b).to(tl.int64)
    rows = tile * block_m + tl.arange(0, block_m)
    ds = tl.arange(0, block_d)
    cols = tl.arange(0, block_n)
    queries = tl.load(
        q + b * qb + h * qh + rows[:, None] * qt + ds[None, :] * qd, (rows[:, None] < nq) & (ds[None, :] < dim), 0
    )
    maximum = tl.full((block_m,), -float("inf"), tl.float32)
    denominator = tl.full((block_m,), 0, tl.float32)
    accumulator = tl.full((block_m, block_d), 0, tl.float32)
    if summarized:
        layout = summary + (b * tl.cdiv(nq, block_m) + tile) * 3
        mode = tl.load(layout)
        head = tl.load(layout + 1)
        tail = tl.load(layout + 2)
        query_valid = tl.load(mask + b * mb + rows * mt, rows < nq, 0)
    for start in range(tl.cdiv(nk, block_n)):
        keys = start * block_n + cols
        kval = tl.load(
            k + kv_b * kb + h * kh + keys[None, :] * kt + ds[:, None] * kd,
            (keys[None, :] < nk) & (ds[:, None] < dim),
            0,
        )
        score = tl.dot(queries, kval, input_precision="tf32") * scale
        valid = (rows[:, None] < nq) & (keys[None, :] < nk)
        if summarized:
            if mode == 1:
                allowed = (keys < head) | ((keys >= nq) & (keys < nq + tail))
                valid = valid & (query_valid[:, None] != 0) & allowed[None, :]
            elif mode == 0:
                keep = tl.load(mask + b * mb + rows[:, None] * mt + keys[None, :] * mk, valid, 0)
                valid = valid & (keep != 0)
        elif has_mask:
            keep = tl.load(mask + b * mb + rows[:, None] * mt + keys[None, :] * mk, valid, 0)
            valid = valid & (keep != 0)
        score = tl.where(valid, score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, 1))
        # Fully masked rows produce zero, matching PyTorch SDPA.
        # Keep the running maximum at -inf until a valid tile arrives. A
        # permanent zero would underflow a later tile with very negative logits.
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        correction = tl.exp(maximum - safe_max)
        prob = tl.exp(score - safe_max[:, None])
        denominator = denominator * correction + tl.sum(prob, 1)
        values = tl.load(
            v + kv_b * vb + h * vh + keys[:, None] * vt + ds[None, :] * vd,
            (keys[:, None] < nk) & (ds[None, :] < dim),
            0,
        )
        accumulator = accumulator * correction[:, None] + tl.dot(prob.to(values.dtype), values, input_precision="tf32")
        maximum = new_max
    result = accumulator / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(
        out + ((b * nq + rows[:, None]) * heads + h) * dim + ds[None, :],
        result,
        (rows[:, None] < nq) & (ds[None, :] < dim),
    )


@torch.library.custom_op("vllm_omni::cfm_tiled_attention", mutates_args=())
def cfm_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    kv_rows: torch.Tensor | None = None,
    mask_summary: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tiled attention; optional ``kv_rows`` indexes a pooled K/V cache in place."""
    b, heads, nq, dim = q.shape
    nk = k.shape[2]
    if q.dtype not in (torch.float32, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("CFM tiled attention requires matching float32 or float16 Q/K/V")
    num_stages = 2
    out = torch.empty((b, nq, heads, dim), device=q.device, dtype=q.dtype)
    bm, bn = _summary_tiles(b, nq) if mask_summary is not None else (32, 64)
    if mask_summary is not None and (
        mask is None
        or mask_summary.shape != (b, triton.cdiv(nq, bm), 3)
        or mask_summary.device != q.device
        or mask_summary.dtype != torch.int32
        or not mask_summary.is_contiguous()
    ):
        raise ValueError("Invalid CFM attention mask summary")
    _attention[(b, heads, triton.cdiv(nq, bm))](
        q,
        k,
        v,
        mask,
        kv_rows,
        out,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *(mask.stride() if mask is not None else (0, 0, 0)),
        heads,
        nq,
        nk,
        dim,
        mask is not None,
        kv_rows is not None,
        dim**-0.5,
        bm,
        bn,
        triton.next_power_of_2(dim),
        summary=mask_summary,
        summarized=mask_summary is not None,
        num_warps=4,
        num_stages=num_stages,
    )
    return out.transpose(1, 2)


@cfm_attention.register_fake
def _cfm_attention_fake(q, k, v, mask=None, kv_rows=None, mask_summary=None):
    b, heads, nq, dim = q.shape
    return q.new_empty((b, nq, heads, dim)).transpose(1, 2)
