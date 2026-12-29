# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tiled CFM attention with FP32/TF32 or FP16 Tensor Core dots and hybrid IEEE-FP32 dispatch."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton


def _summary_tiles(batch: int, queries: int):
    if batch <= 2 and queries <= 128:
        return 16, 64
    return (32, 128) if batch >= 4 and queries <= 64 else (32, 64)


def _attention_tiles(batch: int, queries: int, *, summarized: bool) -> tuple[int, int]:
    return _summary_tiles(batch, queries) if summarized else (32, 64)


@triton.jit
def _compute_key_tile_end(
    mask,
    out,
    mb: tl.constexpr,
    mt: tl.constexpr,
    mk: tl.constexpr,
    nq: tl.constexpr,
    nk: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
):
    b = tl.program_id(0)
    rows = tl.arange(0, block_m)
    cols = tl.arange(0, block_n)
    end_tile = tl.zeros((), dtype=tl.int32)
    for tile in range(tl.cdiv(nk, block_n)):
        keys = tile * block_n + cols
        any_valid = tl.zeros((), dtype=tl.int32)
        for rstart in range(tl.cdiv(nq, block_m)):
            r = rstart * block_m + rows
            valid = (r[:, None] < nq) & (keys[None, :] < nk)
            keep = tl.load(mask + b * mb + r[:, None] * mt + keys[None, :] * mk, valid, 0)
            any_valid = any_valid | (tl.sum((keep != 0).to(tl.int32)) != 0).to(tl.int32)
        end_tile = tl.where(any_valid != 0, tile + 1, end_tile)
    tl.store(out + b, end_tile)


def compute_cfm_key_tile_end(
    mask: torch.Tensor | None,
    *,
    summarized: bool = False,
) -> torch.Tensor | None:
    """Compute per-row upper key-tile bound so masked tail tiles and padded rows skip K/V work."""
    if mask is None or not mask.is_cuda or mask.dtype != torch.bool or mask.ndim != 3:
        return None
    batch, nq, nk = mask.shape
    if batch <= 0 or nq <= 0 or nk <= 0:
        return None
    _, bn = _attention_tiles(batch, nq, summarized=summarized)
    out = torch.empty((batch,), device=mask.device, dtype=torch.int32)
    _compute_key_tile_end[(batch,)](mask, out, *mask.stride(), nq, nk, 32, bn, num_warps=4)
    return out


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
    precision: tl.constexpr,
    summary=None,
    summarized: tl.constexpr = False,
    key_tile_end=None,
    has_key_tile_end: tl.constexpr = False,
    key_tile_stride: tl.constexpr = 1,
    mask_is_1d: tl.constexpr = False,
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
    max_tiles = tl.cdiv(nk, block_n)
    n_tiles = max_tiles
    if has_key_tile_end:
        # Clamp in the caller's units before scaling, including int32 sentinel bounds.
        bound = tl.minimum(tl.maximum(tl.load(key_tile_end + b), 0), max_tiles)
        n_tiles = tl.minimum(bound * key_tile_stride, max_tiles)
    for start in range(n_tiles):
        keys = start * block_n + cols
        kval = tl.load(
            k + kv_b * kb + h * kh + keys[None, :] * kt + ds[:, None] * kd,
            (keys[None, :] < nk) & (ds[:, None] < dim),
            0,
        )
        score = tl.dot(queries, kval, input_precision=precision) * scale
        valid = (rows[:, None] < nq) & (keys[None, :] < nk)
        if summarized:
            if mode == 1:
                allowed = (keys < head) | ((keys >= nq) & (keys < nq + tail))
                valid = valid & (query_valid[:, None] != 0) & allowed[None, :]
            elif mode == 0:
                keep = tl.load(mask + b * mb + rows[:, None] * mt + keys[None, :] * mk, valid, 0)
                valid = valid & (keep != 0)
        elif has_mask:
            if mask_is_1d:
                keep = tl.load(mask + b * mb + keys * mk, keys < nk, 0)
                valid = valid & (keep[None, :] != 0)
            else:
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
        accumulator = accumulator * correction[:, None] + tl.dot(
            prob.to(values.dtype), values, input_precision=precision
        )
        maximum = new_max
    result = accumulator / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(
        out + ((b * nq + rows[:, None]) * heads + h) * dim + ds[None, :],
        result,
        (rows[:, None] < nq) & (ds[None, :] < dim),
    )


@triton.jit
def _attention_splitk_stage1(
    q,
    k,
    v,
    mask,
    kv_rows,
    partial_o,
    partial_l,
    partial_m,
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
    split_k: tl.constexpr,
    tiles_per_split: tl.constexpr,
    key_tile_end=None,
    has_key_tile_end: tl.constexpr = False,
    key_tile_stride: tl.constexpr = 1,
    mask_is_1d: tl.constexpr = False,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    tile_s = tl.program_id(2)
    q_tile = tile_s // split_k
    sk = tile_s % split_k
    kv_b = tl.load(kv_rows + b).to(tl.int64) if has_kv_rows else b
    rows = q_tile * block_m + tl.arange(0, block_m)
    ds = tl.arange(0, block_d)
    cols = tl.arange(0, block_n)
    queries = tl.load(
        q + b * qb + h * qh + rows[:, None] * qt + ds[None, :] * qd,
        (rows[:, None] < nq) & (ds[None, :] < dim),
        0.0,
    )
    maximum = tl.full((block_m,), -float("inf"), tl.float32)
    denominator = tl.full((block_m,), 0.0, tl.float32)
    accumulator = tl.full((block_m, block_d), 0.0, tl.float32)
    max_tiles = tl.cdiv(nk, block_n)
    n_tiles = max_tiles
    if has_key_tile_end:
        bound = tl.minimum(tl.maximum(tl.load(key_tile_end + b), 0), max_tiles)
        n_tiles = tl.minimum(bound * key_tile_stride, max_tiles)
    t_start = sk * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, n_tiles)
    for start in range(t_start, t_end):
        keys = start * block_n + cols
        kval = tl.load(
            k + kv_b * kb + h * kh + keys[None, :] * kt + ds[:, None] * kd,
            (keys[None, :] < nk) & (ds[:, None] < dim),
            0.0,
        )
        score = tl.dot(queries, kval, input_precision="ieee") * scale
        valid = (rows[:, None] < nq) & (keys[None, :] < nk)
        if has_mask:
            if mask_is_1d:
                keep = tl.load(mask + b * mb + keys * mk, keys < nk, 0)
                valid = valid & (keep[None, :] != 0)
            else:
                keep = tl.load(mask + b * mb + rows[:, None] * mt + keys[None, :] * mk, valid, 0)
                valid = valid & (keep != 0)
        score = tl.where(valid, score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, 1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        correction = tl.exp(maximum - safe_max)
        prob = tl.exp(score - safe_max[:, None])
        denominator = denominator * correction + tl.sum(prob, 1)
        values = tl.load(
            v + kv_b * vb + h * vh + keys[:, None] * vt + ds[None, :] * vd,
            (keys[:, None] < nk) & (ds[None, :] < dim),
            0.0,
        )
        accumulator = accumulator * correction[:, None] + tl.dot(prob, values, input_precision="ieee")
        maximum = new_max
    base_bh = (b * heads + h) * split_k + sk
    tl.store(partial_m + base_bh * nq + rows, maximum, rows < nq)
    tl.store(partial_l + base_bh * nq + rows, denominator, rows < nq)
    tl.store(
        partial_o + (base_bh * nq + rows[:, None]) * dim + ds[None, :],
        accumulator,
        (rows[:, None] < nq) & (ds[None, :] < dim),
    )


@triton.jit
def _attention_splitk_reduce(
    partial_o,
    partial_l,
    partial_m,
    out,
    heads: tl.constexpr,
    nq: tl.constexpr,
    dim: tl.constexpr,
    split_k: tl.constexpr,
    block_d: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    r = tl.program_id(2)
    ds = tl.arange(0, block_d)
    dmask = ds < dim
    m_glob = tl.full((), -float("inf"), tl.float32)
    for sk in tl.static_range(split_k):
        idx = ((b * heads + h) * split_k + sk) * nq + r
        m_glob = tl.maximum(m_glob, tl.load(partial_m + idx))
    safe_m = tl.where(m_glob == -float("inf"), 0.0, m_glob)
    l_tot = tl.zeros((), dtype=tl.float32)
    acc = tl.zeros((block_d,), dtype=tl.float32)
    for sk in tl.static_range(split_k):
        idx = ((b * heads + h) * split_k + sk) * nq + r
        mi = tl.load(partial_m + idx)
        li = tl.load(partial_l + idx)
        w = tl.where(mi == -float("inf"), 0.0, tl.exp(mi - safe_m))
        l_tot += li * w
        oi = tl.load(partial_o + idx * dim + ds, dmask, 0.0)
        acc += oi * w
    res = acc / tl.where(l_tot > 0.0, l_tot, 1.0)
    tl.store(out + ((b * nq + r) * heads + h) * dim + ds, res, dmask)


@triton.jit
def _build_sdpa_mask_kernel(
    mask_ptr,
    sdpa_mask_ptr,
    valid_q_ptr,
    mb: tl.constexpr,
    mt: tl.constexpr,
    mk: tl.constexpr,
    nq: tl.constexpr,
    nk: tl.constexpr,
    block_k: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    ks = tl.arange(0, block_k)
    kmask = ks < nk
    keep = tl.load(mask_ptr + b * mb + t * mt + ks * mk, kmask, 0) != 0
    any_valid = tl.sum((keep & kmask).to(tl.int32), 0) > 0
    # Keep col 0 finite on all-masked query rows so CUTLASS FMHA never produces NaN;
    # valid_q zeroes those rows after attention.
    safe_keep = keep | ((~any_valid) & (ks == 0))
    vals = tl.where(safe_keep, 0.0, -float("inf"))
    tl.store(sdpa_mask_ptr + (b * nq + t) * nk + ks, vals, kmask)
    tl.store(valid_q_ptr + b * nq + t, tl.where(any_valid, 1.0, 0.0))


@triton.jit
def _build_sdpa_mask_1d_kernel(
    mask_ptr,
    sdpa_mask_ptr,
    valid_q_ptr,
    mb: tl.constexpr,
    mk: tl.constexpr,
    nk: tl.constexpr,
    block_k: tl.constexpr,
):
    b = tl.program_id(0)
    ks = tl.arange(0, block_k)
    kmask = ks < nk
    keep = tl.load(mask_ptr + b * mb + ks * mk, kmask, 0) != 0
    any_valid = tl.sum((keep & kmask).to(tl.int32), 0) > 0
    safe_keep = keep | ((~any_valid) & (ks == 0))
    vals = tl.where(safe_keep, 0.0, -float("inf"))
    tl.store(sdpa_mask_ptr + b * nk + ks, vals, kmask)
    tl.store(valid_q_ptr + b, tl.where(any_valid, 1.0, 0.0))


@triton.jit
def _scatter_pool_sdpa_mask_kernel(
    mask_ptr,
    rows_ptr,
    active_ptr,
    pool_mask_ptr,
    valid_q_ptr,
    mb: tl.constexpr,
    mt: tl.constexpr,
    mk: tl.constexpr,
    nq: tl.constexpr,
    nk: tl.constexpr,
    block_k: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    is_active = tl.load(active_ptr + b) != 0
    ks = tl.arange(0, block_k)
    kmask = ks < nk
    keep = tl.load(mask_ptr + b * mb + t * mt + ks * mk, kmask, 0) != 0
    any_valid = tl.sum((keep & kmask).to(tl.int32), 0) > 0
    tl.store(valid_q_ptr + b * nq + t, tl.where(is_active & any_valid, 1.0, 0.0))
    if not is_active:
        return
    dst_b = tl.load(rows_ptr + b).to(tl.int64)
    safe_keep = keep | ((~any_valid) & (ks == 0))
    vals = tl.where(safe_keep, 0.0, -float("inf"))
    tl.store(pool_mask_ptr + (dst_b * nq + t) * nk + ks, vals, kmask)


@triton.jit
def _scatter_pool_sdpa_mask_1d_kernel(
    mask_ptr,
    rows_ptr,
    active_ptr,
    pool_mask_ptr,
    valid_q_ptr,
    mb: tl.constexpr,
    mk: tl.constexpr,
    nk: tl.constexpr,
    block_k: tl.constexpr,
):
    b = tl.program_id(0)
    is_active = tl.load(active_ptr + b) != 0
    ks = tl.arange(0, block_k)
    kmask = ks < nk
    keep = tl.load(mask_ptr + b * mb + ks * mk, kmask, 0) != 0
    any_valid = tl.sum((keep & kmask).to(tl.int32), 0) > 0
    tl.store(valid_q_ptr + b, tl.where(is_active & any_valid, 1.0, 0.0))
    if not is_active:
        return
    dst_b = tl.load(rows_ptr + b).to(tl.int64)
    safe_keep = keep | ((~any_valid) & (ks == 0))
    vals = tl.where(safe_keep, 0.0, -float("inf"))
    tl.store(pool_mask_ptr + dst_b * nk + ks, vals, kmask)


@triton.jit
def _scatter_active_q_kernel(
    q_ptr,
    rows_ptr,
    active_ptr,
    q_pool_ptr,
    qb: tl.constexpr,
    qh: tl.constexpr,
    qt: tl.constexpr,
    qd: tl.constexpr,
    pb: tl.constexpr,
    ph: tl.constexpr,
    pt: tl.constexpr,
    pd: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    block_h: tl.constexpr,
    block_d: tl.constexpr,
):
    b = tl.program_id(0)
    if tl.load(active_ptr + b) == 0:
        return
    t = tl.program_id(1)
    dst_b = tl.load(rows_ptr + b).to(tl.int64)
    hs = tl.arange(0, block_h)[:, None]
    ds = tl.arange(0, block_d)[None, :]
    mask = (hs < heads) & (ds < dim)
    val = tl.load(q_ptr + b * qb + hs * qh + t * qt + ds * qd, mask, 0.0)
    tl.store(q_pool_ptr + dst_b * pb + hs * ph + t * pt + ds * pd, val, mask)


@triton.jit
def _gather_o_transpose_kernel(
    o_src_ptr,
    rows_ptr,
    valid_q_ptr,
    out_ptr,
    ob: tl.constexpr,
    oh: tl.constexpr,
    o_t: tl.constexpr,
    od: tl.constexpr,
    heads: tl.constexpr,
    nq: tl.constexpr,
    dim: tl.constexpr,
    has_rows: tl.constexpr,
    has_valid_q: tl.constexpr,
    valid_q_1d: tl.constexpr,
    block_h: tl.constexpr,
    block_d: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    src_b = tl.load(rows_ptr + b).to(tl.int64) if has_rows else b
    hs = tl.arange(0, block_h)[:, None]
    ds = tl.arange(0, block_d)[None, :]
    mask = (hs < heads) & (ds < dim)
    # Only active slot IDs are range-checked. Mask the read itself so an
    # inactive sentinel cannot address outside the pool or return a live row.
    read_mask = mask
    if has_valid_q:
        vq = tl.load(valid_q_ptr + b) if valid_q_1d else tl.load(valid_q_ptr + b * nq + t)
        read_mask = mask & (vq != 0)
    val = tl.load(o_src_ptr + src_b * ob + hs * oh + t * o_t + ds * od, read_mask, 0.0)
    tl.store(out_ptr + ((b * nq + t) * heads + hs) * dim + ds, val, mask)


@dataclass
class CFMSDPAPlan:
    """Per-step reusable SDPA mask/buffer state shared across all DiT layers."""

    mode: str  # "direct" | "qpool" | "gather"
    sdpa_mask: torch.Tensor | None
    valid_q: torch.Tensor | None
    active_rows: torch.Tensor | None
    q_pool: torch.Tensor | None
    mask: torch.Tensor | None
    positions: torch.Tensor | None
    q_shape: tuple[int, int, int, int]
    nk: int
    pool_rows: int
    query_invariant: bool = False


def _qpool_rows_are_safe(rows: torch.Tensor, positions: torch.Tensor, pool_rows: int) -> bool:
    """Reject active row aliases before using scatter-based q-pooling.

    The slot-pool contract assigns one physical row to each active request.  A
    caller outside that contract can pass duplicate active rows; allowing that
    here makes the q and mask scatters race and produces nondeterministic
    attention.  Do this host-visible validation only outside CUDA graph capture;
    graph-owned slot rows are updated by the captured graph and are guaranteed
    unique by ``WholeEuler``.
    """
    if rows.dtype not in (torch.int32, torch.int64) or positions.dtype not in (torch.int32, torch.int64):
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    active = (positions >= 0).any(dim=1)
    active_rows = rows[active]
    if active_rows.numel() == 0:
        return True
    if bool(((active_rows < 0) | (active_rows >= pool_rows)).any().item()):
        return False
    return bool(torch.unique(active_rows).numel() == active_rows.numel())


def _gather_rows_are_safe(rows: torch.Tensor, pool_rows: int) -> bool:
    """Validate that every pooled row index is within ``[0, pool_rows)`` for read-only gather."""
    if rows.dtype not in (torch.int32, torch.int64) or pool_rows <= 0:
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    if rows.numel() == 0:
        return True
    return not bool(((rows < 0) | (rows >= pool_rows)).any().item())


def prepare_cfm_sdpa_plan(
    *,
    batch: int,
    heads: int,
    nq: int,
    nk: int,
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
    attn_mask: torch.Tensor | None,
    slots: tuple[torch.Tensor, torch.Tensor] | None,
    pool_rows: int,
    query_invariant_mask: bool = False,
) -> CFMSDPAPlan | None:
    """Build a strict-IEEE FP32 CUTLASS FMHA plan once per Euler step when profitable.

    Returns ``None`` to keep small-batch or non-eligible shapes on Triton ``cfm_attention``.
    """
    if (
        dtype != torch.float32
        or torch.backends.cuda.matmul.allow_tf32
        or device.type != "cuda"
        or torch.version.hip is not None
        or dim not in (32, 64, 128)
        or not (0 < heads <= 32 and 0 < nq <= 128 and 0 < nk <= 512 and nk % 4 == 0)
    ):
        return None
    if device.index is None:
        device = torch.device(device.type, torch.accelerator.current_device_index())
    if attn_mask is not None and (
        attn_mask.dtype != torch.bool
        or attn_mask.ndim != 3
        or tuple(attn_mask.shape) != (batch, nq, nk)
        or attn_mask.device != device
    ):
        return None

    if slots is None:
        if batch < (12 if nq >= 32 else 16):
            return None
        mode = "direct"
    else:
        rows, positions = slots
        if (
            pool_rows <= 0
            or tuple(rows.shape) != (batch,)
            or not rows.is_contiguous()
            or tuple(positions.shape) != (batch, nq)
            or rows.device != device
            or positions.device != device
            or rows.dtype not in (torch.int32, torch.int64)
            or positions.dtype not in (torch.int32, torch.int64)
        ):
            return None
        # When active rows cover >= 55% of the resident slot pool (including
        # compact 2*B prefix views for B >= 8 and B=24/32 on a 40-slot pool),
        # scattering tiny Q into the pool avoids copying K/V. When full-pool
        # coverage is lower for medium batches (gB=4..16, batch=8..32), gathering
        # only the active K/V rows into direct CUTLASS FMHA still beats Triton
        # SIMT attention while keeping B=1..2 on 0-ULP Triton attention.
        if batch >= 16 and batch * 20 >= pool_rows * 11 and _qpool_rows_are_safe(rows, positions, pool_rows):
            mode = "qpool"
        elif (
            8 <= batch <= 32
            and pool_rows > batch
            and (batch <= 24 or nq >= 36)
            and _gather_rows_are_safe(rows, pool_rows)
        ):
            mode = "gather"
        else:
            return None

    block_k = max(16, triton.next_power_of_2(nk))
    use_1d = bool(query_invariant_mask)
    if mode in ("direct", "gather"):
        plan_pool_rows = pool_rows if mode == "gather" else batch
        if attn_mask is None:
            return CFMSDPAPlan(
                mode=mode,
                sdpa_mask=None,
                valid_q=None,
                active_rows=None,
                q_pool=None,
                mask=None,
                positions=None,
                q_shape=(batch, heads, nq, dim),
                nk=nk,
                pool_rows=plan_pool_rows,
                query_invariant=use_1d,
            )
        dev_idx = 0 if device.index is None else int(device.index)
        if use_1d:
            sdpa_mask = torch.empty((batch, 1, 1, nk), device=device, dtype=torch.float32)
            valid_q = torch.empty((batch,), device=device, dtype=torch.float32)
            with torch.accelerator.device_index(dev_idx):
                _build_sdpa_mask_1d_kernel[(batch,)](
                    attn_mask,
                    sdpa_mask,
                    valid_q,
                    attn_mask.stride(0),
                    attn_mask.stride(2),
                    nk,
                    block_k,
                    num_warps=4,
                )
        else:
            sdpa_mask = torch.empty((batch, 1, nq, nk), device=device, dtype=torch.float32)
            valid_q = torch.empty((batch, nq), device=device, dtype=torch.float32)
            with torch.accelerator.device_index(dev_idx):
                _build_sdpa_mask_kernel[(batch, nq)](
                    attn_mask,
                    sdpa_mask,
                    valid_q,
                    *attn_mask.stride(),
                    nq,
                    nk,
                    block_k,
                    num_warps=4,
                )
        return CFMSDPAPlan(
            mode=mode,
            sdpa_mask=sdpa_mask,
            valid_q=valid_q,
            active_rows=None,
            q_pool=None,
            mask=attn_mask,
            positions=None,
            q_shape=(batch, heads, nq, dim),
            nk=nk,
            pool_rows=plan_pool_rows,
            query_invariant=use_1d,
        )

    rows, positions = slots
    active_rows = (positions >= 0).any(dim=1)
    q_pool = torch.zeros((pool_rows, heads, nq, dim), device=device, dtype=torch.float32)
    if attn_mask is None:
        return CFMSDPAPlan(
            mode="qpool",
            sdpa_mask=None,
            valid_q=None,
            active_rows=active_rows,
            q_pool=q_pool,
            mask=None,
            positions=positions,
            q_shape=(batch, heads, nq, dim),
            nk=nk,
            pool_rows=pool_rows,
            query_invariant=use_1d,
        )

    # Unused pool rows keep col 0 = 0.0 so CUTLASS FMHA stays finite on every pool row.
    dev_idx = 0 if device.index is None else int(device.index)
    if use_1d:
        pool_mask = torch.full((pool_rows, 1, 1, nk), float("-inf"), device=device, dtype=torch.float32)
        pool_mask[:, :, :, 0] = 0.0
        valid_q = torch.empty((batch,), device=device, dtype=torch.float32)
        with torch.accelerator.device_index(dev_idx):
            _scatter_pool_sdpa_mask_1d_kernel[(batch,)](
                attn_mask,
                rows,
                active_rows,
                pool_mask,
                valid_q,
                attn_mask.stride(0),
                attn_mask.stride(2),
                nk,
                block_k,
                num_warps=4,
            )
    else:
        pool_mask = torch.full((pool_rows, 1, nq, nk), float("-inf"), device=device, dtype=torch.float32)
        pool_mask[:, :, :, 0] = 0.0
        valid_q = torch.empty((batch, nq), device=device, dtype=torch.float32)
        with torch.accelerator.device_index(dev_idx):
            _scatter_pool_sdpa_mask_kernel[(batch, nq)](
                attn_mask,
                rows,
                active_rows,
                pool_mask,
                valid_q,
                *attn_mask.stride(),
                nq,
                nk,
                block_k,
                num_warps=4,
            )
    return CFMSDPAPlan(
        mode="qpool",
        sdpa_mask=pool_mask,
        valid_q=valid_q,
        active_rows=active_rows,
        q_pool=q_pool,
        mask=attn_mask,
        positions=positions,
        q_shape=(batch, heads, nq, dim),
        nk=nk,
        pool_rows=pool_rows,
        query_invariant=use_1d,
    )


def run_cfm_sdpa_plan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_rows: torch.Tensor | None,
    plan: CFMSDPAPlan,
    *,
    refresh_mask: bool = True,
    q_scattered: bool = False,
) -> torch.Tensor:
    """Execute a pre-built ``CFMSDPAPlan`` using strict-IEEE FP32 CUTLASS FMHA.

    When ``refresh_mask=True`` (the default), derived masks and active-row state
    are refreshed from the plan's mutable inputs so plans created outside a CUDA
    graph stay valid across mutating replays. Callers that invoke
    ``prepare_cfm_sdpa_plan`` at the start of every step (e.g. inside a captured
    multi-layer body whose ``mask``/``slots`` are invariant across layers) may
    pass ``refresh_mask=False`` to avoid repeating the mask scatter per layer.
    When ``q_scattered=True`` (``qpool`` mode only), ``q`` must already be
    ``plan.q_pool`` populated in place by ``qkv_head_layer_norm``.
    """
    if q.ndim != 4:
        raise ValueError("CFM SDPA plan requires a rank-4 query tensor")
    if q_scattered:
        if plan.mode != "qpool" or q is not plan.q_pool:
            raise ValueError("CFM SDPA plan q_scattered=True requires qpool mode with q is plan.q_pool")
        if torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("CFM SDPA plan q_scattered=True is unsupported when TF32 is enabled")
        b, heads, nq, dim = plan.q_shape
        expected_q_shape = (plan.pool_rows, heads, nq, dim)
    else:
        b, heads, nq, dim = q.shape
        expected_q_shape = plan.q_shape
    expected_k_rows = plan.pool_rows if plan.mode in ("qpool", "gather") else b
    if (
        q.ndim != 4
        or tuple(q.shape) != expected_q_shape
        or k.ndim != 4
        or v.shape != k.shape
        or tuple(k.shape) != (expected_k_rows, heads, plan.nk, dim)
        or q.dtype != torch.float32
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or q.device != k.device
        or q.device != v.device
        or q.device.type != "cuda"
    ):
        raise ValueError("CFM SDPA plan Q/K/V shape, dtype, or device does not match its captured contract")
    if torch.backends.cuda.matmul.allow_tf32:
        return cfm_attention(q, k, v, plan.mask, kv_rows)
    block_h = max(1, triton.next_power_of_2(heads))
    block_d = max(16, triton.next_power_of_2(dim))
    if plan.mode in ("direct", "gather"):
        if plan.mode == "gather":
            if (
                kv_rows is None
                or kv_rows.ndim != 1
                or tuple(kv_rows.shape) != (b,)
                or not kv_rows.is_contiguous()
                or kv_rows.device != q.device
                or kv_rows.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("CFM gather kv_rows must be a contiguous CUDA int32/int64 vector matching batch")
            if (
                refresh_mask
                and not torch.cuda.is_current_stream_capturing()
                and not _gather_rows_are_safe(kv_rows, plan.pool_rows)
            ):
                raise ValueError("CFM gather kv_rows must be within the resident pool")
        dev_idx = 0 if q.device.index is None else int(q.device.index)
        if refresh_mask and plan.sdpa_mask is not None:
            assert plan.mask is not None and plan.valid_q is not None
            block_k = max(16, triton.next_power_of_2(plan.nk))
            with torch.accelerator.device_index(dev_idx):
                if plan.query_invariant:
                    _build_sdpa_mask_1d_kernel[(b,)](
                        plan.mask,
                        plan.sdpa_mask,
                        plan.valid_q,
                        plan.mask.stride(0),
                        plan.mask.stride(2),
                        plan.nk,
                        block_k,
                        num_warps=4,
                    )
                else:
                    _build_sdpa_mask_kernel[(b, nq)](
                        plan.mask,
                        plan.sdpa_mask,
                        plan.valid_q,
                        *plan.mask.stride(),
                        nq,
                        plan.nk,
                        block_k,
                        num_warps=4,
                    )
        if plan.mode == "gather":
            assert kv_rows is not None
            k_use = k.index_select(0, kv_rows)
            v_use = v.index_select(0, kv_rows)
        else:
            k_use = k
            v_use = v
        o = F.scaled_dot_product_attention(q, k_use, v_use, attn_mask=plan.sdpa_mask)
        if plan.valid_q is None:
            return o
        out = torch.empty((b, nq, heads, dim), device=q.device, dtype=q.dtype)
        with torch.accelerator.device_index(dev_idx):
            _gather_o_transpose_kernel[(b, nq)](
                o,
                q,
                plan.valid_q,
                out,
                *o.stride(),
                heads,
                nq,
                dim,
                False,
                True,
                plan.query_invariant,
                block_h,
                block_d,
                num_warps=4,
            )
        return out.transpose(1, 2)

    assert kv_rows is not None and plan.q_pool is not None and plan.active_rows is not None
    q_pool = plan.q_pool
    if (
        kv_rows.ndim != 1
        or tuple(kv_rows.shape) != (b,)
        or not kv_rows.is_contiguous()
        or kv_rows.device != q.device
        or kv_rows.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("CFM q-pool kv_rows must be a contiguous CUDA int32/int64 vector matching the query batch")
    if (
        refresh_mask
        and plan.positions is not None
        and not torch.cuda.is_current_stream_capturing()
        and not _qpool_rows_are_safe(kv_rows, plan.positions, plan.pool_rows)
    ):
        raise ValueError("CFM q-pool active kv_rows must be unique and within the resident pool")
    dev_idx = 0 if q.device.index is None else int(q.device.index)
    if refresh_mask:
        if plan.positions is not None:
            plan.active_rows.copy_(plan.positions.ge(0).any(dim=1))
        if plan.sdpa_mask is not None:
            assert plan.mask is not None and plan.valid_q is not None
            plan.sdpa_mask.fill_(float("-inf"))
            plan.sdpa_mask[..., 0] = 0.0
            block_k = max(16, triton.next_power_of_2(plan.nk))
            with torch.accelerator.device_index(dev_idx):
                if plan.query_invariant:
                    _scatter_pool_sdpa_mask_1d_kernel[(b,)](
                        plan.mask,
                        kv_rows,
                        plan.active_rows,
                        plan.sdpa_mask,
                        plan.valid_q,
                        plan.mask.stride(0),
                        plan.mask.stride(2),
                        plan.nk,
                        block_k,
                        num_warps=4,
                    )
                else:
                    _scatter_pool_sdpa_mask_kernel[(b, nq)](
                        plan.mask,
                        kv_rows,
                        plan.active_rows,
                        plan.sdpa_mask,
                        plan.valid_q,
                        *plan.mask.stride(),
                        nq,
                        plan.nk,
                        block_k,
                        num_warps=4,
                    )
    if not q_scattered:
        with torch.accelerator.device_index(dev_idx):
            _scatter_active_q_kernel[(b, nq)](
                q,
                kv_rows,
                plan.active_rows,
                q_pool,
                *q.stride(),
                *q_pool.stride(),
                heads,
                dim,
                block_h,
                block_d,
                num_warps=4,
            )
    o_pool = F.scaled_dot_product_attention(q_pool, k, v, attn_mask=plan.sdpa_mask)
    out = torch.empty((b, nq, heads, dim), device=q.device, dtype=q.dtype)
    with torch.accelerator.device_index(dev_idx):
        _gather_o_transpose_kernel[(b, nq)](
            o_pool,
            kv_rows,
            plan.valid_q if plan.valid_q is not None else plan.active_rows,
            out,
            *o_pool.stride(),
            heads,
            nq,
            dim,
            True,
            True,
            plan.valid_q is None or plan.query_invariant,
            block_h,
            block_d,
            num_warps=4,
        )
    return out.transpose(1, 2)


@torch.library.custom_op("vllm_omni::cfm_tiled_attention", mutates_args=())
def cfm_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    kv_rows: torch.Tensor | None = None,
    mask_summary: torch.Tensor | None = None,
    key_tile_end: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tiled attention; optional ``kv_rows`` indexes a pooled K/V cache in place."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("CFM tiled attention requires rank-4 Q/K/V tensors")
    b, heads, nq, dim = q.shape
    nk = k.shape[2]
    if (
        q.dtype not in (torch.float32, torch.float16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or v.shape != k.shape
        or k.shape[1] != heads
        or k.shape[3] != dim
        or q.device != k.device
        or q.device != v.device
    ):
        raise ValueError("CFM tiled attention requires matching float32 or float16 Q/K/V")
    if kv_rows is not None and (
        kv_rows.ndim != 1
        or tuple(kv_rows.shape) != (b,)
        or kv_rows.device != q.device
        or kv_rows.dtype not in (torch.int32, torch.int64)
        or not kv_rows.is_contiguous()
    ):
        raise ValueError("Invalid CFM attention kv_rows")
    if mask is not None and (
        mask.ndim != 3 or tuple(mask.shape) != (b, nq, nk) or mask.device != q.device or mask.dtype != torch.bool
    ):
        raise ValueError("Invalid CFM attention mask")
    num_stages = 2
    out = torch.empty((b, nq, heads, dim), device=q.device, dtype=q.dtype)
    bm, bn = _attention_tiles(b, nq, summarized=mask_summary is not None)
    num_warps = 4
    key_tile_stride = 1
    precision = "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee"
    if mask_summary is not None and (
        mask is None
        or mask_summary.shape != (b, triton.cdiv(nq, bm), 3)
        or mask_summary.device != q.device
        or mask_summary.dtype != torch.int32
        or not mask_summary.is_contiguous()
    ):
        raise ValueError("Invalid CFM attention mask summary")
    if key_tile_end is not None and (
        mask is None
        or key_tile_end.shape != (b,)
        or key_tile_end.device != q.device
        or key_tile_end.dtype != torch.int32
        or not key_tile_end.is_contiguous()
    ):
        raise ValueError("Invalid CFM attention key_tile_end")
    mask_is_1d = mask is not None and mask_summary is None and mask.stride(1) == 0
    dev_idx = 0 if q.device.index is None else int(q.device.index)
    if mask_summary is None and q.dtype == torch.float32 and precision == "ieee":
        # Small/medium batches (B=1..2 overflow nk>512, B=2..8 CFG rows b=4..16,
        # or pooled B=9..12 rows b=18..24) under-saturate SMs with a single K loop;
        # Split-K keeps strict IEEE FMA while preserving B=1 short-KV 0-ULP.
        split_k = 0
        if nq >= 16:
            if (b <= 4 and nk > 512) or (4 <= b <= 16 and nk >= 256):
                split_k = 8
            elif 16 < b <= 24 and nk >= 256:
                split_k = 4
        if split_k:
            sk_bm, sk_bn = 32, 32
            sk_stride = bn // sk_bn
            tps = triton.cdiv(triton.cdiv(nk, sk_bn), split_k)
            block_d = max(16, triton.next_power_of_2(dim))
            partial_o = torch.empty((b, heads, split_k, nq, dim), device=q.device, dtype=torch.float32)
            partial_l = torch.empty((b, heads, split_k, nq), device=q.device, dtype=torch.float32)
            partial_m = torch.empty((b, heads, split_k, nq), device=q.device, dtype=torch.float32)
            with torch.accelerator.device_index(dev_idx):
                _attention_splitk_stage1[(b, heads, triton.cdiv(nq, sk_bm) * split_k)](
                    q,
                    k,
                    v,
                    mask,
                    kv_rows,
                    partial_o,
                    partial_l,
                    partial_m,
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
                    sk_bm,
                    sk_bn,
                    block_d,
                    split_k,
                    tps,
                    key_tile_end=key_tile_end,
                    has_key_tile_end=key_tile_end is not None,
                    key_tile_stride=sk_stride,
                    mask_is_1d=mask_is_1d,
                    num_warps=4,
                    num_stages=2,
                )
                _attention_splitk_reduce[(b, heads, nq)](
                    partial_o,
                    partial_l,
                    partial_m,
                    out,
                    heads,
                    nq,
                    dim,
                    split_k,
                    block_d,
                    num_warps=2,
                )
            return out.transpose(1, 2)
        # Strict IEEE FP32 lowers tl.dot to SIMT FMA; smaller (16, 32) tiles with
        # 2 warps and 3 pipeline stages avoid register spills, overlap K/V loads,
        # and double SM occupancy on small batches while scaling key_tile_end
        # (computed in bn=64 tile units) by 2x (0-ULP identical reduction order).
        key_tile_stride = bn // 32
        bm, bn, num_warps, num_stages = 16, 32, 2, 3
    with torch.accelerator.device_index(dev_idx):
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
            max(16, triton.next_power_of_2(dim)),
            # Respect the same FP32 policy as the dense projections, including during capture.
            precision=precision,
            summary=mask_summary,
            summarized=mask_summary is not None,
            key_tile_end=key_tile_end,
            has_key_tile_end=key_tile_end is not None,
            key_tile_stride=key_tile_stride,
            mask_is_1d=mask_is_1d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out.transpose(1, 2)


@cfm_attention.register_fake
def _cfm_attention_fake(q, k, v, mask=None, kv_rows=None, mask_summary=None, key_tile_end=None):
    b, heads, nq, dim = q.shape
    return q.new_empty((b, nq, heads, dim)).transpose(1, 2)
