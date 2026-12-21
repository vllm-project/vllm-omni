# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["start", "count"])
def _gather_rotated(
    cache,
    table,
    scratch,
    cosine,
    sine,
    start,
    count,
    num_heads: tl.constexpr,
    page_size: tl.constexpr,
    half_dim: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    page_stride: tl.constexpr,
    tile_rows: tl.constexpr,
):
    rows = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    token = rows // num_heads
    position = start + token
    page = tl.load(table + position // page_size, token < count, other=0)
    address = page * block_stride + (rows % num_heads) * head_stride + (position % page_size) * page_stride
    lane = tl.arange(0, half_dim)
    source = cache + address[:, None] + lane[None, :]
    target = scratch + rows[:, None] * (4 * half_dim) + lane[None, :]
    mask = token[:, None] < count
    dtype: tl.constexpr = cache.dtype.element_ty
    lo = tl.load(source, mask, other=0).to(tl.float32)
    hi = tl.load(source + half_dim, mask, other=0).to(tl.float32)
    cos = tl.load(cosine + lane).to(tl.float32)
    sin = tl.load(sine + lane).to(tl.float32)
    lo_cos = (lo * cos[None, :]).to(dtype).to(tl.float32)
    hi_sin = (hi * sin[None, :]).to(dtype).to(tl.float32)
    hi_cos = (hi * cos[None, :]).to(dtype).to(tl.float32)
    lo_sin = (lo * sin[None, :]).to(dtype).to(tl.float32)
    val_lo = tl.load(source + 2 * half_dim, mask, other=0)
    val_hi = tl.load(source + 3 * half_dim, mask, other=0)
    tl.store(target, lo_cos + hi_sin, mask)
    tl.store(target + half_dim, hi_cos - lo_sin, mask)
    tl.store(target + 2 * half_dim, val_lo, mask)
    tl.store(target + 3 * half_dim, val_hi, mask)


@triton.jit(do_not_specialize=["start", "count"])
def _scatter(
    cache,
    table,
    scratch,
    start,
    count,
    num_heads: tl.constexpr,
    page_size: tl.constexpr,
    row_width: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    page_stride: tl.constexpr,
    tile_rows: tl.constexpr,
):
    rows = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    token = rows // num_heads
    position = start + token
    page = tl.load(table + position // page_size, token < count, other=0)
    address = page * block_stride + (rows % num_heads) * head_stride + (position % page_size) * page_stride
    lane = tl.arange(0, row_width)
    values = tl.load(scratch + rows[:, None] * row_width + lane[None, :], token[:, None] < count, other=0)
    tl.store(cache + address[:, None] + lane[None, :], values, token[:, None] < count)


def relocate_packed_kv(
    caches: list[torch.Tensor],
    table: torch.Tensor,
    old_start: int,
    new_start: int,
    count: int,
    head_dim: int,
    inv_freq: torch.Tensor,
) -> None:
    """Move overlapping paged rows using one layer of scratch and fused RoPE."""
    if old_start == new_start or count == 0:
        return
    sample = caches[0]
    heads, page = sample.shape[1:3]
    width = head_dim * 2
    if (
        sample.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or count < 0
        or new_start < 0
        or inv_freq.numel() * 2 != head_dim
        or any(
            c.ndim != 4 or c.shape[1:] != (heads, page, width) or c.stride(-1) != 1 or c.dtype != sample.dtype
            for c in caches
        )
    ):
        raise ValueError("Dual-span relocation requires packed KV rows and full rotary dimensions")
    scratch = torch.empty((count, heads, width), dtype=sample.dtype, device=sample.device)
    angle = (old_start - new_start) * inv_freq.to(device=sample.device, dtype=torch.float32)
    cosine, sine = angle.cos().to(sample.dtype), angle.sin().to(sample.dtype)
    grid = (triton.cdiv(count * heads, 8),)
    for cache in caches:
        sb, sh, sp, _ = cache.stride()
        _gather_rotated[grid](
            cache,
            table,
            scratch,
            cosine,
            sine,
            old_start,
            count,
            heads,
            page,
            head_dim // 2,
            sb,
            sh,
            sp,
            8,
            enable_fp_fusion=False,
        )
        _scatter[grid](cache, table, scratch, new_start, count, heads, page, width, sb, sh, sp, 8)
