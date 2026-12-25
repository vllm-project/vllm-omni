# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact fused VAE tile blending for MiniMax-H3-Image on Ascend."""

import math
from collections.abc import Sequence

import torch
from vllm.triton_utils import tl, triton

_MAX_TILE_WIDTH = 256  # One program handles at most 16 rows across the entire padded width.


@triton.jit
def _assemble(
    tiles,
    out,
    starts_y,
    starts_x,
    old_y,
    old_x,
    weights_ay,
    weights_by,
    weights_ax,
    weights_bx,
    ny: tl.constexpr,
    nx: tl.constexpr,
    d: tl.constexpr,
    th: tl.constexpr,
    tw: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
):
    row_blocks: tl.constexpr = triton.cdiv(th, block_rows)
    for job in range(tl.program_id(0), ny * nx * d * row_blocks, tl.num_programs(0)):
        tile = job // (d * row_blocks)
        channel = job // row_blocks % d
        row = (job % row_blocks) * block_rows + tl.arange(0, block_rows)
        col = tl.arange(0, block_cols)
        yi, xi = tile // nx, tile % nx
        gy = tl.load(starts_y + yi)
        gx = tl.load(starts_x + xi)
        ey = tl.load(starts_y + yi + 1)
        ex = tl.load(starts_x + xi + 1)
        oy = tl.load(old_y + yi)
        ox = tl.load(old_x + xi)
        y, x = row[:, None], col[None, :]
        valid = (row < ey - gy)[:, None] & (col < ex - gx)[None, :]
        from_y = valid & (y < oy)
        from_x = valid & (x < ox)
        item_stride: tl.constexpr = d * th * tw
        center = (tile * d + channel) * th * tw + y * tw + x
        raw = tl.load(tiles + center, mask=valid, other=0).to(tl.float32)
        above_offset = tl.where(from_y, center - nx * item_stride + (th - oy) * tw, 0)
        left_offset = tl.where(from_x, center - item_stride + tw - ox, 0)
        above = tl.load(tiles + above_offset, mask=from_y, other=0).to(tl.float32)
        left = tl.load(tiles + left_offset, mask=from_x, other=0).to(tl.float32)
        awy = tl.load(weights_ay + yi * th + row, mask=row < th, other=0).to(tl.float32)[:, None]
        bwy = tl.load(weights_by + yi * th + row, mask=row < th, other=0).to(tl.float32)[:, None]
        awx = tl.load(weights_ax + xi * tw + col, mask=col < tw, other=0).to(tl.float32)[None, :]
        bwx = tl.load(weights_bx + xi * tw + col, mask=col < tw, other=0).to(tl.float32)[None, :]
        ty: tl.constexpr = tiles.dtype.element_ty
        top_term = (above * awy).to(ty).to(tl.float32)
        raw_term = (raw * bwy).to(ty).to(tl.float32)
        vertical = (top_term + raw_term).to(ty).to(tl.float32)
        value = tl.where(from_y, vertical, raw)
        left_term = (left * awx).to(ty).to(tl.float32)
        center_term = (value * bwx).to(ty).to(tl.float32)
        horizontal = (left_term + center_term).to(ty).to(tl.float32)
        result = tl.where(from_x, horizontal, value)
        offset = (channel * height + gy + y) * width + gx + x
        tl.store(out + offset, result, mask=valid)


def _make_axis(
    starts: list[int], length: int, tile_size: int, overlaps: Sequence[int], dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    previous = [0, *overlaps]
    wb = torch.zeros(len(starts), tile_size, device=device, dtype=dtype)
    for index, overlap in enumerate(previous):
        if overlap:
            wb[index, :overlap] = torch.arange(overlap, device=device, dtype=dtype) / overlap
    wa = 1 - wb
    return (
        torch.tensor([*starts, length], device=device, dtype=torch.int32),
        torch.tensor(previous, device=device, dtype=torch.int32),
        wa,
        wb,
    )


def _axis_geometry(tile_size: int, overlaps: Sequence[int]) -> tuple[list[int], int]:
    origins = [0]
    for overlap in overlaps:
        origins.append(origins[-1] + tile_size - overlap)
    return origins, origins[-1] + tile_size


def assemble_image_vae_tiles(
    rows: list[list[torch.Tensor]], y_overlap: Sequence[int], x_overlap: Sequence[int]
) -> torch.Tensor:
    """Blend uniform tiles vertically then horizontally, preserving the reference dtype at each rounding step."""
    first = rows[0][0]
    th, tw = first.shape[-2:]
    dtype, device = first.dtype, first.device
    if len(rows) == len(rows[0]) == 1:
        return first
    if (
        device.type != "npu"
        or dtype not in (torch.bfloat16, torch.float32)
        or th <= 0
        or not 0 < tw <= _MAX_TILE_WIDTH
        or len(y_overlap) != len(rows) - 1
        or len(x_overlap) != len(rows[0]) - 1
        or any(not 0 <= overlap < th for overlap in y_overlap)
        or any(not 0 <= overlap < tw for overlap in x_overlap)
        or any(len(row) != len(rows[0]) for row in rows)
        or any(
            tile.shape != first.shape or tile.dtype != dtype or tile.device != device for row in rows for tile in row
        )
    ):
        from vllm_omni.diffusion.models.minimax_h3.image_vae import _assemble_tiles

        return _assemble_tiles(rows, y_overlap, x_overlap)
    channels = math.prod(first.shape[:-2])
    ys, height = _axis_geometry(th, y_overlap)
    xs, width = _axis_geometry(tw, x_overlap)
    starts_y, old_y, wa_y, wb_y = _make_axis(ys, height, th, y_overlap, dtype, device)
    starts_x, old_x, wa_x, wb_x = _make_axis(xs, width, tw, x_overlap, dtype, device)
    stack = torch.stack([item for row in rows for item in row])
    output = first.new_empty((*first.shape[:-2], height, width))
    _assemble[(24,)](
        stack,
        output,
        starts_y,
        starts_x,
        old_y,
        old_x,
        wa_y,
        wb_y,
        wa_x,
        wb_x,
        len(ys),
        len(xs),
        channels,
        th,
        tw,
        height,
        width,
        16 if th >= 64 else 4,
        triton.next_power_of_2(tw),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output
