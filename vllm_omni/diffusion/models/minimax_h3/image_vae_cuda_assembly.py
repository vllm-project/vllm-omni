# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused CUDA tile blending for the MiniMax H3 Image VAE."""

import math

import torch
from vllm.triton_utils import tl, triton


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
        above = tl.load(tiles + center - nx * item_stride + (th - oy) * tw, mask=from_y, other=0).to(tl.float32)
        left = tl.load(tiles + center - item_stride + tw - ox, mask=from_x, other=0).to(tl.float32)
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


def _make_axis(starts, length, tile_size, overlaps, dtype, device):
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


def _axis_geometry(tile_size, overlaps):
    origins = [0]
    for overlap in overlaps:
        origins.append(origins[-1] + tile_size - overlap)
    return origins, origins[-1] + tile_size


def assemble_image_vae_tiles(rows, y_overlap, x_overlap):
    first = rows[0][0]
    th, tw = first.shape[-2:]
    dtype, device = first.dtype, first.device
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Unexpected H3 tile blend precision {dtype}")
    channels = math.prod(first.shape[:-2])
    ys, height = _axis_geometry(th, y_overlap)
    xs, width = _axis_geometry(tw, x_overlap)
    starts_y, old_y, wa_y, wb_y = _make_axis(ys, height, th, y_overlap, dtype, device)
    starts_x, old_x, wa_x, wb_x = _make_axis(xs, width, tw, x_overlap, dtype, device)
    stack = torch.stack([item for row in rows for item in row]).contiguous()
    output = first.new_empty((*first.shape[:-2], height, width))
    rows_per_program = 4
    jobs = len(ys) * len(xs) * channels * triton.cdiv(th, rows_per_program)
    device_properties = triton.runtime.driver.active.utils.get_device_properties(device.index)
    workers = device_properties["multiprocessor_count"] * 4
    _assemble[(min(jobs, workers),)](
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
        rows_per_program,
        triton.next_power_of_2(tw),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
