# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage this rank's BF16 Q/K/V rows into the CUDA CE receive buffer."""

from collections.abc import Callable

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _stage_qkv(
    q,
    k,
    v,
    dest,
    rows,
    q_pitch,
    k_pitch,
    v_pitch,
    field_stride,
    head_offset,
    width: tl.constexpr,
    block: tl.constexpr,
    wide: tl.constexpr,
):
    chunk = tl.program_id(1)
    tile = tl.program_id(0)
    if wide:
        chunk = chunk.to(tl.int64)
        tile = tile.to(tl.int64)
        field_stride = field_stride.to(tl.int64)
    offset = tile * block + tl.arange(0, block)
    row = offset // width
    col = head_offset + chunk * width + offset % width
    valid = row < rows
    dst = dest + chunk * 3 * field_stride + offset
    tl.store(dst, tl.load(q + row * q_pitch + col, valid, 0), valid)
    tl.store(dst + field_stride, tl.load(k + row * k_pitch + col, valid, 0), valid)
    tl.store(dst + 2 * field_stride, tl.load(v + row * v_pitch + col, valid, 0), valid)


def prepare_ce_qkv_staging(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dest: torch.Tensor, world: int, rank: int, chunks: int
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Bind one launch for the current layout. The inputs may change on every call."""
    _, rows, heads, dim = q.shape
    width = heads // (world * chunks) * dim
    grid = (triton.cdiv(rows * width, 1024), chunks, 1)
    args = (rows, q.stride(1), k.stride(1), v.stride(1), world * rows * width, rank * chunks * width)
    wide = max(q.stride(1), k.stride(1), v.stride(1)) * rows + heads * dim >= 2**31 or 3 * q.numel() >= 2**31
    with torch.accelerator.device_index(q.device.index):
        kernel = _stage_qkv.warmup(q, k, v, dest, *args, width, 1024, wide, grid=grid)
    launch = kernel[grid]

    def stage(query, key, value):
        launch(query, key, value, dest, *args, width, 1024, wide)

    return stage
