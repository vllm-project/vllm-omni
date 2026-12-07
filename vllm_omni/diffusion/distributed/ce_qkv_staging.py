# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage this rank's BF16 Q/K/V rows into the CUDA CE receive buffer."""

from collections.abc import Callable

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize_on_alignment=["q", "k", "v"])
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
):
    field_stride = field_stride.to(tl.int64)
    chunk = tl.program_id(1)
    offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row = offset // width
    col = head_offset + chunk * width + offset % width
    valid = row < rows
    dst = dest + chunk.to(tl.int64) * 3 * field_stride + offset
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
    kernel = _stage_qkv.warmup(q, k, v, dest, *args, width, 1024, grid=grid)
    launch = kernel[grid]

    def stage(query, key, value):
        launch(query, key, value, dest, *args, width, 1024)

    return stage
