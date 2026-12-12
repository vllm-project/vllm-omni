# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Recount each request's active phase history without padding the token input."""

from vllm.triton_utils import tl, triton


@triton.jit
def count_phase_history(
    history,
    slots,
    lengths,
    starts,
    counts,
    history_stride: tl.constexpr,
    vocab_cols: tl.constexpr,
    token_offset: tl.constexpr,
    end_token: tl.constexpr,
    end_col: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    start = tl.load(starts + row).to(tl.int32)
    end = tl.load(lengths + row).to(tl.int32)
    lanes = tl.arange(0, tile)
    for base in range(start, end, tile):
        positions = base + lanes
        valid = positions < end
        token = tl.load(history + slot * history_stride + positions, valid, other=0)
        col = tl.where(token == end_token, end_col, token - token_offset)
        tl.atomic_add(counts + row * vocab_cols + col, 1, valid & (col >= 0) & (col < vocab_cols), sem="relaxed")
