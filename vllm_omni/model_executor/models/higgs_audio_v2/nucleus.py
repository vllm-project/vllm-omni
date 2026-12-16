# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Apply the shifted nucleus cutoff in the original codec vocabulary order."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _apply_cutoff(cumulative, indices, logits, threshold, width: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * width
    rank = tl.arange(0, block)
    previous = tl.load(cumulative + offset + rank - 1, (rank > 0) & (rank < width), other=0.0)
    column = tl.load(indices + offset + rank, rank < width, other=0)
    tl.store(logits + offset + column, -float("inf"), (rank < width) & (previous > threshold))


def apply_nucleus_mask_(logits: torch.Tensor, cumulative: torch.Tensor, indices: torch.Tensor, top_p: float) -> None:
    """Mask contiguous float32 scratch logits; indices are a permutation per row."""
    rows, width = logits.shape
    _apply_cutoff[(rows,)](cumulative, indices, logits, top_p, width, triton.next_power_of_2(width))
