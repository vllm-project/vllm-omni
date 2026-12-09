# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small top-k nucleus sampling using the Talker's original per-token exponential draws."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _partial_top(scores, partial, vocab: tl.constexpr, block: tl.constexpr, keep: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    columns = tile * block + tl.arange(0, block)
    values = tl.load(scores + row * vocab + columns, columns < vocab, -float("inf"))
    target = (row * tl.cdiv(vocab, block) + tile) * keep
    tl.store(partial + target + tl.arange(0, keep), tl.topk(values, keep))


@triton.jit
def _sample_from_candidates(
    partial,
    scores,
    noise,
    output,
    tail_mass,
    vocab: tl.constexpr,
    k: tl.constexpr,
    keep: tl.constexpr,
    tiles: tl.constexpr,
    partial_size: tl.constexpr,
    row_size: tl.constexpr,
):
    row = tl.program_id(0)
    indices = tl.arange(0, partial_size)
    parts = tl.load(partial + row * tiles * keep + indices, indices < tiles * keep, -float("inf"))
    top = tl.topk(parts, keep)
    rank = tl.arange(0, keep)
    kth = tl.sum(tl.where(rank == k - 1, top, 0.0), 0)
    peak = tl.max(top, 0)
    columns = tl.arange(0, row_size)
    values = tl.load(scores + row * vocab + columns, columns < vocab, -float("inf"))
    # Top-k masks strictly below the kth logit: every tie at its boundary survives.
    ties = tl.sum(((columns < vocab) & (values == kth)).to(tl.int32), 0)
    weight = tl.exp(kth - peak)
    tied_mass = ties * weight
    higher = tl.where((rank < k) & (top > kth), tl.exp(top - peak), 0.0)
    limit = tail_mass * (tied_mass + tl.sum(higher, 0))
    ascending = tl.gather(top, keep - 1 - rank, axis=0)
    cumulative = tied_mass + tl.cumsum(tl.gather(higher, keep - 1 - rank, axis=0))
    boundary = tl.min(tl.where((ascending > kth) & (cumulative > limit), ascending, float("inf")), 0)
    boundary = tl.where(tied_mass > limit, kth, boundary)
    rejected = tl.sum(((ascending == boundary) & (ascending > kth) & (cumulative <= limit)).to(tl.int32), 0)
    rejected = tl.where(tied_mass > limit, tl.minimum(ties, (limit / weight).to(tl.int32)), rejected)
    # CUDA's segmented ascending sort preserves vocabulary order within ties.
    same = values == boundary
    survivors = (values > boundary) | (same & (tl.cumsum(same.to(tl.int32)) > rejected))
    draws = tl.load(noise + row * vocab + columns, columns < vocab, 1.0)
    # The final softmax denominator is common to all tokens in this row.
    ratios = tl.where((columns < vocab) & survivors, tl.exp(values - peak) / draws, -1.0)
    winner = tl.argmax(ratios, 0, tie_break_left=True)
    tl.store(output + row, tl.where(peak == -float("inf"), 0, winner))


def sample_codec_tail(scores: torch.Tensor, noise: torch.Tensor, k: int, p: float) -> torch.Tensor:
    rows, vocab = scores.shape
    block, keep = 512, triton.next_power_of_2(k)
    tiles = triton.cdiv(vocab, block)
    partial = scores.new_empty((rows, tiles, keep))
    output = torch.empty(rows, device=scores.device, dtype=torch.long)
    _partial_top[(rows, tiles)](scores, partial, vocab, block, keep, num_warps=4)
    _sample_from_candidates[(rows,)](
        partial,
        scores,
        noise,
        output,
        1.0 - p,
        vocab,
        k,
        keep,
        tiles,
        triton.next_power_of_2(tiles * keep),
        triton.next_power_of_2(vocab),
        num_warps=8,
    )
    return output
