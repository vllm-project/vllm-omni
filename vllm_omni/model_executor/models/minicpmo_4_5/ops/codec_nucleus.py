# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["k"])
def _build_sorted_logits(
    logits, thresholds, ordered, invalid, vocab: tl.constexpr, k, block: tl.constexpr, top_width: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, block)
    values = tl.load(logits + row * vocab + ids, ids < vocab, -float("inf"))
    # Torch descending topk orders NaNs before +inf. Keep the original kth
    # value for the nonfinite-row fallback in the mask kernel.
    nans = tl.sum((values != values).to(tl.int32), 0)
    top = tl.topk(tl.where(values == values, values, float("inf")), top_width)
    kth = tl.max(tl.where(tl.arange(0, top_width) == k - 1, top, -float("inf")), 0)
    tl.store(thresholds + row, tl.where(nans >= k, float("nan"), kth))
    higher_count = tl.sum(((ids < vocab) & (values > kth)).to(tl.int32), 0)
    tied_count = tl.sum(((ids < vocab) & (values == kth)).to(tl.int32), 0)
    higher = (ids >= vocab - higher_count) & (ids < vocab)
    rank = tl.minimum(tl.maximum(vocab - 1 - ids, 0), top_width - 1)
    ascending = tl.gather(top, rank, 0)
    ranked = tl.where(higher, ascending, tl.where(ids >= vocab - higher_count - tied_count, kth, -float("inf")))
    tl.store(ordered + row * vocab + ids, ranked, ids < vocab)
    has_invalid = tl.sum(((ids < vocab) & ((values != values) | (values == float("inf")))).to(tl.int32), 0) > 0
    tl.store(invalid + row, has_invalid | (tl.max(values, 0) == -float("inf")))


@triton.jit
def _mask_nucleus(logits, thresholds, ordered, cumulative, invalid, tail, vocab: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, block)
    values = tl.load(logits + row * vocab + ids, ids < vocab, -float("inf"))
    kth = tl.load(thresholds + row)
    ranked = tl.load(ordered + row * vocab + ids, ids < vocab, -float("inf"))
    cdf = tl.load(cumulative + row * vocab + ids, ids < vocab, 0)
    discarded = (ids < vocab - 1) & (cdf <= tail)
    first = tl.sum(discarded.to(tl.int32), 0)
    boundary = tl.load(ordered + row * vocab + first)
    dropped_ties = tl.sum((discarded & (ranked == boundary)).to(tl.int32), 0)
    tied = (values == boundary) & (ids < vocab)
    remove = (values < boundary) | (tied & (tl.cumsum(tied.to(tl.int32), axis=0) <= dropped_ties))
    remove = tl.where(tl.load(invalid + row), values < kth, remove)
    tl.store(logits + row * vocab + ids, -float("inf"), (ids < vocab) & remove)


def filter_codec_nucleus(logits: torch.Tensor, k: int, p: float) -> torch.Tensor:
    rows, vocab = logits.shape
    if not 0 < k <= vocab:
        raise ValueError("k must fit the codec vocabulary")
    thresholds = logits.new_empty(rows)
    ordered = torch.empty_like(logits)
    invalid = torch.empty(rows, device=logits.device, dtype=torch.bool)
    block = triton.next_power_of_2(vocab)
    top_width = min(block, max(32, triton.next_power_of_2(k)))
    _build_sorted_logits[(rows,)](logits, thresholds, ordered, invalid, vocab, k, block, top_width, num_warps=8)
    cumulative = ordered.softmax(-1).cumsum(-1)
    _mask_nucleus[(rows,)](logits, thresholds, ordered, cumulative, invalid, 1.0 - p, vocab, block, num_warps=8)
    return logits


@triton.jit
def _draw_frame_noise(probabilities, noise, cursor, output, vocab: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, block)
    frame = tl.load(cursor)
    prob = tl.load(probabilities + row * vocab + ids, ids < vocab, other=0.0)
    sample = tl.load(noise + (frame * tl.num_programs(0) + row) * vocab + ids, ids < vocab, other=1.0)
    scores = tl.div_rn(prob, sample)
    # Torch argmax returns the first NaN, otherwise the first maximum.
    nan_index = tl.min(tl.where((ids < vocab) & (scores != scores), ids, vocab), 0)
    maximum = tl.max(tl.where((ids < vocab) & (scores == scores), scores, -float("inf")), 0)
    winner = tl.min(tl.where((ids < vocab) & (scores == maximum), ids, vocab), 0)
    tl.store(output + row, tl.where(nan_index < vocab, nan_index, winner))


def draw_frame_noise(probabilities: torch.Tensor, noise: torch.Tensor, cursor: torch.Tensor) -> torch.Tensor:
    """Draw from contiguous FP32 probabilities using the selected row of the packet's noise table."""
    rows, vocab = probabilities.shape
    output = torch.empty(rows, device=probabilities.device, dtype=torch.long)
    _draw_frame_noise[(rows,)](probabilities, noise, cursor, output, vocab, triton.next_power_of_2(vocab), num_warps=8)
    return output
