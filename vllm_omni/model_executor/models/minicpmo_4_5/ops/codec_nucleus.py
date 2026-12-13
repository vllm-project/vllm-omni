# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["k"])
def _build_sorted_logits(logits, top, ordered, invalid, vocab: tl.constexpr, k, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, block)
    values = tl.load(logits + row * vocab + ids, ids < vocab, -float("inf"))
    kth = tl.load(top + row * k + k - 1)
    higher_count = tl.sum(((ids < vocab) & (values > kth)).to(tl.int32), 0)
    tied_count = tl.sum(((ids < vocab) & (values == kth)).to(tl.int32), 0)
    higher = (ids >= vocab - higher_count) & (ids < vocab)
    ascending = tl.load(top + row * k + (vocab - 1 - ids), higher & (ids >= vocab - k), -float("inf"))
    ranked = tl.where(higher, ascending, tl.where(ids >= vocab - higher_count - tied_count, kth, -float("inf")))
    tl.store(ordered + row * vocab + ids, ranked, ids < vocab)
    has_invalid = tl.sum(((ids < vocab) & ((values != values) | (values == float("inf")))).to(tl.int32), 0) > 0
    tl.store(invalid + row, has_invalid | (tl.max(values, 0) == -float("inf")))


@triton.jit(do_not_specialize=["k"])
def _mask_nucleus(logits, top, ordered, cumulative, invalid, tail, vocab: tl.constexpr, k, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, block)
    values = tl.load(logits + row * vocab + ids, ids < vocab, -float("inf"))
    kth = tl.load(top + row * k + k - 1)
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
    top = torch.topk(logits, k, dim=-1).values
    ordered = torch.empty_like(logits)
    invalid = torch.empty(rows, device=logits.device, dtype=torch.bool)
    block = triton.next_power_of_2(vocab)
    _build_sorted_logits[(rows,)](logits, top, ordered, invalid, vocab, k, block, num_warps=8)
    cumulative = ordered.softmax(-1).cumsum(-1)
    _mask_nucleus[(rows,)](logits, top, ordered, cumulative, invalid, 1.0 - p, vocab, k, block, num_warps=8)
    return logits
