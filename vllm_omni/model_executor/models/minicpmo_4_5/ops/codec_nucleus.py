# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.utils.seeded_exponential import torch_exponential_noise, torch_exponential_policy


@triton.jit(do_not_specialize=["k"])
def _build_sorted_logits(
    logits, thresholds, ordered, invalid, vocab: tl.constexpr, k, block: tl.constexpr, top_width: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, block)
    values = tl.load(logits + row * vocab + ids, ids < vocab, -float("inf"))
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
    if not logits.is_contiguous():
        raise ValueError("filter_codec_nucleus requires contiguous logits")
    rows, vocab = logits.shape
    if not 0 < k <= vocab:
        raise ValueError("k must fit the codec vocabulary")
    thresholds = logits.new_empty(rows)
    ordered = torch.empty_like(logits)
    invalid = torch.empty(rows, device=logits.device, dtype=torch.bool)
    block = triton.next_power_of_2(vocab)
    top_width = min(block, max(32, triton.next_power_of_2(k)))
    with torch.accelerator.device_index(logits.device.index):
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
    nan_index = tl.min(tl.where((ids < vocab) & (scores != scores), ids, vocab), 0)
    maximum = tl.max(tl.where((ids < vocab) & (scores == scores), scores, -float("inf")), 0)
    winner = tl.min(tl.where((ids < vocab) & (scores == maximum), ids, vocab), 0)
    tl.store(output + row, tl.where(nan_index < vocab, nan_index, winner))


def draw_frame_noise(probabilities: torch.Tensor, noise: torch.Tensor, cursor: torch.Tensor) -> torch.Tensor:
    if not probabilities.is_contiguous() or not noise.is_contiguous():
        raise ValueError("draw_frame_noise requires contiguous tensors")
    rows, vocab = probabilities.shape
    output = torch.empty(rows, device=probabilities.device, dtype=torch.long)
    with torch.accelerator.device_index(probabilities.device.index):
        _draw_frame_noise[(rows,)](
            probabilities, noise, cursor, output, vocab, triton.next_power_of_2(vocab), num_warps=8
        )
    return output


@triton.jit(do_not_specialize=["k", "tail", "threads", "step_inc", "static_frame"])
def _fused_nucleus_philox_draw_kernel(
    logits_ptr,
    seeds_ptr,
    offsets_ptr,
    cursor_ptr,
    output_ptr,
    k,
    tail,
    threads,
    step_inc,
    static_frame,
    has_cursor: tl.constexpr,
    vocab: tl.constexpr,
    block: tl.constexpr,
    top_width: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, block)
    valid = ids < vocab
    values = tl.load(logits_ptr + row * vocab + ids, valid, -float("inf"))

    # Match _build_sorted_logits non-finite detection (NaN, +inf, or all -inf -> token 0).
    has_nan_or_pos_inf = tl.sum((valid & ((values != values) | (values == float("inf")))).to(tl.int32), 0) > 0
    row_max = tl.max(values, 0)
    has_invalid = has_nan_or_pos_inf | (row_max == -float("inf"))

    # Top-k threshold & ascending ranked sequence (exact match to _build_sorted_logits).
    top = tl.topk(tl.where(values == values, values, float("inf")), top_width)
    kth = tl.max(tl.where(tl.arange(0, top_width) == k - 1, top, -float("inf")), 0)
    higher_count = tl.sum((valid & (values > kth)).to(tl.int32), 0)
    tied_count = tl.sum((valid & (values == kth)).to(tl.int32), 0)
    higher = (ids >= vocab - higher_count) & valid
    rank = tl.minimum(tl.maximum(vocab - 1 - ids, 0), top_width - 1)
    ascending = tl.gather(top, rank, 0)
    ranked = tl.where(
        higher,
        ascending,
        tl.where((ids >= vocab - higher_count - tied_count) & valid, kth, -float("inf")),
    )

    # Top-p cumulative mass over ranked (exact match to ordered.softmax(-1).cumsum(-1) + _mask_nucleus).
    ranked_finite = valid & (ranked > -float("inf"))
    ranked_mx = tl.max(tl.where(ranked_finite, ranked, -float("inf")), 0)
    ranked_exp = tl.where(ranked_finite, tl.extra.cuda.libdevice.exp(ranked - ranked_mx), 0.0)
    ranked_prob = tl.div_rn(ranked_exp, tl.sum(ranked_exp, 0))
    cdf = tl.cumsum(ranked_prob, axis=0)

    discarded = (ids < vocab - 1) & (cdf <= tail)
    first = tl.sum(discarded.to(tl.int32), 0)
    boundary = tl.max(tl.where(ids == first, ranked, -float("inf")), 0)
    dropped_ties = tl.sum((discarded & (ranked == boundary)).to(tl.int32), 0)
    tied = valid & (values == boundary)
    remove = (values < boundary) | (tied & (tl.cumsum(tied.to(tl.int32), axis=0) <= dropped_ties))
    keep = valid & (~remove)

    # Renormalize kept nucleus logits (exact match to scores.softmax(-1)).
    kept_mx = tl.max(tl.where(keep, values, -float("inf")), 0)
    kept_exp = tl.where(keep, tl.extra.cuda.libdevice.exp(values - kept_mx), 0.0)
    prob = tl.div_rn(kept_exp, tl.sum(kept_exp, 0))

    # On-the-fly Philox exponential noise (bit-identical to torch_exponential_noise + _draw_frame_noise).
    frame = (tl.load(cursor_ptr) if has_cursor else static_frame).to(tl.uint64)
    seed = tl.load(seeds_ptr + row).to(tl.uint64)
    offset = tl.load(offsets_ptr + row).to(tl.uint64) + frame * step_inc.to(tl.uint64)
    sample = torch_exponential_noise(seed, offset, ids, threads)

    scores = tl.div_rn(prob, sample)
    nan_index = tl.min(tl.where(valid & (scores != scores), ids, vocab), 0)
    maximum = tl.max(tl.where(valid & (scores == scores), scores, -float("inf")), 0)
    winner = tl.min(tl.where(valid & (scores == maximum), ids, vocab), 0)
    selected = tl.where(nan_index < vocab, nan_index, winner)
    tl.store(output_ptr + row, tl.where(has_invalid, 0, selected).to(tl.int64))


def fused_nucleus_philox_draw(
    logits: torch.Tensor,
    k: int,
    p: float,
    rng_state: torch.Tensor,
    *,
    cursor: torch.Tensor | None = None,
    frame: int = 0,
) -> torch.Tensor:
    """Single-kernel 0-ULP top-k + top-p + softmax + on-the-fly Philox draw."""
    if (
        logits.ndim != 2
        or not logits.is_cuda
        or torch.version.hip is not None
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
    ):
        raise ValueError("logits must be a contiguous CUDA float32 matrix")
    rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if not 0 < k <= min(32, vocab):
        raise ValueError(f"k must satisfy 0 < k <= min(32, {vocab}), got {k}")
    if not 0.0 < float(p) < 1.0:
        raise ValueError(f"p must satisfy 0 < p < 1, got {p}")
    if (
        rng_state.shape != (2, rows)
        or rng_state.dtype != torch.int64
        or not rng_state.is_cuda
        or rng_state.device != logits.device
        or not rng_state.is_contiguous()
    ):
        raise ValueError(
            f"rng_state must be contiguous CUDA int64 on {logits.device} with shape (2, {rows}), "
            f"got shape={tuple(rng_state.shape)}, device={rng_state.device}, contiguous={rng_state.is_contiguous()}"
        )
    if cursor is not None and (
        cursor.numel() != 1
        or cursor.dtype != torch.int64
        or not cursor.is_cuda
        or cursor.device != logits.device
        or not cursor.is_contiguous()
    ):
        raise ValueError(f"cursor must be a contiguous CUDA int64 scalar on {logits.device}")
    if rows == 0:
        return torch.empty(0, device=logits.device, dtype=torch.long)
    threads, step_inc = torch_exponential_policy(vocab, logits.device)
    output = torch.empty(rows, device=logits.device, dtype=torch.long)
    block = triton.next_power_of_2(vocab)
    top_width = min(block, max(32, triton.next_power_of_2(k)))
    seeds = rng_state[0]
    offsets = rng_state[1]
    cursor_arg = cursor if cursor is not None else seeds
    with torch.accelerator.device_index(logits.device.index):
        _fused_nucleus_philox_draw_kernel[(rows,)](
            logits,
            seeds,
            offsets,
            cursor_arg,
            output,
            int(k),
            float(1.0 - float(p)),
            int(threads),
            int(step_inc),
            int(frame),
            has_cursor=cursor is not None,
            vocab=vocab,
            block=block,
            top_width=top_width,
            num_warps=8,
        )
    return output


@triton.jit(do_not_specialize=["threads", "step_inc", "static_frame"])
def _fused_softmax_philox_draw_kernel(
    logits_ptr,
    seeds_ptr,
    offsets_ptr,
    cursor_ptr,
    output_ptr,
    best_ptr,
    threads,
    step_inc,
    static_frame,
    has_cursor: tl.constexpr,
    has_out_best: tl.constexpr,
    vocab: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, block)
    valid = ids < vocab
    values = tl.load(logits_ptr + row * vocab + ids, valid, -float("inf"))

    has_nan_or_pos_inf = tl.sum((valid & ((values != values) | (values == float("inf")))).to(tl.int32), 0) > 0
    row_max = tl.max(values, 0)
    has_invalid = has_nan_or_pos_inf | (row_max == -float("inf"))

    exps = tl.where(valid, tl.extra.cuda.libdevice.exp(values - row_max), 0.0)
    prob = tl.div_rn(exps, tl.sum(exps, 0))

    frame = (tl.load(cursor_ptr) if has_cursor else static_frame).to(tl.uint64)
    seed = tl.load(seeds_ptr + row).to(tl.uint64)
    offset = tl.load(offsets_ptr + row).to(tl.uint64) + frame * step_inc.to(tl.uint64)
    sample = torch_exponential_noise(seed, offset, ids, threads)

    scores = tl.div_rn(prob, sample)
    nan_index = tl.min(tl.where(valid & (scores != scores), ids, vocab), 0)
    maximum = tl.max(tl.where(valid & (scores == scores), scores, -float("inf")), 0)
    winner = tl.min(tl.where(valid & (scores == maximum), ids, vocab), 0)
    selected = tl.where(nan_index < vocab, nan_index, winner)
    tl.store(output_ptr + row, tl.where(has_invalid, 0, selected).to(tl.int64))
    if has_out_best:
        best_val = tl.where(has_invalid | (nan_index < vocab), float("nan"), maximum)
        tl.store(best_ptr + row, best_val.to(tl.float32))


def fused_softmax_philox_draw(
    logits: torch.Tensor,
    rng_state: torch.Tensor,
    *,
    cursor: torch.Tensor | None = None,
    frame: int = 0,
    out_best: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel 0-ULP unfiltered softmax + on-the-fly Philox exponential draw."""
    if (
        logits.ndim != 2
        or not logits.is_cuda
        or torch.version.hip is not None
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
    ):
        raise ValueError("logits must be a contiguous CUDA float32 matrix")
    rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if (
        rng_state.shape != (2, rows)
        or rng_state.dtype != torch.int64
        or not rng_state.is_cuda
        or rng_state.device != logits.device
        or not rng_state.is_contiguous()
    ):
        raise ValueError(
            f"rng_state must be contiguous CUDA int64 on {logits.device} with shape (2, {rows}), "
            f"got shape={tuple(rng_state.shape)}, device={rng_state.device}, contiguous={rng_state.is_contiguous()}"
        )
    if cursor is not None and (
        cursor.numel() != 1
        or cursor.dtype != torch.int64
        or not cursor.is_cuda
        or cursor.device != logits.device
        or not cursor.is_contiguous()
    ):
        raise ValueError(f"cursor must be a contiguous CUDA int64 scalar on {logits.device}")
    if out_best is not None and (
        out_best.shape != (rows,)
        or out_best.dtype != torch.float32
        or not out_best.is_cuda
        or out_best.device != logits.device
        or not out_best.is_contiguous()
    ):
        raise ValueError(
            f"out_best must be contiguous CUDA float32 on {logits.device} with shape ({rows},), "
            f"got shape={tuple(out_best.shape)}, dtype={out_best.dtype}, device={out_best.device}"
        )
    if rows == 0:
        return torch.empty(0, device=logits.device, dtype=torch.long)
    threads, step_inc = torch_exponential_policy(vocab, logits.device)
    output = torch.empty(rows, device=logits.device, dtype=torch.long)
    block = triton.next_power_of_2(vocab)
    seeds = rng_state[0]
    offsets = rng_state[1]
    cursor_arg = cursor if cursor is not None else seeds
    best_arg = out_best if out_best is not None else logits
    with torch.accelerator.device_index(logits.device.index):
        _fused_softmax_philox_draw_kernel[(rows,)](
            logits,
            seeds,
            offsets,
            cursor_arg,
            output,
            best_arg,
            int(threads),
            int(step_inc),
            int(frame),
            has_cursor=cursor is not None,
            has_out_best=out_best is not None,
            vocab=vocab,
            block=block,
            num_warps=8,
        )
    return output
