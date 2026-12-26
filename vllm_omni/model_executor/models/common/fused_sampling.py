# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Gumbel selection after sorted nucleus filtering.

Rank small batches in parallel or reuse the native descending sort for
both top-k and nucleus filtering. For small top-k, skip masked softmax terms
while preserving warp reduction order. Keep ATen cumulative sums. The final
Gumbel selection indexes random numbers by original token id without
scattering logits back to the vocabulary.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _rank_logits(
    logits,
    values,
    indices,
    row_stride,
    token_stride,
    top_k,
    vocab: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    """Use token ID to break rank ties but count only strictly higher logits for top-k."""
    row = tl.program_id(1)
    i = tl.program_id(0) * block + tl.arange(0, block)
    j = tl.arange(0, width)
    start = logits + row * row_stride
    a = tl.load(start + i * token_stride, i < vocab, other=0.0).to(tl.float32)
    b = tl.load(start + j * token_stride, j < vocab, other=0.0).to(tl.float32)
    x = tl.where(a != a, float("inf"), a)
    y = tl.where(b != b, float("inf"), b)
    higher = (y[None, :] > x[:, None]) & (j[None, :] < vocab)
    earlier = (y[None, :] == x[:, None]) & (j[None, :] < i[:, None])
    rank = tl.sum((higher | earlier).to(tl.int32), 1)
    above = tl.sum(higher.to(tl.int32), 1)
    masked = tl.where(above >= top_k, -float("inf"), a)
    tl.store(values + row * vocab + rank, masked, i < vocab)
    tl.store(indices + row * vocab + rank, i, i < vocab)


@triton.jit
def _mask_sorted_logits(logits, output, kth, row_stride, token_stride, vocab: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.program_id(1) * block + tl.arange(0, block)
    start = logits + row * row_stride
    threshold = tl.load(start + kth * token_stride)
    values = tl.load(start + offsets * token_stride, offsets < vocab, other=0)
    values = tl.where(values < threshold, -float("inf"), values)
    tl.store(output + row * vocab + offsets, values, offsets < vocab)


@triton.jit
def _short_nucleus_softmax(values, probs, vocab: tl.constexpr):
    """Sum in CUDA warp order. Past rank 64 only ties at the top-k cutoff can be finite."""
    row = tl.program_id(0)
    start = values + row * vocab
    output = probs + row * vocab
    lane = tl.arange(0, 32)
    peak = tl.load(start)
    a = tl.extra.cuda.libdevice.exp(tl.load(start + lane) - peak)
    b = tl.extra.cuda.libdevice.exp(tl.load(start + lane + 32) - peak)
    partial = a + b
    tail = tl.load(start + 64)
    extra = tl.extra.cuda.libdevice.exp(tail - peak)
    end = 64
    more = tail != -float("inf")
    while more:
        offsets = end + lane
        x = tl.load(start + offsets, offsets < vocab, other=-float("inf"))
        partial += tl.where(x == -float("inf"), 0.0, extra)
        end += 32
        more = tl.load(start + end, end < vocab, other=-float("inf")) != -float("inf")
    total = tl.sum(partial, 0)
    tl.store(output + lane, tl.div_rn(a, total))
    tl.store(output + lane + 32, tl.div_rn(b, total))
    for j in range(64, end, 32):
        offsets = j + lane
        x = tl.load(start + offsets, offsets < vocab, other=-float("inf"))
        tl.store(output + offsets, tl.div_rn(extra, total), x != -float("inf"))


@triton.jit
def _sorted_nucleus_gumbel(
    logits,
    indices,
    probabilities,
    cumulative,
    uniforms,
    output,
    vocab: tl.constexpr,
    logits_stride: tl.constexpr,
    token_stride: tl.constexpr,
    uniform_stride: tl.constexpr,
    top_p: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, block)
    valid = offsets < vocab
    values = tl.load(logits + row * logits_stride + offsets * token_stride, valid, other=-float("inf")).to(tl.float32)
    if top_p < 1.0:
        ids = tl.load(indices + row * vocab + offsets, valid, other=0)
        probs = tl.load(probabilities + row * vocab + offsets, valid, other=0)
        cdf = tl.load(cumulative + row * vocab + offsets, valid, other=0)
        values = tl.where((cdf - probs) >= top_p, -float("inf"), values)
    else:
        ids = offsets
    noise = tl.load(uniforms + row * uniform_stride + ids, valid, other=0.5)
    score = values - tl.extra.cuda.libdevice.log(-tl.extra.cuda.libdevice.log(noise))
    # torch.argmax returns the first original token for a tie or NaN.
    first_nan = tl.min(tl.where(valid & (score != score), ids, 2147483647), 0)
    maximum = tl.max(tl.where(valid, score, -float("inf")), 0)
    winner = tl.min(tl.where(valid & (score == maximum), ids, 2147483647), 0)
    tl.store(output + row, tl.where(first_nan < 2147483647, first_nan, winner))


def sample_top_k_top_p_gumbel(
    logits: torch.Tensor, uniforms: torch.Tensor, *, top_k: int, top_p: float
) -> torch.Tensor:
    """Sample CUDA rows without scattering sorted logits back to the vocabulary.

    Uniforms are caller-owned FP32 values with the same shape as logits; their
    generation and generator advancement are deliberately outside this kernel.
    Pairwise ranking is capped at 16M comparisons. Leave rows of at most 32
    tokens to ATen for its small-sort tie ordering.
    The cumulative sum uses ATen. Exponentials and Gumbel logarithms
    still use libdevice, so this is not a universal bitwise-equivalence claim.
    """
    if logits.ndim != 2 or not logits.is_cuda or uniforms.device != logits.device or torch.version.hip is not None:
        raise ValueError("fused sampling requires two-dimensional CUDA logits and uniforms")
    if uniforms.shape != logits.shape or uniforms.dtype != torch.float32 or uniforms.stride(1) != 1:
        raise ValueError("uniforms must be FP32 with the logits shape and contiguous rows")
    rows, vocab = logits.shape
    # The stored-mode caller disables top-k for both 0 and negative values
    # (vLLM commonly uses -1). Keep that behavior when fusion is enabled.
    top_k = max(top_k, 0)
    if vocab == 0 or top_k > vocab or not 0 < top_p <= 1:
        raise ValueError("invalid top-k/top-p sampling parameters")
    indices = probabilities = cumulative = None
    gumbel_warps = 4
    if top_p < 1:
        width = triton.next_power_of_2(vocab)
        exact_fp32 = logits.dtype in (torch.float32, torch.float16, torch.bfloat16)
        if rows and 32 < vocab <= 2048 and rows * vocab * width <= 2**24 and exact_fp32:
            values = torch.empty((rows, vocab), dtype=torch.float32, device=logits.device)
            indices = torch.empty((rows, vocab), dtype=torch.int32, device=logits.device)
            _rank_logits[(triton.cdiv(vocab, 4), rows)](
                logits,
                values,
                indices,
                logits.stride(0),
                logits.stride(1),
                top_k or vocab,
                vocab,
                width,
                4,
                num_warps=8,
            )
            logits = values
            gumbel_warps = min(16, max(4, width // 128))
            if 0 < top_k <= 64 and vocab > 64:
                probabilities = torch.zeros_like(values)
                _short_nucleus_softmax[(rows,)](values, probabilities, vocab, num_warps=1, enable_fp_fusion=False)
        else:
            logits, indices = logits.contiguous().sort(dim=-1, descending=True)
            if top_k and rows:
                masked = torch.empty((rows, vocab), dtype=torch.float32, device=logits.device)
                _mask_sorted_logits[(rows, triton.cdiv(vocab, 256))](
                    logits, masked, top_k - 1, logits.stride(0), logits.stride(1), vocab, 256
                )
                logits = masked
    elif top_k:
        threshold = logits.topk(top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < threshold, -float("inf"))
    if top_p < 1:
        if probabilities is None:
            probabilities = logits.softmax(dim=-1, dtype=torch.float32)
        cumulative = probabilities.cumsum(-1)
    result = torch.empty((rows, 1), dtype=torch.long, device=logits.device)
    if rows:
        _sorted_nucleus_gumbel[(rows,)](
            logits,
            indices,
            probabilities,
            cumulative,
            uniforms,
            result,
            vocab,
            logits.stride(0),
            logits.stride(1),
            uniforms.stride(0),
            top_p,
            triton.next_power_of_2(vocab),
            num_warps=gumbel_warps,
            enable_fp_fusion=False,
        )
    return result
