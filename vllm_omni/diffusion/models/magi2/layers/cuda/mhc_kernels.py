# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803

"""Single-pass mHC stream kernels for the released MAGI-2.

The residual of the released model is ``n`` BF16 streams of ``c`` features per
row. Around every branch the eager model casts it to FP32 several times (RMS
norm, the pre mix, the post mix), each a full pass over ``4 * n * c`` bytes
per row. These kernels read the BF16 streams once and keep every sum in FP32:

* :func:`mhc_mean_square`: ``mean(s[t]^2)``. The RMS norm is one scale per
  row, so the model applies it to the ``2n + n^2`` coefficient logits instead
  of to the streams.
* :func:`mhc_sinkhorn`: the softmax and Sinkhorn normalization of the ``n x n``
  mixing logits, one row block per program instead of ~120 tiny tensor ops.
* :func:`mhc_pre_mix`: ``sum_n a[t, n] * s[t, n, :]``.
* :func:`mhc_post_mix`: ``sum_j res[t, i, j] * s[t, j, :] + post[t, i] * out[t, :]``.

Each result differs from the eager model only in the order of FP32 sums.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

try:  # Triton's precise exp; ``tl.exp`` lowers to the 29-ULP ex2 approximation.
    from triton.language.extra import libdevice as _tl_libdevice
except ImportError:  # pragma: no cover - non-CUDA Triton builds
    _tl_libdevice = None

_HAS_PRECISE_EXP = _tl_libdevice is not None and hasattr(_tl_libdevice, "exp")

_SINKHORN_BLOCK = 64
_MIX_BLOCK_C = 2048


@triton.jit
def _mean_square_kernel(s_ptr, out_ptr, cast_ptr, width, stride_st, BLOCK_C: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_C)
    # One partial sum per lane, so the FP32 sum is close to pairwise.
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for start in range(0, width, BLOCK_C):
        value = tl.load(s_ptr + row * stride_st + start + offs, mask=start + offs < width, other=0.0).to(tl.float32)
        if cast_ptr is not None:
            tl.store(cast_ptr + row * width + start + offs, value, mask=start + offs < width)
        acc += value * value
    tl.store(out_ptr + row, tl.sum(acc, axis=0) / width)


@triton.jit
def _sinkhorn_kernel(
    logits_ptr,
    out_ptr,
    rows,
    eps,
    iterations,
    stride_lt,
    stride_out_t,
    NUM_STREAMS: tl.constexpr,
    BLOCK: tl.constexpr,
    PRECISE_EXP: tl.constexpr,
):
    offs_t = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    offs_n = tl.arange(0, NUM_STREAMS)
    mask = (offs_t < rows)[:, None, None]
    cell = offs_n[None, :, None] * NUM_STREAMS + offs_n[None, None, :]
    logits = tl.load(logits_ptr + offs_t[:, None, None] * stride_lt + cell, mask=mask, other=0.0)
    shifted = logits - tl.max(logits, axis=2)[:, :, None]
    if PRECISE_EXP:
        m = _tl_libdevice.exp(shifted)
    else:
        m = tl.exp(shifted)
    m = m / tl.sum(m, axis=2)[:, :, None] + eps
    for _ in range(iterations):
        m = m / (tl.sum(m, axis=1)[:, None, :] + eps)
        m = m / (tl.sum(m, axis=2)[:, :, None] + eps)
    tl.store(out_ptr + offs_t[:, None, None] * stride_out_t + cell, m.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _pre_mix_kernel(
    s_ptr,
    a_ptr,
    out_ptr,
    features,
    stride_st,
    stride_sn,
    stride_at,
    stride_out_t,
    NUM_STREAMS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs_c < features
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for n in tl.static_range(NUM_STREAMS):
        a = tl.load(a_ptr + row * stride_at + n).to(tl.float32)
        s = tl.load(s_ptr + row * stride_st + n * stride_sn + offs_c, mask=mask, other=0.0).to(tl.float32)
        acc += a * s
    tl.store(out_ptr + row * stride_out_t + offs_c, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _post_mix_4_kernel(
    s_ptr,
    branch_ptr,
    post_ptr,
    res_ptr,
    out_ptr,
    features,
    stride_st,
    stride_sn,
    stride_bt,
    stride_pt,
    stride_rt,
    stride_ri,
    stride_out_t,
    stride_on,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs_c < features
    s_row = s_ptr + row * stride_st + offs_c
    s0 = tl.load(s_row, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_row + stride_sn, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_row + 2 * stride_sn, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(s_row + 3 * stride_sn, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_bt + offs_c, mask=mask, other=0.0).to(tl.float32)
    out_row = out_ptr + row * stride_out_t + offs_c
    res_row = res_ptr + row * stride_rt
    post_row = post_ptr + row * stride_pt
    for i in tl.static_range(4):
        r_i = res_row + i * stride_ri
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        acc += tl.load(r_i).to(tl.float32) * s0
        acc += tl.load(r_i + 1).to(tl.float32) * s1
        acc += tl.load(r_i + 2).to(tl.float32) * s2
        acc += tl.load(r_i + 3).to(tl.float32) * s3
        acc += tl.load(post_row + i).to(tl.float32) * branch
        tl.store(out_row + i * stride_on, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _post_mix_kernel(
    s_ptr,
    branch_ptr,
    post_ptr,
    res_ptr,
    out_ptr,
    features,
    stride_st,
    stride_sn,
    stride_bt,
    stride_pt,
    stride_rt,
    stride_ri,
    stride_out_t,
    stride_on,
    NUM_STREAMS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs_c < features
    branch = tl.load(branch_ptr + row * stride_bt + offs_c, mask=mask, other=0.0).to(tl.float32)
    for i in tl.static_range(NUM_STREAMS):
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for j in tl.static_range(NUM_STREAMS):
            res = tl.load(res_ptr + row * stride_rt + i * stride_ri + j).to(tl.float32)
            s = tl.load(s_ptr + row * stride_st + j * stride_sn + offs_c, mask=mask, other=0.0).to(tl.float32)
            acc += res * s
        post = tl.load(post_ptr + row * stride_pt + i).to(tl.float32)
        acc += post * branch
        tl.store(out_ptr + row * stride_out_t + i * stride_on + offs_c, acc.to(out_ptr.dtype.element_ty), mask=mask)


def mhc_kernels_supported(s: torch.Tensor) -> bool:
    """Whether the kernels run streams ``s [rows, n, c]``."""

    if not HAS_TRITON or not s.is_cuda or s.dtype != torch.bfloat16 or s.ndim != 3 or not s.is_contiguous():
        return False
    # The Sinkhorn kernel holds the ``n x n`` mixing matrix in registers.
    return s.shape[1] & (s.shape[1] - 1) == 0


def mhc_mean_square(s: torch.Tensor, *, cast_out: torch.Tensor | None = None) -> torch.Tensor:
    """Optionally reuse the mean-square pass to write the flattened FP32 projection input."""

    rows, width = s.shape[0], s.shape[1] * s.shape[2]
    if cast_out is not None and (
        cast_out.shape != (rows, width)
        or cast_out.device != s.device
        or cast_out.dtype != torch.float32
        or not cast_out.is_contiguous()
    ):
        raise ValueError("Expected a contiguous FP32 projection buffer of shape [rows, streams * features]")
    out = torch.empty((rows,), dtype=torch.float32, device=s.device)
    if rows:
        _mean_square_kernel[(rows,)](s, out, cast_out, width, s.stride(0), BLOCK_C=_MIX_BLOCK_C, num_warps=4)
    return out


def mhc_sinkhorn(logits: torch.Tensor, streams: int, eps: float, iterations: int, dtype: torch.dtype) -> torch.Tensor:
    """Doubly stochastic ``[rows, n, n]`` of ``dtype`` from the FP32 mixing logits ``[rows, n * n]``.

    The softmax over the last axis plus ``eps``, then ``iterations`` of column
    and row normalization, as the eager model computes them.
    """

    rows = logits.shape[0]
    if logits.dtype != torch.float32 or logits.shape[1] != streams * streams or logits.stride(1) != 1:
        raise ValueError("unsupported MAGI-2 mHC mixing logits")
    out = torch.empty((rows, streams, streams), dtype=dtype, device=logits.device)
    if rows:
        _sinkhorn_kernel[(triton.cdiv(rows, _SINKHORN_BLOCK),)](
            logits,
            out,
            rows,
            eps,
            iterations,
            logits.stride(0),
            out.stride(0),
            NUM_STREAMS=streams,
            BLOCK=_SINKHORN_BLOCK,
            PRECISE_EXP=_HAS_PRECISE_EXP,
            num_warps=4,
        )
    return out


def mhc_pre_mix(s: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    """``sum_n coefficients[t, n] * s[t, n, :]`` -> ``[rows, c]`` in the dtype of ``s``."""

    rows, streams, features = s.shape
    coefficients = coefficients.contiguous()
    out = torch.empty((rows, features), dtype=s.dtype, device=s.device)
    if rows:
        _pre_mix_kernel[(rows, triton.cdiv(features, _MIX_BLOCK_C))](
            s,
            coefficients,
            out,
            features,
            s.stride(0),
            s.stride(1),
            coefficients.stride(0),
            out.stride(0),
            NUM_STREAMS=streams,
            BLOCK_C=_MIX_BLOCK_C,
            num_warps=4,
        )
    return out


def _storage_span(tensor: torch.Tensor) -> tuple[int, int]:
    elem = tensor.element_size()
    base = tensor.untyped_storage().data_ptr() + tensor.storage_offset() * elem
    if tensor.is_contiguous():
        return base, base + tensor.numel() * elem
    pos = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True) if stride > 0) + 1
    neg = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True) if stride < 0)
    return base + neg * elem, base + pos * elem


def _storage_disjoint(target: torch.Tensor, *others: torch.Tensor) -> bool:
    """Return True when ``target`` does not overlap the storage bytes of any tensor in ``others``."""
    if target.numel() == 0:
        return True
    t_start, t_end = _storage_span(target)
    for other in others:
        if other.numel() == 0:
            continue
        o_start, o_end = _storage_span(other)
        if t_start < o_end and o_start < t_end:
            return False
    return True


_POST_MIX_4_BLOCK_C = 1024


def mhc_post_mix(
    s: torch.Tensor,
    branch: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    *,
    in_place: bool = False,
) -> torch.Tensor:
    """``h_res @ s + h_post[..., None] * branch[:, None]`` -> ``[rows, n, c]`` in the dtype of ``s``.

    For 4-stream contiguous BF16 CUDA inputs, preloads all four streams once per
    tile in the exact ``j = 0..3`` FP32 accumulation order (other stream counts
    and MUSA stay on ``_post_mix_kernel``, materializing a contiguous copy of
    ``s`` if its last stride differs from one). When ``in_place=True``,
    autograd is inactive, and storage is disjoint from all other operands
    (checked before materializing contiguous copies), the update overwrites
    ``s`` in place.
    """

    rows, streams, features = s.shape
    use_4_stream = streams == 4 and s.is_cuda and s.dtype == torch.bfloat16 and s.is_contiguous()
    can_in_place = (
        in_place
        and use_4_stream
        and not torch.is_grad_enabled()
        and not s.requires_grad
        and _storage_disjoint(s, branch, h_post, h_res)
    )
    branch, h_post, h_res = branch.contiguous(), h_post.contiguous(), h_res.contiguous()
    s_in = s if use_4_stream or s.stride(-1) == 1 else s.contiguous()
    out = s if can_in_place else torch.empty(s.shape, dtype=s.dtype, device=s.device)
    if rows and features:
        if use_4_stream:
            _post_mix_4_kernel[(rows, triton.cdiv(features, _POST_MIX_4_BLOCK_C))](
                s,
                branch,
                h_post,
                h_res,
                out,
                features,
                s.stride(0),
                s.stride(1),
                branch.stride(0),
                h_post.stride(0),
                h_res.stride(0),
                h_res.stride(1),
                out.stride(0),
                out.stride(1),
                BLOCK_C=_POST_MIX_4_BLOCK_C,
                num_warps=4,
            )
        else:
            _post_mix_kernel[(rows, triton.cdiv(features, _MIX_BLOCK_C))](
                s_in,
                branch,
                h_post,
                h_res,
                out,
                features,
                s_in.stride(0),
                s_in.stride(1),
                branch.stride(0),
                h_post.stride(0),
                h_res.stride(0),
                h_res.stride(1),
                out.stride(0),
                out.stride(1),
                NUM_STREAMS=streams,
                BLOCK_C=_MIX_BLOCK_C,
                num_warps=4,
            )
    return out


__all__ = ["mhc_kernels_supported", "mhc_mean_square", "mhc_post_mix", "mhc_pre_mix", "mhc_sinkhorn"]
