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
_PROJ_BLOCK_M = 64
_PROJ_BLOCK_M_SMALL = 32
_PROJ_BLOCK_K = 64
_MAX_PROJ_OUT_DIM = 64


@triton.jit
def _mean_square_project_kernel(
    s_ptr,
    w_ptr,
    mean_ptr,
    logits_ptr,
    rows,
    width,
    out_dim,
    stride_st,
    stride_wn,
    stride_lt,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    mask_m = offs_m < rows
    mask_n = offs_n < out_dim
    acc_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_l = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, width, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < width
        x = tl.load(
            s_ptr + offs_m[:, None] * stride_st + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_sq += tl.sum(x * x, axis=1)
        w_t = tl.load(
            w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_l = tl.dot(x, w_t, acc_l, input_precision="ieee")
    tl.store(mean_ptr + offs_m, acc_sq / width, mask=mask_m)
    tl.store(
        logits_ptr + offs_m[:, None] * stride_lt + offs_n[None, :],
        acc_l,
        mask=mask_m[:, None] & mask_n[None, :],
    )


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


def mhc_post_mix(s: torch.Tensor, branch: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    """``h_res @ s + h_post[..., None] * branch[:, None]`` -> ``[rows, n, c]`` in the dtype of ``s``."""

    rows, streams, features = s.shape
    branch, h_post, h_res = branch.contiguous(), h_post.contiguous(), h_res.contiguous()
    out = torch.empty_like(s)
    if rows:
        _post_mix_kernel[(rows, triton.cdiv(features, _MIX_BLOCK_C))](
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
            NUM_STREAMS=streams,
            BLOCK_C=_MIX_BLOCK_C,
            num_warps=4,
        )
    return out


def _validate_mean_square_project(
    s: torch.Tensor,
    weight: torch.Tensor,
    num_modality: int,
) -> tuple[int, int, int] | None:
    if (
        not HAS_TRITON
        or not s.is_cuda
        or s.dtype != torch.bfloat16
        or s.ndim != 3
        or not s.is_contiguous()
        or num_modality <= 0
        or weight.device != s.device
        or weight.dtype != torch.float32
        or weight.ndim != 2
    ):
        return None
    rows, width = s.shape[0], s.shape[1] * s.shape[2]
    if width <= 0 or weight.shape[1] != width or weight.shape[0] % num_modality != 0:
        return None
    out_dim = weight.shape[0] // num_modality
    if not 0 < out_dim <= _MAX_PROJ_OUT_DIM:
        return None
    return rows, width, out_dim


def mhc_mean_square_project_supported(
    s: torch.Tensor,
    weight: torch.Tensor,
    num_modality: int = 1,
) -> bool:
    return _validate_mean_square_project(s, weight, num_modality) is not None


def _launch_mean_square_project(
    s: torch.Tensor,
    weight: torch.Tensor,
    num_modality: int,
    sizes: list[int] | None,
    rows: int,
    width: int,
    out_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    seg_sizes = [rows] if (num_modality == 1 and sizes is None) else list(sizes or ())
    if len(seg_sizes) != num_modality or any(seg < 0 for seg in seg_sizes) or sum(seg_sizes) != rows:
        raise ValueError("modality slice sizes must be non-negative and sum to row count")
    mean = torch.empty((rows,), dtype=torch.float32, device=s.device)
    logits = torch.empty((rows, out_dim), dtype=torch.float32, device=s.device)
    if not rows:
        return mean, logits
    flat = s.view(rows, width)
    w_grouped = weight.contiguous().view(num_modality, out_dim, width)
    block_n = max(16, triton.next_power_of_2(out_dim))
    start = 0
    for mod_idx, seg_len in enumerate(seg_sizes):
        if seg_len:
            w_m = w_grouped[mod_idx]
            block_m = _PROJ_BLOCK_M_SMALL if seg_len < 8192 else _PROJ_BLOCK_M
            _mean_square_project_kernel[(triton.cdiv(seg_len, block_m),)](
                flat[start : start + seg_len],
                w_m,
                mean[start : start + seg_len],
                logits[start : start + seg_len],
                seg_len,
                width,
                out_dim,
                flat.stride(0),
                w_m.stride(0),
                logits.stride(0),
                BLOCK_M=block_m,
                BLOCK_K=_PROJ_BLOCK_K,
                BLOCK_N=block_n,
                num_warps=4,
                num_stages=3,
            )
            start += seg_len
    return mean, logits


def mhc_mean_square_project(
    s: torch.Tensor,
    weight: torch.Tensor,
    num_modality: int = 1,
    sizes: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute row mean-squares and FP32 projection logits in one BF16 stream pass."""

    spec = _validate_mean_square_project(s, weight, num_modality)
    if spec is None:
        raise ValueError("unsupported MAGI-2 mHC fused projection inputs")
    return _launch_mean_square_project(s, weight, num_modality, sizes, *spec)


def try_mhc_mean_square_project(
    s: torch.Tensor,
    weight: torch.Tensor,
    num_modality: int = 1,
    sizes: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    spec = _validate_mean_square_project(s, weight, num_modality)
    if spec is None:
        return None
    return _launch_mean_square_project(s, weight, num_modality, sizes, *spec)


__all__ = [
    "mhc_kernels_supported",
    "mhc_mean_square",
    "mhc_mean_square_project",
    "mhc_mean_square_project_supported",
    "mhc_post_mix",
    "mhc_pre_mix",
    "mhc_sinkhorn",
    "try_mhc_mean_square_project",
]
