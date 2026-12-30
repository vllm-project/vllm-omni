# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803

"""Row kernels for the released MAGI-2.

The eager model computes its FP32 islands (norms, RoPE, gates, SwiGLU7) as a
chain of full-size FP32 temporaries around BF16 activations. Each single-pass kernel
reads the BF16 input once, does the same arithmetic in FP32 registers and
writes the BF16 result:

* :func:`rms_norm_rows`: ``x * rsqrt(mean(x^2) + eps) * weight``.
* :func:`norm_permute_rope`: per-head RMS norm, the move from the modality
  order to the sequence order, and RoPE.
* :func:`scale_rows`: ``src[index] * scale`` (the sink correction and the
  output gate). One product per element: bit-identical to the eager model.
* :func:`swiglu7_rows`: clamped SwiGLU of ``[gate | linear]`` features.

The post adapter keeps the eager FP32 reduction and reuses its squares
buffer for the normalized FP32 projection input.

Except where noted, a result differs from the eager model in the order of an
FP32 sum or in a fused multiply-add; never in the precision of an operand.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

try:  # Triton's precise exp; ``tl.sigmoid`` lowers to the 29-ULP ex2 approximation.
    from triton.language.extra import libdevice as _tl_libdevice
except ImportError:  # pragma: no cover - non-CUDA Triton builds
    _tl_libdevice = None

_HAS_PRECISE_EXP = _tl_libdevice is not None and hasattr(_tl_libdevice, "exp")

_BLOCK = 2048
_BLOCK_H = 16


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    width,
    eps,
    stride_x,
    stride_o,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    # One partial sum per lane, so the FP32 sum is close to pairwise.
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        x = tl.load(x_ptr + row * stride_x + start + offs, mask=start + offs < width, other=0.0).to(tl.float32)
        acc += x * x
    scale = 1.0 / tl.sqrt(tl.sum(acc, axis=0) / width + eps)
    for start in range(0, width, BLOCK):
        mask = start + offs < width
        x = tl.load(x_ptr + row * stride_x + start + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + start + offs, mask=mask, other=0.0)
        tl.store(out_ptr + row * stride_o + start + offs, ((x * scale) * w).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _norm_permute_rope_kernel(
    x_ptr,
    w_ptr,
    group_ptr,
    index_ptr,
    rope_ptr,
    out_ptr,
    num_heads,
    eps,
    stride_xt,
    stride_rt,
    stride_out_t,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_GROUP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, HEAD_DIM)
    mask = (offs_h < num_heads)[:, None]
    source = tl.load(index_ptr + row)
    w_row = w_ptr
    if HAS_GROUP:
        w_row = w_ptr + tl.load(group_ptr + source).to(tl.int64) * HEAD_DIM

    # Feature d rotates with its partner d +- HALF; features past 2 * HALF pass through.
    rotated = offs_d < 2 * HALF
    first = offs_d < HALF
    partner = tl.where(first, offs_d + HALF, tl.where(rotated, offs_d - HALF, offs_d))
    frequency = tl.where(first, offs_d, tl.where(rotated, offs_d - HALF, 0))

    base = x_ptr + source * stride_xt + offs_h[:, None] * HEAD_DIM
    x = tl.load(base + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    x_partner = tl.load(base + partner[None, :], mask=mask, other=0.0).to(tl.float32)
    scale = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)
    y = (x * scale[:, None]) * tl.load(w_row + offs_d)[None, :]
    y_partner = (x_partner * scale[:, None]) * tl.load(w_row + partner)[None, :]

    sin = tl.load(rope_ptr + row * stride_rt + frequency)
    cos = tl.load(rope_ptr + row * stride_rt + HALF + frequency)
    sin = tl.where(first, -sin, sin)
    out = tl.where(rotated[None, :], y * cos[None, :] + y_partner * sin[None, :], y)
    out_ptrs = out_ptr + row * stride_out_t + offs_h[:, None] * HEAD_DIM + offs_d[None, :]
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _scale_rows_kernel(
    src_ptr,
    scale_ptr,
    index_ptr,
    out_ptr,
    num_heads,
    stride_st,
    stride_ct,
    stride_ch,
    stride_out_t,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_INDEX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_h = offs_h < num_heads
    source = row
    if HAS_INDEX:
        source = tl.load(index_ptr + row)
    offs = offs_h[:, None] * HEAD_DIM + offs_d[None, :]
    x = tl.load(src_ptr + source * stride_st + offs, mask=mask_h[:, None], other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + row * stride_ct + offs_h * stride_ch, mask=mask_h, other=0.0)
    scaled = (x * scale[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out_t + offs, scaled, mask=mask_h[:, None])


@triton.jit
def _swiglu7_kernel(
    x_ptr,
    out_ptr,
    features,
    stride_x,
    stride_o,
    BLOCK: tl.constexpr,
    PRECISE_EXP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < features
    gate = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    linear = tl.load(x_ptr + row * stride_x + features + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.minimum(gate, 7.0)
    linear = tl.minimum(tl.maximum(linear, -7.0), 7.0)
    if PRECISE_EXP:
        sigmoid = 1.0 / (1.0 + _tl_libdevice.exp(-1.702 * gate))
    else:
        sigmoid = tl.sigmoid(1.702 * gate)
    out = (gate * sigmoid) * (linear + 1.0)
    tl.store(out_ptr + row * stride_o + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _widen_kernel(src, dst, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + offsets, mask=offsets < size, other=0.0)
    tl.store(dst + offsets, value.to(tl.float32), mask=offsets < size)


@triton.jit
def _post_norm_kernel(x, scale, out, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = row * width + col
    value = tl.load(x + idx, mask=col < width, other=0.0).to(tl.float32)
    factor = value if scale is None else tl.load(scale + row)
    tl.store(out + idx, value * factor, mask=col < width)


def post_adapter_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize contiguous BF16 rows with one FP32 workspace and the eager reduction order."""
    rows, width = x.shape
    out = torch.empty_like(x, dtype=torch.float32)
    grid = (rows, triton.cdiv(width, _BLOCK))
    _post_norm_kernel[grid](x, None, out, width, _BLOCK, num_warps=4)
    scale = torch.rsqrt(out.mean(-1, keepdim=True) + eps)
    _post_norm_kernel[grid](x, scale, out, width, _BLOCK, num_warps=4)
    return out


def widen_rows(x: torch.Tensor) -> torch.Tensor:
    """Cast long contiguous BF16 projection inputs in a single flat pass."""
    if (
        not HAS_TRITON
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not 65536 <= x.numel() < 2**31
    ):
        return x.float()
    out = torch.empty_like(x, dtype=torch.float32)
    _widen_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), 1024, num_warps=4)
    return out


def _rows(x: torch.Tensor) -> bool:
    """A BF16 CUDA tensor of contiguous rows: ``[rows, dim]``, or ``[rows, heads, dim]`` with a power-of-two ``dim``."""

    if not HAS_TRITON or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim not in (2, 3):
        return False
    if x.ndim == 3 and x.shape[-1] & (x.shape[-1] - 1):
        return False
    return x[:1].is_contiguous()


def row_kernels_supported(*tensors: torch.Tensor) -> bool:
    """Whether the kernels run these row tensors."""

    return all(_rows(tensor) for tensor in tensors)


def _head_block(num_heads: int) -> int:
    return min(_BLOCK_H, triton.next_power_of_2(num_heads))


def rms_norm_rows(x: torch.Tensor, weight: torch.Tensor, sizes: list[int], eps: float) -> torch.Tensor:
    """RMS norm of ``x [rows, dim]`` BF16, scaled by ``weight`` -> BF16.

    ``weight`` is FP32 ``[dim]``, or ``[modalities * dim]`` over the modality-
    sorted rows of ``x`` (slice lengths ``sizes``).
    """

    rows, dim = x.shape
    weight = weight.view(-1, dim)
    out = torch.empty((rows, dim), dtype=x.dtype, device=x.device)
    start = 0
    for index, count in enumerate([rows] if weight.shape[0] == 1 else sizes):
        if count:
            _rms_norm_kernel[(count,)](
                x[start : start + count],
                weight[index],
                out[start : start + count],
                dim,
                eps,
                x.stride(0),
                out.stride(0),
                BLOCK=_BLOCK,
                num_warps=4,
            )
        start += count
    return out


def norm_permute_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    groups: torch.Tensor,
    index: torch.Tensor,
    rope: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``apply_rope(rms_norm(x) * weight)[index]`` for ``x [rows, heads, dim]`` BF16 -> BF16.

    Row ``i`` of the result is row ``index[i]`` of ``x``, normalized per head
    with the weight of its modality ``groups[index[i]]`` (``weight`` is FP32
    ``[modalities * dim]``, or ``[dim]`` for every row), then rotated by
    ``rope[i]`` (``[sin | cos]`` FP32).
    """

    rows, heads, dim = x.shape
    half = rope.shape[-1] // 2
    if rope.dtype != torch.float32 or weight.dtype != torch.float32 or 2 * half > dim or dim & (dim - 1):
        raise ValueError("unsupported MAGI-2 attention norm / RoPE tensors")
    rope, weight = rope.contiguous(), weight.contiguous()
    out = torch.empty((rows, heads, dim), dtype=x.dtype, device=x.device)
    if rows:
        block_h = _head_block(heads)
        _norm_permute_rope_kernel[(rows, triton.cdiv(heads, block_h))](
            x,
            weight,
            groups if weight.numel() > dim else index,
            index,
            rope,
            out,
            heads,
            eps,
            x.stride(0),
            rope.stride(0),
            out.stride(0),
            HEAD_DIM=dim,
            HALF=half,
            BLOCK_H=block_h,
            HAS_GROUP=weight.numel() > dim,
            num_warps=4,
        )
    return out


def scale_rows(
    src: torch.Tensor,
    scale: torch.Tensor,
    index: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``src[index] * scale[..., None]`` -> BF16.

    ``src`` is ``[rows, heads, dim]`` BF16 and ``scale`` ``[rows, heads]`` FP32.
    """

    rows, heads, dim = scale.shape[0], src.shape[1], src.shape[2]
    if scale.dtype != torch.float32 or scale.shape[1] != heads or dim & (dim - 1):
        raise ValueError("unsupported MAGI-2 row scale tensors")
    if out is None:
        out = torch.empty((rows, heads, dim), dtype=src.dtype, device=src.device)
    if rows:
        block_h = _head_block(heads)
        _scale_rows_kernel[(rows, triton.cdiv(heads, block_h))](
            src,
            scale,
            index if index is not None else scale,
            out,
            heads,
            src.stride(0),
            scale.stride(0),
            scale.stride(1),
            out.stride(0),
            HEAD_DIM=dim,
            BLOCK_H=block_h,
            HAS_INDEX=index is not None,
            num_warps=4,
        )
    return out


def swiglu7_rows(x: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU of ``x [rows, 2 * features]`` BF16 (gate columns, then linear columns) -> BF16."""

    rows, features = x.shape[0], x.shape[1] // 2
    out = torch.empty((rows, features), dtype=x.dtype, device=x.device)
    if rows:
        _swiglu7_kernel[(rows, triton.cdiv(features, _BLOCK))](
            x,
            out,
            features,
            x.stride(0),
            out.stride(0),
            BLOCK=_BLOCK,
            PRECISE_EXP=_HAS_PRECISE_EXP,
            num_warps=4,
        )
    return out


__all__ = [
    "norm_permute_rope",
    "post_adapter_rms_norm",
    "rms_norm_rows",
    "row_kernels_supported",
    "scale_rows",
    "swiglu7_rows",
    "widen_rows",
]
