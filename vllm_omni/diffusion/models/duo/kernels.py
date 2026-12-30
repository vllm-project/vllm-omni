# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pointwise Realization kernels preserving eager rounding and finite coverage."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["count"])
def _rotary_kernel(
    input_ptr,
    cos_ptr,
    sin_ptr,
    output_ptr,
    count,
    heads: tl.constexpr,
    dim: tl.constexpr,
    width: tl.constexpr,
    s0: tl.constexpr,
    s1: tl.constexpr,
    s2: tl.constexpr,
    c0: tl.constexpr,
    c2: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    row, head, d = i // (heads * dim), (i // dim) % heads, i % dim
    offset = row * s0 + head * s1
    x = tl.load(input_ptr + offset + d * s2, i < count, 0).to(tl.float32)
    half = width // 2
    partner = tl.where(d < half, d + half, d - half)
    other = tl.load(input_ptr + offset + partner * s2, (i < count) & (d < width), 0).to(tl.float32)
    other = tl.where(d < half, -other, other)
    c = tl.load(cos_ptr + row * c0 + d * c2, (i < count) & (d < width), 0).to(tl.float32)
    s = tl.load(sin_ptr + row * c0 + d * c2, (i < count) & (d < width), 0).to(tl.float32)
    a = (x * c).to(output_ptr.dtype.element_ty).to(tl.float32)
    b = (other * s).to(output_ptr.dtype.element_ty).to(tl.float32)
    tl.store(output_ptr + i, tl.where(d < width, a + b, x), i < count)


def rotary_cuda(value: torch.Tensor, coefficients: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = coefficients
    rows, heads, dim = value.shape
    width = cos.shape[-1]
    if (
        value.device.type != "cuda"
        or value.dtype not in (torch.bfloat16, torch.float16)
        or cos.shape != sin.shape
        or cos.shape != (rows, 1, width)
        or any(t.dtype != value.dtype or t.device != value.device for t in (cos, sin))
        or cos.stride() != sin.stride()
        or width > dim
        or width % 2
    ):
        raise ValueError("Unsupported fused Realization rotary signature")
    out = torch.empty(value.shape, device=value.device, dtype=value.dtype)
    _rotary_kernel[(triton.cdiv(value.numel(), 256),)](
        value,
        cos,
        sin,
        out,
        value.numel(),
        heads,
        dim,
        width,
        *value.stride(),
        cos.stride(0),
        cos.stride(2),
        256,
        enable_fp_fusion=False,
    )
    return out


@triton.jit(do_not_specialize=["count", "chunks"])
def _new_kv_finite(
    storage_ptr,
    slots_ptr,
    partial_ptr,
    count,
    row_width: tl.constexpr,
    side_size: tl.constexpr,
    slot_stride: tl.constexpr,
    chunks,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    side = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + (i // row_width) * slot_stride, i < count, 0)
    valid_slot = (slot >= 0) & (slot < side_size // row_width)
    x = tl.load(storage_ptr + side * side_size + slot * row_width + i % row_width, (i < count) & valid_slot, 0).to(
        tl.float32
    )
    finite = (tl.abs(x) < float("inf")) & ((i >= count) | valid_slot)
    tl.store(partial_ptr + side * chunks + tl.program_id(0), tl.sum((~finite).to(tl.int32), 0) == 0)


def new_kv_finite(storage: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Check all layers and K/V, restricted to the transaction's exact slots."""
    if (
        storage.device.type != "cuda"
        or not storage.is_contiguous()
        or storage.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return torch.stack(
            [torch.isfinite(side.flatten(0, 1).index_select(0, slots)).all() for layer in storage for side in layer]
        ).all()
    if (
        storage.ndim != 6
        or storage.shape[1] != 2
        or slots.ndim != 1
        or slots.dtype != torch.long
        or slots.device != storage.device
    ):
        raise ValueError("Invalid Realization finite-check storage/slots")
    count = slots.numel() * storage.shape[-2] * storage.shape[-1]
    if not count:
        return torch.ones((), dtype=torch.bool, device=storage.device)
    chunks, sides = triton.cdiv(count, 2048), storage.shape[0] * 2
    partial = torch.empty((sides, chunks), dtype=torch.bool, device=storage.device)
    _new_kv_finite[(chunks, sides)](
        storage,
        slots,
        partial,
        count,
        storage.shape[-2] * storage.shape[-1],
        storage[0, 0].numel(),
        slots.stride(0),
        chunks,
        2048,
    )
    return partial.all()


@triton.jit
def _indexed_pointwise_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    indices_ptr,
    output_ptr,
    width: tl.constexpr,
    a0: tl.constexpr,
    a1: tl.constexpr,
    b0: tl.constexpr,
    b1: tl.constexpr,
    c0: tl.constexpr,
    c1: tl.constexpr,
    is_modulate: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    idx = tl.load(indices_ptr + row)
    a = tl.load(a_ptr + row * a0 + col * a1, col < width, 0).to(tl.float32)
    b = tl.load(b_ptr + idx * b0 + col * b1, col < width, 0).to(tl.float32)
    c = tl.load(c_ptr + (idx if is_modulate else row) * c0 + col * c1, col < width, 0).to(tl.float32)
    if is_modulate:
        b = (1.0 + b).to(output_ptr.dtype.element_ty).to(tl.float32)
        out = (a * b).to(output_ptr.dtype.element_ty).to(tl.float32) + c
    else:
        out = a + (c * b).to(output_ptr.dtype.element_ty).to(tl.float32)
    tl.store(output_ptr + row * width + col, out, col < width)


def _launch_pointwise(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, indices: torch.Tensor, *, is_modulate: bool
) -> torch.Tensor | None:
    if not (
        a.device.type == "cuda"
        and a.dtype in (torch.bfloat16, torch.float16)
        and a.ndim == 2
        and indices.ndim == 1
        and indices.is_contiguous()
        and indices.numel() == a.shape[0]
        and indices.dtype == torch.long
        and indices.device == a.device
        and all(
            t.ndim == 2 and t.shape[1] == a.shape[1] and t.device == a.device and t.dtype == a.dtype for t in (b, c)
        )
        and (is_modulate or c.shape == a.shape)
    ):
        return None
    out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    _indexed_pointwise_kernel[(a.shape[0], triton.cdiv(a.shape[1], 1024))](
        a,
        b,
        c,
        indices,
        out,
        a.shape[1],
        *a.stride(),
        *b.stride(),
        *c.stride(),
        is_modulate,
        1024,
        enable_fp_fusion=False,
    )
    return out


def modulate(value: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Preserve eager low-precision rounding after 1+scale and multiply."""
    out = _launch_pointwise(value, scale, shift, indices, is_modulate=True)
    return value * (1 + scale[indices]) + shift[indices] if out is None else out


def gated_residual(
    hidden: torch.Tensor, gate: torch.Tensor, value: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Preserve eager gate-product rounding before residual addition."""
    out = _launch_pointwise(hidden, gate, value, indices, is_modulate=False)
    return hidden + gate[indices] * value if out is None else out


def lora_epilogue(base: torch.Tensor, delta: torch.Tensor, scale: float, *, inplace: bool = False) -> torch.Tensor:
    """Keep PEFT's FP32 scale/add, then cast once to the base output dtype."""
    return (base.float() + delta * scale).to(base.dtype)


def packed_lora_epilogue(base: torch.Tensor, deltas: tuple[torch.Tensor, ...], scale: float) -> torch.Tensor:
    """Pack native unequal Q/K/V projections with FP32 multiply/add and one cast."""
    return (base.float() + torch.cat(deltas, dim=-1) * scale).to(base.dtype)
