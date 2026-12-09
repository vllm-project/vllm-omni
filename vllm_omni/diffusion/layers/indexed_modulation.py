# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused indexed modulation with FP32 accumulation."""

from __future__ import annotations

import importlib
import os

import torch
from torch.library import Library
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# Ascend CANN limits the launch coreDim to uint16.
_MAX_1D_GRID_SIZE = 65535
_GATE_BLOCK_N = 2048


def _iter_row_chunks(rows: int):
    for row_offset in range(0, rows, _MAX_1D_GRID_SIZE):
        yield row_offset, min(rows - row_offset, _MAX_1D_GRID_SIZE)


def _launch_row_chunks(kernel, rows: int, device_type: str, *args, **kwargs) -> None:
    if device_type != "npu":
        kernel[(rows,)](*args, 0, **kwargs)
        return
    for row_offset, chunk_rows in _iter_row_chunks(rows):
        kernel[(chunk_rows,)](*args, row_offset, **kwargs)


@triton.jit
def _indexed_scale_shift_kernel(
    output_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)

    tl.store(
        output_ptr + row * stride_x_row + columns,
        x * (1.0 + scale) + shift,
        mask=mask,
    )


@triton.jit
def _indexed_gate_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    other = tl.load(other_ptr + row * stride_other_row + columns, mask=mask, other=0.0).to(tl.float32)

    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + gate * other,
        mask=mask,
    )


@triton.jit
def _indexed_gate_column_tiled_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    block_n: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * block_n + tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    other = tl.load(other_ptr + row * stride_other_row + columns, mask=mask, other=0.0).to(tl.float32)

    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + gate * other,
        mask=mask,
    )


@triton.jit
def _rms_norm_indexed_scale_shift_kernel(
    output_ptr,
    x_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / hidden_size
    # Keep RMSNorm and AdaLN intermediates in FP32 on every architecture.
    # Rounding the normalized value to BF16 before the affine transform
    # changes the fused computation, including values at rounding boundaries.
    normalized = x * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)
    output = normalized * (1.0 + scale) + shift
    tl.store(
        output_ptr + row * hidden_size + columns,
        output,
        mask=mask,
    )


@triton.jit
def _indexed_gate_rms_norm_scale_shift_kernel(
    residual_out_ptr,
    modulated_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    residual = tl.load(residual_ptr + row * stride_residual_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns, mask=mask, other=0.0).to(tl.float32)
    # Match the BF16 residual value consumed by the unfused RMSNorm path.
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated, mask=mask)

    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(updated * updated, axis=0) / hidden_size
    normalized = updated * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)
    output = normalized * (1.0 + scale) + shift
    tl.store(
        modulated_out_ptr + row * hidden_size + columns,
        output,
        mask=mask,
    )


@triton.jit
def _indexed_scale_shift_maskless_kernel(
    output_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    stride_out_row,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    hidden_size: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    col = tl.arange(0, hidden_size)
    idx = tl.load(indices_ptr + row * stride_indices).to(tl.int32)
    x = tl.load(x_ptr + row * stride_x_row + col).to(tl.float32)
    shift = tl.load(shift_ptr + idx * stride_shift_row + col).to(tl.float32)
    scale = tl.load(scale_ptr + idx * stride_scale_row + col).to(tl.float32)
    tl.store(output_ptr + row * stride_out_row + col, x * (1.0 + scale) + shift)


@triton.jit
def _indexed_gate_maskless_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    stride_out_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    row_offset,
    hidden_size: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    col = tl.arange(0, hidden_size)
    idx = tl.load(indices_ptr + row * stride_indices).to(tl.int32)
    x = tl.load(x_ptr + row * stride_x_row + col).to(tl.float32)
    gate = tl.load(gate_ptr + idx * stride_gate_row + col).to(tl.float32)
    other = tl.load(other_ptr + row * stride_other_row + col).to(tl.float32)
    tl.store(output_ptr + row * stride_out_row + col, x + gate * other)


@triton.jit
def _rms_norm_indexed_scale_shift_maskless_kernel(
    output_ptr,
    x_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    stride_out_row,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    col = tl.arange(0, hidden_size)
    idx = tl.load(indices_ptr + row * stride_indices).to(tl.int32)
    x = tl.load(x_ptr + row * stride_x_row + col).to(tl.float32)
    weight = tl.load(weight_ptr + col).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / hidden_size
    normalized = x * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + idx * stride_shift_row + col).to(tl.float32)
    scale = tl.load(scale_ptr + idx * stride_scale_row + col).to(tl.float32)
    tl.store(output_ptr + row * stride_out_row + col, normalized * (1.0 + scale) + shift)


@triton.jit
def _indexed_gate_rms_norm_scale_shift_maskless_kernel(
    residual_out_ptr,
    modulated_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    stride_res_out_row,
    stride_mod_out_row,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    col = tl.arange(0, hidden_size)
    idx = tl.load(indices_ptr + row * stride_indices).to(tl.int32)
    residual = tl.load(residual_ptr + row * stride_residual_row + col).to(tl.float32)
    gate = tl.load(gate_ptr + idx * stride_gate_row + col).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + col).to(tl.float32)
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * stride_res_out_row + col, updated)
    weight = tl.load(weight_ptr + col).to(tl.float32)
    variance = tl.sum(updated * updated, axis=0) / hidden_size
    normalized = updated * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + idx * stride_shift_row + col).to(tl.float32)
    scale = tl.load(scale_ptr + idx * stride_scale_row + col).to(tl.float32)
    tl.store(modulated_out_ptr + row * stride_mod_out_row + col, normalized * (1.0 + scale) + shift)


_NPU_MASKLESS_UNSUPPORTED_SIZES: set[int] = set()


def _is_triton_compile_rejection(exc: BaseException) -> bool:
    """Return True only for expected Triton compile or specialization rejections."""
    if isinstance(exc, MemoryError):
        return False
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return False
    exc_types: list[type[BaseException]] = []
    for mod_path, cls_name in (
        ("triton.compiler.errors", "CompilationError"),
        ("triton.runtime.errors", "OutOfResources"),
        ("triton.runtime.errors", "InterpreterError"),
    ):
        try:
            mod = importlib.import_module(mod_path)
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                exc_types.append(cls)
        except Exception:
            pass
    if exc_types and isinstance(exc, tuple(exc_types)):
        return True
    if isinstance(exc, (ValueError, TypeError, RuntimeError)):
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "power of 2",
                "power of two",
                "pow2",
                "arange",
                "triton",
                "compile",
                "mlir",
            )
        )
    return False


def _npu_maskless_enabled(device_type: str, hidden_size: int, *tensors: torch.Tensor) -> bool:
    """Enable maskless vectorized Triton modulation on Ascend NPU when hidden_size is 16-aligned.

    Triton-Ascend natively supports non-power-of-two 16-aligned ``tl.arange(0, hidden_size)``
    widths (verified bit-exact on Ascend A3 for 3072, 3584, 4096, and 5376). If a Triton build
    rejects a non-power-of-two width at compile time, ``_try_launch_npu_maskless`` records it in
    ``_NPU_MASKLESS_UNSUPPORTED_SIZES`` so subsequent calls bypass directly to the masked kernel.
    """
    if device_type != "npu":
        return False
    if os.getenv("VLLM_OMNI_NPU_MOD_MASKLESS", "1") == "0":
        return False
    if hidden_size <= 0 or hidden_size > 8192 or hidden_size % 16 != 0:
        return False
    if hidden_size in _NPU_MASKLESS_UNSUPPORTED_SIZES:
        return False
    return all(t.stride(-1) == 1 for t in tensors)


def _launch_single_chunk(kernel, chunk_rows: int, row_offset: int, *args, **kwargs) -> None:
    kernel[(chunk_rows,)](*args, row_offset, **kwargs)


def _try_launch_npu_maskless(
    kernel,
    rows: int,
    hidden_size: int,
    *args,
    **kwargs,
) -> bool:
    """Launch a maskless NPU kernel, falling back to the masked kernel only on chunk-0 compile rejection.

    Chunk 0 executes under the narrow ``_is_triton_compile_rejection`` guard before any rows are
    modified. Subsequent chunks (``chunk_idx >= 1``) execute unguarded so in-place ops such as
    ``indexed_scale_shift_`` never re-run chunk 0 on a mid-op runtime error.
    """
    chunks = _iter_row_chunks(rows)
    first = next(chunks, None)
    if first is None:
        return True
    row_offset, chunk_rows = first
    try:
        _launch_single_chunk(kernel, chunk_rows, row_offset, *args, hidden_size=hidden_size, **kwargs)
    except Exception as exc:
        if not _is_triton_compile_rejection(exc):
            raise
        _NPU_MASKLESS_UNSUPPORTED_SIZES.add(hidden_size)
        logger.warning(
            "Maskless NPU Triton modulation kernel rejected hidden_size=%d (%s); "
            "falling back to masked kernel for this width.",
            hidden_size,
            exc,
        )
        return False
    for row_offset, chunk_rows in chunks:
        _launch_single_chunk(kernel, chunk_rows, row_offset, *args, hidden_size=hidden_size, **kwargs)
    return True


def indexed_scale_shift_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Apply indexed scale/shift in-place to a disposable contiguous input."""
    if x.is_cpu:
        x.copy_((x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype))
        return x
    rows, hidden_size = x.shape
    if rows == 0:
        return x
    if _npu_maskless_enabled(x.device.type, hidden_size, x, shift, scale) and _try_launch_npu_maskless(
        _indexed_scale_shift_maskless_kernel,
        rows,
        hidden_size,
        x,
        x,
        shift,
        scale,
        indices,
        x.stride(0),
        x.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
    ):
        return x
    _launch_row_chunks(
        _indexed_scale_shift_kernel,
        rows,
        x.device.type,
        x,
        x,
        shift,
        scale,
        indices,
        hidden_size,
        x.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    return x


def _indexed_gate_impl(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Return ``x + gate[indices] * other`` without indexed temporaries."""
    if x.is_cpu:
        return (x + gate.index_select(0, indices) * other).to(x.dtype)
    output = torch.empty_like(x)
    rows, hidden_size = x.shape
    if rows == 0:
        return output
    # Measured and checked bit-identical on NVIDIA only; ROCm keeps the row kernel.
    if x.device.type == "cuda" and torch.version.hip is None:
        _indexed_gate_column_tiled_kernel[(rows, triton.cdiv(hidden_size, _GATE_BLOCK_N))](
            output,
            x,
            gate,
            other,
            indices,
            hidden_size,
            output.stride(0),
            x.stride(0),
            gate.stride(0),
            other.stride(0),
            indices.stride(0),
            block_n=_GATE_BLOCK_N,
            num_warps=4,
        )
        return output
    if _npu_maskless_enabled(x.device.type, hidden_size, output, x, gate, other) and _try_launch_npu_maskless(
        _indexed_gate_maskless_kernel,
        rows,
        hidden_size,
        output,
        x,
        gate,
        other,
        indices,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
    ):
        return output
    _launch_row_chunks(
        _indexed_gate_kernel,
        rows,
        x.device.type,
        output,
        x,
        gate,
        other,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    return output


def _rms_norm_indexed_scale_shift_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse RMSNorm with an indexed affine transform."""
    if x.is_cpu:
        input_dtype = x.dtype
        normalized = x.float()
        variance = normalized.pow(2).mean(-1, keepdim=True)
        normalized = normalized * torch.rsqrt(variance + eps)
        normalized = (weight.float() * normalized).to(input_dtype)
        return (normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(input_dtype)
    output = torch.empty_like(x)
    rows, hidden_size = x.shape
    if (
        rows
        and _npu_maskless_enabled(x.device.type, hidden_size, output, x, weight, shift, scale)
        and _try_launch_npu_maskless(
            _rms_norm_indexed_scale_shift_maskless_kernel,
            rows,
            hidden_size,
            output,
            x,
            weight,
            shift,
            scale,
            indices,
            output.stride(0),
            x.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            eps=eps,
        )
    ):
        return output
    if rows:
        _launch_row_chunks(
            _rms_norm_indexed_scale_shift_kernel,
            rows,
            x.device.type,
            output,
            x,
            weight,
            shift,
            scale,
            indices,
            hidden_size,
            eps,
            x.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            block_n=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return output


def _indexed_gate_rms_norm_scale_shift_impl(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse gated residual, the following RMSNorm, and AdaLN affine."""
    if residual.is_cpu:
        input_dtype = residual.dtype
        residual_out = (residual + gate.index_select(0, indices) * branch).to(input_dtype)
        normalized = residual_out.float()
        variance = normalized.pow(2).mean(-1, keepdim=True)
        normalized = normalized * torch.rsqrt(variance + eps)
        normalized = (weight.float() * normalized).to(input_dtype)
        modulated_out = (normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(
            input_dtype
        )
        return residual_out, modulated_out
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    rows, hidden_size = residual.shape
    if (
        rows
        and _npu_maskless_enabled(
            residual.device.type, hidden_size, residual_out, modulated_out, residual, gate, branch, weight, shift, scale
        )
        and _try_launch_npu_maskless(
            _indexed_gate_rms_norm_scale_shift_maskless_kernel,
            rows,
            hidden_size,
            residual_out,
            modulated_out,
            residual,
            gate,
            branch,
            weight,
            shift,
            scale,
            indices,
            residual_out.stride(0),
            modulated_out.stride(0),
            residual.stride(0),
            gate.stride(0),
            branch.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            eps=eps,
        )
    ):
        return residual_out, modulated_out
    if rows:
        _launch_row_chunks(
            _indexed_gate_rms_norm_scale_shift_kernel,
            rows,
            residual.device.type,
            residual_out,
            modulated_out,
            residual,
            gate,
            branch,
            weight,
            shift,
            scale,
            indices,
            hidden_size,
            eps,
            residual.stride(0),
            gate.stride(0),
            branch.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            block_n=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return residual_out, modulated_out


def _indexed_gate_fake(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(x)


def _rms_norm_indexed_scale_shift_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(x)


def _indexed_gate_rms_norm_scale_shift_fake(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(residual), torch.empty_like(residual)


_OP_LIB = Library("vllm_omni", "FRAGMENT")
for _name, _impl, _fake in (
    ("indexed_gate", _indexed_gate_impl, _indexed_gate_fake),
    ("rms_norm_indexed_scale_shift", _rms_norm_indexed_scale_shift_impl, _rms_norm_indexed_scale_shift_fake),
    (
        "indexed_gate_rms_norm_scale_shift",
        _indexed_gate_rms_norm_scale_shift_impl,
        _indexed_gate_rms_norm_scale_shift_fake,
    ),
):
    if not hasattr(torch.ops.vllm_omni, _name):
        direct_register_custom_op(
            op_name=_name,
            op_func=_impl,
            fake_impl=_fake,
            mutates_args=[],
            target_lib=_OP_LIB,
        )


def indexed_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Return ``x + gate[indices] * other`` without indexed temporaries."""
    if x.is_cpu:
        return _indexed_gate_impl(x, gate, other, indices)
    return torch.ops.vllm_omni.indexed_gate(x, gate, other, indices)


def rms_norm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse RMSNorm with an indexed affine transform."""
    if x.is_cpu:
        return _rms_norm_indexed_scale_shift_impl(x, weight, shift, scale, indices, eps)
    return torch.ops.vllm_omni.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)


def indexed_gate_rms_norm_scale_shift(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse gated residual, the following RMSNorm, and AdaLN affine."""
    if residual.is_cpu:
        return _indexed_gate_rms_norm_scale_shift_impl(residual, gate, branch, weight, shift, scale, indices, eps)
    return torch.ops.vllm_omni.indexed_gate_rms_norm_scale_shift(
        residual, gate, branch, weight, shift, scale, indices, eps
    )


__all__ = [
    "indexed_gate",
    "indexed_gate_rms_norm_scale_shift",
    "indexed_scale_shift_",
    "rms_norm_indexed_scale_shift",
]
