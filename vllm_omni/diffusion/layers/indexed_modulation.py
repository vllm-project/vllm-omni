# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused indexed modulation with FP32 accumulation."""

from __future__ import annotations

import importlib

import torch
from torch.library import Library
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_omni.diffusion import envs
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

# Ascend CANN limits the launch coreDim to uint16.
_MAX_1D_GRID_SIZE = 65535
_GATE_BLOCK_N = 2048
_EAGLE_INDEXED_GATE_SUPPORTED_SOC_PREFIXES = ("ascend910b", "ascend950")
_EAGLE_INDEXED_GATE_MAX_HIDDEN_SIZE = 7168


def _supports_eagle_indexed_gate_norm_modulate(device: torch.device, hidden_size: int) -> bool:
    if not current_omni_platform.is_npu() or not 1 <= hidden_size <= _EAGLE_INDEXED_GATE_MAX_HIDDEN_SIZE:
        return False
    device_name = current_omni_platform.get_device_name(device.index or 0).lower()
    return device_name.startswith(_EAGLE_INDEXED_GATE_SUPPORTED_SOC_PREFIXES)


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
    use_mask: tl.constexpr = True,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    if use_mask:
        mask = columns < hidden_size
        pad = 0.0
    else:
        mask = None
        pad = None
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=pad).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=pad).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=pad).to(tl.float32)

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
    use_mask: tl.constexpr = True,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    if use_mask:
        mask = columns < hidden_size
        pad = 0.0
    else:
        mask = None
        pad = None
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=pad).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=pad).to(tl.float32)
    other = tl.load(other_ptr + row * stride_other_row + columns, mask=mask, other=pad).to(tl.float32)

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
    use_mask: tl.constexpr = True,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    if use_mask:
        mask = columns < hidden_size
        pad = 0.0
    else:
        mask = None
        pad = None
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=pad).to(tl.float32)
    weight = tl.load(weight_ptr + columns, mask=mask, other=pad).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / hidden_size
    # Keep RMSNorm and AdaLN intermediates in FP32 on every architecture.
    # Rounding the normalized value to BF16 before the affine transform
    # changes the fused computation, including values at rounding boundaries.
    normalized = x * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=pad).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=pad).to(tl.float32)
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
    use_mask: tl.constexpr = True,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    if use_mask:
        mask = columns < hidden_size
        pad = 0.0
    else:
        mask = None
        pad = None
    index = tl.load(indices_ptr + row * stride_indices)

    residual = tl.load(residual_ptr + row * stride_residual_row + columns, mask=mask, other=pad).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=pad).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns, mask=mask, other=pad).to(tl.float32)
    # Match the BF16 residual value consumed by the unfused RMSNorm path.
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated, mask=mask)

    weight = tl.load(weight_ptr + columns, mask=mask, other=pad).to(tl.float32)
    variance = tl.sum(updated * updated, axis=0) / hidden_size
    normalized = updated * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=pad).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=pad).to(tl.float32)
    output = normalized * (1.0 + scale) + shift
    tl.store(
        modulated_out_ptr + row * hidden_size + columns,
        output,
        mask=mask,
    )


@triton.jit
def _gated_residual_tile(
    residual_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    columns,
    row,
    index,
    hidden_size: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
):
    """Return the gated residual of ``columns``, rounded to BF16 as the unfused path consumes it."""
    residual = tl.load(residual_ptr + row * stride_residual_row + columns).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns).to(tl.float32)
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated)
    return updated


@triton.jit
def _indexed_affine_tile(
    modulated_out_ptr,
    updated,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    columns,
    row,
    index,
    inv,
    hidden_size: tl.constexpr,
    stride_shift_row,
    stride_scale_row,
):
    """Normalize ``updated`` of ``columns`` and apply the indexed affine."""
    weight = tl.load(weight_ptr + columns).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns).to(tl.float32)
    normalized = updated * inv * weight
    output = normalized * (1.0 + scale) + shift
    tl.store(modulated_out_ptr + row * hidden_size + columns, output)


@triton.jit
def _indexed_gate_rms_norm_scale_shift_npu_kernel(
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
    tile: tl.constexpr,
):
    """Same result as the whole-row kernel for ``hidden_size`` three times ``tile``.

    The whole-row kernel keeps every operand of a row live as fp32 over
    ``next_power_of_2(hidden_size)`` lanes, which spills out of the vector registers on
    Ascend NPU. Here a program still owns one row, but computes the gated residual and
    the affine on ``tile`` columns at a time. The variance is taken over the whole stored
    row with the same reduction as the whole-row kernel, so both kernels return the same
    tensors. The three gated residual tiles stay live from the first pass, so the affine
    needs no second read of the row; the variance still re-reads the stored row. The op
    selects this kernel only on the Ascend parts whose parity was measured, see
    ``_NPU_TILED_VERIFIED_SOC_PREFIXES``.
    """
    row = tl.program_id(0) + row_offset
    index = tl.load(indices_ptr + row * stride_indices)
    c = tl.arange(0, tile)
    updated0 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated1 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    updated2 = _gated_residual_tile(
        residual_out_ptr,
        residual_ptr,
        gate_ptr,
        branch_ptr,
        2 * tile + c,
        row,
        index,
        hidden_size,
        stride_residual_row,
        stride_gate_row,
        stride_branch_row,
    )
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    whole = tl.load(residual_out_ptr + row * hidden_size + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(whole * whole, axis=0) / hidden_size
    inv = tl.rsqrt(variance + eps)
    _indexed_affine_tile(
        modulated_out_ptr,
        updated0,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _indexed_affine_tile(
        modulated_out_ptr,
        updated1,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )
    _indexed_affine_tile(
        modulated_out_ptr,
        updated2,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        2 * tile + c,
        row,
        index,
        inv,
        hidden_size,
        stride_shift_row,
        stride_scale_row,
    )


_NPU_TILED_BLOCK = 1792

_NPU_TILED_VERIFIED_SOC_PREFIXES = ("ascend910_9382",)
_NPU_TILED_SOC_VERIFIED: dict[int, bool] = {}


def _npu_tiled_soc_verified(device: torch.device) -> bool:
    """Whether the tiled kernel's parity with the whole-row kernel was measured on ``device``'s part.

    The part is read once per device and then cached. A read that fails keeps the whole-row
    kernel and is not cached, so a part that becomes readable later is still resolved.
    """
    index = device.index if device.index is not None else torch.npu.current_device()
    verified = _NPU_TILED_SOC_VERIFIED.get(index)
    if verified is not None:
        return verified
    try:
        name = str(torch.npu.get_device_name(index)).lower()
    except Exception:
        return False
    verified = name.startswith(_NPU_TILED_VERIFIED_SOC_PREFIXES)
    _NPU_TILED_SOC_VERIFIED[index] = verified
    logger.info(
        "NPU modulation kernel: part '%s' uses the %s kernel",
        name,
        "tiled" if verified else "whole-row",
    )
    return verified


_NPU_MASKLESS_MAX_HIDDEN_SIZE = 8192
_NPU_MASKLESS_ALIGNMENT = 16
_NPU_MASKLESS_UNSUPPORTED_KEYS: set[tuple[str, int, str, torch.dtype]] = set()
_TRITON_COMPILE_ERROR_SPECS = (
    ("triton.compiler.errors", "CompilationError"),
    ("triton.compiler.errors", "CompileTimeAssertionFailure"),
    ("triton.runtime.errors", "OutOfResources"),
    ("triton.runtime.errors", "InterpreterError"),
)
_TRITON_RANGE_DIAGNOSTIC_TOKENS = ("arange", "tt.make_range", "make_range")
_TRITON_POW2_DIAGNOSTIC_TOKENS = ("power of 2", "power of two", "power-of-2", "power-of-two")


def _npu_maskless_cache_key(
    kernel: object,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[str, int, str, torch.dtype]:
    kernel_name = getattr(kernel, "__name__", None)
    if not isinstance(kernel_name, str) or not kernel_name:
        kernel_name = type(kernel).__name__
    return (kernel_name, hidden_size, str(device), dtype)


def _is_triton_compile_rejection(exc: BaseException) -> bool:
    """Return True only for Triton compile/resource rejections or known arange range diagnostics."""
    if isinstance(exc, MemoryError):
        return False
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return False
    exc_types: list[type[BaseException]] = []
    for mod_path, cls_name in _TRITON_COMPILE_ERROR_SPECS:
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
        has_range_token = any(token in msg for token in _TRITON_RANGE_DIAGNOSTIC_TOKENS)
        has_pow2_token = any(token in msg for token in _TRITON_POW2_DIAGNOSTIC_TOKENS)
        return has_range_token and has_pow2_token
    return False


def _npu_maskless_enabled(
    kernel: object,
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    *tensors: torch.Tensor,
) -> bool:
    """Return whether opt-in maskless Triton modulation should run on Ascend NPU.

    Triton-Ascend supports non-power-of-two 16-aligned ``tl.arange(0, hidden_size)`` widths
    (up to 8192 elements), eliminating ``columns < hidden_size`` predicate masks and power-of-two
    padding waste on contiguous rows. If a Triton build rejects a specialization at chunk-0
    compile time, ``_try_launch_npu_maskless`` records its ``(kernel, hidden_size, device, dtype)``
    key in ``_NPU_MASKLESS_UNSUPPORTED_KEYS`` so subsequent calls for that specialization bypass
    directly to the default masked kernel.
    """
    if device.type != "npu":
        return False
    if not envs.VLLM_OMNI_NPU_MOD_MASKLESS:
        return False
    if hidden_size <= 0 or hidden_size > _NPU_MASKLESS_MAX_HIDDEN_SIZE or hidden_size % _NPU_MASKLESS_ALIGNMENT != 0:
        return False
    if _npu_maskless_cache_key(kernel, hidden_size, device, dtype) in _NPU_MASKLESS_UNSUPPORTED_KEYS:
        return False
    return all(t.stride(-1) == 1 for t in tensors)


def _launch_single_chunk(kernel, chunk_rows: int, row_offset: int, *args, **kwargs) -> None:
    kernel[(chunk_rows,)](*args, row_offset, **kwargs)


def _try_launch_npu_maskless(
    kernel,
    rows: int,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
    *args,
    **kwargs,
) -> bool:
    """Launch a maskless NPU kernel, falling back to the default kernel only on chunk-0 compile rejection.

    Chunk 0 executes under the narrow ``_is_triton_compile_rejection`` guard before any rows are
    modified. Subsequent chunks (``chunk_idx >= 1``) execute unguarded so in-place ops such as
    ``indexed_scale_shift_`` never re-run chunk 0 on a mid-op runtime error.
    """
    chunks = _iter_row_chunks(rows)
    first = next(chunks, None)
    if first is None:
        return True
    row_offset, chunk_rows = first
    launch_kwargs = {"block_n": hidden_size, "use_mask": False, **kwargs}
    try:
        _launch_single_chunk(kernel, chunk_rows, row_offset, *args, **launch_kwargs)
    except Exception as exc:
        if not _is_triton_compile_rejection(exc):
            raise
        cache_key = _npu_maskless_cache_key(kernel, hidden_size, device, dtype)
        _NPU_MASKLESS_UNSUPPORTED_KEYS.add(cache_key)
        logger.warning(
            "Maskless NPU Triton modulation kernel %s rejected hidden_size=%d on %s (%s): %s; "
            "falling back to masked kernel for this specialization.",
            cache_key[0],
            hidden_size,
            cache_key[2],
            dtype,
            exc,
        )
        return False
    for row_offset, chunk_rows in chunks:
        _launch_single_chunk(kernel, chunk_rows, row_offset, *args, **launch_kwargs)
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
    if x.device.type == "mps":
        gain = 1.0 + scale.float()
        rows_per_chunk = 4096
        for start in range(0, x.shape[0], rows_per_chunk):
            row_slice = slice(start, start + rows_per_chunk)
            target = x[row_slice]
            chunk_indices = indices[row_slice]
            bias = shift.index_select(0, chunk_indices)
            torch.addcmul(bias, target, gain.index_select(0, chunk_indices), out=target)
        return x
    rows, hidden_size = x.shape
    if rows == 0:
        return x
    args = (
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
    )
    if _npu_maskless_enabled(
        _indexed_scale_shift_kernel, x.device, x.dtype, hidden_size, x, shift, scale
    ) and _try_launch_npu_maskless(
        _indexed_scale_shift_kernel,
        rows,
        hidden_size,
        x.device,
        x.dtype,
        *args,
        num_warps=8,
    ):
        return x
    _launch_row_chunks(
        _indexed_scale_shift_kernel,
        rows,
        x.device.type,
        *args,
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
    if x.device.type == "mps":
        return torch.addcmul(x, gate.index_select(0, indices), other).to(x.dtype)

    rows, hidden_size = x.shape
    if rows == 0:
        return torch.empty_like(x)

    if current_omni_platform.is_npu():
        try:
            from mindiesd.layers.index_modulation import indexed_gate as mindiesd_indexed_gate
        except ImportError:
            pass
        else:
            return mindiesd_indexed_gate(x, gate, other, indices)

    output = torch.empty_like(x)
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
    args = (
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
    )
    if _npu_maskless_enabled(
        _indexed_gate_kernel, x.device, x.dtype, hidden_size, output, x, gate, other
    ) and _try_launch_npu_maskless(
        _indexed_gate_kernel,
        rows,
        hidden_size,
        x.device,
        x.dtype,
        *args,
        num_warps=8,
    ):
        return output
    _launch_row_chunks(
        _indexed_gate_kernel,
        rows,
        x.device.type,
        *args,
        block_n=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    return output


def _torch_rms_norm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    normalized = x.float()
    variance = normalized.pow(2).mean(-1, keepdim=True)
    normalized = normalized * torch.rsqrt(variance + eps)
    normalized = weight.float() * normalized
    if x.device.type == "mps":
        gain = (1.0 + scale.float()).index_select(0, indices)
        bias = shift.float().index_select(0, indices)
        return bias.addcmul_(normalized, gain).to(x.dtype)

    normalized = normalized.to(x.dtype)
    return (normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype)


def _rms_norm_indexed_scale_shift_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse RMSNorm with an indexed affine transform."""
    if x.device.type in ("cpu", "mps"):
        return _torch_rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)
    if current_omni_platform.is_npu():
        if x.shape[0] == 0:
            return torch.empty_like(x)
        try:
            from mindiesd.layers.index_modulation import rms_norm_indexed_scale_shift as mindiesd_rms_norm
        except ImportError:
            pass
        else:
            return mindiesd_rms_norm(x, weight, shift, scale, indices, eps)
    output = torch.empty_like(x)
    rows, hidden_size = x.shape
    if rows:
        args = (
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
        )
        if _npu_maskless_enabled(
            _rms_norm_indexed_scale_shift_kernel, x.device, x.dtype, hidden_size, output, x, weight, shift, scale
        ) and _try_launch_npu_maskless(
            _rms_norm_indexed_scale_shift_kernel,
            rows,
            hidden_size,
            x.device,
            x.dtype,
            *args,
            num_warps=8,
        ):
            return output
        _launch_row_chunks(
            _rms_norm_indexed_scale_shift_kernel,
            rows,
            x.device.type,
            *args,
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
    if residual.device.type in ("cpu", "mps"):
        residual_out = _indexed_gate_impl(residual, gate, branch, indices)
        modulated_out = _torch_rms_norm_indexed_scale_shift(residual_out, weight, shift, scale, indices, eps)
        return residual_out, modulated_out
    rows, hidden_size = residual.shape
    if _supports_eagle_indexed_gate_norm_modulate(residual.device, hidden_size):
        if rows == 0:
            return torch.empty_like(residual), torch.empty_like(residual)
        try:
            from mindiesd.fused_ops import eagle_indexed_gate_norm_modulate
        except ImportError:
            pass
        else:
            return eagle_indexed_gate_norm_modulate(
                residual,
                gate,
                branch,
                shift,
                scale,
                indices,
                weight=weight,
                norm_type=0,
                epsilon=eps,
            )
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    args = (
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
    )
    if rows:
        if (
            hidden_size == 3 * _NPU_TILED_BLOCK
            and residual.device.type == "npu"
            and residual.dtype == torch.bfloat16
            and _npu_tiled_soc_verified(residual.device)
        ):
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_npu_kernel,
                rows,
                residual.device.type,
                *args,
                block_n=triton.next_power_of_2(hidden_size),
                tile=_NPU_TILED_BLOCK,
                num_warps=4,
                num_stages=1,
            )
        elif _npu_maskless_enabled(
            _indexed_gate_rms_norm_scale_shift_kernel,
            residual.device,
            residual.dtype,
            hidden_size,
            residual_out,
            modulated_out,
            residual,
            gate,
            branch,
            weight,
            shift,
            scale,
        ) and _try_launch_npu_maskless(
            _indexed_gate_rms_norm_scale_shift_kernel,
            rows,
            hidden_size,
            residual.device,
            residual.dtype,
            *args,
            num_warps=8,
        ):
            return residual_out, modulated_out
        else:
            _launch_row_chunks(
                _indexed_gate_rms_norm_scale_shift_kernel,
                rows,
                residual.device.type,
                *args,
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
    if x.device.type in ("cpu", "mps"):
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
    if x.device.type in ("cpu", "mps"):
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
    if residual.device.type in ("cpu", "mps"):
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
