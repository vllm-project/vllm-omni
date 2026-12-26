# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused indexed modulation with FP32 accumulation."""

from __future__ import annotations

from functools import cache

import torch
from torch import nn
from torch.library import Library
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

# Ascend CANN limits the launch coreDim to uint16.
_MAX_1D_GRID_SIZE = 65535
_GATE_BLOCK_N = 2048
_EAGLE_INDEXED_GATE_SUPPORTED_SOC_PREFIXES = ("ascend910b", "ascend950")
_EAGLE_INDEXED_GATE_MAX_HIDDEN_SIZE = 7168
_MINDIESD_INDEXED_ADALN_MIN_TABLE_ELEMENTS = 1024
_MINDIESD_INDEXED_ADALN_MAX_TABLE_ELEMENTS = 9216
_MINDIESD_INDEXED_ADALN_MAX_HIDDEN_SIZE = 4096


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


@cache
def _mindiesd_indexed_adaln_module():
    try:
        import mindiesd.layers.indexed_adaln as indexed_adaln
    except ImportError:
        return None
    if not hasattr(indexed_adaln, "layernorm_scale_shift_indexed"):
        return None
    return indexed_adaln


def validate_mod_index_range(mod_index: torch.Tensor, table_rows: int) -> None:
    if mod_index.numel() == 0:
        return
    min_index = int(mod_index.min().item())
    max_index = int(mod_index.max().item())
    if min_index < 0 or max_index >= table_rows:
        raise ValueError(f"mod_index values must be in [0, {table_rows}), got min={min_index}, max={max_index}.")


def layernorm_scale_shift_indexed(
    layernorm: nn.LayerNorm,
    x: torch.Tensor,
    scale_table: torch.Tensor,
    shift_table: torch.Tensor,
    mod_index: torch.Tensor,
    *,
    fused: bool = True,
    validate_mod_index: bool = True,
) -> torch.Tensor:
    """Fuse LayerNorm with an indexed AdaLN scale/shift table.

    On NPU, MindIE-SD selects the ``[B, K, C]`` table row inside the LayerNorm
    epilogue, so no ``[B, T, C]`` gather is materialized. Elsewhere (or for
    contracts MindIE-SD rejects) the rows are gathered and applied natively.
    When ``validate_mod_index`` is True, all paths enforce ``0 <= mod_index < K``
    so negative indices are rejected consistently regardless of fusion eligibility.
    """
    if validate_mod_index:
        validate_mod_index_range(mod_index, min(scale_table.shape[1], shift_table.shape[1]))
    if (
        fused
        and x.ndim == 3
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[2] > 0
        and x.device.type == "npu"
        and current_omni_platform.is_npu()
        and isinstance(layernorm, nn.LayerNorm)
        and not layernorm.elementwise_affine
        and len(layernorm.normalized_shape) == 1
        and layernorm.normalized_shape[0] == x.shape[-1]
        and scale_table.ndim == shift_table.ndim == 3
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and scale_table.dtype == x.dtype
        and shift_table.dtype == x.dtype
        and mod_index.dtype == torch.int64
        and scale_table.device == x.device
        and shift_table.device == x.device
        and mod_index.device == x.device
        and scale_table.shape[0] == shift_table.shape[0] == x.shape[0]
        and scale_table.shape[1] == shift_table.shape[1]
        and scale_table.shape[1] > 0
        and scale_table.shape[2] == shift_table.shape[2] == x.shape[2]
        and mod_index.shape == (x.shape[1],)
        and x.is_contiguous()
        and scale_table.is_contiguous()
        and shift_table.is_contiguous()
        and mod_index.is_contiguous()
        and (x.shape[-1] * x.element_size()) % 32 == 0
        and x.shape[-1] <= _MINDIESD_INDEXED_ADALN_MAX_HIDDEN_SIZE
        and (
            _MINDIESD_INDEXED_ADALN_MIN_TABLE_ELEMENTS
            <= scale_table.shape[1] * x.shape[-1]
            <= _MINDIESD_INDEXED_ADALN_MAX_TABLE_ELEMENTS
        )
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    ):
        indexed_adaln = _mindiesd_indexed_adaln_module()
        if indexed_adaln is not None:
            return indexed_adaln.layernorm_scale_shift_indexed(
                layernorm,
                x,
                scale_table,
                shift_table,
                mod_index,
                fused=True,
                validate_mod_index=False,
            )
    scale = scale_table[:, mod_index]
    shift = shift_table[:, mod_index]
    return layernorm(x) * (1 + scale) + shift


__all__ = [
    "indexed_gate",
    "indexed_gate_rms_norm_scale_shift",
    "indexed_scale_shift_",
    "layernorm_scale_shift_indexed",
    "rms_norm_indexed_scale_shift",
    "validate_mod_index_range",
]
