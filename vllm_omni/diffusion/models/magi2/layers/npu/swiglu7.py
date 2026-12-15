# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend SwiGLU7 for the routed, dense, and shared MAGI-2 experts."""

from __future__ import annotations

import os
from functools import cache

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton

from ..native.mh_moe import swiglu7_pair as native_swiglu7_pair


@triton.jit
def _swiglu7_fp32(gate, up):
    gate = gate.to(tl.float32)
    up = up.to(tl.float32)
    # Comparisons preserve NaNs, as do the two torch.clamp calls.
    gate = tl.where(gate > 7.0, 7.0, gate)
    up = tl.where(up < -7.0, -7.0, up)
    up = tl.where(up > 7.0, 7.0, up)
    return gate * tl.sigmoid(1.702 * gate) * (up + 1.0)


@triton.jit
def _swiglu7_pair_kernel(gate_ptr, up_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64) * BLOCK
    for start in range(pid * BLOCK, numel, step):
        offsets = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offsets < numel
        gate = tl.load(gate_ptr + offsets, mask=mask, other=0)
        up = tl.load(up_ptr + offsets, mask=mask, other=0)
        result = _swiglu7_fp32(gate, up)
        tl.store(out_ptr + offsets, result.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu7_interleaved_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64) * BLOCK
    for start in range(pid * BLOCK, numel, step):
        offsets = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offsets < numel
        # The fc1 output stores each gate immediately before its up value.
        gate = tl.load(x_ptr + 2 * offsets, mask=mask, other=0)
        up = tl.load(x_ptr + 2 * offsets + 1, mask=mask, other=0)
        result = _swiglu7_fp32(gate, up)
        tl.store(out_ptr + offsets, result.to(out_ptr.dtype.element_ty), mask=mask)


@cache
def triton_ascend_ready() -> bool:
    if not HAS_TRITON:
        return False
    try:
        return triton.runtime.driver.active.get_current_target().backend in ("npu", "ascend")
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


def is_contiguous_nd(tensor: torch.Tensor) -> bool:
    # torch_npu can report contiguous tensors with blocked physical storage.
    return tensor.is_contiguous() and torch_npu.get_npu_format(tensor) == 2


@cache
def _launch_config() -> tuple[int, int]:
    block = int(os.environ.get("MAGI2_SWIGLU_BLOCK", "1024"))
    max_programs = int(os.environ.get("MAGI2_SWIGLU_PROGRAMS", "512"))
    if block <= 0 or block & (block - 1) or max_programs <= 0:
        raise ValueError("MAGI2_SWIGLU_BLOCK must be a power of two and MAGI2_SWIGLU_PROGRAMS must be positive")
    return block, max_programs


def swiglu7_pair(gate: torch.Tensor, up: torch.Tensor, *, reuse_gate: bool = False) -> torch.Tensor:
    """Run SwiGLU7, optionally reusing a fresh Gate GMM output as scratch."""
    if (
        os.environ.get("MAGI2_FUSED_SWIGLU", "0").lower() in ("0", "false")
        or gate.device.type != "npu"
        or up.device != gate.device
        or gate.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or up.dtype != gate.dtype
        or gate.shape != up.shape
        or gate.numel() == 0
        or torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and (gate.requires_grad or up.requires_grad))
        or not triton_ascend_ready()
        or not is_contiguous_nd(gate)
        or not is_contiguous_nd(up)
    ):
        return native_swiglu7_pair(gate, up)

    output = gate if reuse_gate else torch.empty_like(gate)
    block, max_programs = _launch_config()
    programs = min(triton.cdiv(gate.numel(), block), max_programs)
    _swiglu7_pair_kernel[(programs, 1, 1)](
        gate, up, output, gate.numel(), BLOCK=block, enable_fp_fusion=False
    )
    return output


def try_swiglu7_interleaved(
    x: torch.Tensor,
    alpha: float,
    limit: float,
    out_dtype: torch.dtype | None,
) -> torch.Tensor | None:
    """Activate a packed fc1 projection and write a dense input for fc2."""
    target_dtype = x.dtype if out_dtype is None else out_dtype
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if (
        x.device.type != "npu"
        or x.ndim == 0
        or x.shape[-1] % 2
        or x.numel() == 0
        or x.dtype not in supported_dtypes
        or target_dtype not in supported_dtypes
        or alpha != 1.702
        or limit != 7.0
        or torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and x.requires_grad)
        or not triton_ascend_ready()
        or not is_contiguous_nd(x)
    ):
        return None

    output = x.new_empty((*x.shape[:-1], x.shape[-1] // 2), dtype=target_dtype)
    numel = output.numel()
    block, max_programs = _launch_config()
    programs = min(triton.cdiv(numel, block), max_programs)
    _swiglu7_interleaved_kernel[(programs, 1, 1)](
        x, output, numel, BLOCK=block, enable_fp_fusion=False
    )
    return output
