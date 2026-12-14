# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Single-launch forms of elementwise expressions in the Vidu S3 blocks."""

from __future__ import annotations

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform

from ..utils import is_gpu_tensor


@triton.jit
def _pro_rms_norm_kernel(
    X,
    SCALE,
    RES,
    OUT,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_RES: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    vals = tl.load(X + row * WIDTH + cols, mask, other=0).to(tl.float32)
    var = tl.sum(vals * vals, axis=0) / WIDTH + EPS
    norm_vals = (vals * libdevice.rsqrt(var)).to(OUT.dtype.element_ty, fp_downcast_rounding="rtne")
    if HAS_SCALE:
        scale_vals = tl.load(SCALE + cols, mask, other=0).to(OUT.dtype.element_ty)
        norm_vals = (norm_vals.to(tl.float32) * scale_vals.to(tl.float32)).to(
            OUT.dtype.element_ty, fp_downcast_rounding="rtne"
        )
    if HAS_RES:
        res_vals = tl.load(RES + row * WIDTH + cols, mask, other=0)
        out_vals = (res_vals.to(tl.float32) + norm_vals.to(tl.float32)).to(
            OUT.dtype.element_ty, fp_downcast_rounding="rtne"
        )
    else:
        out_vals = norm_vals
    tl.store(OUT + row * WIDTH + cols, out_vals, mask)


def _pro_rms_norm_impl(x: Tensor, scale: Tensor | None, residual: Tensor | None, eps: float = 1e-6) -> Tensor:
    width = x.shape[-1]
    if scale is not None and (scale.shape != (width,) or scale.device != x.device):
        raise ValueError(f"Expected scale shape ({width},) on {x.device}, got {tuple(scale.shape)} on {scale.device}")
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype or residual.device != x.device):
        raise ValueError("Residual must match x shape, dtype and device")
    if x.device.type == "npu" or not is_gpu_tensor(x):
        fp32 = x.float()
        norm = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
        if scale is not None:
            norm = norm * scale.to(x.dtype)
        return norm if residual is None else residual + norm
    flat = x.reshape(-1, width)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    rows = flat.shape[0]
    if scale is not None:
        if scale.dtype != x.dtype:
            scale = scale.to(x.dtype)
        if not scale.is_contiguous():
            scale = scale.contiguous()
    res_flat = flat
    if residual is not None:
        res_flat = residual.reshape(-1, width)
        if not res_flat.is_contiguous():
            res_flat = res_flat.contiguous()
    out = torch.empty_like(flat)
    if rows:
        block = max(16, triton.next_power_of_2(width))
        warps = 8 if block >= 4096 else (4 if block >= 512 else 2)
        with current_omni_platform.device(x.device):
            _pro_rms_norm_kernel[(rows,)](
                flat,
                scale if scale is not None else flat,
                res_flat,
                out,
                width,
                block,
                scale is not None,
                residual is not None,
                eps,
                num_warps=warps,
                enable_fp_fusion=False,
            )
    return out.reshape(x.shape)


def pro_rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """Pro RMSNorm: normalize in FP32, cast to x.dtype, then multiply BF16/activation-dtype gain."""
    return _pro_rms_norm_impl(x, weight, None, eps)


def pro_rms_norm_mul(x: Tensor, scale: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute ``pro_rms_norm(x) * scale`` in a single pass."""
    return _pro_rms_norm_impl(x, scale, None, eps)


def pro_add_rms_norm_mul(residual: Tensor, x: Tensor, scale: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute ``residual + pro_rms_norm(x) * scale`` in a single pass."""
    return _pro_rms_norm_impl(x, scale, residual, eps)


@triton.jit
def _swiglu(X, OUT, NUMEL, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < NUMEL
    row = offsets // WIDTH
    column = offsets - row * WIDTH
    gate = tl.load(X + row * (2 * WIDTH) + column, valid, other=0).to(tl.float32)
    up = tl.load(X + row * (2 * WIDTH) + WIDTH + column, valid, other=0).to(tl.float32)
    hidden = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    tl.store(OUT + offsets, (hidden * up).to(OUT.dtype.element_ty, fp_downcast_rounding="rtne"), valid)


def swiglu(x: Tensor) -> Tensor:
    """Return ``silu(gate) * up`` for ``x = [gate | up]`` on the last dimension, in ``x``'s dtype.

    Bit-identical to ``(F.silu(gate.float()) * up.float()).to(x.dtype)`` on CUDA:
    torch computes SiLU as ``x / (1 + exp(-x))`` and the kernel keeps that form
    with a correctly rounded division.
    """
    flat = x.reshape(-1, x.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    rows, width = flat.shape[0], flat.shape[1] // 2
    out = torch.empty((rows, width), device=x.device, dtype=x.dtype)
    if rows:
        with current_omni_platform.device(x.device):
            _swiglu[(triton.cdiv(rows * width, 1024),)](
                flat, out, rows * width, width, 1024, num_warps=4, enable_fp_fusion=False
            )
    return out.reshape(*x.shape[:-1], width)
