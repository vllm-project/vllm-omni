# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Single-launch forms of elementwise expressions in the Vidu S3 blocks."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform

from ..utils import is_gpu_tensor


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
    if x.device.type == "npu":
        if not x.numel():
            return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
        from vllm_omni.platforms.npu.models import vidu_s3

        return vidu_s3.fused_swiglu(x)
    if not is_gpu_tensor(x):
        gate, up = x.chunk(2, dim=-1)
        return (F.silu(gate.float()) * up.float()).to(x.dtype)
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


@triton.jit
def _refiner_affine_kernel(
    x_ptr,
    scale_ptr,
    residual_ptr,
    selector_ptr,
    out_ptr,
    scale_stride,
    width: tl.constexpr,
    has_residual: tl.constexpr,
    has_selector: tl.constexpr,
    block_w: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, block_w)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask, other=0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / width) + 1.0e-6)
    scale_row = tl.load(selector_ptr + row).to(tl.int64) if has_selector else 0
    s = tl.load(scale_ptr + scale_row * scale_stride + cols, mask, other=0).to(tl.float32)
    delta = (x * inv_rms * s).to(out_ptr.dtype.element_ty)
    if has_residual:
        res = tl.load(residual_ptr + row * width + cols, mask, other=0)
        out = res + delta
    else:
        out = delta
    tl.store(out_ptr + row * width + cols, out, mask)


def backbone_affine(norm, x: Tensor, scale: Tensor, residual: Tensor | None = None) -> Tensor:
    """The backbone rounds the normalized values before applying the scale."""
    if x.device.type == "npu":
        from vllm_omni.platforms.npu.models import vidu_s3

        result = vidu_s3.try_rms_norm_affine(x, scale, residual, round_norm=True)
        if result is not None:
            return result
    delta = norm(x) * scale
    return delta if residual is None else residual + delta


def backbone_affine_pair(norm, x: Tensor, gate: Tensor, residual: Tensor, mlp_scale: Tensor) -> tuple[Tensor, Tensor]:
    """Return the updated residual and the MLP input derived from it."""
    if x.device.type == "npu":
        from vllm_omni.platforms.npu.models import vidu_s3

        result = vidu_s3.try_rms_norm_affine(x, gate, residual, round_norm=True, mlp_scale=mlp_scale)
        if result is not None:
            return result
    updated = residual + norm(x) * gate
    return updated, norm(updated) * mlp_scale


def refiner_affine_pair(x, gate, residual, mlp_scale, *, selector=None, prefer_fused=False):
    """Apply the same token selection to both refiner modulations."""
    if prefer_fused and x.device.type == "npu":
        from vllm_omni.platforms.npu.models import vidu_s3

        result = vidu_s3.try_rms_norm_affine(x, gate, residual, selector=selector, mlp_scale=mlp_scale)
        if result is not None:
            return result
    updated = refiner_affine(x, gate, residual, selector=selector)
    return updated, refiner_affine(updated, mlp_scale, selector=selector)


def refiner_affine(x, scale, residual=None, *, selector=None, prefer_fused=False):
    if prefer_fused and x.device.type == "npu":
        from vllm_omni.platforms.npu.models import vidu_s3

        result = vidu_s3.try_rms_norm_affine(x, scale, residual, selector=selector)
        if result is not None:
            return result

    width = x.shape[-1]
    rows = x.numel() // width if width > 0 else 0
    has_selector = selector is not None
    can_fuse = (
        is_gpu_tensor(x)
        and rows > 0
        and width <= 8192
        and x.is_contiguous()
        and (
            residual is None
            or (
                residual.shape == x.shape
                and residual.dtype == x.dtype
                and residual.is_contiguous()
                and residual.device == x.device
            )
        )
        and scale.device == x.device
        and scale.stride(-1) == 1
        and (
            (not has_selector and scale.numel() == width)
            or (
                has_selector
                and selector.ndim == 1
                and selector.shape[0] == rows
                and selector.is_contiguous()
                and selector.device == x.device
                and scale.numel() == scale.shape[0] * width
            )
        )
    )
    if can_fuse:
        out = torch.empty_like(x)
        block_w = max(32, triton.next_power_of_2(width))
        scale_stride = scale.stride(0) if has_selector else 0
        with current_omni_platform.device(x.device):
            _refiner_affine_kernel[(rows,)](
                x,
                scale,
                residual if residual is not None else x,
                selector if has_selector else x,
                out,
                scale_stride,
                width,
                residual is not None,
                has_selector,
                block_w,
                num_warps=8 if block_w >= 2048 else 4,
                enable_fp_fusion=False,
            )
        return out
    values = x.float()
    if x.device.type == "npu":
        from vllm_omni.platforms.npu.models import vidu_s3

        normalized = vidu_s3.refiner_rms_norm(values)
    else:
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    delta = (normalized * (scale if selector is None else scale[selector])).to(x.dtype)
    return delta if residual is None else residual + delta
