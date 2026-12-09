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


@triton.jit
def _rms_scale(
    X,
    SCALE,
    SELECTOR,
    RESIDUAL,
    OUT,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    SELECT: tl.constexpr,
    ADD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    valid = lanes < WIDTH
    values = tl.load(X + row * WIDTH + lanes, valid, other=0).to(tl.float32)
    mean = tl.sum(values * values, axis=0) / WIDTH
    normalized = values * tl.rsqrt(mean + 1.0e-6)
    index = tl.load(SELECTOR + row).to(tl.int64) if SELECT else 0
    scale = tl.load(SCALE + index * WIDTH + lanes, valid, other=0)
    delta = (normalized * scale).to(X.dtype.element_ty, fp_downcast_rounding="rtne")
    if ADD:
        residual = tl.load(RESIDUAL + row * WIDTH + lanes, valid, other=0).to(tl.float32)
        delta = (residual + delta.to(tl.float32)).to(X.dtype.element_ty, fp_downcast_rounding="rtne")
    tl.store(OUT + row * WIDTH + lanes, delta, valid)


def rms_scale(x: Tensor, scale: Tensor, residual: Tensor | None = None, *, selector: Tensor | None = None) -> Tensor:
    """Return ``[residual +] (rms_norm(x.float()) * scale).to(x.dtype)`` over the last dimension.

    *scale* is one FP32 row, or an FP32 table indexed per token by *selector*.
    *x* is BF16 or FP16. The result follows the eager expression up to the
    summation order inside the mean of squares, which moves a small share of
    the values by one step of *x*'s dtype.
    """
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("rms_scale takes BF16 or FP16 activations")
    width = x.shape[-1]
    flat = x.reshape(-1, width)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    rows = flat.shape[0]
    scale = scale.reshape(-1, width).contiguous()
    if scale.dtype != torch.float32 or (selector is None and scale.shape[0] != 1):
        raise ValueError("scale must be one FP32 row, or an FP32 table with a selector")
    if selector is not None:
        selector = selector.reshape(-1).contiguous()
        if selector.numel() != rows:
            raise ValueError("selector must name one scale row per token")
    if residual is not None:
        if residual.shape != x.shape or residual.dtype != x.dtype:
            raise ValueError("residual must match x")
        residual = residual.reshape(-1, width)
        if not residual.is_contiguous():
            residual = residual.contiguous()
    out = torch.empty((rows, width), device=x.device, dtype=x.dtype)
    if rows:
        with current_omni_platform.device(x.device):
            _rms_scale[(rows,)](
                flat,
                scale,
                selector,
                residual,
                out,
                width,
                triton.next_power_of_2(width),
                selector is not None,
                residual is not None,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out.reshape(x.shape)


@triton.jit
def _swiglu(X, OUT, NUMEL: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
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
