# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Fuse TurboVAED widening with squaring and normalization with activation.

ATen still controls FP32 mean and rsqrt. Preserve both the incoming memory
layout and BF16 rounding before SiLU or ReLU so changing kernel boundaries
does not change the reduction or the activation's inputs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

try:
    from triton.language.extra import libdevice
except ImportError:
    libdevice = None


@triton.jit
def _square(x, out, size, block: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    value = tl.load(x + pos, mask=pos < size, other=0.0).to(tl.float32)
    tl.store(out + pos, value * value, mask=pos < size)


@triton.jit
def _scale(x, inv, y, stride, channels: tl.constexpr, block: tl.constexpr, activation: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row = tl.program_id(1).to(tl.int64)
    index = row * stride + pos
    weight = tl.load(inv + (row // channels) * stride + pos, mask=pos < stride, other=0.0)
    value = tl.load(x + index, mask=pos < stride, other=0.0).to(tl.float32)
    out = (value * weight).to(tl.bfloat16)
    if activation == 1:
        z = out.to(tl.float32)
        out = tl.div_rn(z, 1.0 + libdevice.exp(-z)).to(tl.bfloat16)
    elif activation == 2:
        out = tl.where(out < 0.0, 0.0, out).to(tl.bfloat16)
    tl.store(y + index, out, mask=pos < stride)


def try_rmsnorm_activation(x: torch.Tensor, eps: float, activation: nn.Module | None) -> torch.Tensor | None:
    """Handle contiguous BCTHW or physical BTCHW, with one scale per pixel."""
    act = {type(None): 0, nn.SiLU: 1, nn.ReLU: 2}.get(type(activation))
    if (
        not HAS_TRITON
        or not hasattr(libdevice, "exp")
        or not hasattr(tl, "div_rn")
        or not current_omni_platform.is_cuda()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 5
        or x.size(0) != 1
        or x.size(1) not in (64, 128, 256, 512)
        or act is None
        or x.numel() == 0
        or not (x.is_contiguous() or x.transpose(1, 2).is_contiguous())
    ):
        return None

    channels, stride = x.size(1), x.stride(1)
    rows = x.numel() // stride
    if rows > 65535:
        return None

    squares = torch.empty_like(x, dtype=torch.float32)
    _square[(triton.cdiv(x.numel(), 2048),)](x, squares, x.numel(), 2048, num_warps=4)
    inv = torch.rsqrt(squares.mean(1, keepdim=True) + eps)
    del squares
    out = torch.empty_like(x)
    _scale[(triton.cdiv(stride, 2048), rows)](x, inv, out, stride, channels, 2048, act, num_warps=4)
    return out
