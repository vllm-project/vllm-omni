# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_PIXELS_PER_PROGRAM = 64
_MAX_CHANNELS_PER_STEP = 64

if HAS_TRITON:

    @triton.jit
    def _layernorm2d_kernel(
        x_ptr,
        weight_ptr,
        bias_ptr,
        out_ptr,
        channels,
        pixels,
        eps,
        channel_step: tl.constexpr,
        pixel_block: tl.constexpr,
    ):
        n = tl.program_id(0)
        pix = tl.program_id(1) * pixel_block + tl.arange(0, pixel_block)[None, :]
        pix_ok = pix < pixels
        base = n * channels * pixels
        total = tl.zeros([pixel_block], dtype=tl.float32)
        for c0 in range(0, channels, channel_step):
            c = c0 + tl.arange(0, channel_step)[:, None]
            x = tl.load(x_ptr + base + c * pixels + pix, mask=(c < channels) & pix_ok, other=0.0).to(tl.float32)
            total += tl.sum(x, axis=0)
        mean = (total / channels)[None, :]
        squares = tl.zeros([pixel_block], dtype=tl.float32)
        for c0 in range(0, channels, channel_step):
            c = c0 + tl.arange(0, channel_step)[:, None]
            ok = (c < channels) & pix_ok
            x = tl.load(x_ptr + base + c * pixels + pix, mask=ok, other=0.0).to(tl.float32)
            d = tl.where(ok, x - mean, 0.0)
            squares += tl.sum(d * d, axis=0)
        denominator = tl.sqrt((squares / channels)[None, :] + eps)
        for c0 in range(0, channels, channel_step):
            c = c0 + tl.arange(0, channel_step)[:, None]
            ok = (c < channels) & pix_ok
            x = tl.load(x_ptr + base + c * pixels + pix, mask=ok, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + c, mask=c < channels, other=0.0).to(tl.float32)
            bias = tl.load(bias_ptr + c, mask=c < channels, other=0.0).to(tl.float32)
            y = weight * ((x - mean) / denominator) + bias
            tl.store(out_ptr + base + c * pixels + pix, y.to(out_ptr.dtype.element_ty), mask=ok)


def can_use_layernorm2d_kernel(x: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and torch.version.hip is not None
        and x.is_cuda
        and x.dim() == 4
        and x.is_contiguous()
        and x.numel() > 0
    )


def layernorm2d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    n, channels, height, width = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=torch.promote_types(x.dtype, weight.dtype))
    channel_step = min(triton.next_power_of_2(channels), _MAX_CHANNELS_PER_STEP)
    grid = (n, triton.cdiv(height * width, _PIXELS_PER_PROGRAM))
    _layernorm2d_kernel[grid](
        x, weight, bias, out, channels, height * width, eps,
        channel_step=channel_step, pixel_block=_PIXELS_PER_PROGRAM, num_warps=2 if channel_step <= 16 else 4,
    )  # fmt: skip
    return out
