# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in CUDA preprocessing matching the CPU float32 antialiased bilinear path.

The coefficient oracle is PyTorch's public CPU interpolate operation. The
separable kernels preserve the multiply/add order of the validated CPU build,
including its scalar FMA tail, before rounding pixels to even. This is not a
replacement for other interpolation modes or an unqualified cross-build
bitwise guarantee.
"""

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton


@lru_cache(maxsize=16)
def _weights(source: int, target: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    # Query basis vectors once per geometry; retain only the local filter taps.
    basis = torch.eye(source, dtype=torch.float32, device="cpu").view(source, 1, 1, source)
    table = F.interpolate(basis, size=(1, target), mode="bilinear", align_corners=False, antialias=True)
    table = table.view(source, target).T
    scale = np.float32(source / target)
    support = max(scale, np.float32(1))
    taps = 2 * math.ceil(float(support)) + 1
    centers = np.asarray([float(scale) * (i + 0.5) for i in range(target)], dtype=np.float32)
    starts = torch.tensor([max(int(float(np.float32(c - support)) + 0.5), 0) for c in centers], device="cpu")
    ends = torch.tensor([min(int(float(np.float32(c + support)) + 0.5), source) for c in centers], device="cpu")
    counts = (ends - starts).clamp(0, taps)
    indices = starts[:, None] + torch.arange(taps, device="cpu")[None, :]
    weights = table.gather(1, indices.clamp_max(source - 1)) * (indices < source)
    return weights.to(device), starts.to(device), counts.to(device), taps


@triton.jit
def _resample_axis(
    inp,
    out,
    weights,
    starts,
    counts,
    h: tl.constexpr,
    w: tl.constexpr,
    oh: tl.constexpr,
    ow: tl.constexpr,
    planes: tl.constexpr,
    taps: tl.constexpr,
    crop: tl.constexpr,
    horizontal: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = i < planes * oh * ow
    x = i % ow
    y = i // ow % oh
    plane = i // (oh * ow)
    coordinate = x + crop if horizontal else y + crop
    first = tl.load(starts + coordinate, valid, 0)
    count = tl.load(counts + coordinate, valid, 1)
    tail = 1 + ((count - 1) // 4) * 4
    acc = tl.full((block,), 0, tl.float32)
    for k in range(taps):
        weight = tl.load(weights + coordinate * taps + k, valid, 0)
        if horizontal:
            offset = plane * h * w + y * w + first + k
        else:
            offset = plane * h * w + (first + k) * w + x
        value = tl.load(inp + offset, valid & (k < count), 0).to(tl.float32)
        acc = tl.where(k >= tail, tl.fma(value, weight, acc), acc + value * weight)
    if not horizontal:
        lower = tl.floor(acc)
        fraction = acc - lower
        increment = (fraction > 0.5) | ((fraction == 0.5) & (lower.to(tl.int32) % 2 != 0))
        acc = tl.minimum(tl.maximum(lower + increment.to(tl.float32), 0), 255)
    tl.store(out + i, acc, valid)


def resize_center_crop_cuda(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize contiguous CUDA uint8 CTHW pixels, then center crop and round."""
    channels, count, source_h, source_w = frames.shape
    scale = max(width / source_w, height / source_h)
    resized_h, resized_w = math.ceil(scale * source_h), math.ceil(scale * source_w)
    wx, bx, nx, kx = _weights(source_w, resized_w, frames.device)
    wy, by, ny, ky = _weights(source_h, resized_h, frames.device)
    intermediate = torch.empty((channels, count, source_h, width), device=frames.device, dtype=torch.float32)
    output = torch.empty((channels, count, height, width), device=frames.device, dtype=torch.uint8)
    _resample_axis[(triton.cdiv(intermediate.numel(), 256),)](
        frames,
        intermediate,
        wx,
        bx,
        nx,
        source_h,
        source_w,
        source_h,
        width,
        channels * count,
        kx,
        round((resized_w - width) / 2),
        True,
        256,
        enable_fp_fusion=False,
    )
    _resample_axis[(triton.cdiv(output.numel(), 256),)](
        intermediate,
        output,
        wy,
        by,
        ny,
        source_h,
        width,
        height,
        width,
        channels * count,
        ky,
        round((resized_h - height) / 2),
        False,
        256,
        enable_fp_fusion=False,
    )
    return output
