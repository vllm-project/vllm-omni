# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exact separable Pillow Bicubic using INT8 cube matmuls and INT32 accumulation."""

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from vllm.triton_utils import tl, triton

from .duplex_bicubic_filter_table import filter_table

_ROUND_BLOCK_SIZE = 1024


def coefficient_planes(source, target):
    starts, counts, weights = filter_table(source, target)
    scale = 256
    padded_source = (source + 31) // 32 * 32
    padded_target = (target + 31) // 32 * 32
    dense = np.zeros((padded_source, padded_target), dtype=np.int32)
    for index, (start, count) in enumerate(zip(starts, counts, strict=True)):
        dense[start : start + count, index] = weights[index, :count]
    low = (dense + 128) % scale - 128
    rest = (dense - low) // scale
    middle = (rest + 128) % scale - 128
    high = (rest - middle) // scale
    values = np.stack((low, middle, high))
    assert np.max(values) <= 127 and np.min(values) >= -128
    parts = values.astype(np.int8)
    assert np.array_equal(dense, low + scale * middle + scale**2 * high)
    center_bias = 128 * dense.sum(axis=0) + (1 << 21)
    bound = 128 * (
        np.abs(low).sum(axis=0) + scale * np.abs(middle).sum(axis=0) + scale**2 * np.abs(high).sum(axis=0)
    ) + np.abs(center_bias)
    assert np.max(bound) < (1 << 31)
    return parts, center_bias.astype(np.int32)


@triton.jit(do_not_specialize=["count"])
def _combine_cube_digits(
    low,
    middle,
    high,
    result,
    count,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    a = tl.load(low + i, valid, other=0)
    b = tl.load(middle + i, valid, other=0)
    c = tl.load(high + i, valid, other=0)
    total = (c * 65536) + (b * 256) + a
    center = tl.maximum(0, tl.minimum(total >> 22, 255)) - 128
    tl.store(result + i, center.to(tl.int8), valid)


def _round_cube_digits(low, middle, high):
    out = torch.empty_like(low, dtype=torch.int8)
    count = low.numel()
    _combine_cube_digits[(triton.cdiv(count, _ROUND_BLOCK_SIZE),)](
        low, middle, high, out, count, _ROUND_BLOCK_SIZE
    )
    return out


def warmup_cube_bicubic(device: str) -> None:
    # The flat kernel can be compiled before the first video geometry is known.
    zeros = torch.zeros(_ROUND_BLOCK_SIZE, device=device, dtype=torch.int32)
    _round_cube_digits(zeros, zeros, zeros)


class ResizeAxis:
    def __init__(self, source, target, device):
        parts, offset = coefficient_planes(source, target)
        self.padded_source, self.padded_target = parts.shape[1:]
        self.target = target
        self.weights = torch.as_tensor(parts, device=device)
        self.offset = torch.as_tensor(offset, device=device)
        self.scale = torch.ones((parts.shape[-1],), dtype=torch.float32, device=device)

    def products(self, centered):
        values = centered.reshape(-1, centered.shape[-1])
        if values.shape[-1] < self.padded_source:
            values = F.pad(values, (0, self.padded_source - values.shape[-1]))
        partials = torch_npu.npu_quant_matmul(values.unsqueeze(0), self.weights, self.scale, output_dtype=torch.int32)
        assert partials.dtype == torch.int32
        assert partials.shape == (3, values.shape[0], self.padded_target)
        return partials.unbind(0)

    def finish(self, partials, shape):
        low, middle, high = partials
        assert all(value.is_contiguous() for value in partials)
        # Keep the matmul's contiguous padded rows through rounding. Applying the
        # bias first lets every camera geometry use the same fused kernel.
        out = _round_cube_digits(low + self.offset, middle, high)
        return out[:, : self.target].reshape(*shape[:-1], self.target)

    def __call__(self, centered):
        return self.finish(self.products(centered), centered.shape)


class DuplexNpuCubeBicubic:
    def __init__(self, source, target, edge, lookup, device):
        self.w, self.h = source
        self.ow, self.oh = target
        self.edge = edge
        if not 0 < self.ow < self.w or not 0 < self.oh < self.h:
            raise ValueError("Both axes must downscale")
        if self.oh % edge or self.ow % edge:
            raise ValueError("The target must tile exactly")
        if self.h - self.oh > 2 * (self.w - self.ow):
            raise ValueError("This path supports Pillow's horizontal-first case")
        self.x = ResizeAxis(self.w, self.ow, device)
        self.y = ResizeAxis(self.h, self.oh, device)
        self.lut = torch.as_tensor(lookup.astype("int32"), device=device).unsqueeze(0)

    def center(self, rgb):
        assert rgb.dtype == torch.uint8 and rgb.is_contiguous()
        assert rgb.shape[1:] == (self.h, self.w, 3)
        return torch.bitwise_xor(rgb, 128).view(torch.int8).permute(0, 3, 1, 2).contiguous()

    def pack(self, vertical):
        batch = vertical.shape[0]
        pixels = vertical.transpose(2, 3).to(torch.int32) + 128
        patches = pixels.reshape(batch, 3, self.oh // self.edge, self.edge, self.ow)
        addresses = patches.transpose(2, 3).reshape(batch, 3, -1).long()
        bits = torch.gather(self.lut.expand(batch, -1, -1), dim=2, index=addresses)
        return bits.to(torch.int16).view(torch.bfloat16).view(batch, 3, self.edge, -1)

    def __call__(self, rgb):
        horizontal = self.x(self.center(rgb))
        return self.pack(self.y(horizontal.transpose(2, 3).contiguous()))
