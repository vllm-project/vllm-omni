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

# Bound the temporary FP32 squares workspace to <= 64 MiB when chunking.
_MAX_SQUARES_BYTES = 64 << 20
_INT32_MAX_BYTES = (1 << 31) - 1
# Minimum outer dimension (32 threads * vec4) so ATen Reduce.cuh selects the
# same block_width=32 / block_height channel reduction tree as the full tensor.
_MIN_CHUNK_PIXELS = 128


@triton.jit
def _square(x, out, size, block: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    value = tl.load(x + pos, mask=pos < size, other=0.0).to(tl.float32)
    tl.store(out + pos, value * value, mask=pos < size)


@triton.jit
def _square_strided(x, out, stride_in, stride_out, block: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row = tl.program_id(1).to(tl.int64)
    mask = pos < stride_out
    value = tl.load(x + row * stride_in + pos, mask=mask, other=0.0).to(tl.float32)
    tl.store(out + row * stride_out + pos, value * value, mask=mask)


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


@triton.jit
def _scale_chunk(
    x,
    inv,
    y,
    stride_x,
    stride_inv,
    stride_y,
    chunk_len,
    channels: tl.constexpr,
    block: tl.constexpr,
    activation: tl.constexpr,
):
    pos = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row = tl.program_id(1).to(tl.int64)
    mask = pos < chunk_len
    weight = tl.load(inv + (row // channels) * stride_inv + pos, mask=mask, other=0.0)
    value = tl.load(x + row * stride_x + pos, mask=mask, other=0.0).to(tl.float32)
    out = (value * weight).to(tl.bfloat16)
    if activation == 1:
        z = out.to(tl.float32)
        out = tl.div_rn(z, 1.0 + libdevice.exp(-z)).to(tl.bfloat16)
    elif activation == 2:
        out = tl.where(out < 0.0, 0.0, out).to(tl.bfloat16)
    tl.store(y + row * stride_y + pos, out, mask=mask)


def _pixel_chunk_lengths(pixels: int, p_chunk: int) -> list[int]:
    """Split ``pixels`` (a multiple of 4) into chunks with ``cur_p % 4 == 0`` and ``cur_p >= 128``."""
    full, rem = divmod(pixels, p_chunk)
    lengths = [p_chunk] * full
    if rem:
        if rem < _MIN_CHUNK_PIXELS and lengths:
            combined = lengths.pop() + rem
            first = (combined // 8) * 4
            lengths.extend((first, combined - first))
        else:
            lengths.append(rem)
    return lengths


def try_rmsnorm_activation(
    x: torch.Tensor,
    eps: float,
    activation: nn.Module | None,
    *,
    max_squares_bytes: int = _MAX_SQUARES_BYTES,
) -> torch.Tensor | None:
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

    channels = x.size(1)
    t_dim, h_dim, w_dim = x.size(2), x.size(3), x.size(4)
    is_btchw = not x.is_contiguous()

    # Physical BTCHW: chunk along T, reusing one bounded FP32 workspace.
    # Guard h*w >= 128 so each frame's outer reduction matches ATen's block_height bit-for-bit.
    if is_btchw and max_squares_bytes > 0 and h_dim * w_dim >= _MIN_CHUNK_PIXELS:
        bytes_per_t = channels * h_dim * w_dim * 4
        t_chunk = max(1, min(t_dim, max_squares_bytes // bytes_per_t, 65535 // channels))
        if t_chunk < t_dim:
            out = torch.empty_like(x)
            ws = torch.empty((1, t_chunk, channels, h_dim, w_dim), dtype=torch.float32, device=x.device)
            x_bt = x.transpose(1, 2)
            out_bt = out.transpose(1, 2)
            stride = h_dim * w_dim
            for t0 in range(0, t_dim, t_chunk):
                cur_t = min(t_chunk, t_dim - t0)
                x_part = x_bt[:, t0 : t0 + cur_t]
                out_part = out_bt[:, t0 : t0 + cur_t]
                sq = ws[:, :cur_t]
                n = x_part.numel()
                _square[(triton.cdiv(n, 2048),)](x_part, sq, n, 2048, num_warps=4)
                inv = torch.rsqrt(sq.mean(2, keepdim=True) + eps)
                _scale[(triton.cdiv(stride, 2048), cur_t * channels)](
                    x_part, inv, out_part, stride, channels, 2048, act, num_warps=4
                )
            return out

    # Contiguous BCTHW: chunk along flattened spatial-temporal pixels when the
    # full FP32 tensor stays inside ATen's 32-bit reduction index range and
    # pixels % 4 == 0 so ATen selects the exact same vec4 reduction tree
    # (block_width=32, block_height=4) on every chunk as on the full tensor.
    pixels = t_dim * h_dim * w_dim
    if (
        not is_btchw
        and max_squares_bytes > 0
        and x.numel() * 4 <= _INT32_MAX_BYTES
        and pixels % 4 == 0
        and pixels >= 2 * _MIN_CHUNK_PIXELS
    ):
        p_chunk = max(_MIN_CHUNK_PIXELS, min(pixels, max_squares_bytes // (channels * 4)))
        if p_chunk < pixels:
            p_chunk = max(_MIN_CHUNK_PIXELS, (p_chunk // 256) * 256)
        if p_chunk < pixels:
            lengths = _pixel_chunk_lengths(pixels, p_chunk)
            max_chunk = max(lengths)
            out = torch.empty_like(x)
            x_2d = x.view(channels, pixels)
            out_2d = out.view(channels, pixels)
            ws = torch.empty((channels, max_chunk), dtype=torch.float32, device=x.device)
            p0 = 0
            for cur_p in lengths:
                # Zero-allocation contiguous view into the single bounded workspace.
                sq = ws if cur_p == max_chunk else ws.view(-1)[: channels * cur_p].view(channels, cur_p)
                _square_strided[(triton.cdiv(cur_p, 2048), channels)](
                    x_2d[:, p0:], sq, pixels, cur_p, 2048, num_warps=4
                )
                inv = torch.rsqrt(sq.mean(0, keepdim=True) + eps)
                _scale_chunk[(triton.cdiv(cur_p, 2048), channels)](
                    x_2d[:, p0:],
                    inv,
                    out_2d[:, p0:],
                    pixels,
                    cur_p,
                    pixels,
                    cur_p,
                    channels,
                    2048,
                    act,
                    num_warps=4,
                )
                p0 += cur_p
            return out

    stride = x.stride(1)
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
