# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Gather both causal convolution histories directly into their output cache."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _update_cnn_cache(
    first,
    second,
    lengths,
    out,
    first_batch: tl.constexpr,
    first_frame: tl.constexpr,
    first_channel: tl.constexpr,
    second_batch: tl.constexpr,
    second_frame: tl.constexpr,
    second_channel: tl.constexpr,
    out_batch: tl.constexpr,
    out_channel: tl.constexpr,
    out_frame: tl.constexpr,
    length_stride: tl.constexpr,
    first_channels: tl.constexpr,
    second_channels: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
    first_layer: tl.constexpr = 0,
    second_layer: tl.constexpr = 0,
    output_layer: tl.constexpr = 0,
):
    layer = tl.program_id(2)
    first += layer * first_layer
    second += layer * second_layer
    out += layer * output_layer
    row = tl.program_id(0)
    offsets = tl.program_id(1) * block + tl.arange(0, block)
    channels = offsets // width
    frame = tl.load(lengths + row * length_stride) + offsets % width
    valid = channels < first_channels + second_channels
    is_first = channels < first_channels
    a = tl.load(
        first + row * first_batch + frame * first_frame + channels * first_channel,
        valid & is_first,
        0,
    )
    b = tl.load(
        second + row * second_batch + frame * second_frame + (channels - first_channels) * second_channel,
        valid & ~is_first,
        0,
    )
    tl.store(
        out + row * out_batch + channels * out_channel + (offsets % width) * out_frame,
        tl.where(is_first, a, b),
        valid,
    )


def _validate_cnn_cache(first: torch.Tensor, second: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> None:
    """Apply the same checks before single-layer and stacked Triton stores."""
    rows = first.shape[-3]
    output_prefix = (*first.shape[:-2], first.shape[-1] + second.shape[-1])
    if second.shape[:-1] != first.shape[:-1] or out.shape[:-1] != output_prefix:
        raise ValueError("Incompatible causal CNN history/cache shapes")
    if lengths.shape != (rows,) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("CNN cache lengths must contain one integer per row")
    if not first.is_cuda or torch.version.hip is not None:
        raise ValueError("Fused CNN cache update requires CUDA")
    if any(t.device != first.device for t in (second, lengths, out)):
        raise ValueError("CNN histories and output cache must share a device")
    if second.dtype != first.dtype or out.dtype != first.dtype:
        raise ValueError("CNN histories and output cache must share a dtype")


def update_cnn_cache(first: torch.Tensor, second: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor) -> None:
    """Copy history[b, lengths[b]:lengths[b]+width] for both cache halves."""
    rows, _, channels = first.shape
    width = out.shape[-1]
    _validate_cnn_cache(first, second, lengths, out)
    if rows == 0:
        return
    _update_cnn_cache[(rows, triton.cdiv((channels + second.shape[2]) * width, 256))](
        first,
        second,
        lengths,
        out,
        *first.stride(),
        *second.stride(),
        *out.stride(),
        lengths.stride(0),
        channels,
        second.shape[2],
        width,
        256,
        num_warps=4,
    )


def update_layer_cnn_caches(
    first: torch.Tensor, second: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor
) -> None:
    """Gather every DiT layer's final convolution state in one launch."""
    depth, rows, _, first_channels = first.shape
    _validate_cnn_cache(first, second, lengths, out)
    if depth == 0 or rows == 0:
        return
    width = out.shape[-1]
    second_channels = second.shape[-1]
    _update_cnn_cache[(rows, triton.cdiv((first_channels + second_channels) * width, 256), depth)](
        first,
        second,
        lengths,
        out,
        *first.stride()[1:],
        *second.stride()[1:],
        *out.stride()[1:],
        lengths.stride(0),
        first_channels,
        second_channels,
        width,
        256,
        first.stride(0),
        second.stride(0),
        out.stride(0),
        num_warps=4,
    )


@triton.jit
def _copy_planes(src, dst, width, shape: tl.constexpr, ss, ds, block: tl.constexpr):
    plane = tl.program_id(1)
    src_base = tl.full((), 0, tl.int64)
    dst_base = tl.full((), 0, tl.int64)
    for index in tl.static_range(4, -1, -1):
        coord = plane % shape[index]
        plane = plane // shape[index]
        src_base += coord.to(tl.int64) * ss[index]
        dst_base += coord.to(tl.int64) * ds[index]
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    data = tl.load(src + src_base + offsets, offsets < width)
    tl.store(dst + dst_base + offsets, data, offsets < width)


def copy_kv_planes(target: torch.Tensor, source: torch.Tensor) -> None:
    """Copy contiguous frame spans between strided per-request and graph KV rows."""
    if source.ndim != 7 or target.ndim != 7:
        raise ValueError(f"copy_kv_planes expects 7D tensors, got {source.ndim}D and {target.ndim}D")
    width = source.shape[-1] * source.shape[-2]
    block = 1024
    _copy_planes[(triton.cdiv(width, block), source.numel() // width)](
        source, target, width, tuple(source.shape[:-2]), source.stride()[:-2], target.stride()[:-2], block
    )
