# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Write decoded Lance VAE chunks into the final video buffer."""

import torch
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton


def can_use_fused_output(chunk: torch.Tensor) -> bool:
    """Use the CUDA kernel only for supported types during eager inference."""
    return (
        HAS_TRITON
        and current_platform.is_cuda()
        and chunk.is_cuda
        and chunk.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    )


@triton.jit(
    do_not_specialize=(
        "frames",
        "total_frames",
        "frame_offset",
        "stride_b",
        "stride_c",
        "stride_t",
        "stride_h",
        "stride_w",
    )
)
def _write_unpatchified_kernel(
    source,
    output,
    frames,
    total_frames,
    frame_offset,
    channels: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    stride_b,
    stride_c,
    stride_t,
    stride_h,
    stride_w,
    clamp: tl.constexpr,
    block_size: tl.constexpr,
):
    pixels: tl.constexpr = height * width * 4
    blocks: tl.constexpr = tl.cdiv(pixels, block_size)
    program = tl.program_id(0).to(tl.int64)
    plane = program // blocks
    pixel = (program % blocks) * block_size + tl.arange(0, block_size)
    out_x = pixel % (width * 2)
    out_y = pixel // (width * 2)
    frame = plane % frames
    remaining = plane // frames
    channel = remaining % channels
    sample = remaining // channels
    source_channel = channel * 4 + (out_x % 2) * 2 + out_y % 2
    source_offset = (
        sample * stride_b
        + source_channel * stride_c
        + frame * stride_t
        + (out_y // 2) * stride_h
        + (out_x // 2) * stride_w
    )
    output_offset = (((sample * channels + channel) * total_frames + frame_offset + frame) * (height * 2) + out_y) * (
        width * 2
    ) + out_x
    value = tl.load(source + source_offset, pixel < pixels, other=0)
    if clamp:
        low = tl.full((block_size,), -1.0, source.dtype.element_ty)
        high = tl.full((block_size,), 1.0, source.dtype.element_ty)
        bits: tl.constexpr = tl.int32 if source.dtype.element_ty == tl.float32 else tl.int16
        raw = value.to(bits, bitcast=True)
        result = tl.where(
            value < low, low.to(bits, bitcast=True), tl.where(value > high, high.to(bits, bitcast=True), raw)
        )
        result = tl.where(value != value, raw, result)
        tl.store(output.to(tl.pointer_type(bits)) + output_offset, result, pixel < pixels)
    else:
        tl.store(output + output_offset, value, pixel < pixels)


def write_unpatchified(chunk: torch.Tensor, output: torch.Tensor, frame_offset: int, *, clamp: bool) -> None:
    """Write a chunk into a separate, contiguous buffer during inference.

    The buffer must have the same dtype and enough frames for the chunk.
    Match the (c r q) channel order in _unpatchify, where q selects the row.
    Integer selection preserves NaN payloads and signed zero during clamping.
    """
    assert output.is_contiguous() and output.dtype == chunk.dtype
    assert 0 <= frame_offset and frame_offset + chunk.shape[2] <= output.shape[2]
    batch, packed_channels, frames, height, width = chunk.shape
    planes = batch * (packed_channels // 4) * frames
    grid = (planes * triton.cdiv(height * width * 4, 512),)
    _write_unpatchified_kernel[grid](
        chunk,
        output,
        frames,
        output.shape[2],
        frame_offset,
        packed_channels // 4,
        height,
        width,
        *chunk.stride(),
        clamp,
        512,
    )
