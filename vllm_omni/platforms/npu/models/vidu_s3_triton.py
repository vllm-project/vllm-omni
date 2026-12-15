# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend Triton kernels for Vidu S3 groupwise W8A8 projections."""

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton


@triton.jit
def _quantize_rows_kernel(
    x,
    quantized,
    scales,
    row_groups: tl.constexpr,
    group_width: tl.constexpr,
    min_amax: tl.constexpr,
    block_groups: tl.constexpr,
    block_k: tl.constexpr,
):
    group = tl.program_id(0) * block_groups + tl.arange(0, block_groups)
    lane = tl.arange(0, block_k)
    offset = group[:, None] * group_width + lane[None, :]
    valid = (group[:, None] < row_groups) & (lane[None, :] < group_width)
    value = tl.load(x + offset, valid, other=0).to(tl.float32)
    amax = tl.max(tl.abs(value), axis=1)
    scale = tl.maximum(amax, min_amax) * (1.0 / 127.0)

    # Match the native split-scale rounding near the INT8 half-step boundaries.
    row_scale = scale[:, None]
    midpoint = tl.minimum(tl.floor(tl.abs(value / row_scale)), 126.0) + 0.5
    midpoint = tl.where(value < 0, -midpoint, midpoint)
    scale_hi = row_scale.to(tl.bfloat16).to(tl.float32)
    residual = (value - midpoint * scale_hi) - midpoint * (row_scale - scale_hi)
    scaled = midpoint + residual / row_scale
    scaled = tl.where(scaled == scaled, tl.minimum(tl.maximum(scaled, -127.0), 127.0), 0.0)
    lower = tl.floor(scaled).to(tl.int32)
    fraction = scaled - lower.to(tl.float32)
    round_up = (fraction > 0.5) | ((fraction == 0.5) & ((lower & 1) != 0))
    tl.store(quantized + offset, (lower + round_up.to(tl.int32)).to(tl.int8), valid)
    tl.store(scales + group, scale, group < row_groups)


@triton.jit
def _grouped_matmul(
    quantized,
    activation_scale,
    weight,
    weight_scale,
    output,
    m: tl.constexpr,
    n: tl.constexpr,
    groups: tl.constexpr,
    group_width: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * block_m + tl.arange(0, block_m)
    cols = tl.program_id(1).to(tl.int64) * block_n + tl.arange(0, block_n)
    lanes = tl.arange(0, block_k)
    k = groups * group_width
    accumulator = tl.full((block_m, block_n), 0.0, tl.float32)
    for group in range(groups):
        indices = group * group_width + lanes
        a = tl.load(
            quantized + rows[:, None] * k + indices[None, :],
            (rows[:, None] < m) & (lanes[None, :] < group_width),
            other=0,
        )
        b = tl.load(
            weight + cols[:, None] * k + indices[None, :],
            (cols[:, None] < n) & (lanes[None, :] < group_width),
            other=0,
        )
        partial = tl.dot(a, tl.trans(b), out_dtype=tl.int32)
        sa = tl.load(activation_scale + rows * groups + group, rows < m, other=0)
        sw = tl.load(weight_scale + cols * groups + group, cols < n, other=0)
        accumulator = tl.fma(partial.to(tl.float32), sa[:, None] * sw[None, :], accumulator)
    tl.store(
        output + rows[:, None] * n + cols[None, :],
        accumulator,
        (rows[:, None] < m) & (cols[None, :] < n),
    )


def _quantize_rows(flat: Tensor, group_width: int, min_amax: float) -> tuple[Tensor, Tensor]:
    m, k = flat.shape
    groups = k // group_width
    quantized = torch.empty((m, groups, group_width), device=flat.device, dtype=torch.int8)
    scales = torch.empty((m, groups), device=flat.device, dtype=torch.float32)
    if m:
        block_groups = 16
        _quantize_rows_kernel[(triton.cdiv(m * groups, block_groups),)](
            flat,
            quantized,
            scales,
            m * groups,
            group_width,
            min_amax,
            block_groups,
            triton.next_power_of_2(group_width),
            enable_fp_fusion=False,
        )
    return quantized, scales


def _int8_matmul(
    quantized: Tensor, activation_scale: Tensor, weight: Tensor, weight_scale: Tensor, output: Tensor
) -> None:
    m, groups, width = quantized.shape
    n = weight.shape[0]
    if m and n:
        block_m, block_n = (128, 128) if m >= 128 else (32, 64)
        _grouped_matmul[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
            quantized,
            activation_scale,
            weight,
            weight_scale,
            output,
            m,
            n,
            groups,
            width,
            block_m,
            block_n,
            max(32, triton.next_power_of_2(width)),
        )


def groupwise_int8_linear(flat: Tensor, weight: Tensor, weight_scale: Tensor, *, min_amax: float) -> Tensor:
    """Apply per-output-channel, per-K-group checkpoint scales on the NPU."""
    output = torch.empty((flat.shape[0], weight.shape[0]), device=flat.device, dtype=flat.dtype)
    with torch.npu.device(flat.device):
        quantized, activation_scale = _quantize_rows(flat, weight.shape[-1], min_amax)
        _int8_matmul(quantized, activation_scale, weight, weight_scale, output)
    return output
