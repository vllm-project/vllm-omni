# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/triton_ops/int8.py).
# ruff: noqa: N803  # Triton kernel arguments keep the math names X, M, K, BLOCK_*
"""Groupwise INT8 and W4A8 linear projections (Triton kernels)."""

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform

from ..utils import is_gpu_tensor


@triton.jit
def _maximum_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _quantize_groups(
    X,
    QUANTIZED,
    SCALES,
    M: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK_K)
    columns = group * GROUP_SIZE + lanes
    valid = (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE)
    offsets = rows[:, None] * K + columns[None, :]
    values = tl.load(X + offsets, valid, other=0).to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=_maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + offsets, quantized, valid)
    tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


@triton.jit
def _grouped_matmul(
    QUANTIZED,
    ACT_SCALES,
    WEIGHT,
    WEIGHT_SCALES,
    OUTPUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for group in range(GROUPS):
        k = group * GROUP_SIZE + lanes
        a = tl.load(
            QUANTIZED + rows[:, None] * K + k[None, :],
            (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE),
            other=0,
        )
        b = tl.load(
            WEIGHT + columns[None, :] * K + k[:, None],
            (columns[None, :] < N) & (lanes[:, None] < GROUP_SIZE),
            other=0,
        )
        dot = tl.dot(a, b, out_dtype=tl.int32)
        act_scale = tl.load(ACT_SCALES + rows * GROUPS + group, rows < M, other=0)
        weight_scale = tl.load(WEIGHT_SCALES + columns * GROUPS + group, columns < N, other=0)
        scale = act_scale[:, None] * weight_scale[None, :]
        accumulator = tl.fma(dot.to(tl.float32), scale, accumulator)
    tl.store(
        OUTPUT + rows[:, None] * N + columns[None, :],
        accumulator,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


def _quantize_rows(flat: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    m, k = flat.shape
    groups = k // group_size
    quantized = torch.empty((m, k), device=flat.device, dtype=torch.int8)
    scales = torch.empty((m, groups), device=flat.device, dtype=torch.float32)
    if m:
        block_k = max(32, triton.next_power_of_2(group_size))
        _quantize_groups[(triton.cdiv(m, 16), groups)](
            flat,
            quantized,
            scales,
            m,
            k,
            groups,
            group_size,
            16,
            block_k,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return quantized, scales


@triton.jit
def _dequantize_groups(
    QUANTIZED,
    SCALES,
    OUTPUT,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK_K)
    columns = group * GROUP_SIZE + lanes
    valid = (rows[:, None] < ROWS) & (lanes[None, :] < GROUP_SIZE)
    offsets = rows[:, None] * K + columns[None, :]
    values = tl.load(QUANTIZED + offsets, valid, other=0).to(tl.float32)
    scale = tl.load(SCALES + rows * GROUPS + group, rows < ROWS, other=0)
    tl.store(OUTPUT + offsets, values * scale[:, None], valid)


def _dequantize_rows_bf16(quantized: Tensor, scales: Tensor) -> Tensor:
    rows, k = quantized.shape
    groups = scales.shape[1]
    group_size = k // groups
    block_k = max(32, triton.next_power_of_2(group_size))
    out = torch.empty((rows, k), device=quantized.device, dtype=torch.bfloat16)
    if rows:
        _dequantize_groups[(triton.cdiv(rows, 16), groups)](
            quantized,
            scales,
            out,
            rows,
            k,
            groups,
            group_size,
            16,
            block_k,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def _int8_matmul(quantized, scales, weight, weight_scale, output):
    if quantized.device.type == "musa":
        act_bf16 = _dequantize_rows_bf16(quantized, scales)
        weight_bf16 = _dequantize_rows_bf16(weight, weight_scale)
        mm_out = torch.mm(act_bf16, weight_bf16.T, out=output if output.dtype == torch.bfloat16 else None)
        if output.dtype != torch.bfloat16:
            output.copy_(mm_out)
        return
    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    block_k = max(32, triton.next_power_of_2(group_size))
    block_m, block_n, warps = 16, 64, 4
    if min(m, n) >= 128 and block_k <= 128:
        block_m, block_n, warps = (128, 128, 8) if m * n >= (1 << 24) else (64, 128, 4)
    _grouped_matmul[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        quantized,
        scales,
        weight,
        weight_scale,
        output,
        m,
        n,
        k,
        groups,
        group_size,
        block_m,
        block_n,
        block_k,
        num_warps=warps,
        num_stages=2,
        enable_fp_fusion=False,
    )


def int8_linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """Apply [N,K] INT8 weights with FP32 [N,K/G] scales; keep x's dtype and leading shape."""
    if not is_gpu_tensor(x) or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires GPU FP16, BF16 or FP32 activations")
    k = x.shape[-1]
    if weight.ndim != 2 or weight_scale.ndim != 2:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    n, groups = weight_scale.shape
    if (
        weight.shape[0] != n
        or weight.shape[1] != k
        or k % groups
        or weight.device != x.device
        or weight.dtype != torch.int8
        or weight_scale.device != x.device
        or weight_scale.dtype != torch.float32
        or not weight.is_contiguous()
        or not weight_scale.is_contiguous()
    ):
        raise ValueError("INT8 weight/scale shapes, dtypes and contiguity must match the input")
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with current_omni_platform.device(x.device):
            quantized, scales = _quantize_rows(flat, k // groups)
            _int8_matmul(quantized, scales, weight, weight_scale, output)
    return output.reshape(*x.shape[:-1], n)


@triton.jit
def _w4a8_quantize_rows_kernel(
    X,
    INV_SMOOTH,
    QUANTIZED,
    ROW_SCALE,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + row.to(tl.int64) * K + columns, columns < K, other=0).to(tl.float32)
    inverse = tl.load(INV_SMOOTH + columns, columns < K, other=0)
    values = values * inverse
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + row.to(tl.int64) * PADDED_K + columns, quantized, columns < PADDED_K)
    tl.store(ROW_SCALE + row, scale)


@triton.jit
def _packed_matmul(
    QUANTIZED,
    ROW_SCALE,
    WEIGHT,
    GROUP_SCALE,
    CHANNEL_SCALE,
    OUTPUT,
    M: tl.constexpr,
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)

    for start in range(0, PADDED_K, BLOCK_K):
        k = start + lanes
        a = tl.load(
            QUANTIZED + rows[:, None].to(tl.int64) * PADDED_K + k[None, :],
            rows[:, None] < M,
            other=0,
        )
        byte_offset = (k // 128) * 64 + k % 64
        packed = tl.load(
            WEIGHT + columns[None, :].to(tl.int64) * (PADDED_K // 2) + byte_offset[:, None],
            columns[None, :] < N,
            other=0,
        ).to(tl.int32)
        nibble = (packed >> (((k % 128) // 64) * 4)[:, None]) & 15
        scale = tl.load(
            GROUP_SCALE + columns[None, :].to(tl.int64) * (PADDED_K // 16) + (k // 16)[:, None],
            columns[None, :] < N,
            other=0,
        ).to(tl.int32)
        magnitude = (nibble & 7) * scale
        b = tl.where((nibble & 8) != 0, -magnitude, magnitude).to(tl.int8)
        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)

    row_scale = tl.load(ROW_SCALE + rows, rows < M, other=0)
    channel_scale = tl.load(CHANNEL_SCALE + columns, columns < N, other=0)
    output = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
    tl.store(
        OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
        output,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


def _w4a8_quantize_rows(flat: Tensor, inv_smooth: Tensor) -> tuple[Tensor, Tensor]:
    m, k = flat.shape
    padded_k = inv_smooth.shape[0]
    quantized = torch.empty((m, padded_k), device=flat.device, dtype=torch.int8)
    row_scale = torch.empty((m,), device=flat.device, dtype=torch.float32)
    if m:
        block = triton.next_power_of_2(padded_k)
        _w4a8_quantize_rows_kernel[(m,)](
            flat,
            inv_smooth,
            quantized,
            row_scale,
            k,
            padded_k,
            block,
            num_warps=8 if block >= 8192 else 4,
            enable_fp_fusion=False,
        )
    return quantized, row_scale


@triton.jit
def _unpack_w4a8_weight_bf16(
    WEIGHT,
    GROUP_SCALE,
    CHANNEL_SCALE,
    OUT,
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    valid_n = rows < N
    valid_k = k < PADDED_K
    byte_offset = (k // 128) * 64 + (k % 64)
    packed = tl.load(
        WEIGHT + rows[:, None] * (PADDED_K // 2) + byte_offset[None, :],
        valid_n[:, None] & valid_k[None, :],
        other=0,
    ).to(tl.int32)
    nibble = (packed >> (((k % 128) // 64) * 4)[None, :]) & 15
    gscale = tl.load(
        GROUP_SCALE + rows[:, None] * (PADDED_K // 16) + (k // 16)[None, :],
        valid_n[:, None] & valid_k[None, :],
        other=0,
    ).to(tl.int32)
    magnitude = (nibble & 7) * gscale
    signed_w = tl.where((nibble & 8) != 0, -magnitude, magnitude).to(tl.float32)
    cscale = tl.load(CHANNEL_SCALE + rows, valid_n, other=0)
    tl.store(
        OUT + rows[:, None] * PADDED_K + k[None, :],
        signed_w * cscale[:, None],
        valid_n[:, None] & valid_k[None, :],
    )


def _packed_matmul_into(
    quantized: Tensor,
    row_scale: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    output: Tensor,
) -> None:
    m, n = output.shape
    if quantized.device.type == "musa":
        padded_k = quantized.shape[1]
        weight_bf16 = torch.empty((n, padded_k), device=quantized.device, dtype=torch.bfloat16)
        _unpack_w4a8_weight_bf16[(triton.cdiv(n, 16), triton.cdiv(padded_k, 128))](
            weight,
            group_scale,
            channel_scale,
            weight_bf16,
            n,
            padded_k,
            16,
            128,
            num_warps=4,
            enable_fp_fusion=False,
        )
        act_bf16 = (quantized.float() * row_scale.unsqueeze(1)).to(torch.bfloat16)
        mm_out = torch.mm(act_bf16, weight_bf16.T, out=output if output.dtype == torch.bfloat16 else None)
        if output.dtype != torch.bfloat16:
            output.copy_(mm_out)
        return
    _packed_matmul[(triton.cdiv(m, 16), triton.cdiv(n, 64))](
        quantized,
        row_scale,
        weight,
        group_scale,
        channel_scale,
        output,
        m,
        n,
        quantized.shape[1],
        16,
        64,
        128,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
    )


def w4a8_linear(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
) -> Tensor:
    """Apply the inverse-smoothed W4A8 projection with rowwise A8 quantization."""
    if not is_gpu_tensor(x) or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("W4A8 requires GPU FP16, BF16 or FP32 activations")
    if x.ndim < 1 or x.shape[-1] < 1 or weight.ndim != 2 or weight.shape[0] < 1:
        raise ValueError("W4A8 requires a nonempty input dimension and a two-dimensional weight")
    k, n = x.shape[-1], weight.shape[0]
    padded_k = triton.cdiv(k, 128) * 128
    if (
        weight.shape != (n, padded_k // 2)
        or group_scale.shape != (n, padded_k // 16)
        or channel_scale.shape != (n,)
        or inv_smooth.shape != (padded_k,)
    ):
        raise ValueError("W4A8 weight/scale shapes do not match the planar K128/G16 format")
    for tensor, dtype in (
        (weight, torch.uint8),
        (group_scale, torch.uint8),
        (channel_scale, torch.float32),
        (inv_smooth, torch.float32),
    ):
        if tensor.device != x.device or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(
                "W4A8 weights and scales must have their declared dtype, be contiguous and share x's device"
            )
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with current_omni_platform.device(x.device):
            quantized, row_scale = _w4a8_quantize_rows(flat, inv_smooth)
            _packed_matmul_into(quantized, row_scale, weight, group_scale, channel_scale, output)
    return output.reshape(*x.shape[:-1], n)
