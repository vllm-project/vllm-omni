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
    FP16_DOT: tl.constexpr = False,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for group in range(GROUPS):
        act_scale = tl.load(ACT_SCALES + rows * GROUPS + group, rows < M, other=0)
        weight_scale = tl.load(WEIGHT_SCALES + columns * GROUPS + group, columns < N, other=0)
        scale = act_scale[:, None] * weight_scale[None, :]
        if FP16_DOT:
            group_dot = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
            for sub in tl.static_range(0, GROUP_SIZE, BLOCK_K):
                k = group * GROUP_SIZE + sub + lanes
                in_group = (sub + lanes) < GROUP_SIZE
                a = tl.load(
                    QUANTIZED + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & in_group[None, :],
                    other=0,
                ).to(tl.float16)
                b = tl.load(
                    WEIGHT + columns[None, :] * K + k[:, None],
                    (columns[None, :] < N) & in_group[:, None],
                    other=0,
                ).to(tl.float16)
                group_dot += tl.dot(a, b)
            accumulator = tl.fma(group_dot, scale, accumulator)
        else:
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


def _int8_tile(m: int, n: int, group_size: int, device: torch.device) -> tuple[int, int, int, int, int]:
    """Return ``(block_m, block_n, block_k, warps, stages)`` for the grouped INT8 matmul.

    Hopper takes a three-stage pipeline, and the 64x128 tile for the large
    products. Neither changes the per-group INT32 dots or the order of the FP32
    accumulation, so the output does not depend on the choice.
    """
    if device.type == "musa":
        return 16, 128 if n >= 128 else 64, 64, 4, 1
    block_k = max(32, triton.next_power_of_2(group_size))
    hopper = device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)
    stages = 3 if hopper else 2
    if min(m, n) < 128 or block_k > 128:
        return 16, 64, block_k, 4, stages
    if hopper or m * n < (1 << 24):
        return 64, 128, block_k, 4, stages
    return 128, 128, block_k, 8, stages


def _int8_matmul(quantized, scales, weight, weight_scale, output):
    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    is_musa = quantized.device.type == "musa"
    block_m, block_n, block_k, warps, stages = _int8_tile(m, n, group_size, quantized.device)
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
        is_musa,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )


def int8_linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """Apply [N,K] INT8 weights with FP32 [N,K/G] scales; keep x's dtype and leading shape."""
    if (x.device.type != "npu" and not is_gpu_tensor(x)) or x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("INT8 linear requires accelerator FP16, BF16 or FP32 activations")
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
    if x.device.type == "npu" and m:
        from vllm_omni.platforms.npu.models import vidu_s3

        grouped_weights = weight.view(n, groups, k // groups)
        output = vidu_s3.groupwise_int8_linear(flat, grouped_weights, weight_scale, min_amax=1.0e-6)
        return output.reshape(*x.shape[:-1], n)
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
    FP16_DOT: tl.constexpr = False,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    acc_dtype: tl.constexpr = tl.float32 if FP16_DOT else tl.int32
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0 if FP16_DOT else 0, acc_dtype)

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
        if FP16_DOT:
            accumulator = tl.dot(a.to(tl.float16), b.to(tl.float16), accumulator)
        else:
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


def _packed_matmul_into(
    quantized: Tensor,
    row_scale: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    output: Tensor,
) -> None:
    m, n = output.shape
    is_musa = quantized.device.type == "musa"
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
        64 if is_musa else 128,
        is_musa,
        num_warps=4,
        num_stages=1 if is_musa else 3,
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
    if (x.device.type != "npu" and not is_gpu_tensor(x)) or x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("W4A8 requires accelerator FP16, BF16 or FP32 activations")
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
    if x.device.type == "npu" and m:
        from vllm_omni.platforms.npu.models.vidu_s3 import w4a8_linear as npu_w4a8_linear

        return npu_w4a8_linear(flat, weight, group_scale, channel_scale, inv_smooth).reshape(*x.shape[:-1], n)
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with current_omni_platform.device(x.device):
            quantized, row_scale = _w4a8_quantize_rows(flat, inv_smooth)
            _packed_matmul_into(quantized, row_scale, weight, group_scale, channel_scale, output)
    return output.reshape(*x.shape[:-1], n)
