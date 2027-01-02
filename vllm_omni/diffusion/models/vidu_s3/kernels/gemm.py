# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/triton_ops/int8.py).
# ruff: noqa: N803  # Triton kernel arguments keep the math names X, M, K, BLOCK_*
"""Groupwise INT8 and W4A8 linear projections (Triton kernels)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform

from ..utils import cuda_capability, is_accelerator_device, is_gpu_device, is_gpu_tensor, is_nvidia_cuda_device


@triton.jit
def _maximum_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["M", "SCALE_GROUP_STRIDE"])
def _quantize_groups(
    X,
    QUANTIZED,
    SCALES,
    M,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANSPOSED_SCALES: tl.constexpr = False,
    SCALE_GROUP_STRIDE=0,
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
    if TRANSPOSED_SCALES:
        tl.store(SCALES + group * SCALE_GROUP_STRIDE + rows, scale, rows < M)
    else:
        tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


@triton.jit(do_not_specialize=["M", "SCALE_GROUP_STRIDE"])
def _swiglu_quantize_groups(
    GATE_UP,
    QUANTIZED,
    SCALES,
    M,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CAST_INTERMEDIATE: tl.constexpr,
    TRANSPOSED_SCALES: tl.constexpr = False,
    SCALE_GROUP_STRIDE=0,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK_K)
    columns = group * GROUP_SIZE + lanes
    valid = (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE)
    base = rows[:, None] * (2 * K) + columns[None, :]
    gate = tl.load(GATE_UP + base, valid, other=0).to(tl.float32)
    up = tl.load(GATE_UP + base + K, valid, other=0).to(tl.float32)
    values = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)) * up
    if CAST_INTERMEDIATE:
        values = values.to(GATE_UP.dtype.element_ty).to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=_maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    offsets = rows[:, None] * K + columns[None, :]
    tl.store(QUANTIZED + offsets, quantized, valid)
    if TRANSPOSED_SCALES:
        tl.store(SCALES + group * SCALE_GROUP_STRIDE + rows, scale, rows < M)
    else:
        tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


@triton.jit(do_not_specialize=["M", "STRIDE_SA"])
def _grouped_matmul(
    QUANTIZED,
    ACT_SCALES,
    WEIGHT,
    WEIGHT_SCALES,
    OUTPUT,
    M,
    STRIDE_SA,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
    UNROLL: tl.constexpr = 1,
    FP16_DOT: tl.constexpr = False,
    UNMASKED: tl.constexpr = False,
):
    if GROUP_M > 0:
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

    if not UNMASKED:
        pid_m = pid_m.to(tl.int64)
        pid_n = pid_n.to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    even_k: tl.constexpr = GROUP_SIZE == BLOCK_K
    lanes = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)

    a_base = QUANTIZED + rows[:, None] * K
    b_base = WEIGHT + columns[None, :] * K
    a_ptrs = a_base + lanes[None, :]
    b_ptrs = b_base + lanes[:, None]
    sa_base = ACT_SCALES + rows
    sb_base = WEIGHT_SCALES + columns * GROUPS
    mask_m = rows < M
    mask_n = columns < N
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)

    for group in tl.range(GROUPS, loop_unroll_factor=UNROLL):
        if UNMASKED:
            act_scale = tl.load(sa_base + group * STRIDE_SA)
            weight_scale = tl.load(sb_base + group)
        else:
            act_scale = tl.load(sa_base + group * STRIDE_SA, mask_m, other=0.0)
            weight_scale = tl.load(sb_base + group, mask_n, other=0.0)
        if FP16_DOT:
            scale = act_scale[:, None] * weight_scale[None, :]
            group_dot = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
            for sub in tl.static_range(0, GROUP_SIZE, BLOCK_K):
                k = group * GROUP_SIZE + sub + lanes
                if UNMASKED:
                    a = tl.load(a_base + k[None, :]).to(tl.float16)
                    b = tl.load(b_base + k[:, None]).to(tl.float16)
                else:
                    in_group = (sub + lanes) < GROUP_SIZE
                    a = tl.load(a_base + k[None, :], mask_m[:, None] & in_group[None, :], other=0).to(tl.float16)
                    b = tl.load(b_base + k[:, None], mask_n[None, :] & in_group[:, None], other=0).to(tl.float16)
                group_dot = tl.dot(a, b, group_dot)
            accumulator = tl.fma(group_dot, scale, accumulator)
        else:
            if UNMASKED:
                tl.static_assert(GROUP_SIZE == BLOCK_K)
                a = tl.load(a_ptrs + group * GROUP_SIZE)
                b = tl.load(b_ptrs + group * GROUP_SIZE)
            elif even_k:
                a = tl.load(a_ptrs + group * GROUP_SIZE, mask_m[:, None], other=0)
                b = tl.load(b_ptrs + group * GROUP_SIZE, mask_n[None, :], other=0)
            else:
                in_group = lanes < GROUP_SIZE
                a = tl.load(a_ptrs + group * GROUP_SIZE, mask_m[:, None] & in_group[None, :], other=0)
                b = tl.load(b_ptrs + group * GROUP_SIZE, mask_n[None, :] & in_group[:, None], other=0)
            dot = tl.dot(a, b, out_dtype=tl.int32)
            scale = act_scale[:, None] * weight_scale[None, :]
            accumulator = tl.fma(dot.to(tl.float32), scale, accumulator)
    tl.store(
        OUTPUT + rows[:, None] * N + columns[None, :],
        accumulator,
        mask_m[:, None] & mask_n[None, :],
    )


# Ampere-class tiles for the grouped INT8 product. Each group's INT32 dot and
# the FP32 accumulation over groups run in the same order for every tile, so
# every candidate returns the same bits. The first is the previous fixed choice.
INT8_TILES = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=st)
    for bm, bn, w, st in (
        (128, 128, 8, 2),
        (128, 128, 8, 3),
        (128, 128, 4, 3),
        (64, 128, 4, 3),
        (128, 64, 4, 3),
        (64, 64, 4, 4),
        (128, 256, 8, 3),
        (256, 128, 8, 3),
    )
]


# The previous fixed choice below 2**24 output elements won 22 of the 48
# measured SM120 refiner shapes by more than 3% over the entire INT8_TILES list.
_SM120_INT8_BASELINE = triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2)


# (BM, BN, warps, stages). The reduction tile follows the scale group.
_INT8_TILES_BY_CAPABILITY = {
    (8, 0): {(128, 64, 4, 3), (64, 128, 4, 3), (64, 64, 4, 4)},
    (12, 0): {(64, 128, 4, 2), (128, 128, 8, 2), (128, 128, 8, 3), (128, 64, 4, 3)},
}


def _prune_int8_tiles(configs, named_args, **kwargs):
    allowed = _INT8_TILES_BY_CAPABILITY.get(cuda_capability(named_args["QUANTIZED"].device))
    if allowed is None:
        return [c for c in configs if c is not _SM120_INT8_BASELINE]
    return [c for c in configs if (c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.num_warps, c.num_stages) in allowed]


def bench_tile(kernel_call, quantiles):
    """Time one tile candidate with a shorter run than Triton's default 25 ms warm-up and 100 ms.

    Realtime Pro tunes several hundred candidates at startup, so the default
    durations alone would take more than a minute.
    """
    return triton.testing.do_bench(kernel_call, warmup=5, rep=20, quantiles=quantiles)


# MUSA uses fixed tiles and its Triton 3.2 lacks the cache_results argument.
if not current_omni_platform.is_musa():
    _grouped_matmul_tuned = triton.autotune(
        configs=[*INT8_TILES, _SM120_INT8_BASELINE],
        key=["M", "N", "K", "GROUPS"],
        prune_configs_by={"early_config_prune": _prune_int8_tiles},
        do_bench=bench_tile,
        cache_results=True,
    )(_grouped_matmul)


def _prepare_quant_buffers(
    m: int, k: int, group_size: int, device: torch.device, *, transposed_scales: bool
) -> tuple[Tensor, Tensor, int, int, int]:
    groups = k // group_size
    quantized = torch.empty((m, k), device=device, dtype=torch.int8)
    if transposed_scales:
        padded_m = (m + 3) // 4 * 4
        scales = torch.empty((groups, padded_m), device=device, dtype=torch.float32)
    else:
        padded_m = 0
        scales = torch.empty((m, groups), device=device, dtype=torch.float32)
    block_k = max(32, triton.next_power_of_2(group_size))
    return quantized, scales, groups, padded_m, block_k


def _quantize_rows(flat: Tensor, group_size: int, *, transposed_scales: bool = False) -> tuple[Tensor, Tensor]:
    m, k = flat.shape
    quantized, scales, groups, padded_m, block_k = _prepare_quant_buffers(
        m, k, group_size, flat.device, transposed_scales=transposed_scales
    )
    if m:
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
            transposed_scales,
            padded_m,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return quantized, scales


def _swiglu_quantize_rows(
    flat: Tensor, group_size: int, *, cast_intermediate: bool, transposed_scales: bool = False
) -> tuple[Tensor, Tensor]:
    m, two_k = flat.shape
    k = two_k // 2
    quantized, scales, groups, padded_m, block_k = _prepare_quant_buffers(
        m, k, group_size, flat.device, transposed_scales=transposed_scales
    )
    if m:
        _swiglu_quantize_groups[(triton.cdiv(m, 16), groups)](
            flat,
            quantized,
            scales,
            m,
            k,
            groups,
            group_size,
            16,
            block_k,
            cast_intermediate,
            transposed_scales,
            padded_m,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return quantized, scales


def _is_hopper(device: torch.device) -> bool:
    return cuda_capability(device) == (9, 0)


def _int8_tile(
    m: int, n: int, group_size: int, device: torch.device, pro_k: int | None = None
) -> tuple[int, int, int, int, int, int]:
    """Return ``(block_m, block_n, block_k, warps, stages, waves_per_eu)`` for the grouped INT8 matmul.

    Hopper and Ada (SM89) take three-stage rectangular tiles tuned to their
    shared-memory budgets. Only the CUDA Pro refiner supplies pro_k; Hopper
    uses measured FFN tiles for it without online tuning. ROCm gfx942 (MI300
    series) takes its own tiles with ``waves_per_eu=2``; other ROCm targets
    keep the default launch until measured. ``waves_per_eu=0`` leaves the
    backend default. None of these choices changes the per-group INT32 dots or
    the order of the FP32 accumulation, so the output does not depend on the
    choice.
    """
    if device.type == "musa":
        if m >= 512 and n >= 256 and group_size % 32 == 0:
            # Wide video projections favor the larger row tile even for shorter sequences on S5000.
            if m >= 4096 or n >= 4096:
                return 128, 256, 32, 16, 1, 0
            return 64, 256, 32, 8, 1, 0
        return 16, 128 if n >= 128 else 64, 64, 4, 1, 0
    block_k = max(32, triton.next_power_of_2(group_size))
    if (
        block_k <= 128
        and current_omni_platform.is_rocm()
        and current_omni_platform.get_device_capability(device.index or 0) == (9, 4)
    ):
        if min(m, n) < 128:
            return 16, 32, block_k, 2, 3, 2
        if m * n >= (1 << 26):
            return 128, 256, block_k, 8, 2, 2
        return 128, 128, block_k, 4, 2, 2
    capability = cuda_capability(device)
    if capability == (8, 9) and group_size in (64, 128):
        if min(m, n) < 128:
            return 16, 64, block_k, 4, 3, 0
        if group_size == 128 or m >= n:
            return 128, 64, block_k, 4, 3, 0
        return 64, 128, block_k, 4, 3, 0
    hopper = capability == (9, 0)
    stages = 3 if hopper else 2
    if min(m, n) < 128 or block_k > 128:
        return 16, 64, block_k, 4, stages, 0
    if hopper and (n, pro_k, group_size) == (4096, 10880, 64):
        return (64, 64, 64, 4, 4, 0) if m < 2048 else (128, 64, 64, 4, 3, 0)
    if hopper or m * n < (1 << 24):
        return 64, 128, block_k, 4, stages, 0
    return 128, 128, block_k, 8, stages, 0


def _int8_linear_sm90(
    flat: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    output: Tensor,
    *,
    swiglu: bool = False,
    cast_intermediate: bool = True,
) -> bool:
    from .int8_sm90 import get_sm90_module, transposed_weight_scale

    n, groups = weight_scale.shape
    k = weight.shape[-1]
    group_size = k // groups
    if output.dtype != torch.bfloat16 or group_size not in (64, 128) or k <= 0 or k % 128 or n <= 0 or n % 8:
        return False
    module = get_sm90_module(flat.device)
    if module is None:
        return False
    if swiglu:
        quantized, scales_t = _swiglu_quantize_rows(
            flat, group_size, cast_intermediate=cast_intermediate, transposed_scales=True
        )
    else:
        quantized, scales_t = _quantize_rows(flat, group_size, transposed_scales=True)
    module.group_gemm(output, quantized, scales_t, weight, transposed_weight_scale(weight_scale), group_size)
    return True


def _int8_matmul(quantized, scales, weight, weight_scale, output, *, autotune: bool):
    m, k = quantized.shape
    n, groups = weight_scale.shape
    if scales.ndim != 2 or scales.shape[0] != groups or scales.shape[1] < m or scales.stride(1) != 1:
        raise ValueError("INT8 activation scales must use the transposed [groups, padded_m] layout")
    group_size = k // groups
    is_musa = quantized.device.type == "musa"
    pro = autotune and current_omni_platform.is_cuda()
    if pro:
        tile = _int8_tile(m, n, group_size, quantized.device, k)
    else:
        tile = _int8_tile(m, n, group_size, quantized.device)
    block_m, block_n, block_k, warps, stages, waves_per_eu = tile
    launch_options = {"waves_per_eu": waves_per_eu} if waves_per_eu else {}
    if pro and not _is_hopper(quantized.device) and min(m, n) >= 128 and block_k <= 128:

        def tuned_grid(meta):
            return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

        _grouped_matmul_tuned[tuned_grid](
            quantized,
            scales,
            weight,
            weight_scale,
            output,
            M=m,
            STRIDE_SA=scales.stride(0),
            N=n,
            K=k,
            GROUPS=groups,
            GROUP_SIZE=group_size,
            BLOCK_K=block_k,
            GROUP_M=8,
            UNROLL=1,
            FP16_DOT=False,
            enable_fp_fusion=False,
        )
        return
    sm89_tuned = group_size in (64, 128) and cuda_capability(quantized.device) == (8, 9)
    group_m = 8 if (not sm89_tuned) or (min(m, n) >= 128 and m * k > (1 << 25)) else 0
    unroll = 2 if sm89_tuned and group_size == 64 and groups >= 2 else 1
    grid_m = triton.cdiv(m, block_m)
    grid_n = triton.cdiv(n, block_n)
    grid = (grid_m * grid_n,) if group_m > 0 else (grid_m, grid_n)
    unmasked = False
    if is_musa:
        # Unmasked loads also use 32-bit offsets, including the padded activation scale stride.
        full_tiles = m % block_m == 0 and n % block_n == 0 and group_size % block_k == 0
        small_offsets = max(m * k, n * k, m * n, groups * scales.stride(0)) < 2**31
        unmasked = full_tiles and small_offsets
    _grouped_matmul[grid](
        quantized,
        scales,
        weight,
        weight_scale,
        output,
        m,
        scales.stride(0),
        n,
        k,
        groups,
        group_size,
        block_m,
        block_n,
        block_k,
        group_m,
        unroll,
        FP16_DOT=is_musa,
        UNMASKED=unmasked,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
        **launch_options,
    )


def prepare_quantized_weights(
    model: nn.Module,
    device: torch.device,
    *,
    path: Path | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> None:
    """Prepare loaded quantized weights for device-native GEMM kernels when applicable."""
    if device.type != "npu":
        return
    from vllm_omni.platforms.npu.models import vidu_s3

    vidu_s3.prepare_native_int8_weights(model, device)
    if path is not None:
        vidu_s3.load_native_w4_cache(model, path, tp_rank=tp_rank, tp_size=tp_size, device=device)


def native_int8_linear(x: Tensor, weight_t: Tensor, weight_scale: Tensor, group_size: int) -> Tensor:
    """Execute a pre-transposed device-native INT8 linear projection."""
    from vllm_omni.platforms.npu.models import vidu_s3

    return vidu_s3.native_int8_linear(x, weight_t, weight_scale, group_size)


def swiglu_int8_supported(x: Tensor) -> bool:
    """Return True when fused Triton SwiGLU + INT8 linear is supported for *x*."""
    return is_gpu_tensor(x)


def fused_w4a8_gelu_supported(x: Tensor, in_features: int) -> bool:
    """Return True when fused GELU + W4A8 quantization is profitable for *x*."""
    # A 16K-wide reduction with GELU was slower than separate kernels on A100.
    return x.is_cuda and in_features <= 8192


def supports_w4a8_int8_expansion(device: torch.device) -> bool:
    """Return True when W4A8 layers benefit from cuBLAS INT8 expansion and tile warmup."""
    return is_nvidia_cuda_device(device)


def _validate_int8_linear_inputs(x: Tensor, k: int, weight: Tensor, weight_scale: Tensor) -> tuple[int, int]:
    if not is_accelerator_device(x.device) or x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("INT8 linear requires accelerator FP16, BF16 or FP32 activations")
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
    return n, groups


def int8_linear(
    x: Tensor, weight: Tensor, weight_scale: Tensor, *, use_sm90: bool = False, autotune: bool = False
) -> Tensor:
    """Apply [N,K] INT8 weights with FP32 [N,K/G] scales; keep x's dtype and leading shape."""
    k = x.shape[-1]
    n, groups = _validate_int8_linear_inputs(x, k, weight, weight_scale)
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
            if not (use_sm90 and _int8_linear_sm90(flat, weight, weight_scale, output)):
                quantized, scales = _quantize_rows(flat, k // groups, transposed_scales=True)
                _int8_matmul(quantized, scales, weight, weight_scale, output, autotune=autotune)
    return output.reshape(*x.shape[:-1], n)


def swiglu_int8_linear(
    gate_up: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    *,
    output_dtype: torch.dtype | None = None,
    cast_intermediate: bool = True,
    use_sm90: bool = False,
    autotune: bool = False,
) -> Tensor:
    """Fuse SwiGLU activation and groupwise A8 quantization before INT8 projection."""
    two_k = gate_up.shape[-1]
    if two_k <= 0 or two_k % 2:
        raise ValueError("SwiGLU INT8 linear requires an even positive last dimension")
    k = two_k // 2
    n, groups = _validate_int8_linear_inputs(gate_up, k, weight, weight_scale)
    if not is_gpu_device(gate_up.device):
        raise ValueError("SwiGLU INT8 linear requires a GPU tensor")
    out_dtype = output_dtype or gate_up.dtype
    flat = gate_up.reshape(-1, two_k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=gate_up.device, dtype=out_dtype)
    if m:
        do_cast = cast_intermediate and gate_up.dtype != torch.float32
        with current_omni_platform.device(gate_up.device):
            if not (
                use_sm90
                and _int8_linear_sm90(flat, weight, weight_scale, output, swiglu=True, cast_intermediate=do_cast)
            ):
                quantized, scales = _swiglu_quantize_rows(
                    flat,
                    k // groups,
                    cast_intermediate=do_cast,
                    transposed_scales=True,
                )
                _int8_matmul(quantized, scales, weight, weight_scale, output, autotune=autotune)
    return output.reshape(*gate_up.shape[:-1], n)


@triton.jit(do_not_specialize=["M", "STRIDE_X"])
def _swiglu_quantize_fp8_kernel(
    X,
    OUT,
    SCALE,
    M,
    K: tl.constexpr,
    STRIDE_X,
    BLOCK_K: tl.constexpr,
    QMAX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    base_gate = row * STRIDE_X
    base_up = base_gate + K
    amax = 0.0
    for col_start in range(0, K, BLOCK_K):
        cols = col_start + tl.arange(0, BLOCK_K)
        mask = cols < K
        gate = tl.load(X + base_gate + cols, mask=mask, other=0).to(tl.float32)
        up = tl.load(X + base_up + cols, mask=mask, other=0).to(tl.float32)
        val = gate * tl.sigmoid(gate) * up
        amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
    scale = tl.maximum(amax, 1.0e-12) * (1.0 / QMAX)
    inv_scale = 1.0 / scale
    tl.store(SCALE + row, scale)
    base_out = row * K
    for col_start in range(0, K, BLOCK_K):
        cols = col_start + tl.arange(0, BLOCK_K)
        mask = cols < K
        gate = tl.load(X + base_gate + cols, mask=mask, other=0).to(tl.float32)
        up = tl.load(X + base_up + cols, mask=mask, other=0).to(tl.float32)
        val = gate * tl.sigmoid(gate) * up
        q = tl.minimum(tl.maximum(val * inv_scale, -QMAX), QMAX).to(OUT.dtype.element_ty)
        tl.store(OUT + base_out + cols, q, mask=mask)


def fp8_format() -> tuple[torch.dtype, float]:
    """Return the platform FP8 dtype and its largest finite value (e4m3fn / 448, or e4m3fnuz / 240 on gfx942)."""
    from vllm.platforms import current_platform

    dtype = current_platform.fp8_dtype()
    return dtype, torch.finfo(dtype).max


def _swiglu_quantize_fp8(flat: Tensor) -> tuple[Tensor, Tensor]:
    m, width = flat.shape
    k = width // 2
    dtype, qmax = fp8_format()
    out = torch.empty((m, k), device=flat.device, dtype=dtype)
    scale = torch.empty((m, 1), device=flat.device, dtype=torch.float32)
    if m:
        block_k = 2048 if k >= 2048 else max(128, triton.next_power_of_2(k))
        with current_omni_platform.device(flat.device):
            _swiglu_quantize_fp8_kernel[(m,)](
                flat,
                out,
                scale,
                m,
                k,
                flat.stride(0),
                block_k,
                qmax,
                num_warps=8,
            )
    return out, scale


def fp8_linear(x: Tensor, weight_t: Tensor, weight_scale_t: Tensor, *, swiglu: bool = False) -> Tensor:
    """Apply per-channel FP8 weights ``[K, N]`` (column-major) with dynamic per-token FP8 activations.

    On NVIDIA, dispatches large Refiner shapes (``M > 4096`` and ``N >= 16384`` or ``4096x4096``) to
    ``cutlass_scaled_mm`` and remaining shapes to ``torch._scaled_mm``; ROCm has no
    ``cutlass_scaled_mm`` and takes ``torch._scaled_mm`` (hipBLASLt) for every shape.
    """
    from vllm import _custom_ops as ops

    rocm = x.device.type == "cuda" and current_omni_platform.is_rocm()
    if not (is_nvidia_cuda_device(x.device) or rocm) or x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("FP8 linear requires CUDA or ROCm FP16 or BF16 activations")
    if weight_t.ndim != 2 or weight_t.stride(0) != 1 or weight_scale_t.ndim != 2:
        raise ValueError("FP8 linear requires a 2D column-major weight_t and 2D weight_scale_t")
    k, n = weight_t.shape
    expected_in = 2 * k if swiglu else k
    if x.shape[-1] != expected_in or weight_scale_t.shape != (1, n) or k % 16 or n % 16:
        raise ValueError("FP8 linear shapes must match weight dimensions and be divisible by 16")
    flat = x.reshape(-1, x.size(-1)).contiguous()
    m = flat.shape[0]
    if not m:
        return torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    if swiglu:
        xq, xs = _swiglu_quantize_fp8(flat)
    else:
        xq, xs = ops.scaled_fp8_quant(flat, use_per_token_if_dynamic=True)
    if not rocm and m > 4096 and (n >= 16384 or (n == 4096 and k == 4096)):
        out = ops.cutlass_scaled_mm(xq, weight_t, xs, weight_scale_t, out_dtype=x.dtype)
    else:
        out = torch._scaled_mm(xq, weight_t, scale_a=xs, scale_b=weight_scale_t, out_dtype=x.dtype)
    return out.reshape(*x.shape[:-1], n)


@triton.jit
def _w4a8_quantize_rows_kernel(
    X,
    INV_SMOOTH,
    QUANTIZED,
    ROW_SCALE,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK: tl.constexpr,
    APPLY_GELU: tl.constexpr = False,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + row.to(tl.int64) * K + columns, columns < K, other=0).to(tl.float32)
    if APPLY_GELU:
        gelu_f32 = 0.5 * values * (1.0 + libdevice.erf(values * 0.7071067811865476))
        values = gelu_f32.to(X.dtype.element_ty).to(tl.float32)
    inverse = tl.load(INV_SMOOTH + columns, columns < K, other=0.0)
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
    M,
    ROW_BUCKET,  # autotune key only
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    FP16_DOT: tl.constexpr = False,
):
    if GROUP_SIZE_M == 0:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    else:
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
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


def dense_bucket_splits(padded_k: int, device: torch.device) -> tuple[int, ...]:
    """Separate measured tile changes within Editing Pro FC2 row buckets."""
    if padded_k != 24576:
        return ()
    capability = cuda_capability(device)
    if capability == (8, 0):
        return (320, 384)
    if capability == (9, 0):
        return (448,)
    if capability == (12, 0):
        return (576, 1152, 1536)
    return ()


def _dense_row_bucket(m: int, padded_k: int, device: torch.device) -> int:
    bucket = 1 << (m - 1).bit_length()
    for split in dense_bucket_splits(padded_k, device):
        if m <= split < bucket:
            return split
    return bucket


# (BM, BN, BK, warps, stages) measured on Pro TP4 shapes. The A800 can use
# the 112 KiB tile that exceeds the RTX PRO 6000 shared memory limit.
_DENSE_TILES_BY_CAPABILITY = {
    (8, 0): {
        (16, 128, 128, 4, 4),
        (32, 128, 128, 4, 3),
        (64, 64, 64, 4, 3),
        (64, 128, 128, 4, 4),
        (64, 256, 128, 8, 3),
        (128, 256, 64, 8, 3),
    },
    (9, 0): {
        (16, 128, 128, 4, 4),
        (64, 128, 128, 4, 4),
        (128, 256, 64, 8, 3),
    },
    (12, 0): {
        (16, 128, 128, 4, 4),
        (64, 64, 64, 4, 3),
        (128, 128, 128, 8, 3),
        (128, 256, 64, 8, 3),
    },
}


def _prune_w4a8_tiles(configs, named_args, **kwargs):
    """Drop tiles that cannot help or cannot compile for this product.

    A row tile wider than the row bucket only adds masked rows. ``BLOCK_K ==
    PADDED_K == 128`` hits a Triton compiler bug (see ``moe_gemm``), so a
    single-step K loop is never offered.
    """
    rows = named_args["ROW_BUCKET"]
    padded_k = named_args["PADDED_K"]
    # The benchmark also calls this helper without a tensor to sweep the full search space.
    x = named_args.get("QUANTIZED")
    capability = cuda_capability(x.device) if x is not None and padded_k > 128 else None
    allowed = _DENSE_TILES_BY_CAPABILITY.get(capability)
    # Short timing windows inconsistently selected the slower 64x64 tile
    # for the A800 TP4 caption projection. Rechecked M=65 through 128.
    if capability == (8, 0) and (rows, named_args.get("N"), padded_k) == (128, 4096, 1024):
        allowed = {(64, 128, 128, 4, 4)}
    kept = []
    for config in configs:
        block_m = config.kwargs["BLOCK_M"]
        block_k = config.kwargs["BLOCK_K"]
        if block_m > max(16, rows) or block_k > padded_k:
            continue
        if block_k == padded_k == 128:
            continue
        if allowed is not None:
            tile = (block_m, config.kwargs["BLOCK_N"], block_k, config.num_warps, config.num_stages)
            if tile not in allowed:
                continue
        kept.append(config)
    return kept


# Full search space for other architectures and the standalone benchmark.
W4A8_TILES = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_SIZE_M": 8}, num_warps=w, num_stages=st)
    for bm, bn, bk, w, st in (
        (64, 128, 128, 8, 3),
        (64, 64, 128, 4, 3),
        (32, 64, 128, 4, 3),
        (16, 64, 128, 4, 3),
        (64, 128, 64, 8, 3),
        (64, 64, 64, 4, 3),
        (32, 64, 64, 4, 3),
        (16, 64, 64, 4, 3),
        (128, 128, 128, 8, 3),
        (128, 128, 64, 8, 4),
        (128, 64, 128, 4, 3),
        (128, 256, 64, 8, 3),
        (64, 256, 128, 8, 3),
        (64, 128, 128, 4, 4),
        (32, 128, 128, 4, 3),
        (16, 128, 128, 4, 4),
    )
]

# The INT32 dot is exact and the FP32 epilogue is per element, so every
# candidate returns the same bits: the tile only changes speed. The choices are
# kept in Triton's disk cache, so a restarted server does not tune again.
if not current_omni_platform.is_musa():
    _packed_matmul_tuned = triton.autotune(
        configs=W4A8_TILES,
        key=["ROW_BUCKET", "N", "PADDED_K"],
        prune_configs_by={"early_config_prune": _prune_w4a8_tiles},
        do_bench=bench_tile,
        cache_results=True,
    )(_packed_matmul)


def _w4a8_quantize_rows(flat: Tensor, inv_smooth: Tensor, *, apply_gelu: bool = False) -> tuple[Tensor, Tensor]:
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
            apply_gelu,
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
    padded_k = quantized.shape[1]
    row_bucket = _dense_row_bucket(m, padded_k, quantized.device)
    if not current_omni_platform.is_cuda():
        # Preserve the original 2-D launch and fixed tiles on ROCm and MUSA.
        is_musa = quantized.device.type == "musa"
        grid = (triton.cdiv(m, 16), triton.cdiv(n, 64))
        _packed_matmul[grid](
            quantized,
            row_scale,
            weight,
            group_scale,
            channel_scale,
            output,
            m,
            row_bucket,
            n,
            padded_k,
            16,
            64,
            64 if is_musa else 128,
            0,
            is_musa,
            num_warps=4,
            num_stages=1 if is_musa else 3,
            enable_fp_fusion=False,
        )
        return

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

    _packed_matmul_tuned[grid](
        quantized,
        row_scale,
        weight,
        group_scale,
        channel_scale,
        output,
        m,
        row_bucket,
        n,
        padded_k,
        enable_fp_fusion=False,
    )


@triton.jit
def _scale_accumulator(
    ACCUMULATOR,
    ROW_SCALE,
    CHANNEL_SCALE,
    OUTPUT,
    M,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """The packed kernel's epilogue, applied to an INT32 product computed elsewhere."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = (rows[:, None] < M) & (columns[None, :] < N)
    offsets = rows[:, None].to(tl.int64) * N + columns[None, :]
    accumulator = tl.load(ACCUMULATOR + offsets, valid, other=0)
    row_scale = tl.load(ROW_SCALE + rows, rows < M, other=0)
    channel_scale = tl.load(CHANNEL_SCALE + columns, columns < N, other=0)
    output = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
    tl.store(OUTPUT + offsets, output, valid)


def expand_w4a8_weight(weight: Tensor, group_scale: Tensor) -> Tensor:
    """Return the INT8 ``[N, padded K]`` matrix the packed W4A8 kernel multiplies by.

    Each K128 block keeps columns 0..63 in low nibbles and 64..127 in high
    nibbles. A value is its sign-magnitude nibble times the G16 integer scale,
    narrowed to INT8 the same way the packed kernel narrows it.
    """
    n, half = weight.shape
    padded_k = 2 * half
    packed = weight.view(n, padded_k // 128, 64)
    nibble = torch.cat((packed & 15, packed >> 4), dim=-1).reshape(n, padded_k).to(torch.int32)
    scale = group_scale.to(torch.int32).repeat_interleave(16, dim=1)
    magnitude = (nibble & 7) * scale
    return torch.where((nibble & 8) != 0, -magnitude, magnitude).to(torch.int8)


def int8_weight_linear(x: Tensor, weight: Tensor, channel_scale: Tensor, inv_smooth: Tensor) -> Tensor:
    """``w4a8_linear`` on a weight from ``expand_w4a8_weight``, with the product in cuBLAS.

    The rows are quantized by the same kernel, the INT32 product is exact in
    any order, and the epilogue repeats the packed kernel's, so the result has
    the same bits.
    """
    k, n = x.shape[-1], weight.shape[0]
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with current_omni_platform.device(x.device):
            quantized, row_scale = _w4a8_quantize_rows(flat, inv_smooth)
            if m <= 16:
                # cuBLASLt INT8 needs more than 16 rows; zero rows leave the others unchanged.
                quantized = torch.cat((quantized, quantized.new_zeros((32 - m, quantized.shape[1]))))
            accumulator = torch._int_mm(quantized, weight.t())
            _scale_accumulator[(triton.cdiv(m, 64), triton.cdiv(n, 128))](
                accumulator,
                row_scale,
                channel_scale,
                output,
                m,
                n,
                64,
                128,
                num_warps=8,
                enable_fp_fusion=False,
            )
    return output.reshape(*x.shape[:-1], n)


def w4a8_linear(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    *,
    apply_gelu: bool = False,
) -> Tensor:
    """Optionally apply GELU before inverse smoothing and rowwise A8 quantization."""
    if weight.dtype == torch.int32 and x.device.type == "npu":
        from vllm_omni.platforms.npu.models.vidu_s3 import native_g16_linear

        if apply_gelu:
            x = F.gelu(x)
        out_channels = group_scale.shape[-2]
        flat = x.reshape(-1, x.shape[-1])
        out = (
            native_g16_linear(flat, weight, group_scale, channel_scale, inv_smooth)
            if flat.shape[0]
            else x.new_empty((0, out_channels))
        )
        return out.reshape(*x.shape[:-1], out_channels)
    if not is_accelerator_device(x.device) or x.dtype not in (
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

        if apply_gelu:
            flat = F.gelu(flat)
        return npu_w4a8_linear(flat, weight, group_scale, channel_scale, inv_smooth).reshape(*x.shape[:-1], n)
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with current_omni_platform.device(x.device):
            quantized, row_scale = _w4a8_quantize_rows(flat, inv_smooth, apply_gelu=apply_gelu)
            _packed_matmul_into(quantized, row_scale, weight, group_scale, channel_scale, output)
    return output.reshape(*x.shape[:-1], n)
