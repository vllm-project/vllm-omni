# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/triton_ops/moe.py).
# ruff: noqa: N803  # Triton kernel arguments keep the math names X, M, K, BLOCK_*
"""Device-side expert dispatch and grouped W4A8 GEMM.

Blackwell (sm_120) note
-----------------------
Triton 3.x (through at least 3.8) fails in ``TritonGPUReduceDataDuplication``
when ``BLOCK_K == PADDED_K == 128`` and the K dimension is consumed in a single
unrolled step under the specific nibble-addressing pattern used here.  The
failure is a Triton compiler bug, not a logical defect.  The tile candidates
therefore never pair ``BLOCK_K = 128`` with ``PADDED_K = 128``; MUSA keeps
``BLOCK_K = 64`` for its SQMMA path.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform

from ..utils import cuda_capability, is_accelerator_device
from .gemm import bench_tile


class ExpertRouting(NamedTuple):
    token_indices: Tensor
    expert_indices: Tensor
    reverse_indices: Tensor  # [tokens, top_k] -> dispatched row
    row_offsets: Tensor
    tile_offsets: Tensor  # [experts + 1], exclusive prefix of row tiles


def expert_tile_rows(rows: int, experts: int, device: torch.device | None = None) -> int:
    if device is not None and device.type == "musa":
        return 16
    if rows >= 48 * experts:
        return 64
    return 32 if rows >= 16 * experts else 16


def expert_tuning_rows(limit: int, experts: int) -> list[int]:
    """Routed row counts that reach every grouped-GEMM autotune key up to ``limit`` rows.

    The key holds the power-of-two bucket of the rows and the ``BLOCK_M`` that
    ``expert_tile_rows`` picks. ``BLOCK_M`` grows with the rows and its
    thresholds are three times apart, so a bucket, which spans a factor of two,
    holds at most two tiles: one at each end.
    """
    rows_list = []
    bucket = 1
    while bucket < 2 * limit:
        low = bucket // 2 + 1
        rows_list.append(low)
        if bucket != low and expert_tile_rows(bucket, experts) != expert_tile_rows(low, experts):
            rows_list.append(bucket)
        bucket *= 2
    return rows_list


@triton.jit
def _expert_bucket(raw_id, num_experts: tl.constexpr):
    active = (raw_id >= 0) & (raw_id < num_experts)
    return tl.where(active, raw_id, 0).to(tl.int32), active


@triton.jit
def _count_routes(INDICES, COUNTS, ROUTES: tl.constexpr, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    route = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    expert, _ = _expert_bucket(tl.load(INDICES + route, route < ROUTES, other=0), EXPERTS)
    tl.atomic_add(COUNTS + expert, 1, route < ROUTES, sem="relaxed")


@triton.jit
def _prefix_routes(
    COUNTS,
    ROW_OFFSETS,
    TILE_OFFSETS,
    CURSORS,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    expert = tl.arange(0, BLOCK)
    counts = tl.load(COUNTS + expert, expert < EXPERTS, other=0)
    rows = tl.cumsum(counts, axis=0)
    tiles = tl.cumsum((counts + BLOCK_M - 1) // BLOCK_M, axis=0)
    tl.store(ROW_OFFSETS, 0)
    tl.store(TILE_OFFSETS, 0)
    tl.store(ROW_OFFSETS + expert + 1, rows, expert < EXPERTS)
    tl.store(TILE_OFFSETS + expert + 1, tiles, expert < EXPERTS)
    tl.store(CURSORS + expert, rows - counts, expert < EXPERTS)


@triton.jit
def _scatter_routes(
    INDICES,
    CURSORS,
    TOKEN_INDICES,
    EXPERT_INDICES,
    REVERSE_INDICES,
    ROUTES: tl.constexpr,
    TOP_K: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = route < ROUTES
    expert, active = _expert_bucket(tl.load(INDICES + route, valid, other=0), EXPERTS)
    destination = tl.atomic_add(CURSORS + expert, 1, valid, sem="relaxed")
    tl.store(TOKEN_INDICES + destination, route // TOP_K, valid)
    tl.store(EXPERT_INDICES + destination, expert, valid)
    tl.store(REVERSE_INDICES + route, tl.where(active, destination, -1), valid)


def dispatch(indices: Tensor, num_experts: int, *, native_g16: bool = False) -> ExpertRouting:
    """Group accelerator int32/int64 top-k IDs into a fixed-size expert-major buffer.

    ``native_g16`` selects the fused Ascend routing used by the native int32
    G16 expert path; the default keeps the sort-based routing shared with the
    other Ascend paths.
    """
    if (
        indices.ndim != 2
        or not is_accelerator_device(indices.device)
        or indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("dispatch requires an accelerator int32 or int64 [tokens, top_k] tensor")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if indices.numel() > torch.iinfo(torch.int32).max:
        raise ValueError("dispatch offsets must fit in int32")
    indices = indices.contiguous()
    tokens, top_k = indices.shape
    routes = tokens * top_k
    if indices.device.type == "npu":
        from vllm_omni.platforms.npu.models.vidu_s3 import dispatch_expert_routes, dispatch_expert_routes_fused

        routes_fn = dispatch_expert_routes_fused if native_g16 else dispatch_expert_routes
        return ExpertRouting(*routes_fn(indices, num_experts, expert_tile_rows(routes, num_experts)))
    counts = torch.zeros(num_experts, device=indices.device, dtype=torch.int32)
    cursors = torch.empty_like(counts)
    row_offsets = torch.empty(num_experts + 1, device=indices.device, dtype=torch.int32)
    tile_offsets = torch.empty_like(row_offsets)
    token_indices = torch.empty(routes, device=indices.device, dtype=torch.int32)
    expert_indices = torch.empty_like(token_indices)
    reverse_indices = torch.empty((tokens, top_k), device=indices.device, dtype=torch.int32)
    with current_omni_platform.device(indices.device):
        if routes:
            _count_routes[(triton.cdiv(routes, 256),)](indices, counts, routes, num_experts, 256)
        _prefix_routes[(1,)](
            counts,
            row_offsets,
            tile_offsets,
            cursors,
            num_experts,
            triton.next_power_of_2(num_experts),
            expert_tile_rows(routes, num_experts, indices.device),
        )
        if routes:
            _scatter_routes[(triton.cdiv(routes, 256),)](
                indices,
                cursors,
                token_indices,
                expert_indices,
                reverse_indices,
                routes,
                top_k,
                num_experts,
                256,
            )
    return ExpertRouting(token_indices, expert_indices, reverse_indices, row_offsets, tile_offsets)


@triton.jit
def _quantize_expert_rows(
    X,
    TOKEN_INDICES,
    EXPERT_INDICES,
    INV_SMOOTH,
    QUANTIZED,
    ROW_SCALE,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
    GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(TOKEN_INDICES + row) if GATHER else row
    expert = tl.load(EXPERT_INDICES + row)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + source.to(tl.int64) * K + columns, columns < K, other=0).to(tl.float32)
    inverse = tl.load(INV_SMOOTH + expert.to(tl.int64) * PADDED_K + columns, columns < K, other=0)
    values = values * inverse
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-8) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + row.to(tl.int64) * PADDED_K + columns, quantized, columns < PADDED_K)
    tl.store(ROW_SCALE + row, scale)


@triton.jit
def _grouped_matmul(
    QUANTIZED,
    ROW_SCALE,
    WEIGHT,
    GROUP_SCALE,
    CHANNEL_SCALE,
    OUTPUT,
    ROW_OFFSETS,
    TILE_OFFSETS,
    ROW_BUCKET,  # autotune key only: power-of-two bucket of the routed rows
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FP16_DOT: tl.constexpr = False,
):
    tile = tl.program_id(1 if BLOCK_M == 64 else 0)
    if tile < tl.load(TILE_OFFSETS + EXPERTS):
        lower = 0
        upper = EXPERTS
        for _ in tl.static_range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            go_right = tl.load(TILE_OFFSETS + middle) <= tile
            lower = tl.where(go_right, middle, lower)
            upper = tl.where(go_right, upper, middle)
        expert = lower.to(tl.int64)
        local_tile = tile - tl.load(TILE_OFFSETS + expert)
        first_row = tl.load(ROW_OFFSETS + expert)
        last_row = tl.load(ROW_OFFSETS + expert + 1)
        rows = first_row + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        columns = tl.program_id(0 if BLOCK_M == 64 else 1) * BLOCK_N + tl.arange(0, BLOCK_N)
        lanes = tl.arange(0, BLOCK_K)
        acc_dtype: tl.constexpr = tl.float32 if FP16_DOT else tl.int32
        accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0 if FP16_DOT else 0, acc_dtype)
        for start in range(0, PADDED_K, BLOCK_K):
            k = start + lanes
            a = tl.load(
                QUANTIZED + rows[:, None].to(tl.int64) * PADDED_K + k[None, :],
                rows[:, None] < last_row,
                other=0,
            )
            byte = (k // 128) * 64 + k % 64
            packed = tl.load(
                WEIGHT + (expert * N + columns[None, :]) * (PADDED_K // 2) + byte[:, None],
                columns[None, :] < N,
                other=0,
            ).to(tl.int32)
            nibble = (packed >> (((k % 128) // 64) * 4)[:, None]) & 15
            scale = tl.load(
                GROUP_SCALE + (expert * N + columns[None, :]) * (PADDED_K // 16) + (k // 16)[:, None],
                columns[None, :] < N,
                other=0,
            ).to(tl.int32)
            magnitude = (nibble & 7) * scale
            b = tl.where((nibble & 8) != 0, -magnitude, magnitude).to(tl.int8)
            if FP16_DOT:
                accumulator = tl.dot(a.to(tl.float16), b.to(tl.float16), accumulator)
            else:
                accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
        row_scale = tl.load(ROW_SCALE + rows, rows < last_row, other=0)
        channel_scale = tl.load(CHANNEL_SCALE + expert * N + columns, columns < N, other=0)
        result = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
        tl.store(
            OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
            result,
            (rows[:, None] < last_row) & (columns[None, :] < N),
        )


# (BN, BK, warps, stages). Routing supplies BM independently.
_GROUPED_TILES_BY_CAPABILITY = {
    (8, 0): {(128, 128, 4, 3), (128, 64, 4, 4)},
    (12, 0): {(64, 64, 4, 3), (128, 64, 4, 4)},
}


def _prune_grouped_tiles(configs, named_args, **kwargs):
    """Skip K tiles wider than the expert input and the Triton ``BLOCK_K == PADDED_K == 128`` bug."""
    padded_k = named_args["PADDED_K"]
    x = named_args.get("QUANTIZED")
    capability = cuda_capability(x.device) if x is not None else None
    allowed = _GROUPED_TILES_BY_CAPABILITY.get(capability)
    # On H800 the routing tile alone predicted all 66 Pro TP4 winners.
    if capability == (9, 0) and (named_args["N"], padded_k) in ((512, 4096), (4096, 512)):
        if named_args["BLOCK_M"] == 32:
            allowed = {(128, 64, 4, 4)}
        elif named_args["BLOCK_M"] == 64:
            allowed = {(128, 128, 4, 3)}
    kept = []
    for config in configs:
        block_k = config.kwargs["BLOCK_K"]
        if block_k > padded_k or block_k == padded_k == 128:
            continue
        if allowed is not None:
            tile = (config.kwargs["BLOCK_N"], block_k, config.num_warps, config.num_stages)
            if tile not in allowed:
                continue
        kept.append(config)
    return kept


# BLOCK_M is fixed by the routing tile table, so only the column and K tiles
# are tuned. The first two are the previous fixed choices (BLOCK_K 128, or 64
# on sm_120). The INT32 dot is exact, so every candidate returns the same bits.
GROUPED_TILES = [
    triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=st)
    for bn, bk, w, st in (
        (64, 128, 4, 3),
        (64, 64, 4, 3),
        (128, 128, 4, 3),
        (128, 128, 8, 3),
        (128, 64, 4, 4),
        (128, 64, 8, 3),
        (256, 64, 8, 3),
        (64, 128, 4, 4),
        (64, 64, 4, 4),
    )
]

if not current_omni_platform.is_musa():
    _grouped_matmul_tuned = triton.autotune(
        configs=GROUPED_TILES,
        key=["ROW_BUCKET", "EXPERTS", "N", "PADDED_K", "BLOCK_M"],
        prune_configs_by={"early_config_prune": _prune_grouped_tiles},
        do_bench=bench_tile,
        cache_results=True,
    )(_grouped_matmul)


def _quantize_grouped_rows(
    x: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    padded_k: int,
    gather: bool,
) -> tuple[Tensor, Tensor]:
    rows = routing.token_indices.numel()
    quantized = torch.empty((rows, padded_k), device=x.device, dtype=torch.int8)
    row_scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(padded_k)
    _quantize_expert_rows[(rows,)](
        x,
        routing.token_indices,
        routing.expert_indices,
        inv_smooth,
        quantized,
        row_scale,
        x.shape[-1],
        padded_k,
        gather,
        block,
        num_warps=8 if block >= 8192 else 4,
        enable_fp_fusion=False,
    )
    return quantized, row_scale


def grouped_w4a8_linear(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    *,
    gather: bool = False,
) -> Tensor:
    """Apply contiguous K128/G16 expert weights with routing returned by dispatch."""
    if weight.dtype == torch.int32 and x.device.type == "npu":
        from vllm_omni.platforms.npu.models.vidu_s3 import native_g16_moe

        return native_g16_moe(x, weight, group_scale, channel_scale, inv_smooth, routing, gather=gather)
    if (
        x.ndim != 2
        or not is_accelerator_device(x.device)
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("Grouped W4A8 requires an accelerator floating-point activation matrix")
    if weight.ndim != 3 or min(weight.shape) < 1 or x.shape[1] < 1:
        raise ValueError("Grouped W4A8 requires nonempty [experts, N, packed K] weights")
    experts, n, _ = weight.shape
    padded_k = triton.cdiv(x.shape[1], 128) * 128
    if routing.reverse_indices.ndim != 2:
        raise ValueError("Grouped W4A8 routing requires [tokens, top_k] reverse indices")
    tokens, top_k = routing.reverse_indices.shape
    rows = tokens * top_k
    if x.shape[0] != (tokens if gather else rows):
        raise ValueError("Grouped W4A8 activation rows do not match routing")
    for name, tensor, shape, dtype in (
        ("weight", weight, (experts, n, padded_k // 2), torch.uint8),
        ("group_scale", group_scale, (experts, n, padded_k // 16), torch.uint8),
        ("channel_scale", channel_scale, (experts, n), torch.float32),
        ("inv_smooth", inv_smooth, (experts, padded_k), torch.float32),
        ("token_indices", routing.token_indices, (rows,), torch.int32),
        ("expert_indices", routing.expert_indices, (rows,), torch.int32),
        ("reverse_indices", routing.reverse_indices, (tokens, top_k), torch.int32),
        ("row_offsets", routing.row_offsets, (experts + 1,), torch.int32),
        ("tile_offsets", routing.tile_offsets, (experts + 1,), torch.int32),
    ):
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f"Grouped W4A8 {name} must be contiguous, shape {shape}, dtype {dtype}, device {x.device}")
    x = x.contiguous()
    output = torch.empty((rows, n), device=x.device, dtype=x.dtype)
    if x.device.type == "npu" and rows:
        from vllm_omni.platforms.npu.models.vidu_s3 import grouped_w4a8_into

        grouped_w4a8_into(
            x,
            weight,
            group_scale,
            channel_scale,
            inv_smooth,
            routing.row_offsets,
            routing.token_indices if gather else None,
            output,
        )
        return output
    if rows:
        block_m = expert_tile_rows(rows, experts, x.device)
        row_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
        row_bucket = triton.next_power_of_2(rows)
        with current_omni_platform.device(x.device):
            quantized, row_scale = _quantize_grouped_rows(x, inv_smooth, routing, padded_k, gather)
            if not current_omni_platform.is_cuda():
                is_musa = x.device.type == "musa"
                col_tiles = triton.cdiv(n, 64)
                if block_m == 64:
                    grid = (col_tiles, row_tiles)
                else:
                    grid = (row_tiles, col_tiles)
                _grouped_matmul[grid](
                    quantized,
                    row_scale,
                    weight,
                    group_scale,
                    channel_scale,
                    output,
                    routing.row_offsets,
                    routing.tile_offsets,
                    row_bucket,
                    experts,
                    n,
                    padded_k,
                    experts.bit_length(),
                    block_m,
                    64,
                    64 if is_musa else 128,
                    is_musa,
                    num_warps=4,
                    num_stages=1 if is_musa else 3,
                    enable_fp_fusion=False,
                )
            else:

                def grid(meta):
                    col_tiles = triton.cdiv(n, meta["BLOCK_N"])
                    if block_m == 64:
                        return (col_tiles, row_tiles)
                    return (row_tiles, col_tiles)

                _grouped_matmul_tuned[grid](
                    quantized,
                    row_scale,
                    weight,
                    group_scale,
                    channel_scale,
                    output,
                    routing.row_offsets,
                    routing.tile_offsets,
                    row_bucket,
                    experts,
                    n,
                    padded_k,
                    experts.bit_length(),
                    block_m,
                    enable_fp_fusion=False,
                )
    return output


@triton.jit
def _grouped_int8_matmul(
    QUANTIZED,
    ROW_SCALE,
    WEIGHT,
    CHANNEL_SCALE,
    OUTPUT,
    ROW_OFFSETS,
    TILE_OFFSETS,
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``_grouped_matmul`` on weights already expanded to INT8 by ``expand_w4a8_weight``.

    The expanded values are exactly the ones the packed kernel builds from the
    nibbles and group scales, and the INT32 dot is exact, so the result has the
    same bits without decoding the weights in the inner loop.
    """
    tile = tl.program_id(1 if BLOCK_M == 64 else 0)
    if tile < tl.load(TILE_OFFSETS + EXPERTS):
        lower = 0
        upper = EXPERTS
        for _ in tl.static_range(SEARCH_STEPS):
            middle = (lower + upper) // 2
            go_right = tl.load(TILE_OFFSETS + middle) <= tile
            lower = tl.where(go_right, middle, lower)
            upper = tl.where(go_right, upper, middle)
        expert = lower.to(tl.int64)
        local_tile = tile - tl.load(TILE_OFFSETS + expert)
        first_row = tl.load(ROW_OFFSETS + expert)
        last_row = tl.load(ROW_OFFSETS + expert + 1)
        rows = first_row + local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        columns = tl.program_id(0 if BLOCK_M == 64 else 1) * BLOCK_N + tl.arange(0, BLOCK_N)
        lanes = tl.arange(0, BLOCK_K)
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
        for start in range(0, PADDED_K, BLOCK_K):
            k = start + lanes
            a = tl.load(
                QUANTIZED + rows[:, None].to(tl.int64) * PADDED_K + k[None, :],
                rows[:, None] < last_row,
                other=0,
            )
            b = tl.load(
                WEIGHT + (expert * N + columns[None, :]) * PADDED_K + k[:, None],
                columns[None, :] < N,
                other=0,
            )
            accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
        row_scale = tl.load(ROW_SCALE + rows, rows < last_row, other=0)
        channel_scale = tl.load(CHANNEL_SCALE + expert * N + columns, columns < N, other=0)
        result = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
        tl.store(
            OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
            result,
            (rows[:, None] < last_row) & (columns[None, :] < N),
        )


def grouped_int8_weight_linear(
    x: Tensor,
    weight: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    *,
    gather: bool = False,
) -> Tensor:
    """``grouped_w4a8_linear`` on ``[experts, N, padded K]`` weights from ``expand_w4a8_weight``: same bits."""
    experts, n, padded_k = weight.shape
    tokens, top_k = routing.reverse_indices.shape
    rows = tokens * top_k
    if x.shape[0] != (tokens if gather else rows):
        raise ValueError("Grouped INT8 activation rows do not match routing")
    x = x.contiguous()
    output = torch.empty((rows, n), device=x.device, dtype=x.dtype)
    if not rows:
        return output
    block_m = expert_tile_rows(rows, experts, x.device)
    row_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
    # Narrower columns won on different Pro TP4 FC2 routing tiles on A800 and H800.
    block_n = 128
    if (n, padded_k) == (4096, 512) and (cuda_capability(x.device), block_m) in (((8, 0), 64), ((9, 0), 32)):
        block_n = 64
    block_k = 64 if padded_k == 128 else 128
    col_tiles = triton.cdiv(n, block_n)
    grid = (col_tiles, row_tiles) if block_m == 64 else (row_tiles, col_tiles)
    with current_omni_platform.device(x.device):
        quantized, row_scale = _quantize_grouped_rows(x, inv_smooth, routing, padded_k, gather)

        _grouped_int8_matmul[grid](
            quantized,
            row_scale,
            weight,
            channel_scale,
            output,
            routing.row_offsets,
            routing.tile_offsets,
            experts,
            n,
            padded_k,
            experts.bit_length(),
            block_m,
            block_n,
            block_k,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
    return output


def grouped_bf16_linear(x: Tensor, weight: Tensor, routing: ExpertRouting, *, gather: bool = False) -> Tensor:
    """Execute routed BF16 expert projections with backend dispatch."""
    if gather:
        x = x.index_select(0, routing.token_indices.long())
    if not x.shape[0]:
        return x.new_empty((0, weight.shape[-1]))
    if x.device.type == "npu":
        from vllm_omni.platforms.npu.models.vidu_s3 import grouped_bf16_linear as npu_grouped_bf16_linear

        return npu_grouped_bf16_linear(x, weight, routing.row_offsets)
    offsets = routing.row_offsets.tolist()
    output = x.new_empty((x.shape[0], weight.shape[-1]))
    for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start < end:
            output[start:end] = x[start:end] @ weight[expert]
    return output
