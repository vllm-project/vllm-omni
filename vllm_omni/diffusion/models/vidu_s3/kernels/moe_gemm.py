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
failure is a Triton compiler bug, not a logical defect.  The workaround is to
set ``BLOCK_K = 64`` so the K loop runs two iterations; the kernel emits
identical results and passes on all tested architectures.  Whenever the device
capability is (12, x) we therefore override ``BLOCK_K`` to 64 at dispatch time.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform


def _safe_block_k(device: torch.device) -> int:
    """Return 64 on Blackwell (sm_120+) to work around a Triton 3.x compiler bug."""
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 12:
            return 64
    return 128


class ExpertRouting(NamedTuple):
    token_indices: Tensor
    expert_indices: Tensor
    reverse_indices: Tensor  # [tokens, top_k] -> dispatched row
    row_offsets: Tensor
    tile_offsets: Tensor  # [experts + 1], exclusive prefix of row tiles


def expert_tile_rows(rows: int, experts: int) -> int:
    if rows >= 48 * experts:
        return 64
    return 32 if rows >= 16 * experts else 16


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


def dispatch(indices: Tensor, num_experts: int) -> ExpertRouting:
    """Group CUDA int32/int64 top-k IDs into a fixed-size expert-major buffer."""
    if (
        indices.ndim != 2
        or indices.device.type not in ("cuda", "npu")
        or indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("dispatch requires a CUDA or NPU int32 or int64 [tokens, top_k] tensor")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if indices.numel() > torch.iinfo(torch.int32).max:
        raise ValueError("dispatch offsets must fit in int32")
    indices = indices.contiguous()
    tokens, top_k = indices.shape
    routes = tokens * top_k
    if indices.device.type == "npu":
        ids = indices.flatten()
        active = (ids >= 0) & (ids < num_experts)
        ids = torch.where(active, ids, 0).to(torch.int32)
        order = torch.argsort(ids, stable=True)
        expert_ids = ids[order]
        counts = torch.bincount(ids.cpu().long(), minlength=num_experts).to(indices.device)
        prefix = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
        tile = expert_tile_rows(routes, num_experts)
        tile_prefix = torch.nn.functional.pad(((counts + tile - 1) // tile).cumsum(0), (1, 0)).to(torch.int32)
        reverse = torch.empty(routes, dtype=torch.int32, device=indices.device)
        reverse.scatter_(0, order, torch.arange(routes, dtype=torch.int32, device=indices.device))
        reverse.masked_fill_(~active, -1)
        return ExpertRouting(
            (order // top_k).to(torch.int32), expert_ids, reverse.view(tokens, top_k), prefix, tile_prefix
        )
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
            expert_tile_rows(routes, num_experts),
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
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    PADDED_K: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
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
        accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)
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
            accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
        row_scale = tl.load(ROW_SCALE + rows, rows < last_row, other=0)
        channel_scale = tl.load(CHANNEL_SCALE + expert * N + columns, columns < N, other=0)
        result = (accumulator.to(tl.float32) * row_scale[:, None]) * channel_scale[None, :]
        tl.store(
            OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
            result,
            (rows[:, None] < last_row) & (columns[None, :] < N),
        )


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
    if (
        x.ndim != 2
        or x.device.type not in ("cuda", "npu")
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("Grouped W4A8 requires a CUDA or NPU floating-point activation matrix")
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
    if rows and x.device.type == "npu":
        from .gemm import _npu_w4a8_reference

        offsets = routing.row_offsets.cpu().tolist()
        for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
            if start == end:
                continue
            values = x[routing.token_indices[start:end].long()] if gather else x[start:end]
            output[start:end] = _npu_w4a8_reference(
                values, weight[expert], group_scale[expert], channel_scale[expert], inv_smooth[expert]
            )
    elif rows:
        block_m = expert_tile_rows(rows, experts)
        row_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
        col_tiles = triton.cdiv(n, 64)
        grid = (col_tiles, row_tiles) if block_m == 64 else (row_tiles, col_tiles)
        with current_omni_platform.device(x.device):
            quantized, row_scale = _quantize_grouped_rows(x, inv_smooth, routing, padded_k, gather)
            block_k = _safe_block_k(x.device)
            _grouped_matmul[grid](
                quantized,
                row_scale,
                weight,
                group_scale,
                channel_scale,
                output,
                routing.row_offsets,
                routing.tile_offsets,
                experts,
                n,
                padded_k,
                experts.bit_length(),
                block_m,
                64,
                block_k,
                num_warps=4,
                num_stages=3,
                enable_fp_fusion=False,
            )
    return output
