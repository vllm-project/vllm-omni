# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend kernel and layout adapters for Vidu S3."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import ExpertRouting


logger = init_logger(__name__)


def supports_avatar_acceleration(device: torch.device) -> bool:
    """Match the Ascend model validated with both accelerated Avatar variants."""
    import torch_npu

    return torch_npu.npu.get_device_name(device).startswith("Ascend910B4")


@contextmanager
def fast_runtime_settings() -> Iterator[None]:
    """Use ACLNN kernels for this request and restore the TorchNPU process settings."""
    import torch_npu

    with ExitStack() as restore:
        # TorchNPU exposes the internal-format flag via a write-only property.
        if torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable":
            restore.callback(setattr, torch.npu.config, "allow_internal_format", True)
            torch.npu.config.allow_internal_format = False
        if not torch.npu.is_jit_compile_false():
            restore.callback(torch.npu.set_compile_mode, jit_compile=True)
            torch.npu.set_compile_mode(jit_compile=False)
        yield


def fused_swiglu(projected: Tensor) -> Tensor:
    import torch_npu

    return torch_npu.npu_swiglu(projected, dim=-1)


def refiner_rms_norm(values: Tensor, weight: Tensor | None = None) -> Tensor:
    import torch_npu

    if weight is None:
        weight = values.new_ones(values.shape[-1])
    return torch_npu.npu_rms_norm(values.contiguous(), weight.contiguous(), epsilon=1e-6)[0]


def _quantize_int8(values: Tensor, scales: Tensor) -> Tensor:
    """Round using a split-scale residual at the last finite INT8 boundary."""
    midpoint = (values / scales).abs_().floor_().clamp_max_(126).add_(0.5).mul_(values.sign())
    scale_hi = scales.bfloat16().float()
    residual = values - midpoint * scale_hi
    residual.sub_(midpoint * (scales - scale_hi)).div_(scales)
    return midpoint.add_(residual).round_().clamp_(-127, 127).to(torch.int8)


def groupwise_int8_linear(
    flat: Tensor,
    grouped_weights: Tensor,
    weight_scale: Tensor,
    *,
    min_amax: float,
) -> Tensor:
    """Accumulate INT8 dot products with FP32 scales in bounded group and row tiles.

    Splitting the scale preserves the residual near an INT8 rounding boundary.
    Limiting the midpoint to the last boundary keeps the residual products finite.
    """
    import torch_npu

    m = flat.shape[0]
    n, groups, group_width = grouped_weights.shape
    rows = flat.reshape(m, groups, group_width).float()
    activation_scale = rows.abs().amax(dim=-1).clamp_min(min_amax) * (1.0 / 127.0)
    row_scales = activation_scale.unsqueeze(-1)
    quantized = _quantize_int8(rows, row_scales)
    del rows

    result = torch.zeros((m, n), dtype=torch.float32, device=flat.device)
    group_tile = min(8, groups)
    row_tile = max(16, min(m, (4 << 20) // (group_tile * n)))
    unit_scale = torch.ones(n, dtype=torch.float32, device=flat.device)
    for start in range(0, groups, group_tile):
        stop = start + group_tile
        right = grouped_weights[:, start:stop, :].permute(1, 0, 2).contiguous().transpose(-1, -2)
        scale = weight_scale[:, start:stop].transpose(0, 1).unsqueeze(1)
        for row in range(0, m, row_tile):
            end = row + row_tile
            left = quantized[row:end, start:stop, :].transpose(0, 1).contiguous()
            dot = torch_npu.npu_quant_matmul(left, right, unit_scale, output_dtype=torch.int32)
            row_scale = activation_scale[row:end, start:stop].transpose(0, 1).unsqueeze(-1)
            result[row:end].add_((dot.float() * (row_scale * scale)).sum(dim=0))
    return result.to(flat.dtype)


def fused_attention_bnsd(query: Tensor, key: Tensor, value: Tensor, *, fast: bool = False) -> Tensor:
    """Run unmasked BNSD attention with the Ascend fused operator."""
    import torch_npu

    if fast and query.dtype == torch.bfloat16 and max(query.shape[-2], key.shape[-2]) <= 65535:
        return torch_npu.npu_fused_infer_attention_score(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            num_heads=query.shape[1],
            num_key_value_heads=key.shape[1],
            input_layout="BNSD",
            scale=query.shape[-1] ** -0.5,
            pre_tokens=65535,
            next_tokens=65535,
        )[0]

    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.shape[1],
        "BNSD",
        scale=query.shape[-1] ** -0.5,
        pre_tockens=2147483647,
        next_tockens=2147483647,
    )[0]


def _fused_multiply_add(left: Tensor, right: Tensor, addend: Tensor) -> Tensor:
    """Recover FP32 product and sum rounding errors before rounding the result.

    The Ascend addcmul path rounds the product before adding. Splitting each
    input into high and low significand parts preserves the missing residual.
    """
    left_high = left.view(torch.int32).bitwise_and(~0xFFF).view(torch.float32)
    right_high = right.view(torch.int32).bitwise_and(~0xFFF).view(torch.float32)
    left_low, right_low = left - left_high, right - right_high
    product = left * right
    product_error = (((left_high * right_high - product) + left_high * right_low) + left_low * right_high) + (
        left_low * right_low
    )
    total = product + addend
    recovered_addend = total - product
    sum_error = (product - (total - recovered_addend)) + (addend - recovered_addend)
    return total + (product_error + sum_error)


def apply_grouped_rotary(
    x: Tensor,
    cosine: Tensor,
    sine: Tensor,
    widths: tuple[int, ...],
    *,
    fused: bool,
    low_precision: bool,
    dtype: torch.dtype,
) -> Tensor:
    """Apply split-half rotations with a separate phase table for each channel group."""
    if x.ndim == 3:
        cosine, sine = cosine[:, None, :], sine[:, None, :]
    rotated: list[Tensor] = []
    channel = 0
    for width in widths:
        half = width // 2
        left, right = x[..., channel : channel + width].float().split(half, dim=-1)
        cos = cosine[..., channel // 2 : channel // 2 + half].float()
        sin = sine[..., channel // 2 : channel // 2 + half].float()
        if low_precision:
            rotated.extend(
                (
                    (left * cos).to(x.dtype) - (right * sin).to(x.dtype),
                    (right * cos).to(x.dtype) + (left * sin).to(x.dtype),
                )
            )
        elif fused:
            rotated.extend((_fused_multiply_add(left, cos, -right * sin), _fused_multiply_add(right, cos, left * sin)))
        else:
            rotated.extend((left * cos - right * sin, right * cos + left * sin))
        channel += width
    rotated.append(x[..., channel:])
    return torch.cat([part.to(dtype) for part in rotated], dim=-1)


def _unpack_w4a8_weights(weight: Tensor, group_scale: Tensor, padded_k: int) -> Tensor:
    """Expand sign-magnitude K128/G16 weights using integer-exact FP16 arithmetic."""
    blocks = (*weight.shape[:-1], padded_k // 128)
    packed = weight.view(*blocks, 4, 16).half()
    scales = group_scale.view(*blocks, 2, 4, 1).half()
    upper = torch.floor(packed * (1.0 / 16))
    lower = packed - 16 * upper
    del packed

    low_sign = torch.floor(lower * (1.0 / 8))
    high_sign = torch.floor(upper * (1.0 / 8))
    low = (lower - 8 * low_sign) * (1 - 2 * low_sign) * scales.select(-3, 0)
    high = (upper - 8 * high_sign) * (1 - 2 * high_sign) * scales.select(-3, 1)
    # Keep the modulo-256 result of the uint8 product and int8 sign in the reference.
    low = low - 256 * torch.floor((low + 128) * (1.0 / 256))
    high = high - 256 * torch.floor((high + 128) * (1.0 / 256))
    return torch.stack((low, high), dim=-3).to(torch.int8).view(*weight.shape[:-1], padded_k)


def w4a8_linear(
    flat: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
) -> Tensor:
    """Unpack K128/G16 weights and apply row and channel scales on Ascend.

    In each 64-byte block, the low and high nibbles hold separate halves of
    the 128 input channels. Four group scales apply to each half.
    """
    import torch_npu

    padded_k = inv_smooth.shape[-1]
    unpacked = _unpack_w4a8_weights(weight, group_scale, padded_k)

    values = flat.float() * inv_smooth[..., None, : flat.shape[-1]]
    row_scale = values.abs().amax(dim=-1, keepdim=True).clamp_min_(1.0e-8) * (1.0 / 127.0)
    quantized = _quantize_int8(values, row_scale)
    del values
    if padded_k != flat.shape[-1]:
        quantized = F.pad(quantized, (0, padded_k - flat.shape[-1]))

    unit_scale = torch.ones(weight.shape[-2], dtype=torch.float32, device=flat.device)
    dot = torch_npu.npu_quant_matmul(quantized, unpacked.transpose(-1, -2), unit_scale, output_dtype=torch.int32)
    return dot.float().mul_(row_scale).mul_(channel_scale.unsqueeze(-2)).to(flat.dtype)


def dispatch_expert_routes(
    indices: Tensor, num_experts: int, block_rows: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build the expert-major routing buffers used by the Ascend projections."""
    selected = indices.flatten()
    valid = (selected >= 0) & (selected < num_experts)
    buckets = selected.masked_fill(~valid, 0).int()
    experts, order = buckets.sort()
    routes = torch.arange(selected.numel(), device=indices.device, dtype=torch.int32)
    reverse = torch.empty_like(routes).scatter_(0, order, routes)
    reverse.masked_fill_(~valid, -1)
    counts = routes.new_zeros(num_experts)
    counts.scatter_add_(0, buckets.long(), torch.ones_like(routes))
    tiles = (counts + block_rows - 1) // block_rows
    start = counts.new_zeros(1)
    token_indices = (order // max(indices.shape[1], 1)).int()
    return (
        token_indices,
        experts,
        reverse.view_as(indices),
        torch.cat((start, counts.cumsum(0, dtype=torch.int32))),
        torch.cat((start, tiles.cumsum(0, dtype=torch.int32))),
    )


def dispatch_topk_routes(indices: Tensor, num_experts: int) -> ExpertRouting:
    """Route in-range TopK indices with the vendor's prefix and reverse map."""
    import torch_npu

    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import ExpertRouting

    tokens, topk = indices.shape
    indices = indices.int().contiguous()
    # Routing uses only the indices; the BF16 payload is ignored.
    dummy = torch.empty((tokens, 16), device=indices.device, dtype=torch.bfloat16)
    _, reverse, offsets, _ = torch_npu.npu_moe_init_routing_v2(
        dummy, indices, expert_num=num_experts, active_num=tokens * topk,
        expert_tokens_num_flag=True, expert_tokens_num_type=0,
        active_expert_range=[0, num_experts], quant_mode=-1, row_idx_type=0,
    )
    if os.environ.get("VIDU_PRO_FUSED_ROUTE_MAP") == "1":
        from .vidu_s3_w4a8 import invert_routes

        token_indices, expert_indices = invert_routes(indices, reverse)
    else:
        dest = reverse.long()
        routes = torch.arange(tokens * topk, device=indices.device, dtype=torch.int32)
        token_indices = torch.empty_like(reverse).scatter_(0, dest, routes // topk)
        expert_indices = torch.empty_like(reverse).scatter_(0, dest, indices.flatten())
    # Cached grouped matmul consumes row prefixes and doesn't tile per expert.
    return ExpertRouting(token_indices, expert_indices, reverse.view_as(indices), F.pad(offsets, (1, 0)), offsets[:0])


class NativeExpertCounts(NamedTuple):
    token_indices: Tensor
    expert_indices: Tensor
    reverse_indices: Tensor
    group_counts: Tensor
    tile_offsets: Tensor

    @property
    def row_offsets(self):
        return F.pad(self.group_counts.cumsum(0), (1, 0))


def dispatch_packed_fc1_routes(
    indices: Tensor, num_experts: int, packed: tuple[Tensor, Tensor],
) -> tuple[ExpertRouting, tuple[Tensor, Tensor]]:
    """Move already quantized rows in the same sort that produces the TopK map."""
    import torch_npu

    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import ExpertRouting

    from .vidu_s3_w4a8 import route_fc1_metadata

    quant, scales = packed
    indices = indices.int().contiguous()
    native_counts = os.getenv("VIDU_PRO_NATIVE_EXPERT_COUNTS") == "1"
    routed, reverse, offsets, _ = torch_npu.npu_moe_init_routing_v2(
        quant, indices, expert_num=num_experts, active_num=indices.numel(),
        expert_tokens_num_flag=True, expert_tokens_num_type=int(native_counts),
        active_expert_range=[0, num_experts], quant_mode=-1, row_idx_type=0,
    )
    experts, routed_scales = route_fc1_metadata(indices, reverse, scales)
    if native_counts:
        return (NativeExpertCounts(reverse[:0], experts, reverse.view_as(indices), offsets.long(), offsets[:0]),
                (routed, routed_scales))
    return (
        ExpertRouting(reverse[:0], experts, reverse.view_as(indices), F.pad(offsets, (1, 0)), offsets[:0]),
        (routed, routed_scales),
    )


def _expert_row_batches(row_offsets: list[int]) -> Iterator[tuple[list[tuple[int, int, int]], int]]:
    """Bound each batch to eight experts and 4096 padded rows.

    An expert with more than 4096 rows runs alone. Within a batch the
    largest expert can have at most twice as many rows as the smallest.
    """
    active = [(expert, lo, hi) for expert, (lo, hi) in enumerate(zip(row_offsets, row_offsets[1:])) if lo < hi]
    active.sort(key=lambda entry: entry[2] - entry[1], reverse=True)
    batch: list[tuple[int, int, int]] = []
    max_rows = 0
    for entry in active:
        rows = entry[2] - entry[1]
        if batch and (len(batch) == 8 or (len(batch) + 1) * max_rows > 4096 or max_rows > 2 * rows):
            yield batch, max_rows
            batch = []
        if not batch:
            max_rows = rows
        batch.append(entry)
    if batch:
        yield batch, max_rows


def grouped_w4a8_into(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    row_offsets: Tensor,
    token_indices: Tensor | None,
    output: Tensor,
) -> None:
    """Unpack bounded batches of experts with similar token counts."""
    for batch, max_rows in _expert_row_batches(row_offsets.cpu().tolist()):
        expert_ids = torch.tensor([expert for expert, _, _ in batch], device=x.device)
        first_rows = row_offsets.index_select(0, expert_ids)
        last_rows = row_offsets.index_select(0, expert_ids + 1) - 1
        lanes = torch.arange(max_rows, device=x.device)
        rows = torch.minimum(first_rows[:, None] + lanes, last_rows[:, None]).flatten()
        if token_indices is not None:
            rows = token_indices.index_select(0, rows).long()
        values = x.index_select(0, rows).reshape(len(batch), max_rows, x.shape[-1])
        results = w4a8_linear(
            values,
            weight.index_select(0, expert_ids),
            group_scale.index_select(0, expert_ids),
            channel_scale.index_select(0, expert_ids),
            inv_smooth.index_select(0, expert_ids),
        )
        for index, (_, lo, hi) in enumerate(batch):
            output[lo:hi] = results[index, : hi - lo]


def prepare_w4a8_expert_matmul(weight: Tensor, group_scale: Tensor) -> Tensor:
    """Expand W4/G16 to its exact signed INT8 coefficients once, in [E,K,N] order."""
    experts, channels, half_k = weight.shape
    transposed = os.environ.get("VIDU_PRO_TRANSPOSED_EXPERTS") == "1"
    shape = (experts, channels, 2 * half_k) if transposed else (experts, 2 * half_k, channels)
    expanded = weight.new_empty(shape, dtype=torch.int8)
    # Bound the temporary unpack buffers instead of expanding a whole TP shard at once.
    for start in range(0, experts, 8):
        end = min(start + 8, experts)
        unpacked = _unpack_w4a8_weights(weight[start:end], group_scale[start:end], 2 * half_k)
        expanded[start:end].copy_(unpacked if transposed else unpacked.transpose(1, 2))
    # The same logical [E,K,N] tensor selects GMM's transposed-weight path.
    if transposed and shape == (256, 512, 4096) and os.environ.get("VIDU_PRO_NZ_FC1") == "1":
        import torch_npu

        previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
        try:
            torch.npu.config.allow_internal_format = True
            expanded = torch_npu.npu_format_cast(expanded, 29)
        finally:
            torch.npu.config.allow_internal_format = previous
    return expanded.transpose(1, 2) if transposed else expanded


def prepare_w4a8_dense_matmul(weight: Tensor, group_scale: Tensor) -> Tensor:
    return _unpack_w4a8_weights(weight, group_scale, weight.shape[-1] * 2)


def w4a8_dense_cached(
    x: Tensor, weight: Tensor, channels: Tensor, smooth: Tensor, unit_scale: Tensor,
) -> Tensor:
    from .vidu_s3_w4a8 import pack_rows

    flat = x.reshape(-1, x.shape[-1]).contiguous()
    if flat.shape[0] == 0:
        return x.new_empty((*x.shape[:-1], weight.shape[0]))
    quant, scale = pack_rows(flat, smooth)
    out = w4a8_dense_from_packed(quant, scale, weight, channels, unit_scale, x.dtype)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def w4a8_dense_from_packed(
    quant: Tensor, scale: Tensor, weight: Tensor, channels: Tensor, unit_scale: Tensor, dtype: torch.dtype,
) -> Tensor:
    import torch_npu

    from .vidu_s3_w4a8 import scale_rows

    dot = torch_npu.npu_quant_matmul(quant, weight.t(), unit_scale, output_dtype=torch.int32)
    return scale_rows(dot, scale, channels, dtype)


def grouped_w4a8_cached(
    x: Tensor,
    weight: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    *,
    gather: bool,
    fused: bool = False,
    combine_weights: Tensor | None = None,
    share_input_quant: bool = False,
    all_routes_valid: bool = False,
    packed_input: tuple[Tensor, Tensor] | None = None,
    routed_input: tuple[Tensor, Tensor] | None = None,
    fc2_combine_stream: torch.npu.Stream | None = None,
    fc2_reduce: tuple[torch.npu.Stream, torch.distributed.ProcessGroup] | None = None,
    return_planes: bool = False,
    tile_mark=None,
    token_ids=None,
) -> Tensor:
    """Preserve W4A8 quantization, INT32 dot products, and the two FP32 scale multiplications."""
    import torch_npu

    rows = routing.expert_indices.numel()
    if rows == 0:
        return x.new_empty((0, channel_scale.shape[-1]))
    if routed_input is not None:
        quantized, row_scale = routed_input
    elif fused:
        from .vidu_s3_w4a8 import pack_rows

        if share_input_quant and gather:
            token_quantized, token_scale = pack_rows(x, inv_smooth[:1]) if packed_input is None else packed_input
            selected = routing.token_indices.long()
            quantized = token_quantized.index_select(0, selected)
            row_scale = token_scale.index_select(0, selected)
        else:
            quantized, row_scale = pack_rows(
                x, inv_smooth, expert=routing.expert_indices, token=routing.token_indices if gather else None,
            )
    else:
        selected = x.index_select(0, routing.token_indices.long()) if gather else x
        experts = routing.expert_indices.long()
        values = selected.float() * inv_smooth.index_select(0, experts)[:, : x.shape[-1]]
        row_scale = values.abs().amax(dim=-1, keepdim=True).clamp_min_(1.0e-8) * (1.0 / 127.0)
        quantized = _quantize_int8(values, row_scale)
        if quantized.shape[-1] != weight.shape[1]:
            quantized = F.pad(quantized, (0, weight.shape[1] - quantized.shape[-1]))
    direct_counts = isinstance(routing, NativeExpertCounts) and fc2_combine_stream is not None
    group_ends = routing.group_counts if direct_counts else routing.row_offsets[1:].long()
    if fc2_combine_stream is not None:
        if gather or not all_routes_valid or combine_weights is None or combine_weights.size(-1) != 8:
            raise ValueError("Tiled FC2 requires complete native Top8 routes")
        from .vidu_s3_w4a8 import combine_fc2_columns

        main = torch.npu.current_stream(x.device)
        column_weights = weight if isinstance(weight, tuple) else weight.unbind(0)
        factors = combine_weights.contiguous()
        split_tail = len(column_weights) == 5
        side = fc2_combine_stream if len(factors) >= 512 else main
        if fc2_reduce is None:
            out = x.new_empty((len(factors), 4096))
        else:
            reduce_stream, group = fc2_reduce
            size = torch.distributed.get_world_size(group)
            direct_sum = os.environ.get("VIDU_PRO_DIRECT_FC2_SUM") == "1"
            exchange = ((direct_sum or os.environ.get("VIDU_PRO_EXCHANGE_FC2_SUM") == "1") and size == 4
                        and len(factors) == 3096 and len(column_weights) == 4 and not return_planes
                        and x.dtype == torch.bfloat16)
            pending = []
            outputs = []
            joined = x.new_empty((774,4096)) if exchange and direct_sum else None
            pair_reduce = (os.environ.get("VIDU_PRO_PAIR_FC2_REDUCE") == "1" and not exchange
                           and len(factors) == 3096 and len(column_weights) == 4 and not return_planes)
            planes = x.new_empty((4, len(factors)//size, 1024)) if return_planes and len(column_weights) == 4 else None
        # Keep the main stream's allocations alive until it has enqueued
        # the join. Their reuse on that stream is then ordered behind the
        # side stream, without one allocator event per tile.
        inflight = []
        if tile_mark:
            observer = torch.npu.Stream(device=x.device)
            tile_mark("tile_begin")
        # Each tile has the full reduction dimension, so its INT32 dot
        # products and all eight scale/round/add operations are unchanged.
        column_offset = 0
        for i, cols in enumerate(column_weights):
            if tile_mark: tile_mark(f"tile_d{i}s")
            dot = torch_npu.npu_grouped_matmul(
                [quantized], [cols.transpose(1, 2)], group_list=group_ends,
                group_type=0, group_list_type=int(direct_counts), split_item=3, output_dtype=torch.int32,
            )[0]
            if tile_mark: tile_mark(f"tile_d{i}e")
            if side is not main:
                side.wait_stream(main)
                inflight.append(dot)
            paired = fc2_reduce is not None and not split_tail and (dot.shape[1] == 512 or pair_reduce)
            if fc2_reduce is None:
                tile = out
            elif not paired or i % 2 == 0:
                tile = x.new_empty((len(factors), dot.shape[1] * (2 if paired else 1)))
            with torch.npu.stream(side):
                if tile_mark: tile_mark(f"tile_c{i}s")
                combine_fc2_columns(
                    dot, row_scale, channel_scale, routing.expert_indices, routing.reverse_indices,
                    factors, tile, column_offset,
                    tile_offset=(i % 2) * dot.shape[1] if paired else None,
                    token_ids=token_ids,
                )
                if tile_mark: tile_mark(f"tile_c{i}e")
            column_offset += dot.shape[1]
            if fc2_reduce is not None and (not paired or i % 2):
                output = (torch.empty_like(tile) if exchange else
                          planes[i] if planes is not None else x.new_empty((len(factors) // size, tile.shape[1])))
                reduce_stream.wait_stream(side)
                with torch.npu.stream(reduce_stream):
                    if exchange:
                        work = torch.distributed.all_to_all_single(output, tile, group=group, async_op=True)
                        if joined is not None:
                            from .vidu_s3_w4a8 import write_tp4_column
                            work.wait()
                            write_tp4_column(output, joined, i)
                        else:
                            pending.append(work)
                    else:
                        pending.append(torch.distributed.reduce_scatter_tensor(output, tile, group=group, async_op=True))
                if tile_mark and not exchange:
                    with torch.npu.stream(observer):
                        pending[-1].wait()
                        tile_mark(f"tile_r{i}e")
                inflight.append(tile)
                outputs.append(output)
        if fc2_reduce is not None:
            # Waiting on HCCL also orders each preceding combine and the
            # corresponding dot before the allocator can reuse the buffers.
            for work in pending:
                work.wait()
            if tile_mark: tile_mark("tile_join")
            if joined is not None:
                main.wait_stream(reduce_stream)
                return joined
            if exchange:
                from .vidu_s3_w4a8 import join_tp4_columns
                return join_tp4_columns(outputs)
            return planes if planes is not None else torch.cat(outputs, dim=1)
        if side is not main:
            main.wait_stream(side)
        return out
    dot = torch_npu.npu_grouped_matmul(
        [quantized], [weight], group_list=group_ends,
        group_type=0, group_list_type=0, split_item=3, output_dtype=torch.int32,
    )[0]
    if combine_weights is not None:
        from .vidu_s3_w4a8 import scale_combine

        return scale_combine(
            dot, row_scale, channel_scale, routing.expert_indices, routing.reverse_indices, combine_weights,
            all_routes_valid=all_routes_valid,
        )
    if fused:
        from .vidu_s3_w4a8 import scale_rows

        return scale_rows(dot, row_scale, channel_scale, x.dtype, expert=routing.expert_indices)
    return dot.float().mul_(row_scale).mul_(channel_scale.index_select(0, experts)).to(x.dtype)


def shuffle_weighted_sum(
    inputs: torch.Tensor, output: torch.Tensor, permutation: torch.Tensor, weights: torch.Tensor
) -> None:
    """Combine routed expert outputs in FP32 while ignoring invalid routes."""
    rows = inputs.shape[0]
    if rows == 0:
        output.zero_()
        return
    total = torch.zeros_like(output, dtype=torch.float32)
    for indices, factors in zip(permutation.unbind(1), weights.unbind(1)):
        active = (indices >= 0) & (indices < rows)
        values = inputs.index_select(0, indices.clamp(0, rows - 1).long()).float()
        total.add_(values.mul_(factors[:, None]).masked_fill_(~active[:, None], 0))
    output.copy_(total)


def native_int8_linear(x: Tensor, weight: Tensor, scale: Tensor, group_size: int) -> Tensor:
    """Use BF16 activations with pretransposed groupwise INT8 weights."""
    import torch_npu

    flat = x.reshape(-1, x.shape[-1]).bfloat16().contiguous()
    output = torch_npu.npu_weight_quant_batchmatmul(flat, weight, scale, antiquant_group_size=group_size)
    return output.reshape(*x.shape[:-1], weight.shape[-1]).to(x.dtype)


def load_native_w4_cache(model: nn.Module, checkpoint: Path, *, tp_rank: int, tp_size: int) -> None:
    """Use the checkpoint's optional Ascend G16 cache when present."""
    root = checkpoint.parent / "ascend_g16"
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return

    from vllm_omni.diffusion.models.vidu_s3.layers import GroupedW4A8Linear, W4A8Linear

    manifest = json.loads(manifest_path.read_text())
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if manifest["schema"] != 1 or manifest["source_index_sha256"] != checkpoint_sha:
        raise ValueError("The Vidu G16 cache does not belong to the selected checkpoint")
    for name, module in model.named_modules():
        if not isinstance(module, (W4A8Linear, GroupedW4A8Linear)):
            continue
        entry = manifest["weights"].get(f"{name}.weight")
        if entry is None:
            continue
        expected = tuple(module.weight.shape)
        original = tuple(entry["checkpoint_shape"])
        if original not in (expected, (tp_size, *expected)):
            raise ValueError(f"Vidu G16 checkpoint shape differs for {name}")
        channels, half_k = original[-2:]
        packed_shape = (*original[:-2], half_k * 2, channels // 8)
        filename = entry["filename"]
        if (
            channels % 8
            or half_k % 64
            or tuple(entry["vendor_shape"]) != packed_shape
            or filename != f"{name}.weight.i32"
            or not 0 <= entry["max_group_scale"] <= 18
        ):
            raise ValueError(f"Invalid Vidu G16 cache layout for {name}")
        path = root / filename
        count = math.prod(packed_shape)
        if path.stat().st_size != 4 * count:
            raise ValueError(f"Invalid Vidu G16 cache size for {name}")
        stored = torch.from_file(str(path), shared=False, size=count, dtype=torch.int32).view(packed_shape)
        if original != expected:
            stored = stored[tp_rank]
        module.weight = stored.unsqueeze(0) if stored.ndim == 2 else stored
    if tp_rank == 0:
        logger.info("Loaded Vidu Pro Ascend G16 cache", extra={"cache_dir": str(root)})


def native_g16_linear(
    flat: Tensor, weight: Tensor, group_scale: Tensor, channel_scale: Tensor, inv_smooth: Tensor
) -> Tensor:
    """Apply one cache-backed G16 projection using BF16 activations."""
    import torch_npu

    smooth = inv_smooth[: flat.shape[-1]]
    values = (flat.float() * smooth).bfloat16()
    if values.shape[-1] != inv_smooth.shape[-1]:
        values = F.pad(values, (0, inv_smooth.shape[-1] - values.shape[-1]))
    scale = (group_scale.float() * channel_scale[:, None]).T.contiguous().bfloat16()[None]
    ends = torch.tensor([values.shape[0]], dtype=torch.int64, device=flat.device)
    return torch_npu.npu_grouped_matmul(
        [values.contiguous()],
        [weight],
        antiquant_scale=[scale],
        group_list=ends,
        group_type=0,
        split_item=2,
        group_list_type=0,
        output_dtype=torch.bfloat16,
    )[0].to(flat.dtype)


def native_g16_moe(
    x: Tensor,
    weight: Tensor,
    group_scale: Tensor,
    channel_scale: Tensor,
    inv_smooth: Tensor,
    routing: ExpertRouting,
    *,
    gather: bool,
) -> Tensor:
    """Run native grouped matmuls with at most 16 expert weights gathered at once."""
    import torch_npu

    if gather:
        x = x.index_select(0, routing.token_indices.long())
    offsets = routing.row_offsets.cpu().tolist()
    expert_count = group_scale.shape[0]
    result = x.new_empty((x.shape[0], channel_scale.shape[-1]))
    for first in range(0, expert_count, 16):
        stop = min(first + 16, expert_count)
        start_row, stop_row = offsets[first], offsets[stop]
        if stop_row == start_row:
            continue
        active = [expert for expert in range(first, stop) if offsets[expert] < offsets[expert + 1]]
        members = torch.tensor(active, dtype=torch.int64, device=x.device)
        values = x[start_row:stop_row]
        inverse = inv_smooth.index_select(0, routing.expert_indices[start_row:stop_row].long())[:, : x.shape[-1]]
        values = (values.float() * inverse).bfloat16().contiguous()
        if values.shape[-1] != inv_smooth.shape[-1]:
            values = F.pad(values, (0, inv_smooth.shape[-1] - values.shape[-1]))
        scale = (
            (group_scale.index_select(0, members).float() * channel_scale.index_select(0, members)[..., None])
            .transpose(1, 2)
            .contiguous()
            .bfloat16()
        )
        weights = weight.index_select(0, members).contiguous()
        ends = torch.tensor([offsets[e + 1] - start_row for e in active], dtype=torch.int64, device=x.device)
        result[start_row:stop_row].copy_(
            torch_npu.npu_grouped_matmul(
                [values],
                [weights],
                antiquant_scale=[scale],
                group_list=ends,
                group_type=0,
                split_item=2,
                group_list_type=0,
                output_dtype=torch.bfloat16,
            )[0]
        )
    return result
