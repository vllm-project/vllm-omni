# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend kernel and layout adapters for Vidu S3."""

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor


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


def fused_attention_bnsd(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Run unmasked BNSD attention with the Ascend fused operator."""
    import torch_npu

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
    blocks = (*weight.shape[:-1], padded_k // 128)
    packed = weight.view(*blocks, 4, 16)
    scales = group_scale.view(*blocks, 2, 4, 1)
    low = ((packed & 7) * scales.select(-3, 0)).to(torch.int8)
    high = (((packed >> 4) & 7) * scales.select(-3, 1)).to(torch.int8)
    low = torch.where((packed & 8) != 0, -low, low)
    high = torch.where((packed & 128) != 0, -high, high)
    unpacked = torch.stack((low, high), dim=-3).view(*weight.shape[:-1], padded_k)
    del low, high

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
