# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend kernels and layout adapters for Vidu S3 Mini."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor


def int8_linear(flat: Tensor, grouped_weights: Tensor, weight_scale: Tensor) -> Tensor:
    """Accumulate INT8 dot products with FP32 scales in bounded group and row tiles.

    Splitting the scale preserves the residual near an INT8 rounding boundary.
    Limiting the midpoint to the last boundary keeps the residual products finite.
    """
    import torch_npu

    m = flat.shape[0]
    n, groups, group_width = grouped_weights.shape
    rows = flat.reshape(m, groups, group_width).float()
    activation_scale = rows.abs().amax(dim=-1).clamp_min(1.0e-6) * (1.0 / 127.0)
    row_scales = activation_scale.unsqueeze(-1)
    midpoint = (rows / row_scales).abs_().floor_().clamp_max_(126).add_(0.5).mul_(rows.sign())
    scale_hi = row_scales.bfloat16().float()
    residual = rows - midpoint * scale_hi
    residual.sub_(midpoint * (row_scales - scale_hi)).div_(row_scales)
    quantized = midpoint.add_(residual).round_().clamp_(-127, 127).to(torch.int8)
    del rows, midpoint, residual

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


def attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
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


def _frequency(width: int, device: torch.device, mode: str) -> Tensor:
    exponent = torch.arange(width // 2, device=device, dtype=torch.float32) * (-2.0 / width)
    if mode == "exp2":
        return torch.exp2(exponent * 8.0)
    if mode == "pow":
        return torch.pow(256.0, -exponent).reciprocal()
    if mode == "exp":
        return torch.exp(exponent * math.log(256.0))
    raise ValueError(f"Unknown rotary frequency mode: {mode}")


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    widths: tuple[int, ...],
    device: torch.device,
    *,
    mode: str,
    pinned: bool,
) -> tuple[Tensor, Tensor]:
    tables = []
    frequencies = [_frequency(width, device, mode) for width in widths]
    for frames, height, width in grids:
        time = torch.arange(start, start + frames, dtype=torch.float32, device=device)
        if pinned:
            time.zero_()
        y = torch.arange(height, dtype=torch.float32, device=device)
        x = torch.arange(width, dtype=torch.float32, device=device)
        time_angle = (time[:, None] * frequencies[0])[..., None, None, :]
        y_angle = (y[:, None] * frequencies[1])[None, :, None, :]
        x_angle = (x[:, None] * frequencies[2])[None, None, :, :]
        axes = (time_angle, y_angle, x_angle)
        tables.append(torch.cat([axis.expand(frames, height, width, -1) for axis in axes], dim=-1).flatten(0, 2))
        start += frames
    angle = torch.cat(tables) if tables else torch.empty((0, sum(widths) // 2), device=device)
    return angle.cos(), angle.sin()


def temporal_rotary(
    start: int,
    length: int,
    dim: int,
    device: torch.device,
    *,
    mode: str,
    interpolation: float,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    position = torch.arange(start, start + length, device=device, dtype=torch.float32) / interpolation
    angle = position[:, None] * _frequency(dim, device, mode)[None, :]
    return angle.cos().to(dtype), angle.sin().to(dtype)


def apply_rotary(
    x: Tensor,
    cosine: Tensor,
    sine: Tensor,
    widths: tuple[int, ...],
    *,
    fused: bool,
    low_precision: bool,
    dtype: torch.dtype,
) -> Tensor:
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
            rotated.extend((torch.addcmul(left * cos, -right, sin), torch.addcmul(right * cos, left, sin)))
        else:
            rotated.extend((left * cos - right * sin, right * cos + left * sin))
        channel += width
    rotated.append(x[..., channel:])
    return torch.cat([part.to(dtype) for part in rotated], dim=-1)
