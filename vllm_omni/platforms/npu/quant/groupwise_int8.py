# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Groupwise INT8 linear execution on Ascend."""

import torch
from torch import Tensor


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
