# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend inference kernel for MAGI-2 TurboVAE's non-affine channel RMSNorm."""

import torch
import torch.nn as nn
from vllm.triton_utils import tl, triton


@triton.jit
def _channel_rms(
    input_ptr,
    output_ptr,
    size,
    eps: tl.constexpr,
    channels: tl.constexpr,
    block: tl.constexpr,
    act: tl.constexpr,
    exact: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    blocks = tl.cdiv(size, block)
    for tile in range(pid, blocks, step):
        spatial = tile * block + tl.arange(0, block)
        offsets = tl.arange(0, channels)[:, None] * size + spatial[None, :]
        if exact:
            x = tl.load(input_ptr + offsets).to(tl.float32)
        else:
            x = tl.load(input_ptr + offsets, mask=spatial[None, :] < size, other=0.0).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / channels) + eps)
        # Match the BF16 rounding boundary between normalization and activation.
        y = (x * scale[None, :]).to(tl.bfloat16)
        if act == 1:
            z = y.to(tl.float32)
            y = (z * tl.sigmoid(z)).to(tl.bfloat16)
        elif act == 2:
            y = tl.maximum(y.to(tl.float32), 0.0).to(tl.bfloat16)
        if exact:
            tl.store(output_ptr + offsets, y)
        else:
            tl.store(output_ptr + offsets, y, mask=spatial[None, :] < size)


def rmsnorm_activation(x: torch.Tensor, eps: float, activation: nn.Module | None) -> torch.Tensor:
    """Reduce across channels at each THW position. The caller checks shape and dtype."""
    n, c, t, h, w = x.shape
    act = 0 if activation is None else (1 if isinstance(activation, nn.SiLU) else 2)
    s = t * h * w
    # Keep the channel-by-position tile within the tested Ascend local memory budget.
    block = min(128, 16384 // c)
    x = x.contiguous()
    out = torch.empty_like(x)
    grid = (min(128, triton.cdiv(s, block)),)
    for j in range(n):
        _channel_rms[grid](x[j], out[j], s, eps, c, block, act, s % block == 0)
    return out
