# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Video RoPE for Vidu's 128-channel Ascend attention heads."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _rotate_band(x, cos, sin, output, token, batch_head,
                 tokens: tl.constexpr, xh: tl.constexpr, xt: tl.constexpr,
                 oh: tl.constexpr, ot: tl.constexpr,
                 cos_stride: tl.constexpr, sin_stride: tl.constexpr,
                 start: tl.constexpr, half: tl.constexpr, padded_half: tl.constexpr):
    d = tl.arange(0, padded_half)
    mask = (token[:, None] < tokens) & (d[None, :] < half)
    source = batch_head * xh + token[:, None] * xt + start + d[None, :]
    target = batch_head * oh + token[:, None] * ot + start + d[None, :]
    phase = start // 2 + d[None, :]
    left = tl.load(x + source, mask, 0).to(tl.float32)
    right = tl.load(x + source + half, mask, 0).to(tl.float32)
    c = tl.load(cos + token[:, None] * cos_stride + phase, mask, 0).to(tl.float32)
    s = tl.load(sin + token[:, None] * sin_stride + phase, mask, 0).to(tl.float32)
    # Match the separate FP32 multiplies and add/subtract before the BF16 cast.
    tl.store(output + target, left * c - right * s, mask)
    tl.store(output + target + half, right * c + left * s, mask)


@triton.jit
def _video_rotary(x, cos, sin, output, tokens: tl.constexpr, heads: tl.constexpr,
                  xh: tl.constexpr, xt: tl.constexpr, oh: tl.constexpr, ot: tl.constexpr,
                  cs: tl.constexpr, ss: tl.constexpr,
                  block: tl.constexpr, tiles: tl.constexpr):
    for tile in range(tl.program_id(0), heads * tiles, tl.num_programs(0)):
        head = tile // tiles
        token = (tile % tiles) * block + tl.arange(0, block)
        _rotate_band(x, cos, sin, output, token, head, tokens, xh, xt, oh, ot, cs, ss, 0, 16, 16)
        _rotate_band(x, cos, sin, output, token, head, tokens, xh, xt, oh, ot, cs, ss, 32, 24, 32)
        _rotate_band(x, cos, sin, output, token, head, tokens, xh, xt, oh, ot, cs, ss, 80, 24, 32)


def video_rotary_bf16(
    x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, *, sequence_major: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate independent 32/48/48 bands into the requested output layout."""
    if (
        x.ndim != 4 or x.shape[0] != 1 or x.shape[-1] != 128
        or x.dtype not in (torch.float32, torch.bfloat16) or x.stride(-1) != 1
    ):
        raise ValueError("Expected a single FP32 or BF16 BNSD batch with 128 channels per head")
    if cosine.stride(-1) != 1 or sine.stride(-1) != 1:
        raise ValueError("Expected contiguous RoPE phase channels")
    _, heads, tokens, _ = x.shape
    if out is not None:
        if out.shape != x.shape or out.device != x.device or out.dtype != torch.bfloat16 or out.stride(-1) != 1:
            raise ValueError("RoPE output must match the input shape and have contiguous channels")
    elif sequence_major:
        out = torch.empty((1, tokens, heads, 128), device=x.device, dtype=torch.bfloat16).transpose(1, 2)
    else:
        out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    _video_rotary[(40,)](
        x, cosine, sine, out, tokens, heads, x.stride(1), x.stride(2), out.stride(1), out.stride(2),
        cosine.stride(0), sine.stride(0), 32, triton.cdiv(tokens, 32), enable_fp_fusion=False,
    )
    return out
