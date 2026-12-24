# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend lossless Wan VAE normalization epilogue for Vidu Avatar Mini."""

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.diffusion.layers.vae_rms_norm import fp32_channel_norm


@triton.jit
def _norm_epilogue(
    x, denom, gamma, out, channels: tl.constexpr, frames: tl.constexpr, hw: tl.constexpr,
    xc: tl.constexpr, xt: tl.constexpr, oc: tl.constexpr, ot: tl.constexpr,
    scale: tl.constexpr, block: tl.constexpr, tiles: tl.constexpr,
):
    for task in range(tl.program_id(0), channels * frames * tiles, tl.num_programs(0)):
        channel = task // (frames * tiles)
        time = (task // tiles) % frames
        i = (task % tiles) * block + tl.arange(0, block)
        value = tl.load(x + channel * xc + time * xt + i, i < hw, 0).to(tl.float32)
        d = tl.load(denom + time * hw + i, i < hw, 1)
        g = tl.load(gamma + channel).to(tl.float32)
        # Keep each BF16 store's rounding, and the addition that clears -0.
        value = tl.math.div_rn(value, d).to(tl.bfloat16).to(tl.float32)
        value = (value * scale).to(tl.bfloat16).to(tl.float32)
        value = (value * g).to(tl.bfloat16).to(tl.float32) + 0.0
        tl.store(out + channel * oc + time * ot + i, value, i < hw)


def rms_norm_epilogue(
    x: torch.Tensor, gamma: torch.Tensor, scale: float, *, probe_reduction: bool,
) -> torch.Tensor | None:
    if (
        x.device.type != "npu" or x.dtype != torch.bfloat16 or x.ndim != 5 or x.size(0) != 1
        or x.stride(-1) != 1 or x.stride(-2) != x.size(-1) or not gamma.is_contiguous()
    ):
        return None
    _, channels, frames, height, width = x.shape
    # Reuse the reference reduction, including its per-layout FP32 probe.
    denom = fp32_channel_norm(x, probe=probe_reduction).clamp_min_(1e-12).contiguous()
    out = torch.empty_like(x)
    block = 2048
    _norm_epilogue[(40,)](
        x, denom, gamma, out, channels, frames, height * width,
        x.stride(1), x.stride(2), out.stride(1), out.stride(2),
        scale, block, triton.cdiv(height * width, block), enable_fp_fusion=False,
    )
    return out
