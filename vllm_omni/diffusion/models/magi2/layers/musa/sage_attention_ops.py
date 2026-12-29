# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MUSA FP8 block-128 SageAttention for the MAGI-2 transformer.

MATE's ``sage_attn_quantized_varlen`` consumes pre-quantized E4M3 Q/K/V with
block-128 scales and fuses the learned attention sink.  This module keeps the
quantization explicitly in eager PyTorch so the surrounding Ulysses exchange
and its block boundaries stay unchanged.

The MUSA ``sageattention`` compatibility shim mirrors the dense NVIDIA-style
API but does not expose a learned-sink argument.  MAGI-2 needs the sink fused
inside the varlen kernel, so this path calls MATE directly instead of routing
through ``layers/cuda/approx_attention.resolve_attention``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from vllm_omni.platforms import current_omni_platform

from ...execution_policy import deterministic

FP8_BLOCK_SIZE = 128
FP8_E4M3_MAX = 448.0


def _quantize_thd_block128(x_thd: torch.Tensor, seqlens: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a local ``[T, H, 128]`` tensor to packed block-128 E4M3."""

    total_tokens, heads, dim = x_thd.shape
    total_blocks = sum((s + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE for s in seqlens)
    if total_tokens == 0 or total_blocks == 0:
        return (
            torch.empty((total_tokens, heads, dim), dtype=torch.float8_e4m3fn, device=x_thd.device),
            torch.empty((total_blocks, heads, 1), dtype=torch.float32, device=x_thd.device),
        )
    q_parts: list[torch.Tensor] = []
    s_parts: list[torch.Tensor] = []
    off = 0
    for s in seqlens:
        if s == 0:
            continue
        seg = x_thd[off : off + s]
        n_blk = (s + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE
        pad = n_blk * FP8_BLOCK_SIZE - s
        seg_pad = F.pad(seg, (0, 0, 0, 0, 0, pad)) if pad > 0 else seg
        blks = seg_pad.float().view(n_blk, FP8_BLOCK_SIZE, heads, dim)
        amax = blks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12)
        scale = amax / FP8_E4M3_MAX
        q_pad = (
            (blks / scale)
            .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
            .view(n_blk * FP8_BLOCK_SIZE, heads, dim)
        )
        q_parts.append(q_pad[:s] if pad > 0 else q_pad)
        s_parts.append(scale.view(n_blk, heads, 1))
        off += s
    return torch.cat(q_parts, dim=0).contiguous(), torch.cat(s_parts, dim=0).contiguous()


def _mate_sage_varlen() -> Any | None:
    try:
        from mate import sage_attn_quantized_varlen
    except (ImportError, ModuleNotFoundError):
        return None
    return sage_attn_quantized_varlen


def is_musa_sage_attention_enabled(q: torch.Tensor) -> bool:
    """Whether the MUSA FP8 SageAttention path may run on this tensor."""

    return (
        os.environ.get("MAGI2_DETERMINISTIC", "0") != "1"
        and not deterministic()
        and current_omni_platform.is_musa()
        and q.device.type == "musa"
        and q.dtype == torch.bfloat16
        and q.shape[-1] == 128
        and q.shape[0] > 0
        and q.shape[1] > 0
    )


def sage_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
) -> torch.Tensor | None:
    """Run FP8 SageAttention with fused sink correction, or return ``None``.

    ``q`` is the post-Ulysses ``[rows, local_q_heads, 128]`` tensor, and the
    returned tensor has the same shape with padding rows zeroed.  The sink is
    applied inside MATE, so the caller must not apply ``_scale_sink`` again.
    """

    if not is_musa_sage_attention_enabled(q):
        return None
    kernel = _mate_sage_varlen()
    if kernel is None or valid < 32 or valid > q.shape[0]:
        return None
    if k.shape[0] < valid or v.shape[0] < valid:
        return None
    if sinks.numel() != q.shape[1]:
        return None
    if q.shape[1] % k.shape[1]:
        return None

    q_valid = q[:valid].contiguous()
    k_valid = k[:valid].contiguous()
    v_valid = v[:valid].contiguous()
    q_fp8, q_scale = _quantize_thd_block128(q_valid, (valid,))
    k_fp8, k_scale = _quantize_thd_block128(k_valid, (valid,))
    v_fp8, v_scale = _quantize_thd_block128(v_valid, (valid,))

    out = q.new_zeros(q.shape)
    bounds = torch.tensor([0, valid], dtype=torch.int32, device=q.device)
    kernel(
        q_fp8,
        k_fp8,
        v_fp8,
        bounds,
        bounds,
        q_scale,
        k_scale,
        v_scale,
        seqlens_q=(valid,),
        seqlens_k=(valid,),
        softmax_scale=q.shape[-1] ** -0.5,
        quant_recipe=(128, 128, -1, 128),
        sink_lse=sinks,
        out=out[:valid],
    )
    return out
