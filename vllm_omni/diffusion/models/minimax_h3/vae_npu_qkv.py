# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in AscendC QKV RMSNorm + RoPE for the MiniMax-H3 Video VAE decoder.

Use ``video_vae_qkv_fusion`` in the model's additional config. The switch
requires ``video_vae_fused_infer_attention``: the operator returns BNSD-backed
Q/K/V buffers, and the FIA wrapper consumes them without a transpose copy.
"""

import math
from collections.abc import Mapping
from logging import Logger
from types import MethodType

import torch
from torch import nn

from .ops.vae import _optimized_attention, _uses_fp32_attention_norm
from .ops.vae.qkv_norm_rope_npu import (
    h3_vae_npu_qkv_unavailable_reason,
    supports_h3_vae_npu_qkv,
    try_fused_qkv_norm_rope_npu,
)
from .vae_npu_fia import resolve_video_vae_fused_infer_attention

_CONFIG_KEY = "video_vae_qkv_fusion"
_HEADS = 32
_HEAD_DIM = 64


def resolve_video_vae_qkv_fusion(additional_config: Mapping[str, object] | None) -> bool:
    """Read the MiniMax-H3 launch option without coercing non-boolean values."""
    enabled = (additional_config or {}).get(_CONFIG_KEY, False)
    if not isinstance(enabled, bool):
        raise ValueError(f"additional_config.{_CONFIG_KEY} must be a boolean")
    if enabled and not resolve_video_vae_fused_infer_attention(additional_config):
        raise ValueError(f"additional_config.{_CONFIG_KEY} requires additional_config.video_vae_fused_infer_attention")
    return enabled


def _unsupported_reason(blocks: list[nn.Module]) -> str | None:
    """Return the first structural mismatch, or None when every block qualifies."""
    for index, block in enumerate(blocks):
        attn = getattr(block, "attn", None)
        if attn is None:
            return f"block {index} has no attention module"
        if getattr(attn, "dim_head", None) != _HEAD_DIM or getattr(attn, "heads", None) != _HEADS:
            return f"block {index} attention is not {_HEADS} heads of {_HEAD_DIM}"
        if getattr(attn, "spatial_parallel", False):
            return f"block {index} attention uses spatial parallelism"
        norm_q = getattr(attn, "norm_q", None)
        norm_k = getattr(attn, "norm_k", None)
        if (
            not isinstance(norm_q, nn.RMSNorm)
            or not isinstance(norm_k, nn.RMSNorm)
            or norm_q.weight is not None
            or norm_k.weight is not None
            or norm_q.eps != norm_k.eps
            or norm_q.normalized_shape != (_HEAD_DIM,)
            or norm_k.normalized_shape != (_HEAD_DIM,)
            or norm_q.eps is None
            or not math.isfinite(norm_q.eps)
            or not 2**-149 <= norm_q.eps <= torch.finfo(torch.float32).max
            or not _uses_fp32_attention_norm(attn)
        ):
            return f"block {index} Q/K normalization is not the supported FP32 RMSNorm"
        to_qkv = getattr(attn, "to_qkv", None)
        to_out = getattr(attn, "to_out", None)
        if (
            not isinstance(to_qkv, nn.Linear)
            or not isinstance(to_out, nn.Linear)
            or to_qkv.out_features != _HEADS * 3 * _HEAD_DIM
            or to_out.in_features != _HEADS * _HEAD_DIM
        ):
            return f"block {index} projections do not match the operator layout"
        if not callable(getattr(attn, "perform_attention", None)):
            return f"block {index} attention has no perform_attention hook"
        forward = getattr(attn, "forward", None)
        if getattr(forward, "__func__", forward) is not type(attn).forward:
            return f"block {index} attention forward is already patched"
    return None


def install_vae_npu_qkv(
    decoder: torch.nn.Module | None, device: torch.device, logger: Logger, *, enabled: bool
) -> None:
    """Bind the fused QKV operator to each original attention once."""
    if not enabled:
        return
    if not supports_h3_vae_npu_qkv(device):
        logger.info(
            "[H3_VAE_NPU_QKV] leaving attention unchanged: %s",
            h3_vae_npu_qkv_unavailable_reason(device),
        )
        return
    if decoder is None:
        logger.info("[H3_VAE_NPU_QKV] leaving attention unchanged: no video decoder")
        return
    if getattr(decoder, "_h3_npu_qkv_installed", False):
        return
    blocks = list(getattr(decoder, "transformer_blocks", []))
    if not blocks:
        logger.info("[H3_VAE_NPU_QKV] leaving attention unchanged: decoder has no transformer blocks")
        return
    reason = _unsupported_reason(blocks)
    if reason is not None:
        logger.info("[H3_VAE_NPU_QKV] leaving attention unchanged: %s", reason)
        return

    for block in blocks:
        attn = block.attn
        attn._omni_qkv_norm_rope = try_fused_qkv_norm_rope_npu
        attn.forward = MethodType(_optimized_attention, attn)
    decoder._h3_npu_qkv_installed = True
    logger.info("[H3_VAE_NPU_QKV] installed on %d blocks", len(blocks))


__all__ = ["install_vae_npu_qkv", "resolve_video_vae_qkv_fusion"]
