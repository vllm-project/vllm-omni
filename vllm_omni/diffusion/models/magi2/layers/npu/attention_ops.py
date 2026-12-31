# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Ascend fused packed attention for MAGI-2."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch_npu

from ..native.attention_ops import varlen_attention_with_sink as native_varlen_attention_with_sink

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionConfig


def varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Ascend fused-infer-attention-v2 with MAGI-2 sink semantics."""

    # The fused NPU operator has no positive-softcap contract.
    if q.device.type != "npu" or softcap > 0:
        return native_varlen_attention_with_sink(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softcap=softcap,
            sink=sink,
        )
    del max_seqlen_q, max_seqlen_k
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("packed attention expects q/k/v shaped [tokens,heads,dim]")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("query and key cumulative-length arrays must contain the same batch count")

    actual_q = cu_seqlens_q.tolist()[1:]
    actual_kv = cu_seqlens_k.tolist()[1:]
    learnable_sink = None
    if sink is not None and sink.numel() > 0:
        if sink.ndim != 2 or sink.shape[-1] != q.shape[1]:
            raise ValueError(
                f"attention sink must be [num_sink,query_heads], got {tuple(sink.shape)} for {q.shape[1]} heads"
            )
        # The Ascend op accepts one zero-value sink logit per query head.
        # logsumexp exactly folds multiple MAGI sink logits into that one logit.
        learnable_sink = torch.logsumexp(sink.float(), dim=0)
        learnable_sink = learnable_sink.to(device=q.device, dtype=torch.bfloat16).contiguous()

    output, _ = _fused_attention(q, k, v, actual_q, actual_kv, learnable_sink=learnable_sink)
    return output


def attention_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the unsunk attention and FP32 [heads, queries] log normalization.

    The caller trims padding and applies its FP32 sink once, including for
    rectangular video windows with global text and audio keys.
    """
    rows, heads, _ = q.shape
    out, lse = _fused_attention(q, k, v, [rows], [k.shape[0]], return_lse=True)
    return out, lse.reshape(rows, heads).T


def rainfusion_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    config: RainFusionConfig,
    grid: tuple[int, int, int] | None,
    image_spans: list[dict[str, object]] | None = None,
    ref_video_spans: list[dict[str, object]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the selected RainFusion kernel on a trimmed THD sequence, before sink correction."""
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import (
        RainFusionPlan,
        rainfusion_attention,
    )

    rows, heads, width = q.shape
    if width != 128 or heads != 8 * k.shape[1]:
        raise ValueError("MAGI-2 RainFusion expects self-attention with 8:1 GQA and head dimension 128")
    if config.sparsity and (grid is None or math.prod(grid) > rows):
        raise ValueError("MAGI-2 RainFusion needs the target video grid within the valid rows")
    spans = None
    if config.sparsity:
        spans = [{"start": 0, "latent_shape": grid}]
        if config.image_sparsity and ref_video_spans:
            spans.extend(ref_video_spans)
    images = (image_spans or None) if config.image_sparsity else None
    result = rainfusion_attention(
        q[None],
        k[None],
        v[None],
        config=config,
        plan=RainFusionPlan(used_len=rows, video_spans=spans, image_spans=images),
        return_lse=True,
    )
    assert isinstance(result, tuple)
    out, lse = result
    return out[0], lse[0]


def check_rainfusion_runtime(config: RainFusionConfig) -> None:
    """Reject older sparse_attention APIs and invalid LSE before loading the model."""
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import require_gqa_api

    require_gqa_api(config)
    q = torch.zeros((128, 8, 128), dtype=torch.bfloat16, device="npu")
    k = torch.zeros((128, 1, 128), dtype=q.dtype, device=q.device)
    try:
        _, lse = rainfusion_with_lse(q, k, torch.ones_like(k), config=config, grid=(1, 8, 16))
    except Exception as exc:
        raise RuntimeError(
            f"MindIE-SD RainFusion LSE probe failed for {config.precision}, inner_precise={config.inner_precise}. "
            "Install matching Python, plugin, host and device components with GQA and LSE for this precision."
        ) from exc
    expected = math.log(128)
    if config.precision == "mxfp4":
        fp16_shift = 1.9599609375
        fp4_exp_zero = 6
        expected += math.log(fp4_exp_zero) - fp16_shift
    if not torch.allclose(lse, torch.full_like(lse, expected), atol=1e-3, rtol=0):
        raise RuntimeError(f"MindIE-SD RainFusion LSE probe failed for {config.precision}. Expected LSE {expected}.")


def _fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    actual_q: list[int],
    actual_kv: list[int],
    *,
    learnable_sink: torch.Tensor | None = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch_npu.npu_fused_infer_attention_score_v2(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        actual_seq_qlen=actual_q,
        actual_seq_kvlen=actual_kv,
        learnable_sink=learnable_sink,
        num_query_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        softmax_scale=q.shape[-1] ** -0.5,
        input_layout="TND",
        sparse_mode=0,
        return_softmax_lse=return_lse,
    )


__all__ = ["attention_with_lse", "check_rainfusion_runtime", "rainfusion_with_lse", "varlen_attention_with_sink"]
