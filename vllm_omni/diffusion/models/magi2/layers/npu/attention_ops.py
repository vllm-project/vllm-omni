# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Ascend fused packed attention for MAGI-2."""

from __future__ import annotations

import logging
import math

import torch
import torch_npu

from ..native.attention_ops import varlen_attention_with_sink as native_varlen_attention_with_sink

logger = logging.getLogger(__name__)
_SPARSE_ACTIVE_LOGGED: set[tuple[float, int, int, int]] = set()
_SPARSE_UNAVAILABLE_LOGGED = False


def _sparse_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    video_spans: tuple[tuple[int, tuple[int, int, int]], ...] | None,
    fa_sparsity: float,
) -> torch.Tensor | None:
    """Run MindIE-SD block-sparse attention when the packed layout qualifies.

    MAGI-2 packs each CFG branch into its own varlen segment in VIDEO ->
    AUDIO -> TEXT order; the video tokens are the only sparse region and the
    trailing audio/text/ref rows stay dense context in MindIE-SD's
    ``rf_v2``/``rf_v3`` multi-span plan. Returns ``None`` when the inputs do
    not match that contract so the caller keeps the dense FIA path.
    """

    global _SPARSE_UNAVAILABLE_LOGGED
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return None
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    if q.shape[1:] != k.shape[1:] or q.shape[1:] != v.shape[1:] or q.shape[1] != k.shape[1]:
        return None
    bounds_q = [int(x) for x in cu_seqlens_q.tolist()]
    bounds_k = [int(x) for x in cu_seqlens_k.tolist()]
    if bounds_q != bounds_k or len(bounds_q) < 2:
        return None
    if not video_spans or len(video_spans) != len(bounds_q) - 1:
        if not _SPARSE_UNAVAILABLE_LOGGED:
            _SPARSE_UNAVAILABLE_LOGGED = True
            logger.warning("MAGI-2 FA sparse requested but packed video spans are unavailable; using dense FIA")
        return None

    spans_by_start: dict[int, tuple[int, int, int]] = {}
    for start, shape in video_spans:
        shape_tuple = tuple(int(dim) for dim in shape)
        if len(shape_tuple) != 3 or any(dim <= 0 for dim in shape_tuple):
            return None
        spans_by_start[int(start)] = shape_tuple

    segments: list[tuple[int, int, list[dict[str, object]]]] = []
    for index in range(len(bounds_q) - 1):
        start, end = bounds_q[index], bounds_q[index + 1]
        shape = spans_by_start.get(start)
        if shape is None or end - start < math.prod(shape):
            return None
        segments.append((start, end, [{"start": 0, "latent_shape": list(shape)}]))

    from mindiesd import sparse_attention

    heads = q.shape[1]
    scale = q.shape[-1] ** -0.5
    outputs: list[torch.Tensor] = []
    for start, end, spans in segments:
        out = sparse_attention(
            q[start:end].unsqueeze(0).contiguous(),
            k[start:end].unsqueeze(0).contiguous(),
            v[start:end].unsqueeze(0).contiguous(),
            scale=scale,
            head_num=heads,
            input_layout="BSND",
            sparse_type="rf_v2",
            sparsity=float(fa_sparsity),
            video_spans=spans,
            precision="bf16",
        )
        outputs.append(out.squeeze(0))
    result = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    if result.shape != q.shape:
        raise RuntimeError(f"MAGI-2 FA sparse output shape {tuple(result.shape)} does not match query {tuple(q.shape)}")
    key = (float(fa_sparsity), heads, len(segments), int(bounds_q[-1]))
    if key not in _SPARSE_ACTIVE_LOGGED:
        _SPARSE_ACTIVE_LOGGED.add(key)
        logger.info(
            "MAGI-2 FA sparse active: sparsity=%.3f heads=%d segments=%d tokens=%d "
            "type=MindIE-SD/rf_v2 (A5->rf_v3, sink omitted)",
            float(fa_sparsity),
            heads,
            len(segments),
            int(bounds_q[-1]),
        )
    return result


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
    video_spans: tuple[tuple[int, tuple[int, int, int]], ...] | None = None,
    fa_sparsity: float = 0.0,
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
    if fa_sparsity > 0.0:
        try:
            sparse_out = _sparse_varlen_attention(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                video_spans=video_spans,
                fa_sparsity=fa_sparsity,
            )
        except Exception as exc:  # pragma: no cover - NPU runtime guard
            logger.warning(
                "MAGI-2 FA sparse failed (%s: %s); falling back to dense FIA",
                type(exc).__name__,
                exc,
            )
            sparse_out = None
        if sparse_out is not None:
            return sparse_out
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

    output, _ = torch_npu.npu_fused_infer_attention_score_v2(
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
        return_softmax_lse=False,
    )
    return output


__all__ = ["varlen_attention_with_sink"]
