# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MindIE-SD SLA dispatch; the H3 model owns the learned projection module."""

from __future__ import annotations

import math

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    VideoTokenLayout,
)
from vllm_omni.diffusion.attention.backends.sla_attention.config import SLA_HEAD_SIZES, SLASpec

logger = init_logger(__name__)


def _video_tail_start(layout: VideoTokenLayout | None, used: int) -> int:
    if layout is None:
        raise ValueError("SLA prefix protection requires the packed H3 video layout.")
    if layout.video_spans:
        spans = layout.video_spans
        if len(spans) != 1 or spans[0].role != "target" or layout.used_len != used:
            raise ValueError("SLA prefix protection requires one target video tail.")
        start, video_length = spans[0].start, spans[0].length
    else:
        if layout.prefix_len is None or layout.latent_grid is None:
            raise ValueError("SLA prefix protection requires the target video start and grid.")
        start, video_length = layout.prefix_len, math.prod(layout.latent_grid)
    if not 0 < start < used or start + video_length != used:
        raise ValueError("SLA prefix protection found an inconsistent packed video boundary.")
    return start


def _mindiesd_sla_cls() -> type[nn.Module]:
    try:
        from mindiesd.layers import SparseLinearAttention
    except ImportError as exc:
        raise ImportError(
            "SLA_ATTN requires MindIE-SD exporting mindiesd.layers.SparseLinearAttention "
            "and its compatible torch-npu/triton-ascend dependencies."
        ) from exc
    return SparseLinearAttention


class SLAAttentionBackend(AttentionBackend):
    supported_platforms = ("npu",)

    @classmethod
    def validate_available(cls) -> None:
        _mindiesd_sla_cls()

    @staticmethod
    def get_name() -> str:
        return "SLA_ATTN"

    @staticmethod
    def get_impl_cls() -> type[SLAAttentionImpl]:
        return SLAAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type[AttentionMetadata]:
        return AttentionMetadata

    @staticmethod
    def get_builder_cls():
        return None

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return list(SLA_HEAD_SIZES)

    @classmethod
    def supports_packed_mask_free(cls) -> bool:
        return True


class SLAAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: dict | None = None,
        role: str | None = None,
        **extra_impl_args,
    ) -> None:
        if role != "minimax_h3.dit" or not prefix.startswith("blocks."):
            raise ValueError("SLA_ATTN supports MiniMax-H3 DiT blocks only; keep minimax_h3.token_refiner dense.")
        if causal or qkv_layout != "BSND" or num_kv_heads not in (None, num_heads):
            raise ValueError("SLA_ATTN requires noncausal BSND self-attention with equal Q/K/V heads.")
        if head_size not in SLA_HEAD_SIZES:
            raise ValueError(f"SLA_ATTN does not support head_size={head_size}. Supported sizes are {SLA_HEAD_SIZES}.")
        if not math.isclose(softmax_scale, head_size**-0.5):
            raise ValueError("MindIE-SD SLA requires the standard head_size**-0.5 scale.")
        self.config = SLASpec(**(backend_kwargs or {}).get("sla", {}))
        self.sla_module = _mindiesd_sla_cls()(
            head_dim=head_size,
            topk=self.config.topk,
            BLKQ=self.config.blkq,
            BLKK=self.config.blkk,
            feature_map=self.config.feature_map,
            use_bf16=True,
        )
        if self.config.precision == "fp8":
            from .sla_attention.fp8 import MindIESDFP8SLA

            self.sla_module = MindIESDFP8SLA(self.sla_module)
        elif self.config.protect_prefix_kv:
            from .sla_attention.bf16 import MindIESDBF16SLA

            self.sla_module = MindIESDBF16SLA(self.sla_module)

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if query.ndim != 4 or query.shape != key.shape or key.shape != value.shape or query.shape[0] != 1:
            raise ValueError("SLA_ATTN requires one square packed request in BSND layout.")
        if query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype:
            raise ValueError("MiniMax-H3 SLA_ATTN requires BF16 Q/K/V.")
        used = query.shape[1]
        if attn_metadata is not None:
            if (
                attn_metadata.attn_mask is not None
                or attn_metadata.full_attn_spans is not None
                or attn_metadata.query_ranges is not None
                or attn_metadata.joint_query is not None
                or attn_metadata.joint_key is not None
                or attn_metadata.joint_value is not None
            ):
                raise ValueError("SLA_ATTN does not support masks, piecewise spans or sharded query ranges.")
            padding = attn_metadata.packed_padding
            if padding is None and "cu_seqlens_q" in attn_metadata.extra:
                raise ValueError("SLA_ATTN packed input requires validated [real, pad] metadata.")
            if padding is not None:
                if padding.q_length != padding.kv_length:
                    raise ValueError("SLA_ATTN does not support compact reference KV or unequal Q/KV lengths.")
                used = padding.q_length
        if not 0 < used <= query.shape[1]:
            raise ValueError("SLA_ATTN valid sequence length is outside the packed tensor.")
        kv_blocks = math.ceil(used / self.config.blkk)
        if not self.config.protect_prefix_kv and int(self.config.topk * kv_blocks) < 1:
            raise ValueError(
                f"MindIE-SD SLA topk={self.config.topk} selects zero KV blocks for {used} tokens; "
                "increase the sequence length or sla.topk."
            )
        q, k, v = (x[:, :used].transpose(1, 2).contiguous() for x in (query, key, value))
        if self.config.protect_prefix_kv:
            layout = attn_metadata.video_layout if attn_metadata is not None else None
            result = self.sla_module(q, k, v, prefix_tokens=_video_tail_start(layout, used))
        else:
            result = self.sla_module(q, k, v)
        result = result.transpose(1, 2)
        logger.info_once(
            "Executed MindIE-SD SparseLinearAttention: topk=%s BLKQ=%d BLKK=%d",
            self.config.topk,
            self.config.blkq,
            self.config.blkk,
        )
        out = torch.zeros_like(query)
        out[:, :used] = result
        return out
