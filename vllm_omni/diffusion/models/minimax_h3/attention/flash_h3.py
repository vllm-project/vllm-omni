# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 grouped ROCm FlashAttention for the packed Ulysses head shard."""

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.utils.rocm_h3_bounds import has_packed_fmha_bounds
from vllm_omni.diffusion.config import get_current_diffusion_config_or_none
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_GROUPED_KEYS = frozenset(
    {
        "cu_seqlens_q",
        "cu_seqlens_k",
        "max_seqlen_q",
        "max_seqlen_k",
        "protected_kv_prefix",
        "minimax_h3_grouped_fmha",
        "accepts_strided_ulysses_qkv",
        "valid_kv_length",
        "npu_attn_varlen",
        "laser_input_scale",
        "vsa_h3_tile_size",
        "vsa_h3_ref_policy",
        "vsa_h3_ref_keep_rate",
    }
)


def grouped_fmha_requested(role: str, role_category: str | None) -> bool:
    """Whether the baseline or any schedule profile enables ``rocm_h3_grouped_fmha`` for this role."""
    config = get_current_diffusion_config_or_none()
    if config is None:
        return False
    schedule = getattr(config, "diffusion_attention_schedule", None)
    profiles = schedule.profiles.values() if schedule is not None else ()
    for attention_config in (getattr(config, "diffusion_attention_config", None), *profiles):
        # An active strategy excludes default and per_role specs, so it cannot carry this option.
        if attention_config is None or attention_config.strategy is not None:
            continue
        spec, _ = attention_config.resolve_with_source(role=role, role_category=role_category)
        options = getattr(spec, "rocm_h3_grouped_fmha", None)
        if options is not None and options.enabled:
            return True
    return False


class MiniMaxH3FlashAttentionImpl(FlashAttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        *,
        backend_kwargs: dict | None = None,
        **kwargs,
    ) -> None:
        options = dict(backend_kwargs or {})
        grouped = options.pop("rocm_h3_grouped_fmha", False)
        super().__init__(num_heads, head_size, softmax_scale, backend_kwargs=options, **kwargs)
        unusable = self._grouped_fmha_unusable_reason(head_size, softmax_scale) if grouped else None
        if unusable is not None:
            logger.warning_once(
                "rocm_h3_grouped_fmha is enabled but %s; this layer uses the standard FlashAttention path.",
                unusable,
            )
        self.rocm_h3_grouped_fmha = bool(grouped) and unusable is None

    def _grouped_fmha_unusable_reason(self, head_size: int, softmax_scale: float) -> str | None:
        if not current_omni_platform.is_rocm():
            return "the current platform is not ROCm"
        if self._kernel_variant != "aiter":
            return "FlashAttention is not backed by AITER"
        if self.causal or self.is_cross_attn or self.fa_deterministic:
            return "it requires non-causal, non-deterministic self-attention"
        if head_size != 128 or softmax_scale != 128**-0.5:
            return "it requires 128-wide heads with the default softmax scale"
        return None

    def forward_hip(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if self.rocm_h3_grouped_fmha and attn_metadata is not None:
            extra = attn_metadata.extra
            if extra.get("minimax_h3_grouped_fmha") is True:
                cu = extra.get("cu_seqlens_q")
                max_seqlen = extra.get("max_seqlen_q")
                if (
                    attn_metadata.attn_mask is None
                    and attn_metadata.full_attn_spans is None
                    and attn_metadata.joint_attn_mask is None
                    and attn_metadata.joint_query is None
                    and attn_metadata.joint_key is None
                    and attn_metadata.joint_value is None
                    and attn_metadata.query_ranges is None
                    and attn_metadata.cross_query_mask is None
                    and extra.keys() <= _GROUPED_KEYS
                    and extra.get("protected_kv_prefix", 0) == 0
                    and cu is not None
                    and cu is extra.get("cu_seqlens_k")
                    and max_seqlen == extra.get("max_seqlen_k") == extra.get("valid_kv_length")
                    and has_packed_fmha_bounds(cu, max_seqlen)
                ):
                    from vllm_omni.diffusion.attention.backends.utils.rocm_h3_fmha import try_grouped_fmha

                    output = try_grouped_fmha(query, key, value, cu, cu, max_seqlen=max_seqlen)
                    if output is not None:
                        return output

                query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        return super().forward_hip(query, key, value, attn_metadata)
