# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Image-2.1 Transformer with CATLASS block execution."""

from collections.abc import Iterable
from inspect import signature

import torch

from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.qwen_image_21.decode_graph import _dynamic_lora_wrappers_present
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    QwenImage21BlockContext,
    QwenImage21Transformer2DModel,
    _normalize_prefix_kv_cache_dtype,
)

from .executor import CatlassExecutor


class CatlassTransformer(QwenImage21Transformer2DModel):
    """Reuse Qwen's modules and forward, specializing only the eligible block stack."""

    def __init__(self, od_config: OmniDiffusionConfig, **kwargs):
        params = signature(QwenImage21Transformer2DModel.__init__).bind(self, od_config, **kwargs)
        params.apply_defaults()
        self._validate_config(od_config, params.arguments)
        super().__init__(od_config, **kwargs)
        options = od_config.additional_config or {}
        self._catlass = CatlassExecutor(chunk_sizes=options.get("ulysses_overlap_chunk_sizes"))
        self._catlass.require_library(self.parallel_config)

    @classmethod
    def _validate_config(cls, config: OmniDiffusionConfig, params: dict) -> None:
        if not config.enforce_eager:
            raise ValueError("Qwen-Image-2.1 catlass requires --enforce-eager")
        shape = tuple(params[k] for k in ("num_attention_heads", "attention_head_dim", "mlp_ratio", "eps"))
        if config.dtype != torch.bfloat16 or shape != (32, 128, 3, 1e-6):
            raise ValueError("catlass requires BF16 and Qwen-Image-2.1 geometry (32 heads, D=128, FFN=3H)")
        if getattr(config, "lora_config", None) is not None or not cls._nz_weights_supported_for(
            config, params["quant_config"]
        ):
            raise ValueError("catlass requires TP1 with no HSDP, quantization, LoRA or offload")
        if (
            _normalize_prefix_kv_cache_dtype((config.extras or {}).get("prefix_kv_cache_dtype")) is not None
            or config.diffusion_kv_cache_dtype
            or config.diffusion_attention_config != AttentionConfig()
            or config.diffusion_attention_schedule is not None
            or config.cache_backend not in (None, "none")
            or config.parallel_config.allgather_degree != 1
            or not params["causal_condition"]
        ):
            raise ValueError("catlass requires default attention, causal prefix KV, no cache backend or allgather")

    def _run_blocks(self, joint_hidden_states: torch.Tensor, ctx: QwenImage21BlockContext) -> torch.Tensor:
        cache = ctx.kv_cache
        if (
            not cache
            or self._cache_dit_wrapped_blocks()
            or (not ctx.is_decode and (ctx.has_padding or ctx.sp_prefix_sharded))
        ):
            return super()._run_blocks(joint_hidden_states, ctx)
        prefix_len = cache[0][ctx.cache_branch]["key"].shape[1] if ctx.is_decode else ctx.cache_write_len
        step = self._catlass.plan(
            self.parallel_config,
            joint_hidden_states,
            ctx.attn_metadata,
            prefix_len,
            prefill=not ctx.is_decode,
            has_lora=_dynamic_lora_wrappers_present(self),
        )
        if step is None:
            return super()._run_blocks(joint_hidden_states, ctx)
        rows = ctx.modulation[:-1] if ctx.is_decode else ctx.modulation
        scale1, gate1, scale2, gate2 = rows.unsqueeze(1).chunk(4, dim=-1)
        return step(
            self.transformer_blocks,
            joint_hidden_states,
            ctx.freqs,
            (1 + scale1, gate1.tanh(), 1 + scale2, gate2.tanh()),
            cache,
            ctx.cache_branch,
            ctx.attn_metadata,
            ctx.geometry,
            self.parallel_config,
        )

    def release_derived_weights(self) -> None:
        self._catlass.invalidate()

    def release_captured_graphs(self) -> None:
        self.release_derived_weights()
        super().release_captured_graphs()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.release_derived_weights()
        return super().load_weights(weights)
