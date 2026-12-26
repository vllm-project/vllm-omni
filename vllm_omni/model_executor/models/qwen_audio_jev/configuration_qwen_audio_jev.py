# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configuration for Qwen-Audio-3.1-Jev-Tiny decision checkpoints.

A Jev checkpoint couples an audio encoder, an audio-to-language adaptor, a
dense Qwen3.5 text backbone and three decision heads (choice / noul / score).
The autoregressive output head is intentionally absent. Only the released
Tiny variant is supported here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from transformers import PretrainedConfig, Qwen3_5TextConfig

TINY_TEXT_CONFIG: dict[str, Any] = {
    "vocab_size": 248320,
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "num_hidden_layers": 24,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 262144,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "full_attention_interval": 4,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    },
}

TINY_AUDIO_CONFIG: dict[str, Any] = {
    "encoder_dim": 1536,
    "conv_dim": 1280,
    "attention_heads": 16,
    "kv_heads": 8,
    "head_dim": 128,
    "num_blocks": 5,
    "intermediate_size": 4608,
    "block_causal_size": 4,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "adaptor_downsample_rate": 4,
    "adaptor_layers": 0,
    "adaptor_ffn_dim": 2048,
    "adaptor_attention_heads": 8,
    "window_size": 6000,
}

AUDIO_INPUT_SIZE = 128


class QwenAudioJevConfig(PretrainedConfig):
    """Hugging Face configuration of a Qwen-Audio-3.1-Jev-Tiny checkpoint."""

    model_type = "qwen_audio_jev"
    sub_configs = {"text_config": Qwen3_5TextConfig}

    def __init__(
        self,
        text_config: Mapping[str, Any] | Qwen3_5TextConfig | None = None,
        audio_config: Mapping[str, Any] | None = None,
        max_choice_options: int = 64,
        max_score_levels: int = 10,
        variant: str = "tiny",
        **kwargs: Any,
    ) -> None:
        if variant != "tiny":
            raise ValueError(
                f"QwenAudioJevConfig only supports the released Tiny variant (qwen-audio-3.1-jev-tiny); got {variant!r}"
            )
        kwargs.pop("tie_word_embeddings", None)
        super().__init__(tie_word_embeddings=False, **kwargs)

        if isinstance(text_config, Qwen3_5TextConfig):
            resolved_text_config = text_config
        else:
            raw_text_config = dict(TINY_TEXT_CONFIG if text_config is None else text_config)
            model_type = raw_text_config.get("model_type", Qwen3_5TextConfig.model_type)
            if model_type != Qwen3_5TextConfig.model_type:
                raise ValueError(
                    "Qwen-Audio-3.1-Jev-Tiny needs a dense qwen3_5_text backbone, "
                    f"got text_config.model_type={model_type!r}; the 35B MoE Jev variant is not supported"
                )
            resolved_text_config = Qwen3_5TextConfig(**raw_text_config)
        resolved_text_config.use_cache = False
        self.text_config = resolved_text_config

        resolved_audio_config = {**TINY_AUDIO_CONFIG, "input_size": AUDIO_INPUT_SIZE, **(dict(audio_config or {}))}
        if "adaptor_num_layers" in resolved_audio_config:
            resolved_audio_config["adaptor_layers"] = resolved_audio_config.pop("adaptor_num_layers")
        if int(resolved_audio_config["adaptor_layers"]) != 0:
            raise ValueError(
                "Qwen-Audio-3.1-Jev-Tiny uses a projection-only audio adaptor; "
                f"got adaptor_layers={resolved_audio_config['adaptor_layers']}"
            )
        if int(resolved_audio_config["input_size"]) != AUDIO_INPUT_SIZE:
            input_size = resolved_audio_config["input_size"]
            raise ValueError(f"Qwen-Audio-3.1-Jev-Tiny expects {AUDIO_INPUT_SIZE} mel bins; got {input_size}")
        self.audio_config = resolved_audio_config

        max_choice_options = int(max_choice_options)
        max_score_levels = int(max_score_levels)
        if not 2 <= max_choice_options <= 64:
            raise ValueError(f"max_choice_options must be in [2, 64], got {max_choice_options}")
        if not 2 <= max_score_levels <= 10:
            raise ValueError(f"max_score_levels must be in [2, 10], got {max_score_levels}")
        self.max_choice_options = max_choice_options
        self.max_score_levels = max_score_levels
        self.variant = variant
        self.ar_head_removed = True
        self.hidden_size = resolved_text_config.hidden_size


JevConfig = QwenAudioJevConfig

__all__ = [
    "AUDIO_INPUT_SIZE",
    "JevConfig",
    "QwenAudioJevConfig",
    "TINY_AUDIO_CONFIG",
    "TINY_TEXT_CONFIG",
]
