# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configuration classes for Higgs STT 3 (``bosonai/higgs-audio-v3-stt``)."""

from __future__ import annotations

from typing import Any

import transformers
from transformers import AutoConfig, PretrainedConfig

__all__ = ["HiggsAudioEncoderConfig", "HiggsAudio3Config"]


class HiggsAudioEncoderConfig(PretrainedConfig):
    """Whisper-Large-v3 audio encoder config used by Higgs STT 3."""

    model_type = "higgs_audio_encoder"

    def __init__(
        self,
        num_mel_bins: int = 128,
        encoder_layers: int = 32,
        encoder_attention_heads: int = 20,
        encoder_ffn_dim: int = 5120,
        encoder_layerdrop: float = 0.0,
        d_model: int = 1280,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        activation_function: str = "gelu",
        activation_dropout: float = 0.0,
        scale_embedding: bool = False,
        init_std: float = 0.02,
        max_source_positions: int = 1500,
        frame_rate: int = 25,
        pad_token_id: int = 151643,
        **kwargs: Any,
    ) -> None:
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.num_mel_bins = num_mel_bins
        self.d_model = d_model
        self.encoder_layers = encoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_function = activation_function
        self.activation_dropout = activation_dropout
        self.num_hidden_layers = encoder_layers
        self.init_std = init_std
        self.encoder_layerdrop = encoder_layerdrop
        self.scale_embedding = scale_embedding
        self.max_source_positions = max_source_positions
        self.frame_rate = frame_rate


def _coerce_text_config(raw: Any) -> PretrainedConfig:
    if isinstance(raw, PretrainedConfig):
        return raw
    cfg = dict(raw or {})
    model_type = cfg.get("model_type", "qwen3")
    try:
        cfg_cls = transformers.CONFIG_MAPPING[model_type]
    except KeyError as exc:
        raise ValueError(f"Unknown text_config model_type: {model_type!r}") from exc
    return cfg_cls(**cfg)


class HiggsAudio3Config(PretrainedConfig):
    """Configuration for Higgs STT 3 (``HiggsAudio3Model``).

    Pairs a Whisper-Large-v3 ``HiggsAudioEncoder`` (``audio_tower``) and a
    temporal-downsampling MLP projector (``audio_encoder_proj``) with a Qwen3
    causal language model backbone.
    """

    model_type = "higgs_audio_3"
    sub_configs = {
        "text_config": PretrainedConfig,
        "audio_encoder_config": HiggsAudioEncoderConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | PretrainedConfig | None = None,
        audio_encoder_config: dict[str, Any] | HiggsAudioEncoderConfig | None = None,
        audio_adapter_type: str = "stack",
        audio_bos_token: str = "<|audio_bos|>",
        audio_eos_token: str = "<|audio_eos|>",
        audio_eos_token_id: int = 151670,
        audio_in_token: str = "<|AUDIO|>",
        audio_in_token_idx: int = 151672,
        audio_out_bos_token: str = "<|audio_out_bos|>",
        audio_out_bos_token_id: int = 151671,
        audio_out_token: str = "<|AUDIO_OUT|>",
        audio_out_token_idx: int = 151673,
        audio_num_codebooks: int = 1,
        audio_codebook_size: int = 1,
        audio_decoder_proj_num_layers: int = 0,
        encode_whisper_embed: int = 1,
        encode_audio_in_tokens: bool = False,
        projector_type: str = "mlp",
        projector_temporal_downsample: int = 2,
        chunk_size_seconds: float = 4.0,
        encoder_padding_method: str = "longest",
        skip_audio_tower: bool = False,
        pad_token_id: int = 151643,
        **kwargs: Any,
    ) -> None:
        self.text_config = _coerce_text_config(text_config)
        # Upstream HiggsAudio3Model stores ``embed_tokens.weight`` and
        # ``audio_decoder_proj.text_lm_head.weight`` as separate untied tensors
        # even when ``text_config.tie_word_embeddings`` is True in config.json.
        self.text_config.tie_word_embeddings = False
        if isinstance(audio_encoder_config, HiggsAudioEncoderConfig):
            self.audio_encoder_config = audio_encoder_config
        elif isinstance(audio_encoder_config, dict):
            self.audio_encoder_config = HiggsAudioEncoderConfig(**audio_encoder_config)
        else:
            self.audio_encoder_config = HiggsAudioEncoderConfig()

        self.audio_adapter_type = audio_adapter_type
        self.audio_bos_token = audio_bos_token
        self.audio_eos_token = audio_eos_token
        self.audio_eos_token_id = audio_eos_token_id
        self.audio_in_token = audio_in_token
        self.audio_in_token_idx = audio_in_token_idx
        self.audio_out_bos_token = audio_out_bos_token
        self.audio_out_bos_token_id = audio_out_bos_token_id
        self.audio_out_token = audio_out_token
        self.audio_out_token_idx = audio_out_token_idx
        self.audio_num_codebooks = audio_num_codebooks
        self.audio_codebook_size = audio_codebook_size
        self.audio_decoder_proj_num_layers = audio_decoder_proj_num_layers
        self.encode_whisper_embed = encode_whisper_embed
        self.encode_audio_in_tokens = encode_audio_in_tokens
        self.projector_type = projector_type
        self.projector_temporal_downsample = projector_temporal_downsample
        self.chunk_size_seconds = chunk_size_seconds
        self.encoder_padding_method = encoder_padding_method
        self.skip_audio_tower = skip_audio_tower

        # Expose core text-backbone attributes at top level for vLLM compatibility.
        for attr in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
            "intermediate_size",
            "rms_norm_eps",
            "rope_theta",
            "rope_scaling",
            "tie_word_embeddings",
        ):
            if hasattr(self.text_config, attr) and attr not in kwargs:
                kwargs[attr] = getattr(self.text_config, attr)

        super().__init__(pad_token_id=pad_token_id, **kwargs)


AutoConfig.register("higgs_audio_encoder", HiggsAudioEncoderConfig, exist_ok=True)
AutoConfig.register("higgs_audio_3", HiggsAudio3Config, exist_ok=True)
