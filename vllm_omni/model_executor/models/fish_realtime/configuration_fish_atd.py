# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HF config for Fish Audio Realtime1-Mini-ATD (``model_type = "fish_atd"``).

The text backbone is a 32-layer Qwen3.5 dense hybrid (24 Gated DeltaNet +
8 gated GQA full-attention layers), so ``text_config`` converts cleanly to
transformers' ``Qwen3_5TextConfig`` for native vLLM ``Qwen3_5ForCausalLM``.
"""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig, Qwen3_5TextConfig

_FISH_ATD_ONLY_TEXT_KEYS = {
    "model_type": None,
    "mlp_layer_types": None,
    "rotary_interleaved": False,
    "use_qk_norm": True,
    "layernorm_zero_centered_gamma": True,
}


def to_qwen3_5_dense_text_config(text_config: dict[str, Any]) -> Qwen3_5TextConfig:
    kwargs = dict(text_config)
    for key, expected in _FISH_ATD_ONLY_TEXT_KEYS.items():
        value = kwargs.pop(key, expected)
        if expected is not None and value != expected:
            raise ValueError(f"fish_atd text_config.{key}={value!r} is not supported (expected {expected!r})")
    mlp_types = text_config.get("mlp_layer_types")
    if mlp_types is not None and any(kind != "dense" for kind in mlp_types):
        raise ValueError("fish_atd text_config: every backbone layer must be dense")
    for key in ("id2label", "label2id", "architectures", "_name_or_path", "dtype"):
        kwargs.pop(key, None)
    return Qwen3_5TextConfig(**kwargs)


class FishAtdAudioEncoderConfig(PretrainedConfig):
    """Causal sliding-window RoPE audio encoder config for Realtime1-Mini-ATD."""

    model_type = "fish_atd_audio_encoder"

    def __init__(
        self,
        num_mel_bins: int = 128,
        d_model: int = 1280,
        encoder_layers: int = 32,
        encoder_attention_heads: int = 20,
        encoder_ffn_dim: int = 5120,
        output_dim: int = 2560,
        downsample_hidden_size: int = 480,
        max_source_positions: int = 32000,
        n_window: int = 50,
        n_window_infer: int = 800,
        conv_block_limit: int = 500,
        scale_embedding: bool = False,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        activation_function: str = "gelu",
        activation_dropout: float = 0.0,
        pe_mode: str = "rope",
        rope_base: float = 10000.0,
        attention_segment_mode: str = "sample",
        attention_window_size: list[int] | None = None,
        first_layer_attention_window_size: list[int] | None = None,
        proj_hidden_dim: int | None = None,
        chunk_frames: int = 300,
        chunk_encoder_frames: list[int] | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("model_type", None)
        self.num_mel_bins = int(num_mel_bins)
        self.d_model = int(d_model)
        self.encoder_layers = int(encoder_layers)
        self.encoder_attention_heads = int(encoder_attention_heads)
        self.encoder_ffn_dim = int(encoder_ffn_dim)
        self.output_dim = int(output_dim)
        self.downsample_hidden_size = int(downsample_hidden_size)
        self.max_source_positions = int(max_source_positions)
        self.n_window = int(n_window)
        self.n_window_infer = int(n_window_infer)
        self.conv_block_limit = int(conv_block_limit)
        self.scale_embedding = bool(scale_embedding)
        self.dropout = float(dropout)
        self.attention_dropout = float(attention_dropout)
        self.activation_function = str(activation_function)
        self.activation_dropout = float(activation_dropout)
        self.pe_mode = str(pe_mode)
        self.rope_base = float(rope_base)
        self.attention_segment_mode = str(attention_segment_mode)
        self.attention_window_size = [255, 0] if attention_window_size is None else list(attention_window_size)
        self.first_layer_attention_window_size = (
            None if first_layer_attention_window_size is None else list(first_layer_attention_window_size)
        )
        self.proj_hidden_dim = None if proj_hidden_dim is None else int(proj_hidden_dim)
        self.chunk_frames = int(chunk_frames)
        self.chunk_encoder_frames = [35, 39] if chunk_encoder_frames is None else list(chunk_encoder_frames)
        super().__init__(**kwargs)


class FishAtdConfig(PretrainedConfig):
    """Top-level Realtime1-Mini-ATD config (causal audio encoder + dense Qwen3.5 hybrid)."""

    model_type = "fish_atd"

    def __init__(
        self,
        text_config: dict | Qwen3_5TextConfig | None = None,
        audio_encoder_config: dict | FishAtdAudioEncoderConfig | None = None,
        eos_token_id: int = 248046,
        pad_token_id: int = 248044,
        audio_pad_token_id: int = 248076,
        tie_word_embeddings: bool = True,
        turn_detection: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict):
            text_config = to_qwen3_5_dense_text_config(text_config)
        if isinstance(audio_encoder_config, dict):
            audio_encoder_config = FishAtdAudioEncoderConfig(**audio_encoder_config)
        self.text_config = text_config or Qwen3_5TextConfig()
        self.audio_encoder_config = audio_encoder_config or FishAtdAudioEncoderConfig()
        self.audio_pad_token_id = int(audio_pad_token_id)
        self.turn_detection = None if turn_detection is None else dict(turn_detection)
        super().__init__(
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=bool(tie_word_embeddings),
            **kwargs,
        )

    def get_text_config(self, **kwargs: Any) -> Qwen3_5TextConfig:
        return self.text_config


__all__ = [
    "FishAtdAudioEncoderConfig",
    "FishAtdConfig",
    "to_qwen3_5_dense_text_config",
]
