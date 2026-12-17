# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HF config for Fish Audio ``model_type = "fish_omni"`` models.

Covers both checkpoints sharing ``model_type = "fish_omni"``:

- **Fish Audio Drama 3** (``FishOmniForConditionalGeneration``): Qwen3.5 MoE
  backbone plus 10-codebook audio decoder tower (``audio_decoder_config`` set,
  ``audio_encoder_config = None``).
- **Fish Audio Realtime1-Mini-Thinker** (``FishOmniModel``): causal streaming
  audio encoder (``audio_encoder_config`` set, ``audio_decoder_config = None``)
  plus Qwen3.5-35B-A3B MoE backbone with optional 1-layer MTP head.
"""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig, Qwen3_5MoeTextConfig

# Checkpoint text_config keys that Qwen3_5MoeTextConfig has no field for. The
# backbone hard-codes what they describe (NeoX rope, q/k norm, zero-centered
# norms, gated shared expert, MoE in every layer), so they are checked, then dropped.
_FISH_ONLY_TEXT_KEYS = {
    "model_type": None,
    "mlp_layer_types": None,
    "rotary_interleaved": False,
    "use_qk_norm": True,
    "layernorm_zero_centered_gamma": True,
    "shared_expert_gate": True,
}


def to_qwen3_5_moe_text_config(text_config: dict[str, Any]) -> Qwen3_5MoeTextConfig:
    kwargs = dict(text_config)
    for key, expected in _FISH_ONLY_TEXT_KEYS.items():
        value = kwargs.pop(key, expected)
        if expected is not None and value != expected:
            raise ValueError(f"fish_omni text_config.{key}={value!r} is not supported (expected {expected!r})")
    mlp_types = text_config.get("mlp_layer_types")
    if mlp_types is not None and any(kind != "moe" for kind in mlp_types):
        raise ValueError("fish_omni text_config: every backbone layer must be MoE")
    for key in ("id2label", "label2id", "architectures", "_name_or_path", "dtype"):
        kwargs.pop(key, None)
    return Qwen3_5MoeTextConfig(**kwargs)


class FishOmniAudioEncoderConfig(PretrainedConfig):
    """Causal RoPE sliding-window audio encoder config (``fish_qwen3_audio_encoder``)."""

    model_type = "fish_qwen3_audio_encoder"

    def __init__(
        self,
        num_mel_bins: int = 128,
        d_model: int = 1280,
        encoder_layers: int = 32,
        encoder_attention_heads: int = 20,
        encoder_ffn_dim: int = 5120,
        output_dim: int = 2048,
        downsample_hidden_size: int = 480,
        max_source_positions: int = 32000,
        n_window: int = 50,
        n_window_infer: int = 800,
        conv_chunksize: int = 500,
        conv_block_limit: int | None = None,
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
        self.conv_chunksize = int(conv_chunksize)
        self.conv_block_limit = int(conv_block_limit) if conv_block_limit is not None else int(conv_chunksize)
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
        super().__init__(**kwargs)


class FishOmniAudioDecoderConfig(PretrainedConfig):
    """Codebook tower config under the checkpoint's field names.

    Not registered with AutoConfig: its model_type ``fish_qwen3_audio_decoder``
    already names the Fish S2-Pro fast-AR config.
    """

    model_type = "fish_omni_audio_decoder"

    def __init__(
        self,
        dim: int = 2048,
        n_head: int = 16,
        n_local_heads: int = 2,
        head_dim: int = 256,
        intermediate_size: int = 6144,
        norm_eps: float = 1e-6,
        num_codebooks: int = 10,
        vocab_size: int = 4096,
        shared_enrichment_layers: int = 4,
        rope_base: float = 1e7,
        rotary_percent: float = 0.25,
        vq_backbone_codebooks: int = 1,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("model_type", None)
        self.dim = dim
        self.n_head = n_head
        self.n_local_heads = n_local_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.norm_eps = norm_eps
        self.num_codebooks = num_codebooks
        self.vocab_size = vocab_size
        self.shared_enrichment_layers = shared_enrichment_layers
        self.rope_base = rope_base
        self.rotary_percent = rotary_percent
        self.rotary_dim = int(head_dim * rotary_percent)
        self.vq_backbone_codebooks = vq_backbone_codebooks
        super().__init__(**kwargs)


class FishOmniConfig(PretrainedConfig):
    """Top-level ``fish_omni`` config (Drama 3 TTS or Realtime1-Mini Thinker)."""

    model_type = "fish_omni"

    def __init__(
        self,
        text_config: dict | Qwen3_5MoeTextConfig | None = None,
        audio_decoder_config: dict | FishOmniAudioDecoderConfig | None = None,
        audio_encoder_config: dict | FishOmniAudioEncoderConfig | None = None,
        fish_audio_frontend: dict[str, Any] | None = None,
        semantic_start_token_id: int = 248099,
        semantic_end_token_id: int = 252194,
        audio_pad_token_id: int = 248076,
        eos_token_id: int = 248046,
        speech_template_version: str = "reference-bracket-v1",
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict):
            text_config = to_qwen3_5_moe_text_config(text_config)
        if isinstance(audio_decoder_config, dict):
            audio_decoder_config = FishOmniAudioDecoderConfig(**audio_decoder_config)
        if isinstance(audio_encoder_config, dict):
            audio_encoder_config = FishOmniAudioEncoderConfig(**audio_encoder_config)
        self.text_config = text_config or Qwen3_5MoeTextConfig()
        self.audio_encoder_config = audio_encoder_config
        # Keep Drama-3 default when constructing FishOmniConfig() with no encoder;
        # preserve explicit audio_decoder_config=None for Realtime1-Mini Thinker.
        if audio_decoder_config is None and audio_encoder_config is None:
            self.audio_decoder_config: FishOmniAudioDecoderConfig | None = FishOmniAudioDecoderConfig()
        else:
            self.audio_decoder_config = audio_decoder_config
        self.fish_audio_frontend = None if fish_audio_frontend is None else dict(fish_audio_frontend)
        self.semantic_start_token_id = semantic_start_token_id
        self.semantic_end_token_id = semantic_end_token_id
        self.audio_pad_token_id = audio_pad_token_id
        self.speech_template_version = speech_template_version
        kwargs.pop("tie_word_embeddings", None)
        super().__init__(eos_token_id=eos_token_id, tie_word_embeddings=False, **kwargs)

    @property
    def is_thinker_only(self) -> bool:
        """True for speech-in/text-out Realtime1-Mini-Thinker checkpoints."""
        return self.audio_encoder_config is not None and self.audio_decoder_config is None

    def get_text_config(self, **kwargs: Any) -> Qwen3_5MoeTextConfig:
        return self.text_config
