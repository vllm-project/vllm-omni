# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HuggingFace configuration for Zonos3-Small."""

from __future__ import annotations

from transformers import AutoConfig, PretrainedConfig


class Zonos3SmallConfig(PretrainedConfig):
    """Configuration for Zonos3-Small (hybrid GDN + Attention + Latent MoE + Block AttnRes)."""

    model_type = "zonos3_small"

    def __init__(
        self,
        vocab_size: int = 41089,
        hidden_size: int = 2560,
        intermediate_size: int = 5120,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 16384,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        rope_theta: float = 10000.0,
        rope_parameters: dict[str, object] | None = None,
        layer_types: list[str] | None = None,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_num_key_heads: int = 12,
        linear_num_value_heads: int = 24,
        linear_value_head_dim: int = 128,
        mlp_layer_types: list[str] | None = None,
        moe_intermediate_size: int = 2560,
        moe_latent_size: int = 640,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        block_attnres_block_size: int = 8,
        embedding_norm: bool = True,
        final_logit_softcapping: float = 15.0,
        num_codebooks: int = 10,
        codebook_size: int = 4096,
        codebook_sizes: list[int] | None = None,
        context_codebooks: int = 2,
        audio_eos_token_id: int = 4096,
        audio_pad_token_id: int = 4097,
        context_audio_token_id: int = 41087,
        text_pad_token_id: int = 41088,
        bos_token_id: int = 2,
        eos_token_id: int = 40967,
        pad_token_id: int | None = None,
        refcomp_encoder: str = "transformer",
        refcomp_enc_dim: int = 1024,
        refcomp_enc_ffn: int = 0,
        refcomp_enc_head_dim: int = 128,
        refcomp_enc_layers: int = 16,
        refcomp_latent_dim: int = 1024,
        refcomp_x: int = 8,
        refcomp_x_tts: int = 2,
        refcomp_x_asr: int | None = None,
        wave_encoder: str | None = None,
        audio_tokenizer_name_or_path: str | None = None,
        codec_path: str | None = None,
        speaker_enabled: bool = False,
        speaker_embedding_size: int = 256,
        semantic_codebook_loss_weight: float = 3.0,
        text_loss_weight: float = 12.0,
        **kwargs,
    ) -> None:
        if layer_types is None:
            layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_hidden_layers)
            ]
        if mlp_layer_types is None:
            mlp_layer_types = ["dense" if i == 0 else "sparse" for i in range(num_hidden_layers)]
        if codebook_sizes is None:
            codebook_sizes = [codebook_size] * num_codebooks
        if rope_parameters is None:
            rope_parameters = {"rope_theta": rope_theta, "rope_type": "default"}
        else:
            raw_theta = rope_parameters.get("rope_theta", rope_theta)
            if isinstance(raw_theta, (int, float, str)):
                rope_theta = float(raw_theta)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.qk_norm_eps = qk_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.rope_theta = rope_theta
        self.rope_parameters = rope_parameters

        self.layer_types = list(layer_types)
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_value_head_dim = linear_value_head_dim

        self.mlp_layer_types = list(mlp_layer_types)
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok

        self.block_attnres_block_size = block_attnres_block_size
        self.embedding_norm = embedding_norm
        self.final_logit_softcapping = final_logit_softcapping

        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.codebook_sizes = list(codebook_sizes)
        self.context_codebooks = context_codebooks
        self.audio_eos_token_id = audio_eos_token_id
        self.audio_pad_token_id = audio_pad_token_id
        self.context_audio_token_id = context_audio_token_id
        self.text_pad_token_id = text_pad_token_id

        self.refcomp_encoder = refcomp_encoder
        self.refcomp_enc_dim = refcomp_enc_dim
        self.refcomp_enc_ffn = refcomp_enc_ffn
        self.refcomp_enc_head_dim = refcomp_enc_head_dim
        self.refcomp_enc_layers = refcomp_enc_layers
        self.refcomp_latent_dim = refcomp_latent_dim
        self.refcomp_x = refcomp_x
        self.refcomp_x_tts = refcomp_x_tts
        self.refcomp_x_asr = refcomp_x_asr
        self.wave_encoder = wave_encoder

        self.audio_tokenizer_name_or_path = audio_tokenizer_name_or_path
        self.codec_path = codec_path
        self.speaker_enabled = speaker_enabled
        self.speaker_embedding_size = speaker_embedding_size
        self.semantic_codebook_loss_weight = semantic_codebook_loss_weight
        self.text_loss_weight = text_loss_weight

        self.full_attention_interval = 4
        self.mamba_d_conv = linear_conv_kernel_dim

        kwargs.setdefault("bos_token_id", bos_token_id)
        kwargs.setdefault("eos_token_id", eos_token_id)
        kwargs.setdefault("pad_token_id", pad_token_id)
        kwargs.setdefault("tie_word_embeddings", tie_word_embeddings)
        super().__init__(**kwargs)

    @property
    def layers_per_block(self) -> int:
        """Transformer layers per Block AttnRes block (2 sublayers per layer)."""
        return self.block_attnres_block_size // 2

    @property
    def num_attnres_blocks(self) -> int:
        return -(-self.num_hidden_layers // self.layers_per_block)

    @property
    def num_attnres_queries(self) -> int:
        return 2 * self.num_hidden_layers + 1

    @property
    def audio_vocab_size(self) -> int:
        return self.codebook_size + 2

    @property
    def text_vocab_size(self) -> int:
        return self.text_pad_token_id

    @property
    def refcomp_enc_hidden(self) -> int:
        if self.refcomp_enc_ffn:
            return self.refcomp_enc_ffn
        return 64 * ((int(2.75 * self.refcomp_enc_dim) + 63) // 64)

    @property
    def refcomp_x_user(self) -> int:
        """Frames per prompt row of user/input audio (transcription, translation, chat)."""
        return self.refcomp_x_asr or self.refcomp_x

    def is_gdn_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "linear_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == "sparse" and self.num_experts > 1

    def starts_attnres_block(self, layer_idx: int) -> bool:
        return layer_idx % self.layers_per_block == 0

    def attnres_bank_before_attn(self, layer_idx: int) -> int:
        b = self.layers_per_block
        return layer_idx // b if layer_idx % b == 0 else layer_idx // b + 1

    def attnres_bank_before_ffn(self, layer_idx: int) -> int:
        return layer_idx // self.layers_per_block + 1


AutoConfig.register("zonos3_small", Zonos3SmallConfig)

__all__ = ["Zonos3SmallConfig"]
