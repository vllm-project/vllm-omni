# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OmniVoice configuration for vLLM-Omni two-stage pipeline."""

import os

from transformers import AutoConfig
from transformers.configuration_utils import PretrainedConfig


class OmniVoiceConfig(PretrainedConfig):
    """Configuration for OmniVoice model in vLLM-Omni.

    This mirrors the HuggingFace OmniVoiceConfig but adds fields needed
    for the two-stage serving pipeline. ``rope_theta`` is read from
    ``llm_config`` or, as transformers 5 nests it, from its ``rope_parameters``.
    The HiggsAudioV2 codec is bundled under ``<model>/audio_tokenizer``
    (k2-fsa/OmniVoice) unless ``audio_tokenizer_id`` names a standalone codec
    repo (at ``audio_tokenizer_revision``) or a local path, which then wins, as
    in HiggsAudioV2Config.
    """

    model_type = "omnivoice"

    def get_text_config(self, **kwargs):
        """Return self so vLLM uses our top-level config (which has
        num_attention_heads etc.) instead of trying to extract a sub-config."""
        return self

    def __init__(self, **kwargs):
        # HF repos (e.g. k2-fsa/OmniVoice) may nest generation hyperparameters.
        gen_cfg = kwargs.pop("generation_config", None)
        if isinstance(gen_cfg, dict):
            for k, v in gen_cfg.items():
                kwargs.setdefault(k, v)

        super().__init__(**kwargs)

        # Audio codec params (prefer values set by PretrainedConfig from config.json)
        self.audio_vocab_size = getattr(self, "audio_vocab_size", 1025)
        self.audio_mask_id = getattr(self, "audio_mask_id", 1024)
        self.num_audio_codebook = getattr(self, "num_audio_codebook", 8)
        self.audio_codebook_weights = getattr(
            self,
            "audio_codebook_weights",
            [8, 8, 6, 6, 4, 4, 2, 2],
        )

        # LLM backbone params (Qwen3-0.6B defaults from HF config)
        llm_config = getattr(self, "llm_config", None) or {}
        if isinstance(llm_config, PretrainedConfig):
            llm_config = llm_config.to_dict()
        elif not isinstance(llm_config, dict):
            llm_config = {}
        self.llm_hidden_size = llm_config.get("hidden_size", 1024)
        self.llm_num_hidden_layers = llm_config.get("num_hidden_layers", 28)
        self.llm_num_attention_heads = llm_config.get("num_attention_heads", 16)
        self.llm_num_key_value_heads = llm_config.get("num_key_value_heads", 8)
        self.llm_intermediate_size = llm_config.get("intermediate_size", 3072)
        self.llm_vocab_size = llm_config.get("vocab_size", 151676)
        self.llm_max_position_embeddings = llm_config.get("max_position_embeddings", 40960)
        rope_parameters = llm_config.get("rope_parameters") or {}
        self.llm_rope_theta = llm_config.get("rope_theta", rope_parameters.get("rope_theta", 1000000.0))
        self.llm_rms_norm_eps = llm_config.get("rms_norm_eps", 1e-6)
        self.llm_head_dim = llm_config.get("head_dim", self.llm_hidden_size // self.llm_num_attention_heads)

        # Expose LLM params at top level for vLLM ModelConfig compatibility
        # (vLLM expects num_attention_heads, hidden_size, etc. on the config)
        self.num_attention_heads = self.llm_num_attention_heads
        self.num_key_value_heads = self.llm_num_key_value_heads
        self.num_hidden_layers = self.llm_num_hidden_layers
        self.hidden_size = self.llm_hidden_size
        self.head_dim = self.llm_head_dim
        if not hasattr(self, "vocab_size"):
            self.vocab_size = self.llm_vocab_size

        # Generation params (defaults from OmniVoiceGenerationConfig)
        self.num_step = getattr(self, "num_step", 32)
        self.guidance_scale = getattr(self, "guidance_scale", 2.0)
        self.t_shift = getattr(self, "t_shift", 0.1)
        self.layer_penalty_factor = getattr(self, "layer_penalty_factor", 5.0)
        self.position_temperature = getattr(self, "position_temperature", 5.0)
        self.class_temperature = getattr(self, "class_temperature", 0.0)
        self.audio_chunk_duration = getattr(self, "audio_chunk_duration", 15.0)
        self.audio_chunk_threshold = getattr(self, "audio_chunk_threshold", 30.0)

        # Audio output
        self.sample_rate = getattr(self, "sample_rate", 24000)
        self.frame_rate = getattr(self, "frame_rate", 25)

        self.audio_tokenizer_id = getattr(self, "audio_tokenizer_id", None)
        self.audio_tokenizer_revision = getattr(self, "audio_tokenizer_revision", None)

        # Serving
        self.speculative_config = None
        # Precedence: config.json > OMNIVOICE_CUDA_GRAPH env var > default (enabled).
        # Read once at init; changing OMNIVOICE_CUDA_GRAPH at runtime has no effect.
        self.enable_cuda_graph = getattr(self, "enable_cuda_graph", os.environ.get("OMNIVOICE_CUDA_GRAPH", "1") != "0")
        self.cuda_graph_capture_sizes = getattr(
            self,
            "cuda_graph_capture_sizes",
            [128, 192, 256, 320, 384, 448, 512, 640, 768, 1024],
        )
        # TF32 matmuls: not bit-identical; opt-in (matches vLLM default-off), set OMNIVOICE_TF32=1 to enable.
        self.enable_tf32 = getattr(self, "enable_tf32", os.environ.get("OMNIVOICE_TF32", "0") != "0")


def _config_section(section: object, name: str) -> dict:
    """Return a checkpoint config section, empty when absent, or reject one that is not a mapping."""
    section = section or {}
    if not isinstance(section, dict):
        raise ValueError(f"Reverb config section {name} must be a mapping, got {type(section).__name__}")
    return section


class ReverbConfig(OmniVoiceConfig):
    """Configuration for Reverb-TTS (software-mansion/Reverb-TTS).

    Reverb is a pruned, CFG-distilled OmniVoice: its checkpoint config keeps
    ``model_type: omnivoice`` and adds a ``reverb`` section. This class checks
    that section and sets what differs from OmniVoice; the sampler's own
    settings live in ``ReverbSamplerConfig``. It is not registered with
    AutoConfig, because the ``omnivoice`` model type already is; the Reverb
    pipeline constructs it directly.

    Defaults it sets, unless the checkpoint config gives them:

    - ``text_embedding_rank``: ``reverb.architecture.embedding_rank``, required;
      the text embedding is a ``[vocab, rank]`` table then a ``rank -> hidden``
      projection.
    - ``audio_tokenizer_id`` and ``audio_tokenizer_revision``: the codec is not
      bundled, so it comes from a pinned standalone repo.
    - ``num_step``: 8 main sampler passes, as ``reverb_tts.sampler.SamplerConfig``
      (OmniVoice's default is 32).
    - ``end_cut``: 0.2 seconds cut from every take's end, where the codec can
      leave a burst of noise.
    """

    def __init__(self, reverb: dict | None = None, quantization: dict | None = None, **kwargs):
        reverb = _config_section(reverb, "reverb")
        if quantization:
            raise ValueError("Quantized Reverb-TTS checkpoints (int8, int4) are not supported; use the fp16 weights.")
        if not _config_section(reverb.get("prefix_blocking"), "reverb.prefix_blocking").get("enabled", False):
            raise ValueError(
                "Reverb-TTS checkpoints must be trained with prefix blocking (reverb.prefix_blocking.enabled), "
                "since the sampler runs the prompt prefix once and caches its keys and values."
            )
        architecture = _config_section(reverb.get("architecture"), "reverb.architecture")
        rank = kwargs.setdefault("text_embedding_rank", architecture.get("embedding_rank"))
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError(f"Reverb-TTS checkpoints need a positive reverb.architecture.embedding_rank, got {rank!r}")
        kwargs.setdefault("audio_tokenizer_id", "eustlb/higgs-audio-v2-tokenizer")
        kwargs.setdefault("audio_tokenizer_revision", "0e3a9177c2991016b8e5e17d23aa474ee665bef2")
        kwargs.setdefault("num_step", 8)
        kwargs.setdefault("end_cut", 0.2)
        super().__init__(reverb=reverb, quantization=quantization, **kwargs)


AutoConfig.register("omnivoice", OmniVoiceConfig)

__all__ = ["OmniVoiceConfig", "ReverbConfig"]
