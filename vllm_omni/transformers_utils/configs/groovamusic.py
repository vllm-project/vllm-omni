# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load GroovaMusic Producer geometry before vLLM allocates the KV cache."""

import json
from pathlib import Path

from transformers import AutoConfig, LlamaConfig, PretrainedConfig


class GroovaCFMConfig(PretrainedConfig):
    history_noise_enabled: bool = False
    history_noise_amax: float = 0.3
    history_noise_mean: tuple[float, ...] = (0.0,)
    history_noise_std: tuple[float, ...] = (1.0,)


class GroovaEncoderConfig(PretrainedConfig):
    hidden_dim: int = 1024
    num_heads: int = 16
    num_layers: int = 4
    kv_channels: int | None = None


class GroovaDiTConfig(GroovaEncoderConfig):
    sub_configs_defaults = {"cfm_config": GroovaCFMConfig}
    cfm_config: GroovaCFMConfig | dict | None = None
    dit_mean_mode: bool = False
    cond_history_patches: int = 4
    cond_free_layers: int = 0


class GroovaMusicConfig(PretrainedConfig):
    model_type = "groovamusic"
    sub_configs_defaults = {
        "lm_config": LlamaConfig,
        "encoder_config": GroovaEncoderConfig,
        "dit_config": GroovaDiTConfig,
    }
    architectures: list[str] | None = None
    lm_config: LlamaConfig | dict | None = None
    encoder_config: GroovaEncoderConfig | dict | None = None
    dit_config: GroovaDiTConfig | dict | None = None
    patch_size: int = 4
    feat_dim: int = 64
    residual_lm_num_layers: int = 8
    residual_lm_no_rope: bool = False
    scalar_quantization_scale: int = 9
    vae_batch_size: int = 4
    vae_dtype: str = "bfloat16"
    abc_enabled: bool = True
    abc_max_tokens: int = 3000
    max_position_embeddings: int = 8192

    @classmethod
    def get_config_dict(cls, pretrained_model_name_or_path, **kwargs):
        config, remaining = super().get_config_dict(pretrained_model_name_or_path, **kwargs)
        remaining.setdefault("name_or_path", str(pretrained_model_name_or_path))
        return config, remaining

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config = dict(config_dict)
        root = kwargs.get("name_or_path") or config.get("_name_or_path")
        if root and "lm_config" not in config and Path(root).is_dir():
            producer = json.loads((Path(root) / "groova" / "config.json").read_text())
            producer.pop("model_type", None)
            config["vae_dtype"] = producer.pop("dtype", "bfloat16")
            config["max_position_embeddings"] = producer.pop("max_length", 8192)
            config.update(producer)
        return super().from_dict(config, **kwargs)

    def __post_init__(self, **kwargs):
        # vLLM's LlamaModel implements the Producer's Qwen2 geometry with QKV-only bias.
        lm = self.lm_config.to_dict() if isinstance(self.lm_config, LlamaConfig) else dict(self.lm_config or {})
        lm.pop("model_type", None)
        lm.setdefault("no_rope", False)
        if not lm.get("rope_parameters"):
            lm.setdefault("rope_theta", 1000000.0)
        lm.update(attention_bias=False, qkv_bias=True, tie_word_embeddings=False)
        limit = self.max_position_embeddings
        lm["max_position_embeddings"] = min(limit, lm.get("max_position_embeddings", limit))
        self.lm_config = lm
        super().__post_init__(**kwargs)
        if not self.architectures:
            self.architectures = ["GroovaMusicForConditionalGeneration"]
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "num_hidden_layers",
            "head_dim",
            "intermediate_size",
            "vocab_size",
            "rms_norm_eps",
            "max_position_embeddings",
        ):
            setattr(self, key, getattr(self.lm_config, key))


AutoConfig.register("groovamusic", GroovaMusicConfig)
