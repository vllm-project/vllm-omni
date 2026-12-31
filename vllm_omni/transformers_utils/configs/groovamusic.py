# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Expose the nested Producer Qwen2 geometry to vLLM before KV allocation."""

import json
from pathlib import Path

from transformers import AutoConfig, PretrainedConfig


class GroovaMusicConfig(PretrainedConfig):
    model_type = "groovamusic"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # AutoConfig reads the root JSON before dispatching to this class.
        config = dict(config_dict)
        root = kwargs.get("name_or_path") or config.get("_name_or_path")
        if root:
            nested = Path(root) / "groova" / "config.json"
            if nested.is_file():
                producer = json.loads(nested.read_text())
                config["lm_config"] = producer["lm_config"]
                config["max_position_embeddings"] = producer.get("max_length", 8192)
        return super().from_dict(config, **kwargs)

    def __init__(self, lm_config=None, **kwargs):
        lm_config = lm_config or {}
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "num_hidden_layers",
            "head_dim",
            "intermediate_size",
            "vocab_size",
            "rms_norm_eps",
            "rope_theta",
        ):
            if lm_config.get(key) is not None:
                kwargs[key] = lm_config[key]
        kwargs.setdefault("architectures", ["GroovaMusicForConditionalGeneration"])
        kwargs.setdefault("max_position_embeddings", 8192)
        super().__init__(**kwargs)
        self.lm_config = lm_config


AutoConfig.register("groovamusic", GroovaMusicConfig)
