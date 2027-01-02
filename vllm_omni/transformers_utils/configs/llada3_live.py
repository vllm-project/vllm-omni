# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load the thinker/ subdirectory without executing checkpoint Python."""

from transformers import AutoConfig, PretrainedConfig

from .ming3_audio import BailingMoeV3TextConfig


class LLaDA3LiveConfig(PretrainedConfig):
    model_type = "llada3_live"
    is_composition = True

    def __init__(self, thinker_config=None, duplex=None, **kwargs):
        self.thinker_config = thinker_config or {}
        self.duplex = duplex or {}
        self.text_config = BailingMoeV3TextConfig(**self.thinker_config.get("text_config", {}))
        self.audio_config = PretrainedConfig(**self.thinker_config.get("audio_config", {}))
        # The derived views can also be present in a serialized config.
        kwargs.pop("text_config", None)
        kwargs.pop("audio_config", None)
        super().__init__(**kwargs)

    def get_text_config(self, decoder=False, **kwargs):
        return self.text_config


AutoConfig.register(LLaDA3LiveConfig.model_type, LLaDA3LiveConfig, exist_ok=True)
