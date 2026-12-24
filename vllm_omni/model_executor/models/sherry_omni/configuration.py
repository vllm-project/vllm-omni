# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Use the native Qwen4 text config and the Omni speech configuration."""

from transformers import Qwen3OmniMoeConfig


class SherryOmniConfig(Qwen3OmniMoeConfig):
    model_type = "sherry_omni"

    def __post_init__(self, **kwargs):
        from transformers import Qwen4ExpTextConfig

        if not isinstance(self.thinker_config, Qwen4ExpTextConfig):
            self.thinker_config = Qwen4ExpTextConfig(**(self.thinker_config or {}))
        super().__post_init__(**kwargs)
        # Speech stages parse the retokenized Omni prompt in their own vocabulary.
        for field in ("audio_token_id", "image_token_id", "video_token_id"):
            setattr(self.thinker_config, field, getattr(self.talker_config, field))

    def get_text_config(self, decoder=False, **kwargs):
        return self.thinker_config
