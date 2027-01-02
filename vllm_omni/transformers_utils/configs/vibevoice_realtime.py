# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register the official VibeVoice realtime config when its source is present."""

import os
import sys

from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

source = os.environ.get("VIBEVOICE_SOURCE")
if source and source not in sys.path:
    sys.path.insert(0, source)

try:
    from vibevoice.modular.configuration_vibevoice_streaming import VibeVoiceStreamingConfig
except ImportError:
    pass
else:
    if "vibevoice_streaming" not in CONFIG_MAPPING:
        AutoConfig.register("vibevoice_streaming", VibeVoiceStreamingConfig)

__all__ = ["VibeVoiceStreamingConfig"]
