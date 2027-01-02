# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Breeze-TTS-2 config registration with Transformers AutoConfig and vLLM."""

from transformers import AutoConfig

from vllm_omni.model_executor.models.breeze_tts_2.configuration_breeze import BreezeConfig

AutoConfig.register(BreezeConfig.model_type, BreezeConfig, exist_ok=True)

try:
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    _CONFIG_REGISTRY.setdefault(BreezeConfig.model_type, BreezeConfig)
except ImportError:
    pass

__all__ = ["BreezeConfig"]
