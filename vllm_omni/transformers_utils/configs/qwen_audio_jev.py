# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Audio-3.1-Jev-Tiny config registration.

Registers ``QwenAudioJevConfig`` (model_type ``qwen_audio_jev``) with
transformers AutoConfig and maps the architecture to vLLM's text-only Qwen3.5
config hook (hybrid-cache handling and one-dimensional RoPE positions).
"""

from transformers import AutoConfig
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, Qwen3_5ForCausalLMConfig

from vllm_omni.model_executor.models.qwen_audio_jev.configuration_qwen_audio_jev import QwenAudioJevConfig

AutoConfig.register("qwen_audio_jev", QwenAudioJevConfig, exist_ok=True)
MODELS_CONFIG_MAP.setdefault("JevForAudioDecision", Qwen3_5ForCausalLMConfig)

__all__ = ["QwenAudioJevConfig"]
