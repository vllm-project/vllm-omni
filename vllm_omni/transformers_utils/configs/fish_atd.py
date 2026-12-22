# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Fish Audio Realtime1-Mini-ATD config registration.

Registers FishAtdConfig (model_type="fish_atd") with transformers AutoConfig
and maps FishAtdForConditionalGeneration to vLLM's Qwen3.5 config handler so
Gated DeltaNet state dtypes follow the checkpoint's ``mamba_ssm_dtype``.
"""

from transformers import AutoConfig
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, Qwen3_5ForCausalLMConfig

from vllm_omni.model_executor.models.fish_realtime.configuration_fish_atd import FishAtdConfig

AutoConfig.register("fish_atd", FishAtdConfig)
MODELS_CONFIG_MAP.setdefault("FishAtdForConditionalGeneration", Qwen3_5ForCausalLMConfig)

__all__ = ["FishAtdConfig"]
