# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Speculative method config for the Qwen3-TTS Marlin INT8 drafter."""

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

QWEN3_TTS_SPEC_METHOD = "qwen3_tts_int8"


class Qwen3TTSSpeculatorConfig(SpeculatorConfig):
    speculator_class = "vllm_omni.model_executor.models.qwen3_tts.spec_decode.Qwen3TTSSpeculator"
