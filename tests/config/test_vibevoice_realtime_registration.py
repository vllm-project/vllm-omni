# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys

import pytest
from transformers import AutoConfig, PretrainedConfig

from vllm_omni.engine import arg_utils
from vllm_omni.engine.arg_utils import _register_omni_hf_configs

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_missing_vibevoice_source_does_not_block_omni_config_registration(monkeypatch):
    monkeypatch.delenv("VIBEVOICE_SOURCE", raising=False)
    monkeypatch.setitem(sys.modules, "vibevoice", None)

    _register_omni_hf_configs()


def test_vibevoice_architecture_registers_official_model_type(monkeypatch):
    class StreamingConfig(PretrainedConfig):
        model_type = "vibevoice_streaming"

    monkeypatch.setattr(
        "vllm_omni.transformers_utils.configs.vibevoice_realtime.VibeVoiceStreamingConfig",
        StreamingConfig,
        raising=False,
    )
    _register_omni_hf_configs()

    assert arg_utils._ARCH_TO_MODEL_TYPE["VibeVoiceStreamingForConditionalGenerationInference"] == "vibevoice_streaming"
    assert isinstance(AutoConfig.for_model("vibevoice_streaming"), StreamingConfig)
