# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sweep conversions: stop tokens sourced from HF configs (INFERENG-12000).

Covers the models converted after Fish (task 4 of the plan): MOSS-TTS-Local,
Higgs Audio v2, and Audio8 TTS. Each test proves the registered pipeline
resolves its stop tokens from the config object the way production does, and
that a variant config with different values needs no pipeline change.
"""

from unittest.mock import patch

import pytest

from vllm_omni.config.config_factory import StageConfigFactory, _materialize_object_storage_configs
from vllm_omni.config.stage_config import pipeline_has_lazy_values
from vllm_omni.model_executor.models.audio8_tts.configuration_audio8_tts import Audio8TTSConfig
from vllm_omni.model_executor.models.higgs_audio_v2.configuration_higgs_audio_v2 import (
    HiggsAudioV2Config,
)
from vllm_omni.model_executor.models.moss_tts.configuration_moss_tts import MossTTSLocalConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clear_config_factory_caches():
    """Clear cached classmethods from the StageConfigFactory to prevent test pollution."""
    yield
    StageConfigFactory.get_hf_config.cache_clear()
    StageConfigFactory.try_infer_model_type.cache_clear()
    _materialize_object_storage_configs.cache_clear()


def _resolve_with(config):
    with patch("vllm_omni.config.config_factory.get_config", return_value=config):
        return StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)


class TestMossTtsLocal:
    def test_stop_token_stays_literal(self):
        # AutoConfig cannot load a moss_tts_local checkpoint at selection time
        # (transformers does not recognize the model type; MossTTSLocalConfig
        # is only constructed engine-side), so the stop token keeps its
        # literal — verified against real-checkpoint resolution attempts.
        resolved = _resolve_with(MossTTSLocalConfig())
        assert resolved is not None
        assert resolved.model_type == "moss_tts_local"
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [151645]
        assert not pipeline_has_lazy_values(resolved)


class TestHiggsAudioV2:
    def test_reference_config_resolves_eos_only(self):
        # eos_token_id is declared by the checkpoint config (verified against
        # bosonai/higgs-audio-v2-generation-3B-base through the real
        # resolution path). The audio eos stays literal: AutoConfig loads the
        # *native* transformers HiggsAudioV2Config, which declares no
        # audio_eos_token_id.
        resolved = _resolve_with(HiggsAudioV2Config())
        assert resolved is not None
        assert resolved.model_type == "higgs_audio_v2"
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [128009, 128012]
        assert not pipeline_has_lazy_values(resolved)

    def test_variant_config_tracks_eos(self):
        resolved = _resolve_with(HiggsAudioV2Config(eos_token_id=100))
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [100, 128012]


class TestAudio8Tts:
    def test_reference_config_resolves_eos(self):
        resolved = _resolve_with(Audio8TTSConfig())
        assert resolved is not None
        assert resolved.model_type == "arktts"
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [151645]
        assert not pipeline_has_lazy_values(resolved)

    def test_variant_config_tracks_eos(self):
        resolved = _resolve_with(Audio8TTSConfig(eos_token_id=777))
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [777]
