# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish pipelines source their stop token from the HF config (INFERENG-12000).

Fish is the motivating case: Fish Speech S2 Pro stops on 151645 while Fish
Omni (Drama 3) stops on 248046, and both values are declared by the
checkpoint's top-level ``eos_token_id``. The pipelines register a
``LazyCfgValue`` marker and finalization fills in the per-checkpoint value.
"""

from unittest.mock import patch

import pytest

from vllm_omni.config.config_factory import StageConfigFactory, _materialize_object_storage_configs
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import LazyCfgValue, pipeline_has_lazy_values
from vllm_omni.model_executor.models.fish_omni.configuration_fish_omni import FishOmniConfig
from vllm_omni.model_executor.models.fish_speech.configuration_fish_speech import FishSpeechConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clear_config_factory_caches():
    """Clear cached classmethods from the StageConfigFactory to prevent test pollution."""
    yield
    StageConfigFactory.get_hf_config.cache_clear()
    StageConfigFactory.try_infer_model_type.cache_clear()
    _materialize_object_storage_configs.cache_clear()


class TestFishSpeechStopToken:
    def test_registered_pipeline_declares_marker(self):
        pipeline = resolve_pipeline_config("fish_qwen3_omni")
        assert pipeline is not None
        assert isinstance(pipeline.stages[0].sampling_constraints["stop_token_ids"][0], LazyCfgValue)

    def test_config_class_exposes_checkpoint_eos(self):
        # s2-pro's config.json carries a top-level eos_token_id that reaches
        # the config object through the PretrainedConfig kwargs passthrough.
        config = FishSpeechConfig(eos_token_id=151645)
        assert config.model_type == "fish_qwen3_omni"
        assert config.eos_token_id == 151645

    def test_selection_resolves_s2_pro_stop_token(self):
        config = FishSpeechConfig(eos_token_id=151645)
        with patch("vllm_omni.config.config_factory.get_config", return_value=config):
            resolved = StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)
        assert resolved is not None
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [151645]
        assert not pipeline_has_lazy_values(resolved)

    def test_selection_tracks_checkpoint_variant_value(self):
        # A future s2-pro revision that changes the end-of-turn token needs no
        # pipeline change: the same registered definition picks up the new value.
        config = FishSpeechConfig(eos_token_id=999)
        with patch("vllm_omni.config.config_factory.get_config", return_value=config):
            resolved = StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)
        assert resolved is not None
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [999]

    def test_missing_eos_raises_with_fish_context(self):
        # FishSpeechConfig does not declare a default eos_token_id, so a
        # checkpoint whose config.json omits the field fails loudly rather
        # than silently using a wrong stop token.
        config = FishSpeechConfig()
        assert not hasattr(config, "eos_token_id")
        with patch("vllm_omni.config.config_factory.get_config", return_value=config):
            with pytest.raises(ValueError, match="fish_qwen3_omni.*eos_token_id"):
                StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)


class TestFishOmniStopToken:
    def test_selection_resolves_drama3_stop_token(self):
        config = FishOmniConfig(eos_token_id=248046)
        assert config.model_type == "fish_omni"
        with patch("vllm_omni.config.config_factory.get_config", return_value=config):
            resolved = StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)
        assert resolved is not None
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [248046]

    def test_config_default_matches_drama3_checkpoint(self):
        # The declared default is the Drama 3 value, so a checkpoint that omits
        # the field still resolves (config-level default, not a lazy fallback).
        assert FishOmniConfig().eos_token_id == 248046
