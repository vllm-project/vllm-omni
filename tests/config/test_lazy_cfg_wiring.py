# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests that every pipeline selection path finalizes LazyCfgValues (INFERENG-12000)."""

from unittest.mock import patch

import pytest
from transformers import PretrainedConfig

from vllm_omni.config.config_factory import StageConfigFactory, _materialize_object_storage_configs
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import register_pipeline
from vllm_omni.config.stage_config import (
    LazyCfgValue,
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
    finalize_pipeline_config,
    pipeline_has_lazy_values,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clear_config_factory_caches():
    """Clear cached classmethods from the StageConfigFactory to prevent test pollution."""
    yield
    StageConfigFactory.get_hf_config.cache_clear()
    StageConfigFactory.try_infer_model_type.cache_clear()
    _materialize_object_storage_configs.cache_clear()


def _lazy_pipeline(model_type: str, **pipeline_kwargs) -> PipelineConfig:
    """Single-stage pipeline whose stop token must come from the HF config."""
    stage = StagePipelineConfig(
        stage_id=0,
        model_stage="ar",
        execution_type=StageExecutionType.LLM_AR,
        input_sources=(),
        final_output=True,
        final_output_type="text",
        sampling_constraints={"detokenize": False, "stop_token_ids": [LazyCfgValue("eos_token_id")]},
    )
    return PipelineConfig(model_type=model_type, stages=(stage,), **pipeline_kwargs)


def _plain_pipeline(model_type: str, **pipeline_kwargs) -> PipelineConfig:
    """Same shape but with a literal stop token (no markers)."""
    stage = StagePipelineConfig(
        stage_id=0,
        model_stage="ar",
        execution_type=StageExecutionType.LLM_AR,
        input_sources=(),
        final_output=True,
        final_output_type="text",
        sampling_constraints={"detokenize": False, "stop_token_ids": [7]},
    )
    return PipelineConfig(model_type=model_type, stages=(stage,), **pipeline_kwargs)


class TestSelectionPathsFinalize:
    """Each of the three selection doors must hand out a filled-in pipeline."""

    def test_registry_path_finalizes(self, clean_pipeline_registry):
        key = "lazy_registry_pipeline"
        registered = _lazy_pipeline(key)
        register_pipeline(registered)

        class FakeConfig(PretrainedConfig):
            model_type = key

        fake_config = FakeConfig(eos_token_id=151645)
        with patch("vllm_omni.config.config_factory.get_config", return_value=fake_config):
            resolved = StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)

        assert resolved is not None
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [151645]
        assert not pipeline_has_lazy_values(resolved)
        # The registered class-level definition keeps its marker for the next checkpoint.
        assert pipeline_has_lazy_values(registered)

    def test_deploy_override_path_finalizes(self, clean_pipeline_registry, tmp_path):
        deploy_key = "lazy_deploy_pipeline"
        registered = _lazy_pipeline(deploy_key)
        register_pipeline(registered)

        deploy_path = tmp_path / "deploy.yaml"
        deploy_path.write_text(f"pipeline: {deploy_key}\n", encoding="utf-8")

        class FakeConfig(PretrainedConfig):
            model_type = deploy_key

        fake_config = FakeConfig(eos_token_id=248046)
        with patch("vllm_omni.config.config_factory.get_config", return_value=fake_config):
            resolved = StageConfigFactory.get_pipeline_config(
                "fake/model", trust_remote_code=True, deploy_config_path=str(deploy_path)
            )

        assert resolved is not None
        # The same registered pipeline yields a different value per checkpoint.
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [248046]

    def test_architecture_fallback_path_finalizes(self, clean_pipeline_registry):
        registered = _lazy_pipeline(
            "lazy_arch_fallback_pipeline",
            hf_architectures=("LazyArchFallbackForTest",),
        )
        register_pipeline(registered)

        class FakeConfig(PretrainedConfig):
            model_type = "unregistered_lazy_model_type"

        fake_config = FakeConfig(eos_token_id=99)
        fake_config.architectures = ["LazyArchFallbackForTest"]
        with patch("vllm_omni.config.config_factory.get_config", return_value=fake_config):
            resolved = StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)

        assert resolved is not None
        assert resolved.stages[0].sampling_constraints["stop_token_ids"] == [99]

    def test_no_marker_identity_preserved(self, clean_pipeline_registry):
        key = "plain_registry_pipeline"
        registered = _plain_pipeline(key)
        register_pipeline(registered)

        class FakeConfig(PretrainedConfig):
            model_type = key

        with patch("vllm_omni.config.config_factory.get_config", return_value=FakeConfig()):
            resolved = StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)

        # Zero-overhead fast path: pipelines without markers get the same object back.
        assert resolved is registered

    def test_unresolvable_marker_raises_with_context(self, clean_pipeline_registry):
        key = "lazy_broken_pipeline"
        register_pipeline(_lazy_pipeline(key))

        class FakeConfig(PretrainedConfig):
            model_type = key

        with patch("vllm_omni.config.config_factory.get_config", return_value=FakeConfig()):
            with pytest.raises(ValueError, match="lazy_broken_pipeline.*eos_token_id"):
                StageConfigFactory.get_pipeline_config("fake/model", trust_remote_code=True)


class TestFinalizationGuard:
    """VllmOmniConfig construction refuses pipelines that still hold markers."""

    def test_from_pipeline_config_rejects_unfinalized(self):
        pipeline = _lazy_pipeline("lazy_guard_pipeline")
        with pytest.raises(ValueError, match="finalize_pipeline_config was skipped"):
            VllmOmniConfig.from_pipeline_config(pipeline)

    def test_from_pipeline_config_accepts_finalized(self):
        pipeline = _lazy_pipeline("lazy_guard_ok_pipeline")
        finalized = finalize_pipeline_config(pipeline, PretrainedConfig(eos_token_id=151645))
        # Guard passes; the engine-visible config carries the resolved value.
        omni_config = VllmOmniConfig.from_pipeline_config(finalized)
        assert omni_config.stage_configs[0].sampling_constraints["stop_token_ids"] == [151645]
