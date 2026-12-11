# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for LazyCfgValue and finalize_pipeline_config (INFERENG-12000)."""

import pytest
from transformers import PretrainedConfig

from vllm_omni.config.stage_config import (
    LazyCfgValue,
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
    assert_finalized,
    finalize_pipeline_config,
    pipeline_has_lazy_values,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _pipeline(**stage_kwargs) -> PipelineConfig:
    """Minimal valid pipeline: one AR stage that final-outputs text."""
    defaults = dict(
        stage_id=0,
        model_stage="ar",
        execution_type=StageExecutionType.LLM_AR,
        input_sources=(),
        final_output=True,
        final_output_type="text",
    )
    defaults.update(stage_kwargs)
    return PipelineConfig(model_type="test_lazy", stages=(StagePipelineConfig(**defaults),))


# --- LazyCfgValue.resolve ---------------------------------------------------


def test_resolve_top_level_int():
    hf_config = PretrainedConfig(eos_token_id=151645)
    assert LazyCfgValue("eos_token_id").resolve(hf_config) == 151645


def test_resolve_nested_dot_path():
    hf_config = PretrainedConfig(text_config=PretrainedConfig(eos_token_id=1234))
    assert LazyCfgValue("text_config.eos_token_id").resolve(hf_config) == 1234


def test_resolve_list_valued_config():
    hf_config = PretrainedConfig(eos_token_id=[151643, 151671])
    assert LazyCfgValue("eos_token_id").resolve(hf_config) == [151643, 151671]


def test_resolve_missing_attribute_raises():
    hf_config = PretrainedConfig()
    with pytest.raises(ValueError, match="eos_token_id.*missing"):
        LazyCfgValue("eos_token_id").resolve(hf_config)


def test_resolve_none_value_raises_without_default():
    hf_config = PretrainedConfig(eos_token_id=None)
    with pytest.raises(ValueError, match="eos_token_id"):
        LazyCfgValue("eos_token_id").resolve(hf_config)


def test_resolve_missing_attribute_uses_explicit_default():
    hf_config = PretrainedConfig()
    marker = LazyCfgValue("eos_token_id", default=42)
    assert marker.resolve(hf_config) == 42


def test_resolve_none_value_uses_explicit_default():
    hf_config = PretrainedConfig(eos_token_id=None)
    assert LazyCfgValue("eos_token_id", default=42).resolve(hf_config) == 42


def test_resolve_without_hf_config_raises():
    with pytest.raises(ValueError, match="no HF config"):
        LazyCfgValue("eos_token_id").resolve(None)


def test_resolve_without_hf_config_uses_explicit_default():
    assert LazyCfgValue("eos_token_id", default=42).resolve(None) == 42


# --- finalize_pipeline_config ------------------------------------------------


def test_finalize_fills_stop_token_from_int_config():
    pipeline = _pipeline(sampling_constraints={"detokenize": False, "stop_token_ids": [LazyCfgValue("eos_token_id")]})
    finalized = finalize_pipeline_config(pipeline, PretrainedConfig(eos_token_id=151645))
    assert finalized.stages[0].sampling_constraints["stop_token_ids"] == [151645]
    assert not pipeline_has_lazy_values(finalized)
    assert_finalized(finalized)  # does not raise


def test_finalize_splices_list_valued_config_flat():
    pipeline = _pipeline(sampling_constraints={"stop_token_ids": [LazyCfgValue("eos_token_id")]})
    finalized = finalize_pipeline_config(pipeline, PretrainedConfig(eos_token_id=[151643, 151671]))
    assert finalized.stages[0].sampling_constraints["stop_token_ids"] == [151643, 151671]


def test_finalize_preserves_marker_free_siblings_in_list():
    pipeline = _pipeline(sampling_constraints={"stop_token_ids": [7, LazyCfgValue("eos_token_id")]})
    finalized = finalize_pipeline_config(pipeline, PretrainedConfig(eos_token_id=9))
    assert finalized.stages[0].sampling_constraints["stop_token_ids"] == [7, 9]


def test_finalize_resolves_nested_dot_path():
    pipeline = _pipeline(sampling_constraints={"stop_token_ids": [LazyCfgValue("text_config.eos_token_id")]})
    hf_config = PretrainedConfig(text_config=PretrainedConfig(eos_token_id=1234))
    finalized = finalize_pipeline_config(pipeline, hf_config)
    assert finalized.stages[0].sampling_constraints["stop_token_ids"] == [1234]


def test_finalize_walks_arbitrary_stage_fields():
    pipeline = _pipeline(
        extras={"nested": {"warmup_tokens": (LazyCfgValue("warmup"), 1)}},
    )
    finalized = finalize_pipeline_config(pipeline, PretrainedConfig(warmup=5))
    assert finalized.stages[0].extras["nested"]["warmup_tokens"] == (5, 1)


def test_finalize_identity_when_no_markers():
    pipeline = _pipeline(sampling_constraints={"detokenize": False})
    finalized = finalize_pipeline_config(pipeline, PretrainedConfig(eos_token_id=1))
    assert finalized is pipeline  # zero-overhead fast path


def test_finalize_does_not_mutate_registered_pipeline():
    pipeline = _pipeline(sampling_constraints={"stop_token_ids": [LazyCfgValue("eos_token_id")]})
    finalize_pipeline_config(pipeline, PretrainedConfig(eos_token_id=151645))
    # The static class-level definition keeps its marker for the next checkpoint.
    assert isinstance(pipeline.stages[0].sampling_constraints["stop_token_ids"][0], LazyCfgValue)


def test_finalize_missing_attribute_error_names_context():
    pipeline = _pipeline(sampling_constraints={"stop_token_ids": [LazyCfgValue("eos_token_id")]})
    with pytest.raises(ValueError, match="test_lazy.*stage 0.*sampling_constraints.*eos_token_id"):
        finalize_pipeline_config(pipeline, PretrainedConfig())


def test_finalize_without_hf_config_raises():
    pipeline = _pipeline(sampling_constraints={"stop_token_ids": [LazyCfgValue("eos_token_id")]})
    with pytest.raises(ValueError, match="no HF config"):
        finalize_pipeline_config(pipeline, None)


# --- guards ------------------------------------------------------------------


def test_pipeline_has_lazy_values_detects_nested_marker():
    assert pipeline_has_lazy_values(_pipeline(sampling_constraints={"stop_token_ids": [LazyCfgValue("eos_token_id")]}))
    assert not pipeline_has_lazy_values(_pipeline(sampling_constraints={"stop_token_ids": [1]}))


def test_assert_finalized_raises_on_surviving_marker():
    pipeline = _pipeline(sampling_constraints={"stop_token_ids": [LazyCfgValue("eos_token_id")]})
    with pytest.raises(ValueError, match="finalize_pipeline_config was skipped"):
        assert_finalized(pipeline)
