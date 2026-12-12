# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio Realtime1-Mini pipeline topologies (Thinker & ATD)."""

from __future__ import annotations

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

from .processing import FISH_REALTIME_THINKER_CHAT_TEMPLATE

FISH_REALTIME_THINKER_PIPELINE = PipelineConfig(
    model_type="fish_omni_thinker",
    default_deploy_config_name="fish_omni_thinker.yaml",
    chat_template=FISH_REALTIME_THINKER_CHAT_TEMPLATE,
    model_arch="FishOmniModel",
    hf_architectures=("FishOmniModel",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            model_arch="FishOmniModel",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            sampling_constraints={
                "detokenize": True,
                "stop_token_ids": [248046],
            },
        ),
    ),
)

# Backwards-compatible alias
FISH_OMNI_THINKER_PIPELINE = FISH_REALTIME_THINKER_PIPELINE

FISH_ATD_PIPELINE = PipelineConfig(
    model_type="fish_atd",
    default_deploy_config_name="fish_atd.yaml",
    model_arch="FishAtdForConditionalGeneration",
    hf_architectures=("FishAtdForConditionalGeneration",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="atd",
            model_arch="FishAtdForConditionalGeneration",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            sampling_constraints={
                "detokenize": True,
                "max_tokens": 1,
            },
        ),
    ),
)

__all__ = [
    "FISH_ATD_PIPELINE",
    "FISH_OMNI_THINKER_PIPELINE",
    "FISH_REALTIME_THINKER_PIPELINE",
]
