# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stage VoXtream2 speech-generation topology."""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

VOXTREAM2_PIPELINE = PipelineConfig(
    model_type="voxtream2",
    model_arch="Voxtream2ForConditionalGeneration",
    default_deploy_config_name="voxtream2_1stage.yaml",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="voxtream2",
            model_arch="Voxtream2ForConditionalGeneration",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            supports_native_mrv2_data_plane=True,
        ),
    ),
)
