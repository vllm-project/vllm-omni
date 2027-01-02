# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stage VibeVoice realtime speech-generation topology."""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

VIBEVOICE_REALTIME_PIPELINE = PipelineConfig(
    model_type="vibevoice_realtime",
    model_arch="VibeVoiceStreamingForConditionalGenerationInference",
    default_deploy_config_name="vibevoice_realtime.yaml",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="vibevoice_realtime",
            model_arch="VibeVoiceRealtimeForConditionalGeneration",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            supports_native_mrv2_data_plane=True,
        ),
    ),
)
