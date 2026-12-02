# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone speech transcription using vLLM's native GLM-ASR model."""

from vllm_omni.config.endpoint_policy import EndpointRestriction, OmniServingCapability
from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

GLMASR_PIPELINE = PipelineConfig(
    model_type="glmasr",
    model_arch="GlmAsrForConditionalGeneration",
    default_deploy_config_name="glmasr.yaml",
    supports_transcription=True,
    endpoint_restrictions=(
        EndpointRestriction(
            OmniServingCapability.AUDIO_TRANSLATIONS,
            "GLM-ASR serves speech transcription. Use /v1/audio/transcriptions.",
        ),
    ),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="asr",
            execution_type=StageExecutionType.LLM_AR,
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            final_output=True,
            final_output_type="text",
            sampling_constraints={"detokenize": True},
        ),
    ),
)
