# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

LONGCAT_AUDIODIT2_PIPELINE = PipelineConfig(
    model_type="longcat_audiodit",
    model_arch="LongCatAudioDiT",
    default_deploy_config_name="longcat_audiodit.yaml",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="longcat_audiodit2",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="audio",
            owns_tokenizer=False,
            requires_multimodal_data=False,
            engine_output_type="audio",
        ),
    ),
)
