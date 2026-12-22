# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Single-stage audio-to-translated-text pipeline."""

from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

_ARCH = "HYV3SpeechForCausalLM"

HY_SIMULMT_PIPELINE = PipelineConfig(
    model_type="hy_simulmt",
    default_deploy_config_name="hy_simulmt.yaml",
    model_arch=_ARCH,
    hf_architectures=(_ARCH,),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="simulmt",
            execution_type=StageExecutionType.LLM_AR,
            model_arch=_ARCH,
            final_output=True,
            final_output_type="text",
            engine_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            supports_transcription=True,
            sampling_constraints={"detokenize": True},
        ),
    ),
)
