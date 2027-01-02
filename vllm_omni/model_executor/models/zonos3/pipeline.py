# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

ZONOS3_PIPELINE = PipelineConfig(
    model_type="zonos3",
    default_deploy_config_name="zonos3.yaml",
    model_arch="Zonos3TalkerForConditionalGeneration",
    hf_architectures=("Zonos3TalkerForConditionalGeneration",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="zonos3",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            owns_tokenizer=True,
            engine_output_type="latent",
            recompute_preemption="fail",
            sampling_constraints={"detokenize": False, "stop_token_ids": [2]},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="Zonos3Code2WavForConditionalGeneration",
            sync_process_input_func="vllm_omni.model_executor.stage_input_processors.zonos3.talker2code2wav",
            sampling_constraints={"detokenize": False},
        ),
    ),
)
