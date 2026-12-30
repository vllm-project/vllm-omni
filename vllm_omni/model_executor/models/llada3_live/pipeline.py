# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resumable greedy Thinker from an LLaDA3.0-Live thinker/ directory."""

from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

_ARCH = "LLaDA3LiveForConditionalGeneration"

LLADA3_LIVE_PIPELINE = PipelineConfig(
    model_type="llada3_live",
    default_deploy_config_name="llada3_live_thinker_only.yaml",
    duplex_plugin="vllm_omni.model_executor.models.llada3_live.duplex.LLaDA3LivePlugin",
    model_arch=_ARCH,
    hf_architectures=(_ARCH,),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            model_arch=_ARCH,
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            input_sources=(),
            owns_tokenizer=True,
            hf_config_name="text_config",
            final_output=True,
            final_output_type="text",
            engine_output_type="text",
            # Earlier mel windows are no longer available for prefix replay.
            recompute_preemption="fail",
            sampling_constraints={"detokenize": False},
        ),
    ),
)


LLADA3_LIVE_SPEECH_PIPELINE = PipelineConfig(
    model_type="llada3_live_speech",
    default_deploy_config_name="llada3_live_speech.yaml",
    model_arch=_ARCH,
    duplex_plugin=LLADA3_LIVE_PIPELINE.duplex_plugin,
    stages=(
        LLADA3_LIVE_PIPELINE.stages[0],
        StagePipelineConfig(
            stage_id=1,
            model_stage="talker",
            model_arch="LLaDA3LiveTalkerStage",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            supports_pending_generation=True,
            retains_state_across_chunks=True,
            custom_process_input_func="vllm_omni.model_executor.models.llada3_live.duplex.thinker_to_talker",
            sampling_constraints={"detokenize": False},
        ),
    ),
)
