# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame-v5 duplex topology on official session/plugin and stage engines."""

from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

_P = "vllm_omni.model_executor.stage_input_processors.duo"
DUO_PIPELINE = PipelineConfig(
    model_type="duo_duplex",
    model_arch="DuoIntentForConditionalGeneration",
    hf_architectures=("DuoIntentForConditionalGeneration",),
    duplex_plugin="vllm_omni.model_executor.models.duo.duplex.DuoDuplexPlugin",
    stages=(
        StagePipelineConfig(
            0,
            "intent",
            StageExecutionType.LLM_AR,
            owns_tokenizer=True,
            requires_multimodal_data=True,
            model_arch="DuoIntentForConditionalGeneration",
            engine_output_type="latent",
        ),
        StagePipelineConfig(
            1,
            "realization",
            StageExecutionType.DIFFUSION,
            input_sources=(0,),
            model_arch="DuoPipeline",
            custom_process_input_func=f"{_P}.intent_to_realization",
            inline_diffusion=True,
        ),
        StagePipelineConfig(
            2,
            "codec",
            StageExecutionType.DIFFUSION,
            input_sources=(1,),
            model_arch="DuoCodecPipeline",
            final_output=True,
            final_output_type="video",
            custom_process_input_func=f"{_P}.realization_to_codec",
            inline_diffusion=True,
        ),
    ),
)
