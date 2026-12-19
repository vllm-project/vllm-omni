# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ACE-Music-V1-Flash pipeline topology: Looped Qwen3.5 AR LM -> FlowText2Music DiT + SpecDecoder."""

from dataclasses import replace

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.request_capabilities import InputConstraint, RequestConstraints
from vllm_omni.serving_capabilities import AUDIO_RESPONSE, LYRICS_TO_MUSIC, TEXT_RESPONSE, declare_capabilities

_PROC = "vllm_omni.model_executor.stage_input_processors.ace_music_flash"

ACE_MUSIC_V1_FLASH_PIPELINE = PipelineConfig(
    serving_capabilities=declare_capabilities(
        replace(
            LYRICS_TO_MUSIC,
            required_inputs=("instructions",),
            request=RequestConstraints(
                inputs={
                    "text": InputConstraint(support="supported", min_count=0, max_count=1),
                    "instructions": InputConstraint(support="supported", min_count=1, max_count=1),
                }
            ),
        ),
        replace(TEXT_RESPONSE, support="unknown", reason_code="chat_prompt_contract_undeclared"),
        replace(AUDIO_RESPONSE, support="unknown", reason_code="chat_prompt_contract_undeclared"),
        sources=("vllm_omni/entrypoints/openai/tts_adapters/ace_music_flash.py",),
    ),
    model_type="ace_music_v1_flash",
    model_arch="AceMusicFlashARForConditionalGeneration",
    hf_architectures=("AceMusicFlashARForConditionalGeneration",),
    default_deploy_config_name="ace_music_flash.yaml",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="ace_music_flash_ar",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            owns_tokenizer=True,
            final_output=True,
            final_output_type="text",
            engine_output_type="text",
            model_subdir="lm-fp8",
            tokenizer_subdir="lm",
            async_chunk_process_next_stage_input_func=f"{_PROC}.ar2acoustic_async_chunk",
            extras={"tts_args": {"max_instructions_length": 4096}},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="ace_music_flash_acoustic",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="AceMusicFlashAcousticForConditionalGeneration",
            # Root config.json omits HuggingFace `model_type`; point ModelConfig at `lm/`
            # while acoustic._resolve_root() walks up to the checkpoint root for `dit/` and `decoder/`.
            model_subdir="lm",
            tokenizer_subdir="lm",
            retains_state_across_chunks=True,
            sync_process_input_func=f"{_PROC}.ar2acoustic",
            sampling_constraints={"detokenize": True},
        ),
    ),
)

__all__ = ["ACE_MUSIC_V1_FLASH_PIPELINE"]
