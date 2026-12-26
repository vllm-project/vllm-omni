# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small multi-capability pipeline topology (frozen).

Stage 0: zonos3_small — 61B hybrid GDN + Attention + 256-expert Latent MoE + Block AttnRes AR LM.
         Emits text directly for text tasks (ASR, translation, audio chat, captioning, completions)
         and streams 10-codebook 15 fps frames via async_chunk to Stage 1 for audio tasks
         (TTS, voice cloning, multi-speaker, sound generation, audio continuation, streamed TTS).
Stage 1: zonos3_codec — Stateful CUDA-graphed ZAC-1 streaming decoder (15 fps -> 44.1 kHz audio).
"""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.model_executor.models.zonos3_small.constants import END_TOKEN_ID, EOS_TOKEN_ID

_PROC = "vllm_omni.model_executor.stage_input_processors.zonos3_small"

ZONOS3_SMALL_PIPELINE = PipelineConfig(
    model_type="zonos3_small",
    default_deploy_config_name="zonos3_small.yaml",
    model_arch="Zonos3SmallForConditionalGeneration",
    hf_architectures=("Zonos3SmallForConditionalGeneration",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="zonos3_small",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="latent",
            model_arch="Zonos3SmallForConditionalGeneration",
            async_chunk_process_next_stage_input_func=f"{_PROC}.zonos3_to_codec_async_chunk",
            sampling_constraints={
                "detokenize": True,
                "stop_token_ids": [END_TOKEN_ID, EOS_TOKEN_ID],
            },
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="zonos3_codec",
            model_arch="Zonos3CodecDecoderStage",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            sampling_constraints={"detokenize": False},
        ),
    ),
)

__all__ = ["ZONOS3_SMALL_PIPELINE"]
