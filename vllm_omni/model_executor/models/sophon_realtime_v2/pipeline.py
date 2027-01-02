# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sophon-Realtime v2 pipeline: one DuplexJev weight and a Qwen3-TTS talker on one GPU.

Stage 0: thinker  -- DuplexJev-27B (the hybrid Qwen3.5 language model, a Qwen3-ASR audio encoder with an
                     Ultravox-style projector, and the Qwen3.5 vision tower): speech, pictures and text in, text out.
                     It answers the turn question, thinks and writes the reply.
Stage 1: talker   -- Qwen3-TTS CustomVoice, unchanged: text -> RVQ codes. Speech requests enter here.
Stage 2: code2wav -- Qwen3-TTS code2wav: codes -> 24 kHz audio.

A chat request that asks for audio goes through all three: the talker says the reply the thinker wrote. The realtime
session (``connection.py``) sends text requests that end at the thinker and speech requests that start at the talker,
and joins them itself. The checkpoint is a Sophon-Realtime package (``thinker/``,
``vision/``, ``talker/``, ``prompts/``) whose ``config.json`` names the architecture ``SophonRealtimeV2``.
"""

from __future__ import annotations

from transformers import PretrainedConfig

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

_QWEN3_TTS = "vllm_omni.model_executor.stage_input_processors.qwen3_tts"
_SOPHON = "vllm_omni.model_executor.models.sophon_realtime_v2"
_CHECKPOINT = f"{_SOPHON}.checkpoint"

ARCHITECTURE = "SophonRealtimeV2"
THINKER_ARCH = "DuplexJevVision35ForConditionalGeneration"

SOPHON_REALTIME_V2_PIPELINE = PipelineConfig(
    model_type="sophon_realtime",
    default_deploy_config_name="sophon_realtime_v2.yaml",
    realtime_handler=f"{_SOPHON}.connection:handler",
    model_arch=THINKER_ARCH,
    hf_architectures=(ARCHITECTURE,),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            model_arch=THINKER_ARCH,
            model_path_resolver=f"{_CHECKPOINT}.resolve_thinker_checkpoint",
            sampling_constraints={"detokenize": True},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="talker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(0,),
            engine_output_type="latent",
            model_subdir="talker",
            tokenizer_subdir="talker",
            model_arch="Qwen3TTSTalkerForConditionalGeneration",
            custom_process_input_func=f"{_SOPHON}.talker.thinker2talker",
            prompt_transform_func="vllm_omni.model_executor.models.qwen3_tts.prompt_checks.check_tts_prompt",
            async_chunk_process_next_stage_input_func=f"{_QWEN3_TTS}.talker2code2wav_async_chunk",
            custom_process_next_stage_input_func=f"{_QWEN3_TTS}.talker2code2wav_full_payload",
            sampling_constraints={"detokenize": False, "stop_token_ids": [2150]},
            recompute_preemption="fail",
        ),
        StagePipelineConfig(
            stage_id=2,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(1,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_subdir="talker",
            tokenizer_subdir="talker",
            model_arch="Qwen3TTSCode2Wav",
            sync_process_input_func=f"{_QWEN3_TTS}.talker2code2wav_token_only",
            sampling_constraints={"detokenize": True},
            requires_full_payload_input=True,
        ),
    ),
)


def resolve_sophon_realtime_pipeline(hf_config: PretrainedConfig | None = None) -> PipelineConfig | None:
    """The v2 pipeline for a package whose root config names SophonRealtimeV2."""
    if hf_config is None or ARCHITECTURE in (getattr(hf_config, "architectures", None) or ()):
        return SOPHON_REALTIME_V2_PIPELINE
    return None
