# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio Realtime1-Mini pipeline topologies (Thinker & ATD)."""

from __future__ import annotations

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.serving_capabilities import TEXT_RESPONSE, declare_capabilities

from .processing import FISH_REALTIME_THINKER_CHAT_TEMPLATE

_FISH_RT_PROC = "vllm_omni.model_executor.stage_input_processors.fish_realtime"
_FISH_SPEECH_PROC = "vllm_omni.model_executor.stage_input_processors.fish_speech"
_QWEN3_TTS_PROC = "vllm_omni.model_executor.stage_input_processors.qwen3_tts"
_FISH_OMNI_PROC = "vllm_omni.model_executor.stage_input_processors.fish_omni"
_FISH_RT_DUPLEX_PLUGIN = "vllm_omni.model_executor.models.fish_realtime.duplex.plugin.FishRealtimeDuplexPlugin"
_DUPLEX_CAPABILITIES = declare_capabilities(
    unsupported_reason="realtime_session_contract_only",
    sources=("recipes/fishaudio/Realtime1-Mini.md", "vllm_omni/model_executor/models/fish_realtime/duplex/plugin.py"),
)

FISH_REALTIME_THINKER_PIPELINE = PipelineConfig(
    serving_capabilities=declare_capabilities(
        TEXT_RESPONSE,
        sources=(
            "vllm_omni/model_executor/models/fish_realtime/processing.py",
            "vllm_omni/model_executor/models/fish_realtime/thinker.py",
        ),
    ),
    model_type="fish_omni_thinker",
    default_deploy_config_name="fish_omni_thinker.yaml",
    chat_template=FISH_REALTIME_THINKER_CHAT_TEMPLATE,
    model_arch="FishOmniModel",
    hf_architectures=("FishOmniModel",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            model_arch="FishOmniModel",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            sampling_constraints={
                "detokenize": True,
                "stop_token_ids": [248046],
            },
        ),
    ),
)

# Backwards-compatible alias
FISH_OMNI_THINKER_PIPELINE = FISH_REALTIME_THINKER_PIPELINE

FISH_ATD_PIPELINE = PipelineConfig(
    serving_capabilities=declare_capabilities(
        unsupported_reason="outside_standard_operations",
        sources=("vllm_omni/model_executor/models/fish_realtime/atd.py",),
    ),
    model_type="fish_atd",
    default_deploy_config_name="fish_atd.yaml",
    model_arch="FishAtdForConditionalGeneration",
    hf_architectures=("FishAtdForConditionalGeneration",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="atd",
            model_arch="FishAtdForConditionalGeneration",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            sampling_constraints={
                "detokenize": True,
                "max_tokens": 1,
            },
        ),
    ),
)

_FISH_REALTIME_DUPLEX_THINKER_STAGE = StagePipelineConfig(
    stage_id=0,
    model_stage="thinker",
    model_arch="FishOmniModel",
    execution_type=StageExecutionType.LLM_AR,
    duplex_plane_role="data",
    supports_native_mrv2_data_plane=True,
    supports_duplex_mrv2=True,
    retains_state_across_chunks=True,
    input_sources=(),
    final_output=True,
    final_output_type="text",
    owns_tokenizer=True,
    requires_multimodal_data=True,
    engine_output_type="text",
    sampling_constraints={
        "detokenize": True,
        "stop_token_ids": [248046],
    },
)

_FISH_REALTIME_DUPLEX_ATD_STAGE = StagePipelineConfig(
    stage_id=1,
    model_stage="turn_controller",
    model_arch="FishAtdForConditionalGeneration",
    execution_type=StageExecutionType.LLM_AR,
    duplex_plane_role="turn_controller",
    supports_native_mrv2_data_plane=True,
    retains_state_across_chunks=True,
    input_sources=(),
    final_output=False,
    owns_tokenizer=True,
    requires_multimodal_data=True,
    engine_output_type="text",
    sampling_constraints={
        "detokenize": False,
        "max_tokens": 1,
    },
)

FISH_REALTIME_DUPLEX_S2_PRO_PIPELINE = PipelineConfig(
    serving_capabilities=_DUPLEX_CAPABILITIES,
    model_type="fish_realtime_duplex",
    default_deploy_config_name="fish_realtime_duplex_s2_pro.yaml",
    chat_template=FISH_REALTIME_THINKER_CHAT_TEMPLATE,
    model_arch="FishOmniModel",
    hf_architectures=("FishOmniModel",),
    duplex_plugin=_FISH_RT_DUPLEX_PLUGIN,
    stages=(
        _FISH_REALTIME_DUPLEX_THINKER_STAGE,
        _FISH_REALTIME_DUPLEX_ATD_STAGE,
        StagePipelineConfig(
            stage_id=2,
            model_stage="fish_speech_slow_ar",
            model_arch="FishSpeechSlowARForConditionalGeneration",
            execution_type=StageExecutionType.LLM_AR,
            duplex_plane_role="data",
            input_sources=(0,),
            owns_tokenizer=True,
            engine_output_type="latent",
            custom_process_input_func=f"{_FISH_RT_PROC}.thinker2s2pro",
            async_chunk_process_next_stage_input_func=f"{_FISH_SPEECH_PROC}.slow_ar_to_dac_decoder_async_chunk",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            recompute_preemption="fail",
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [151645],
            },
        ),
        StagePipelineConfig(
            stage_id=3,
            model_stage="dac_decoder",
            model_arch="FishSpeechDACDecoder",
            execution_type=StageExecutionType.LLM_GENERATION,
            duplex_plane_role="data",
            input_sources=(2,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={"detokenize": True},
        ),
    ),
)

# Default all-Fish-Audio duplex pipeline uses Fish Speech S2 Pro (4B) as Talker.
FISH_REALTIME_DUPLEX_PIPELINE = FISH_REALTIME_DUPLEX_S2_PRO_PIPELINE

FISH_REALTIME_DUPLEX_QWEN3_TTS_PIPELINE = PipelineConfig(
    serving_capabilities=_DUPLEX_CAPABILITIES,
    model_type="fish_realtime_duplex_qwen3_tts",
    default_deploy_config_name="fish_realtime_duplex_qwen3_tts.yaml",
    chat_template=FISH_REALTIME_THINKER_CHAT_TEMPLATE,
    model_arch="FishOmniModel",
    hf_architectures=("FishOmniModel",),
    duplex_plugin=_FISH_RT_DUPLEX_PLUGIN,
    stages=(
        _FISH_REALTIME_DUPLEX_THINKER_STAGE,
        _FISH_REALTIME_DUPLEX_ATD_STAGE,
        StagePipelineConfig(
            stage_id=2,
            model_stage="qwen3_tts",
            model_arch="Qwen3TTSTalkerForConditionalGeneration",
            execution_type=StageExecutionType.LLM_AR,
            duplex_plane_role="data",
            input_sources=(0,),
            owns_tokenizer=True,
            engine_output_type="latent",
            custom_process_input_func=f"{_FISH_RT_PROC}.thinker2qwen3tts",
            custom_process_next_stage_input_func=f"{_QWEN3_TTS_PROC}.talker2code2wav_full_payload",
            async_chunk_process_next_stage_input_func=f"{_QWEN3_TTS_PROC}.talker2code2wav_async_chunk",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            recompute_preemption="fail",
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [2150],
            },
        ),
        StagePipelineConfig(
            stage_id=3,
            model_stage="code2wav",
            model_arch="Qwen3TTSCode2Wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            duplex_plane_role="data",
            input_sources=(2,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            sync_process_input_func=f"{_QWEN3_TTS_PROC}.talker2code2wav_token_only",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={"detokenize": True},
            extras={"tts_args": {"max_instructions_length": 500}},
            requires_full_payload_input=True,
        ),
    ),
)

FISH_REALTIME_DUPLEX_DRAMA3_PIPELINE = PipelineConfig(
    serving_capabilities=_DUPLEX_CAPABILITIES,
    model_type="fish_realtime_duplex_drama3",
    default_deploy_config_name="fish_realtime_duplex_drama3.yaml",
    chat_template=FISH_REALTIME_THINKER_CHAT_TEMPLATE,
    model_arch="FishOmniModel",
    hf_architectures=("FishOmniModel",),
    duplex_plugin=_FISH_RT_DUPLEX_PLUGIN,
    stages=(
        _FISH_REALTIME_DUPLEX_THINKER_STAGE,
        _FISH_REALTIME_DUPLEX_ATD_STAGE,
        StagePipelineConfig(
            stage_id=2,
            model_stage="drama3_tts",
            model_arch="FishOmniForConditionalGeneration",
            execution_type=StageExecutionType.LLM_AR,
            duplex_plane_role="data",
            input_sources=(0,),
            owns_tokenizer=True,
            engine_output_type="latent",
            custom_process_input_func=f"{_FISH_RT_PROC}.thinker2drama3",
            async_chunk_process_next_stage_input_func=f"{_FISH_OMNI_PROC}.fish_omni_to_dac_decoder_async_chunk",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [248046],
            },
        ),
        StagePipelineConfig(
            stage_id=3,
            model_stage="dac_decoder",
            model_arch="FishSpeechDACDecoder",
            execution_type=StageExecutionType.LLM_GENERATION,
            duplex_plane_role="data",
            input_sources=(2,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={"detokenize": True},
        ),
    ),
)

__all__ = [
    "FISH_ATD_PIPELINE",
    "FISH_OMNI_THINKER_PIPELINE",
    "FISH_REALTIME_DUPLEX_DRAMA3_PIPELINE",
    "FISH_REALTIME_DUPLEX_PIPELINE",
    "FISH_REALTIME_DUPLEX_QWEN3_TTS_PIPELINE",
    "FISH_REALTIME_DUPLEX_S2_PRO_PIPELINE",
    "FISH_REALTIME_THINKER_PIPELINE",
]
