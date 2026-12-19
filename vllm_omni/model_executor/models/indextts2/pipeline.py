# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""IndexTTS2 pipeline: GPT AR talker (text → mel codes) → S2Mel + BigVGAN (mel → audio).

Two-stage non-streaming pipeline. S2Mel flow matching (25 Euler steps) requires
the full mel code sequence, so async_chunk is not applicable.
"""

from dataclasses import replace

from vllm_omni.config.endpoint_policy import speech_only_endpoint_restrictions
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.serving_capabilities import (
    AUDIO_RESPONSE,
    TEXT_TO_SPEECH,
    declare_capabilities,
)

_PROC = "vllm_omni.model_executor.stage_input_processors.indextts2"

INDEXTTS2_PIPELINE = PipelineConfig(
    serving_capabilities=declare_capabilities(
        TEXT_TO_SPEECH,
        replace(AUDIO_RESPONSE, support="unknown", reason_code="chat_prompt_contract_undeclared"),
        unknown_reason="chat_prompt_contract_undeclared",
        sources=("vllm_omni/model_executor/models/indextts2/pipeline.py", "docs/serving/speech_api.md"),
    ),
    model_type="indextts2",
    endpoint_restrictions=speech_only_endpoint_restrictions("IndexTTS2"),
    default_deploy_config_name="indextts2.yaml",
    model_arch="IndexTTS2TalkerForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="indextts2_talker",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            owns_tokenizer=True,
            engine_output_type="latent",
            extras={"skip_tokenizer_init": True},
            custom_process_next_stage_input_func=f"{_PROC}.talker2s2mel_full_payload",
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [8193],
            },
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="indextts2_s2mel_decoder",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="IndexTTS2S2MelDecoder",
            sync_process_input_func=f"{_PROC}.talker2s2mel_token_only",
            extras={"skip_tokenizer_init": True},
            sampling_constraints={"detokenize": True},
            requires_full_payload_input=True,
        ),
    ),
)


INDEXTTS25_PIPELINE = PipelineConfig(
    serving_capabilities=declare_capabilities(
        TEXT_TO_SPEECH,
        replace(AUDIO_RESPONSE, support="unknown", reason_code="chat_prompt_contract_undeclared"),
        unknown_reason="chat_prompt_contract_undeclared",
        sources=("vllm_omni/model_executor/models/indextts2/pipeline.py", "docs/serving/speech_api.md"),
    ),
    model_type="indextts2_5",
    endpoint_restrictions=speech_only_endpoint_restrictions("IndexTTS2.5"),
    default_deploy_config_name="indextts2_5.yaml",
    model_arch="IndexTTS25TalkerForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="indextts2_5_talker",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            owns_tokenizer=True,
            engine_output_type="latent",
            extras={"skip_tokenizer_init": True},
            custom_process_next_stage_input_func=f"{_PROC}.talker2s2mel_full_payload",
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [8193],
            },
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="indextts2_5_s2mel_decoder",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="IndexTTS25S2MelDecoder",
            sync_process_input_func=f"{_PROC}.talker2s2mel_token_only",
            extras={"skip_tokenizer_init": True},
            sampling_constraints={"detokenize": True},
            requires_full_payload_input=True,
        ),
    ),
)
