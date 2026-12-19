# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio ``fish_omni`` pipeline topologies (Drama 3 TTS & Realtime1-Mini Thinker).

- **Drama 3** (``FISH_OMNI_PIPELINE``):
  Stage 0: ``fish_omni`` — text + voice references -> 10-codebook frames (MRv2).
  Stage 1: ``dac_decoder`` — frames -> 44.1 kHz audio.
- **Realtime1-Mini-Thinker** (``FISH_OMNI_THINKER_PIPELINE``):
  Stage 0: ``thinker`` — 16 kHz raw audio + chat history -> ``<think>`` + text/tool-call (MRv2).
"""

from __future__ import annotations

from dataclasses import replace

from transformers import PretrainedConfig

from vllm_omni.config.endpoint_policy import speech_only_endpoint_restrictions
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.model_executor.models.fish_realtime.pipeline import (
    FISH_OMNI_THINKER_PIPELINE,
    FISH_REALTIME_THINKER_PIPELINE,
)
from vllm_omni.serving_capabilities import (
    AUDIO_RESPONSE,
    TEXT_TO_SPEECH,
    declare_capabilities,
)

from .configuration_fish_omni import FishOmniConfig

_PROC = "vllm_omni.model_executor.stage_input_processors.fish_omni"

FISH_OMNI_PIPELINE = PipelineConfig(
    serving_capabilities=declare_capabilities(
        TEXT_TO_SPEECH,
        replace(AUDIO_RESPONSE, support="unknown", reason_code="chat_prompt_contract_undeclared"),
        unknown_reason="chat_prompt_contract_undeclared",
        sources=("vllm_omni/model_executor/models/fish_omni/pipeline.py", "docs/serving/speech_api.md"),
    ),
    model_type="fish_omni",
    default_deploy_config_name="fish_omni.yaml",
    model_arch="FishOmniForConditionalGeneration",
    endpoint_restrictions=speech_only_endpoint_restrictions("Drama-3"),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="fish_omni",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            owns_tokenizer=True,
            engine_output_type="latent",
            async_chunk_process_next_stage_input_func=f"{_PROC}.fish_omni_to_dac_decoder_async_chunk",
            sampling_constraints={
                "detokenize": False,
                # Drama 3 end of speech (config eos_token_id).
                "stop_token_ids": [248046],
            },
            # MRv2 saves generated codebooks on preemption and restores the full
            # frame rows on resume, so retain the default recompute policy.
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="dac_decoder",
            model_arch="FishSpeechDACDecoder",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            sampling_constraints={"detokenize": True},
        ),
    ),
)


def resolve_fish_omni_pipeline(hf_config: PretrainedConfig | None = None) -> PipelineConfig | None:
    """Dispatch ``model_type="fish_omni"`` between Realtime1-Mini Thinker and Drama 3 TTS."""
    if hf_config is None:
        return FISH_OMNI_PIPELINE
    if not isinstance(hf_config, FishOmniConfig) and getattr(hf_config, "model_type", None) != "fish_omni":
        return None
    if isinstance(hf_config, FishOmniConfig) and hf_config.is_thinker_only:
        return FISH_REALTIME_THINKER_PIPELINE
    archs = getattr(hf_config, "architectures", None) or ()
    if "FishOmniModel" in archs and getattr(hf_config, "audio_decoder_config", None) is None:
        return FISH_REALTIME_THINKER_PIPELINE
    return FISH_OMNI_PIPELINE


__all__ = [
    "FISH_OMNI_PIPELINE",
    "FISH_OMNI_THINKER_PIPELINE",
    "FISH_REALTIME_THINKER_PIPELINE",
    "resolve_fish_omni_pipeline",
]
