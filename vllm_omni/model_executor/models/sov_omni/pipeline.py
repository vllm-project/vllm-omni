# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SOV-Omni-1-Mini (UltravoxModel / Gemma 4 31B) pipeline topology.

Single-stage audio-native multimodal language model:
  Stage 0: Whisper large-v3-turbo audio encoder + 8x SwiGLU projector +
           Gemma 4 31B backbone -> text or structured tool calls.
"""

from __future__ import annotations

from transformers import PretrainedConfig

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

SOV_OMNI_PIPELINE = PipelineConfig(
    model_type="ultravox",
    model_arch="SovOmniForConditionalGeneration",
    # Leave hf_architectures empty so StageConfigFactory's architecture fallback
    # cannot bypass resolve_ultravox_pipeline for non-Gemma-4 Ultravox models.
    hf_architectures=(),
    default_deploy_config_name="sov_omni.yaml",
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
            model_arch="SovOmniForConditionalGeneration",
            supports_native_mrv2_data_plane=True,
            sampling_constraints={"detokenize": True},
        ),
    ),
)


def _subconfig_model_type(subconfig: object) -> str | None:
    if isinstance(subconfig, dict):
        model_type = subconfig.get("model_type")
        return str(model_type) if model_type is not None else None
    model_type = getattr(subconfig, "model_type", None)
    return str(model_type) if model_type is not None else None


def resolve_ultravox_pipeline(hf_config: PretrainedConfig | None = None) -> PipelineConfig | None:
    """Resolve the SOV-Omni pipeline only for Gemma 4 + Whisper Ultravox models."""
    if hf_config is None:
        return SOV_OMNI_PIPELINE
    text_model_type = _subconfig_model_type(getattr(hf_config, "text_config", None))
    audio_model_type = _subconfig_model_type(getattr(hf_config, "audio_config", None))
    if text_model_type == "gemma4_text" and audio_model_type == "whisper":
        return SOV_OMNI_PIPELINE
    return None
