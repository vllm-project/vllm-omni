# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SOV-Omni-1-Mini (UltravoxModel / Gemma 4 31B) pipeline topology.

Single-stage audio-native multimodal language model:
  Stage 0: Whisper large-v3-turbo audio encoder + 8x SwiGLU projector +
           Gemma 4 31B backbone -> text or structured tool calls.
"""

from __future__ import annotations

from typing import Any

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

SOV_OMNI_PIPELINE = PipelineConfig(
    model_type="ultravox",
    model_arch="SovOmniForConditionalGeneration",
    hf_architectures=("UltravoxModel",),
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


def resolve_ultravox_pipeline(hf_config: Any | None = None) -> PipelineConfig:
    """Resolve the Ultravox / SOV-Omni pipeline from an HF config."""
    del hf_config
    return SOV_OMNI_PIPELINE
