# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Higgs STT 3 ASR single-stage pipeline topology."""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

HIGGS_STT_3_ASR_PIPELINE = PipelineConfig(
    model_type="higgs_audio_3",
    model_arch="HiggsAudio3Model",
    hf_architectures=("HiggsAudio3Model",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="higgs_stt_3",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            model_arch="HiggsAudio3Model",
            sampling_constraints={"detokenize": True},
        ),
    ),
)
