# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Three scheduled stages with Qwen4 as the language backbone."""

from dataclasses import replace

from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE

_thinker, _talker, _decoder = QWEN3_OMNI_PIPELINE.stages
_PROC = "vllm_omni.model_executor.stage_input_processors.sherry_omni"
SHERRY_OMNI_PIPELINE = replace(
    QWEN3_OMNI_PIPELINE,
    model_type="sherry_omni",
    model_arch="SherryOmniForConditionalGeneration",
    default_deploy_config_name="sherry_omni.yaml",
    duplex_plugin=None,
    stages=(
        replace(
            _thinker,
            model_arch="SherryThinker",
            custom_process_next_stage_input_func=f"{_PROC}.thinker2talker_full_payload",
            async_chunk_process_next_stage_input_func=f"{_PROC}.thinker2talker_async_chunk",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=False,
            supports_resumable_speech=False,
        ),
        replace(_talker, model_arch="SherryTalker"),
        replace(_decoder, model_arch="Qwen3OmniMoeForConditionalGeneration"),
    ),
)
