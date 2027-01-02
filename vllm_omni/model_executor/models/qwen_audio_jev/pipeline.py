# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Audio-3.1-Jev-Tiny pipeline topology.

Single pooling stage: audio + question in, one vector of decision logits per
request out. The structured decisions API reads those logits as probabilities.
"""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

QWEN_AUDIO_JEV_PIPELINE = PipelineConfig(
    model_type="qwen_audio_jev",
    default_deploy_config_name="qwen_audio_jev.yaml",
    model_arch="JevForAudioDecision",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="audio_decision",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="decisions",
            model_arch="JevForAudioDecision",
            requires_multimodal_data=True,
            supports_native_mrv2_data_plane=True,
        ),
    ),
)
