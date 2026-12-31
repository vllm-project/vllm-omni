# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GroovaMusic Producer: optional ABC planning and audio share one AR stage."""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

GROOVAMUSIC_PIPELINE = PipelineConfig(
    model_type="groovamusic",
    default_deploy_config_name="groovamusic.yaml",
    model_arch="GroovaMusicForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="groovamusic",
            scheduler_cls="vllm_omni.model_executor.models.groovamusic.scheduler.GroovaMusicScheduler",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="audio",
            owns_tokenizer=True,
            engine_output_type="audio",
            # The adapter supplies distinct stop IDs for ABC and audio requests.
            sampling_constraints={"detokenize": False},
            # Sampled control tokens cannot reconstruct continuous patch feedback.
            recompute_preemption="fail",
        ),
    ),
)

__all__ = ["GROOVAMUSIC_PIPELINE"]
