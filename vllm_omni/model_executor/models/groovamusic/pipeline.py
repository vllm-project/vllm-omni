# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GroovaMusic Producer: optional ABC planning and audio share one AR stage."""

from pathlib import Path

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)


def resolve_groovamusic_root(model: str, revision: str | None, task_type: str | None) -> str:
    """Keep the root config, Producer and MsVAE in the same local snapshot."""
    if Path(model).is_dir():
        return model

    from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

    return download_weights_from_hf_specific(
        model_name_or_path=model,
        cache_dir=None,
        allow_patterns=["config.json", "groova/**", "msvae/**"],
        revision=revision,
        require_all=True,
    )


GROOVAMUSIC_PIPELINE = PipelineConfig(
    model_type="groovamusic",
    default_deploy_config_name="groovamusic.yaml",
    model_arch="GroovaMusicForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="groovamusic",
            model_path_resolver="vllm_omni.model_executor.models.groovamusic.pipeline.resolve_groovamusic_root",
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
