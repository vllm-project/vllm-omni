# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-session first-action benchmark for MiniCPM-o 5.5 duplex prefix caching."""

from dataclasses import replace

PIPELINE = "duplex_prefix_benchmark"
POLICY = "vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefix.MiniCPMO55SchedulerPrefixPolicy"
SCHEDULER = "benchmarks.duplex_prefix.scheduler.MeasuredScheduler"


def register_pipeline():
    """Select an instrumented scheduler for this benchmark's explicit deploy key only."""
    from vllm_omni.config.pipeline_registry import register_pipeline as register
    from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import MINICPMO_5_5_THINKER_ONLY_PIPELINE

    pipeline = MINICPMO_5_5_THINKER_ONLY_PIPELINE
    (stage,) = pipeline.stages
    register(replace(pipeline, stages=(replace(stage, scheduler_cls=SCHEDULER),)), model_type=PIPELINE)
