# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Start the ordinary Omni server with a process-local benchmark pipeline."""

from dataclasses import replace

PIPELINE = "duplex_prefix_benchmark"
SCHEDULER = "benchmarks.duplex_prefix.scheduler.MeasuredScheduler"


def register_pipeline():
    """Select an instrumented scheduler for this benchmark's explicit deploy key only."""
    from vllm_omni.config.pipeline_registry import register_pipeline as register
    from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import MINICPMO_5_5_THINKER_ONLY_PIPELINE

    pipeline = MINICPMO_5_5_THINKER_ONLY_PIPELINE
    (stage,) = pipeline.stages
    register(replace(pipeline, stages=(replace(stage, scheduler_cls=SCHEDULER),)), model_type=PIPELINE)


if __name__ == "__main__":
    from vllm_omni.entrypoints.cli.main import main

    register_pipeline()
    main()
