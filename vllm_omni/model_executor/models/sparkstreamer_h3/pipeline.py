# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""SparkStreamer-H3 single-stage chunk-causal streaming topology.

Serving is opt-in through ``--deploy-config vllm_omni/deploy/sparkstreamer_h3.yaml``.
There is deliberately no ``default_deploy_config_name``: the base directory is the
MiniMax-H3 snapshot, whose model-type inference must keep resolving to the regular
MiniMax-H3 pipeline unless a deploy config selects SparkStreamer-H3.
"""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

SPARKSTREAMER_H3_PIPELINE = PipelineConfig(
    model_type="sparkstreamer_h3",
    model_arch="SparkStreamerH3Pipeline",
    diffusers_class_name="SparkStreamerH3Pipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="diffusion",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="video",
            model_arch="SparkStreamerH3Pipeline",
        ),
    ),
)
