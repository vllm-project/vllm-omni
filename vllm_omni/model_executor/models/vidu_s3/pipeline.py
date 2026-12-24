# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 full-duplex topologies: one AR-Diffusion stage behind a duplex plugin.

Duplex serving resolves its plugin through the pipeline, so Avatar and Editing
each register one. No ``default_deploy_config_name``: the offline and stepwise
Vidu S3 deployments keep the default diffusion topology, and duplex serving is
opt-in through ``vllm_omni/deploy/vidu_s3_{mini,pro}_duplex_{avatar,editing}.yaml``.
"""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

_PLUGINS = "vllm_omni.model_executor.models.vidu_s3.duplex.plugin"


def _duplex_pipeline(name: str, plugin: str) -> PipelineConfig:
    return PipelineConfig(
        model_type=name,
        model_arch="ViduS3Pipeline",
        duplex_plugin=f"{_PLUGINS}.{plugin}",
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="diffusion",
                execution_type=StageExecutionType.DIFFUSION,
                input_sources=(),
                final_output=True,
                final_output_type="video",
                model_arch="ViduS3Pipeline",
            ),
        ),
    )


VIDU_S3_AVATAR_DUPLEX_PIPELINE = _duplex_pipeline("vidu_s3_avatar_duplex", "ViduS3AvatarDuplexPlugin")
VIDU_S3_EDITING_DUPLEX_PIPELINE = _duplex_pipeline("vidu_s3_editing_duplex", "ViduS3EditingDuplexPlugin")
