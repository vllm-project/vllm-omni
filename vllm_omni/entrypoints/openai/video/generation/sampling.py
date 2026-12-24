# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sampling overrides and stage checks shared by video jobs and streaming output."""

from collections.abc import Sequence
from http import HTTPStatus
from typing import Any

from fastapi import HTTPException

from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.entrypoints.openai.utils import is_video_generation_pipeline
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def apply_video_sampling_overrides(request: VideoGenerationRequest, gen_params: OmniDiffusionSamplingParams) -> None:
    """Apply explicit sampling fields before merging model-specific extra parameters."""
    provided_fields = request.model_fields_set
    if "num_inference_steps" in provided_fields and request.num_inference_steps is not None:
        gen_params.num_inference_steps = request.num_inference_steps
    if "quality" in provided_fields:
        gen_params.quality = request.quality
    if "guidance_scale" in provided_fields and request.guidance_scale is not None:
        gen_params.guidance_scale = request.guidance_scale
    if "guidance_scale_2" in provided_fields and request.guidance_scale_2 is not None:
        gen_params.guidance_scale_2 = request.guidance_scale_2
    if "true_cfg_scale" in provided_fields and request.true_cfg_scale is not None:
        gen_params.true_cfg_scale = request.true_cfg_scale
    if "seed" in provided_fields and request.seed is not None:
        gen_params.seed = request.seed
    if "boundary_ratio" in provided_fields and request.boundary_ratio is not None:
        gen_params.boundary_ratio = request.boundary_ratio
    if "flow_shift" in provided_fields and request.flow_shift is not None:
        gen_params.extra_args["flow_shift"] = request.flow_shift


def require_video_stages(stage_configs: Sequence[Any] | None) -> Sequence[Any]:
    """Return the video pipeline, including preparatory stages, or raise HTTP 503."""
    if not stage_configs:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
            detail="Stage configs not found. Start server with an omni diffusion model.",
        )

    if not is_video_generation_pipeline(stage_configs):
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
            detail="No final video output stage found in video generation pipeline.",
        )

    return stage_configs
