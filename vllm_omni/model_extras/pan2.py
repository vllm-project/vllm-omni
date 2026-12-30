# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Example and serving defaults for the PAN 2 text-to-video / image-to-video pipeline."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from vllm_omni.model_extras.video_generation import VideoGenerationDefaults


def get_pan2_video_generation_defaults(
    extra_body: Mapping[str, Any] | None = None,
) -> VideoGenerationDefaults:
    """PAN 2's default geometry: 704x1248, 313 frames (13 s) at 24 fps, 50 steps, CFG 2.5.

    Any size that is a multiple of 32 and any ``4k+1`` frame count can be requested explicitly.
    """
    del extra_body
    return VideoGenerationDefaults(
        width=1248,
        height=704,
        num_frames=313,
        num_inference_steps=50,
        fps=24.0,
        guidance_scale=2.5,
        output="pan2_output.mp4",
        dimension_multiple=32,
        # ``None`` lets the pipeline apply its own negative prompt default.
        default_negative_prompt=None,
    )


def get_pan2_checkpoint_video_generation_defaults(
    extra_body: Mapping[str, Any] | None,
    model: str,
    revision: str | None,
) -> VideoGenerationDefaults:
    """PAN 2's defaults, or FastPAN2's for a checkpoint with ``fastvideo_inference.json``: 8 forwards and no CFG.

    The serving layer and the shared examples fill omitted fields from these defaults before a request reaches the
    pipeline, so a FastPAN2 server must not hand out PAN 2's 50 guided steps.
    """
    from vllm_omni.diffusion.models.pan2.fastpan2 import FASTPAN2_STEPS, load_fastpan2_contract

    defaults = get_pan2_video_generation_defaults(extra_body)
    if load_fastpan2_contract(model, revision) is None:
        return defaults
    return dataclasses.replace(
        defaults, num_inference_steps=FASTPAN2_STEPS, guidance_scale=1.0, output="fastpan2_output.mp4"
    )
