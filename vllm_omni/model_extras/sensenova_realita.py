# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Mapping

from vllm_omni.model_extras.video_generation import VideoGenerationDefaults

SENSENOVA_REALITA_EXTRA_BODY_PARAMS = frozenset({"segments", "source_fps"})


def get_sensenova_realita_video_generation_defaults(
    extra_body: Mapping[str, object] | None = None,
) -> VideoGenerationDefaults:
    return VideoGenerationDefaults(
        width=1344,
        height=768,
        # The pipeline derives the frame count from extra_args["segments"] and the driving audio.
        num_frames=22,
        num_inference_steps=4,
        fps=24.0,
        output="realita_refa2v.mp4",
        dimension_multiple=32,
        default_negative_prompt=None,
    )
