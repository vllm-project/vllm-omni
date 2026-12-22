# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Sampling presets for offline and online model tests."""

from typing import Any

from vllm.sampling_params import SamplingParams

from tests.model_tests.config_types import ModelTasks, ModelTestOpts
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniSamplingParams

IMAGE_DIMS = (512, 512)
HEIGHT, WIDTH = IMAGE_DIMS
IMAGE_GEN_SAMPLING_PARAMS = OmniDiffusionSamplingParams(
    num_inference_steps=4,
    height=HEIGHT,
    width=WIDTH,
    seed=42,
)

VIDEO_NUM_FRAMES = 9
VIDEO_GEN_SAMPLING_PARAMS = OmniDiffusionSamplingParams(
    num_inference_steps=4,
    height=HEIGHT,
    width=WIDTH,
    num_frames=VIDEO_NUM_FRAMES,
    seed=42,
)
AUDIO_GEN_SAMPLING_PARAMS = OmniDiffusionSamplingParams(
    num_inference_steps=2,
    num_frames=9,
    frame_rate=24.0,
    seed=42,
)


# Online extra_body for diffusion requests
IMAGE_GEN_EXTRA_BODY = {
    "height": HEIGHT,
    "width": WIDTH,
    "num_inference_steps": 4,
    "seed": 42,
}

# Online form_data for video generation requests (multipart /v1/videos API)
VIDEO_GEN_FORM_DATA: dict[str, Any] = {
    "height": HEIGHT,
    "width": WIDTH,
    "num_inference_steps": 4,
    "num_frames": VIDEO_NUM_FRAMES,
    "seed": 42,
}


TEXT_PARAMS = SamplingParams(min_tokens=1, max_tokens=32, temperature=0.0)

_SINGLE_STAGE_DEFAULTS: dict[ModelTasks, OmniSamplingParams] = {
    ModelTasks.TEXT_TO_TEXT: TEXT_PARAMS,
    ModelTasks.TEXT_TO_IMAGE: IMAGE_GEN_SAMPLING_PARAMS,
    ModelTasks.IMAGE_TO_IMAGE: IMAGE_GEN_SAMPLING_PARAMS,
    ModelTasks.TEXT_TO_VIDEO: VIDEO_GEN_SAMPLING_PARAMS,
    ModelTasks.IMAGE_TO_VIDEO: VIDEO_GEN_SAMPLING_PARAMS,
    ModelTasks.TEXT_TO_AUDIO: AUDIO_GEN_SAMPLING_PARAMS,
}


def get_sampling_params(settings: ModelTestOpts, task: ModelTasks, num_stages: int) -> list[OmniSamplingParams]:
    """Select sampling params for the task being executed, using the defaults where possible.
    Multistage models currently need to set sampling params in the test opts.
    """
    params = (settings.sampling_params or {}).get(task)
    if params is None and num_stages == 1:
        params = [_SINGLE_STAGE_DEFAULTS[task]]
    if params is None or len(params) != num_stages:
        raise ValueError(f"{settings.model} requires {num_stages} sampling parameter sets for {task}")
    return params


### Sampling params for multistage models
TALKER_PARAMS = SamplingParams(min_tokens=1, max_tokens=64, temperature=0.9, top_k=50, repetition_penalty=1.05)
CODE2WAV_PARAMS = SamplingParams(max_tokens=256, temperature=0.0)
QWEN_OMNI_PARAMS: list[OmniSamplingParams] = [TEXT_PARAMS, TALKER_PARAMS, CODE2WAV_PARAMS]

QWEN_TTS_PARAMS: list[OmniSamplingParams] = [TALKER_PARAMS, CODE2WAV_PARAMS]

BAGEL_IMAGE_PARAMS: list[OmniSamplingParams] = [
    SamplingParams(max_tokens=1, temperature=0.0),
    IMAGE_GEN_SAMPLING_PARAMS,
]
