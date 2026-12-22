# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Output extraction and validation for offline and online model tests."""

import io

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from tests.helpers.runtime import DiffusionResponse, OmniResponse
from tests.model_tests.model_builders.model_params import IMAGE_DIMS
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniSamplingParams
from vllm_omni.outputs import OmniRequestOutput


### Image utils
def validate_images(images: list[Image.Image], expected_n: int = 1):
    """Given a set of images, ensure we got the expected count of images,
    and that all provided images match the expected dimensions."""
    assert len(images) == expected_n
    for img in images:
        assert isinstance(img, Image.Image)
        assert img.size == IMAGE_DIMS
    return images


def validate_image_gen_determinism(images_a: list[Image.Image], images_b: list[Image.Image]):
    """Ensure that two image sets are valid and that the results match."""
    validate_images(images_a)
    validate_images(images_b)
    assert len(images_a) == len(images_b)
    for image_a, image_b in zip(images_a, images_b, strict=True):
        assert np.array_equal(np.array(image_a), np.array(image_b))


def get_offline_images(outputs: list[OmniRequestOutput]) -> list[Image.Image]:
    """Extract the images from an Omni .generate() call."""
    image_outputs = [output for output in outputs if output.final_output_type == "image"]
    assert len(image_outputs) == 1
    return image_outputs[0].images


def get_online_images(responses: list[DiffusionResponse]) -> list[Image.Image]:
    """Extract the images from a server response."""
    assert len(responses) == 1
    images = responses[0].images
    assert images is not None
    return images


def get_online_omni_response(responses: list[OmniResponse]) -> OmniResponse:
    assert len(responses) == 1
    return responses[0]


### Video utils
def validate_video_frames(videos: list, params: list[OmniSamplingParams], expected_n: int = 1):
    """Given a list of videos (one array per generation, each holding all of
    that generation's frames), ensure count and shape are correct."""
    video_params = next(p for p in reversed(params) if isinstance(p, OmniDiffusionSamplingParams))
    expected_frames = video_params.num_frames
    assert len(videos) == expected_n
    for video in videos:
        assert isinstance(video, np.ndarray)
        assert video.ndim == 4, f"Expected 4D video array (frames, H, W, C), got shape {video.shape}"
        assert video.shape[-4] == expected_frames, f"Expected {expected_frames} frames, got {video.shape[-4]}"
        assert video.shape[-3] == video_params.height, f"Expected height {video_params.height}, got {video.shape[-3]}"
        assert video.shape[-2] == video_params.width, f"Expected width {video_params.width}, got {video.shape[-2]}"
        assert video.shape[-1] == 3, f"Expected 3 channels (RGB), got {video.shape[-1]}"


def validate_video_gen_determinism(params: list[OmniSamplingParams], videos_a: list, videos_b: list):
    """Ensure that two video generations are valid and that the results match."""
    validate_video_frames(videos_a, params)
    validate_video_frames(videos_b, params)
    assert len(videos_a) == len(videos_b)
    for video_a, video_b in zip(videos_a, videos_b, strict=True):
        assert np.array_equal(video_a, video_b)


def get_offline_videos(outputs: list[OmniRequestOutput]) -> list:
    """Extract the list of videos (one array per generation) from an Omni .generate() call.

    Multi-output video generations come back as a single 5D array
    (num_outputs, num_frames, H, W, C) rather than one 4D array per output;
    split it into a flat per-output list here so callers always see one
    4D array per generation.
    """
    assert len(outputs) == 1
    videos = []
    for video in outputs[0].images:
        assert isinstance(video, np.ndarray)
        if video.ndim == 5:
            videos.extend(video)
        else:
            videos.append(video)
    return videos


def get_online_videos(responses: list[DiffusionResponse]) -> list:
    """Extract the videos from a server response."""
    assert len(responses) == 1
    videos = responses[0].videos
    assert videos is not None
    assert len(videos) > 0
    return videos


def validate_text_choices(choices, expected_n: int):
    assert choices is not None and len(choices) == expected_n
    for choice in choices:
        assert choice.finish_reason in ("stop", "length"), choice.finish_reason


### Audio utils
def validate_speech(response: OmniResponse) -> bytes:
    assert response.audio_bytes
    return response.audio_bytes


def validate_offline_speech(outputs: list[OmniRequestOutput]):
    audio_stage = next((o for o in outputs if getattr(o, "final_output_type", None) == "audio"), None)
    assert audio_stage is not None
    assert audio_stage.outputs is not None
    assert audio_stage.multimodal_output.get("audio") is not None
    return audio_stage.multimodal_output["audio"]


def validate_audio_determinism(first, second):
    if isinstance(first, bytes):
        first, first_rate = sf.read(io.BytesIO(first))
        second, second_rate = sf.read(io.BytesIO(second))
        assert first_rate == second_rate
        assert first.size > 0
    torch.testing.assert_close(first, second, rtol=0, atol=0)
