# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Integration tests for ComfyUI nodes that use the Omni API client, with a mocked AsyncOmni and a real API server running in a background process.
These tests cover the integration between ComfyUI node and the API server, without actual model inference logic.
It ensures that
1. Changes made to the API (e.g., request and response formats) do not break the ComfyUI frontend that use it.
2. The sampling parameters are correctly passed from the node to AsyncOmni through the API layer.
"""

from __future__ import annotations

import multiprocessing
import time
import traceback
from collections.abc import Iterable, Sequence
from enum import Enum
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import av
import numpy as np
import pytest
import requests
import torch
from comfy_api.input import AudioInput, VideoInput
from comfyui_vllm_omni.nodes import (
    VLLMOmniFastH3Deployment,
    VLLMOmniGenerateImage,
    VLLMOmniGenerateMusic,
    VLLMOmniGenerateVideo,
    VLLMOmniLatentMaskEditing,
    VLLMOmniMiniMaxH3Control,
    VLLMOmniMiniMaxH3Guide,
    VLLMOmniTTS,
    VLLMOmniUnderstanding,
    VLLMOmniVideoReferences,
    VLLMOmniVoiceClone,
    VLLMOmniYuE2Params,
)
from comfyui_vllm_omni.utils.types import (
    AutoregressionSamplingParams,
    DiffusionSamplingParams,
    MiniMaxH3ModelSpecificParams,
    WanModelSpecificParams,
)
from numpy.typing import NDArray
from PIL import Image
from pytest_mock import MockerFixture
from vllm import SamplingParams
from vllm.outputs import CompletionOutput, RequestOutput

from tests.helpers.runtime import get_open_port
from vllm_omni.diffusion.models.seedvr2.pipeline_seedvr2 import read_video
from vllm_omni.entrypoints.async_omni import AsyncOmni as RealAsyncOmni
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniSamplingParams
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class ServerCase(NamedTuple):
    """Parametrizing the model to serve."""

    served_model: str
    stage_list: list
    stage_configs: list[Any]
    outputs: list[OmniRequestOutput]
    supported_tasks: tuple[str, ...]
    tokenizer: Any = None


class SamplingCase(NamedTuple):
    """Parametrizing the input sampling parameters."""

    kind: SamplingKind
    sampling_params: dict | list[dict] | None
    lora: dict | None = None


class H3ControlCase(NamedTuple):
    """Expected MiniMax-H3 conditioning at the mocked engine boundary."""

    mode: str | None
    has_control_video: bool = False
    has_source_video: bool = False
    mask_kind: str | None = None
    strength: float = 1.0


class SamplingKind(str, Enum):
    IMAGE_NONE = "image_none"
    IMAGE_DIFFUSION_SINGLE = "image_diffusion_single"
    UNDERSTANDING_NONE = "understanding_none"
    UNDERSTANDING_AR_LIST = "understanding_ar_list"
    TTS_NONE = "tts_none"
    TTS_DIFFUSION_SINGLE = "tts_diffusion_single"
    MUSIC_NONE = "music_none"
    VIDEO_NONE = "video_none"
    VIDEO_DIFFUSION_SINGLE = "video_diffusion_single"
    VIDEO_RESTORATION = "video_restoration"
    VIDEO_FL2VA = "video_fl2va"
    VIDEO_FASTH3 = "video_fasth3"
    VIDEO_REF2VA_IMAGE_AUDIO = "video_ref2va_image_audio"
    VIDEO_REF2VA_LOCK_SOURCE = "video_ref2va_lock_source"
    VIDEO_REF2VA_MULTI_VIDEO = "video_ref2va_multi_video"
    VIDEO_REF2VA_MIXED = "video_ref2va_mixed"
    VIDEO_TIMELINE_GUIDES = "video_timeline_guides"
    VIDEO_H3_CONTROL = "video_h3_control"


# Pre-defined arguments to be used in function calls during the tests
IMAGE_WIDTH = 64
IMAGE_HEIGHT = 64
VIDEO_WIDTH = 32
VIDEO_HEIGHT = 32
VIDEO_FPS = 8
VIDEO_NUM_FRAMES = 5
VIDEO_DURATION = VIDEO_NUM_FRAMES / VIDEO_FPS  # 0.625 s at the generic 8 fps
# FastH3 pins 24 fps, so the same duration is a different frame count there.
VIDEO_FASTH3_NUM_FRAMES = round(VIDEO_DURATION * 24)
DIFFUSION_SINGLE_SAMPLING_PARAMS = DiffusionSamplingParams(
    {
        "n": 2,
        "num_inference_steps": 30,
        "guidance_scale": 6.0,
        "true_cfg_scale": 1.5,
    }
)

DIFFUSION_VIDEO_SINGLE_SAMPLING_PARAMS = DiffusionSamplingParams(
    {
        "num_inference_steps": 30,
        "guidance_scale": 6.0,
        "true_cfg_scale": 1.5,
    }
)


AR_LIST_SAMPLING_PARAMS = [
    AutoregressionSamplingParams(
        {
            "max_tokens": 64,
            "temperature": 0.6,
            "top_p": 0.9,
            "repetition_penalty": 1.0,
            "seed": 21,
        }
    ),
    AutoregressionSamplingParams(
        {
            "max_tokens": 96,
            "temperature": 0.75,
            "top_p": 0.85,
            "repetition_penalty": 1.05,
            "seed": 22,
        }
    ),
    AutoregressionSamplingParams(
        {
            "max_tokens": 128,
            "temperature": 0.8,
            "top_p": 0.8,
            "repetition_penalty": 1.1,
            "seed": 23,
        }
    ),
]

VIDEO_MODEL_PARAMS = WanModelSpecificParams({"guidance_scale_2": 5.0, "boundary_ratio": 0.98, "flow_shift": 12.0})

# Matches MiniMax-H3 recipe defaults (task is auto-routed by the client).
H3_MODEL_PARAMS = MiniMaxH3ModelSpecificParams(
    {
        "type": "minimax_h3",
        "audio_flow_shift": 3.0,
        "flow_shift": 12.0,
    }
)

H3_STAGE_CONFIG = {
    "stage_type": "diffusion",
    "final_output": True,
    "final_output_type": "video",
    "engine_args": {"model_class_name": "MiniMaxH3Pipeline"},
}

LORA_PARAMS = {"local_path": "test_lora_path", "name": "test_name", "scale": 0.7, "int_id": 10}


def _build_image_output(size: tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT), color: str = "red") -> Image.Image:
    return Image.new("RGB", size, color=color)


def _build_text_output(text: str = "This is a test response.") -> OmniRequestOutput:
    completion_output = CompletionOutput(
        index=0,
        text=text,
        token_ids=[1, 2, 3],
        cumulative_logprob=0.0,
        logprobs=None,
        finish_reason="stop",
        stop_reason=None,
    )
    request_output = RequestOutput(
        request_id="test_req_text",
        prompt="test prompt",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[completion_output],
        finished=True,
        metrics=None,
        lora_request=None,
    )
    return OmniRequestOutput.from_stage_output(
        request_output,
        request_id="test_req_text",
        finished=True,
        final_output_type="text",
    )


def _build_audio_chat_output(num_samples: int = 24000) -> OmniRequestOutput:
    completion_output = CompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=0.0,
        logprobs=None,
        finish_reason="stop",
        stop_reason=None,
    )
    completion_output.multimodal_output = {"audio": [torch.zeros(1, num_samples)]}
    request_output = RequestOutput(
        request_id="test_req_audio_chat",
        prompt="test prompt",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[completion_output],
        finished=True,
        metrics=None,
        lora_request=None,
    )
    return OmniRequestOutput.from_stage_output(
        request_output,
        request_id="test_req_audio_chat",
        finished=True,
        final_output_type="audio",
    )


def _build_audio_speech_output(num_samples: int = 24000) -> OmniRequestOutput:
    return OmniRequestOutput.from_diffusion(
        request_id="test_req_audio_speech",
        images=[],
        multimodal_output={"audio": torch.zeros(num_samples), "sr": 24000},
        final_output_type="audio",
    )


def _build_diffusion_image_output_for_images_endpoint() -> OmniRequestOutput:
    return OmniRequestOutput.from_diffusion(
        request_id="test_req_img_dalle",
        images=[_build_image_output()],
        final_output_type="image",
    )


def _build_diffusion_video_output() -> OmniRequestOutput:
    # Small video: VIDEO_NUM_FRAMES frames of (VIDEO_HEIGHT x VIDEO_WIDTH) RGB, shape (F, H, W, C)
    video_frames = torch.zeros((VIDEO_NUM_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=torch.float32)
    return OmniRequestOutput.from_diffusion(
        request_id="test_req_video",
        images=[video_frames],
        final_output_type="video",
    )


def _build_test_video_bytes() -> bytes:
    output = BytesIO()
    frames: NDArray[np.uint8] = np.zeros((2, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream("h264", rate=VIDEO_FPS)
        stream.width = VIDEO_WIDTH
        stream.height = VIDEO_HEIGHT
        stream.pix_fmt = "yuv420p"
        for image in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode(None))
    return output.getvalue()


class _EncodedVideoInput:
    """VIDEO-compatible input that preserves a valid MP4 payload in tests."""

    def __init__(self, payload: bytes):
        self.payload = payload

    def save_to(
        self,
        output: BytesIO,
        format: str = "auto",
        codec: str = "auto",
        crf: float | None = None,
    ) -> None:
        del format, codec, crf
        output.write(self.payload)


def _build_diffusion_image_output_for_chat_endpoint() -> OmniRequestOutput:
    request_output = SimpleNamespace(
        images=[_build_image_output(color="blue")],
        finished=True,
    )
    return OmniRequestOutput.from_stage_output(
        request_output,
        request_id="test_req_img_chat",
        images=[_build_image_output(color="blue")],
        final_output_type="image",
    )


def _assert_sampling_param_values(
    received: OmniSamplingParams, expected: dict[str, Any], expected_lora: dict | None = None
):
    for key, expected_value in expected.items():
        actual_value = getattr(received, key)
        assert actual_value == expected_value, (
            f"Expected sampling param '{key}'={expected_value}, got {actual_value}. The received sampling params: {received}"
        )
    if expected_lora:
        assert received.lora_request.lora_name == expected_lora["name"], (
            f"Expected lora name={(expected_lora['name'])}, got {received.lora_request.lora_name}. The received sampling params: {received}"
        )
        assert received.lora_request.lora_int_id == expected_lora["int_id"], (
            f"Expected lora int_id={expected_lora['int_id']}, got {received.lora_request.lora_int_id}. The received sampling params: {received}"
        )
        assert received.lora_request.lora_path == expected_lora["local_path"], (
            f"Expected lora path={expected_lora['local_path']}, got {received.lora_request.lora_path}. The received sampling params: {received}"
        )
        assert received.lora_scale == expected_lora["scale"], (
            f"Expected lora scale={expected_lora['scale']}, got {received.lora_scale}. The received sampling params: {received}"
        )


def _assert_model_param_values(received: OmniSamplingParams, expected: dict):
    for key, expected_value in expected.items():
        try:
            actual_value = getattr(received, key)
            expected_param_name = key
        except AttributeError:
            actual_value = received.extra_args.get(key, None)
            expected_param_name = f'extra_args["{key}"]'
        assert actual_value == expected_value, (
            f"Expected model param '{expected_param_name}'={expected_value}, got {actual_value}. The received sampling params: {received}"
        )


def _make_stage_config(
    stage_type: str,
    *,
    is_comprehension: bool = False,
    model_stage: str | None = None,
):
    engine_args = SimpleNamespace()
    if model_stage is not None:
        engine_args.model_stage = model_stage
    return SimpleNamespace(
        stage_type=stage_type,
        is_comprehension=is_comprehension,
        engine_args=engine_args,
    )


def _stage_type(stage: Any) -> str | None:
    return getattr(stage, "stage_type", None)


def _build_output_modalities(stage_configs: list[Any]) -> list[str]:
    modalities: list[str] = []
    for stage in stage_configs:
        final_output = getattr(stage, "final_output", False)
        final_output_type = getattr(stage, "final_output_type", None)
        if final_output and isinstance(final_output_type, str):
            modalities.append(final_output_type)
    if modalities:
        return modalities
    if any(_stage_type(stage) == "diffusion" for stage in stage_configs):
        return ["image"]
    return ["text", "audio"]


def _build_mock_outputs(
    outputs: Iterable[OmniRequestOutput],
    sampling_case: SamplingCase,
    server_case: ServerCase,
    h3_control_case: H3ControlCase | None,
    h3_control_paths: multiprocessing.Queue | None,
):
    async def _mock_generate(*args, **kwargs):
        received_sampling_params_list: Sequence[OmniSamplingParams] | None = (
            args[2] if len(args) > 2 else kwargs.get("sampling_params_list")
        )
        prompt = args[0] if len(args) > 0 else kwargs.get("prompt")

        assert received_sampling_params_list is not None, (
            "In the current codebase, the API layer always provides not-None sampling parameter list when calling `AsyncOmni.generate`"
            "This test also uses this assumption for now."
            "If this assertion fails, it means the API layer has changed and this test needs to be updated accordingly."
            "It does not necessarily mean there is a bug, because `AsyncOmni.generate` does allow sampling_params_list to be None."
        )
        assert isinstance(received_sampling_params_list, Sequence), "sampling_params_list should be a Sequence"

        if sampling_case.kind is SamplingKind.IMAGE_NONE:
            assert len(received_sampling_params_list) == 1
            _assert_sampling_param_values(
                received_sampling_params_list[0],
                {
                    "width": IMAGE_WIDTH,
                    "height": IMAGE_HEIGHT,
                },
            )
        elif sampling_case.kind is SamplingKind.IMAGE_DIFFUSION_SINGLE:
            assert len(received_sampling_params_list) == 1
            expected = DIFFUSION_SINGLE_SAMPLING_PARAMS.copy()
            expected["num_outputs_per_prompt"] = expected.pop("n")  # convert from n to num_outputs_per_prompt
            _assert_sampling_param_values(
                received_sampling_params_list[0],
                {
                    "width": IMAGE_WIDTH,
                    "height": IMAGE_HEIGHT,
                    **expected,
                },
                LORA_PARAMS,
            )
        elif sampling_case.kind is SamplingKind.UNDERSTANDING_NONE:
            assert len(received_sampling_params_list) == 3
        elif sampling_case.kind is SamplingKind.UNDERSTANDING_AR_LIST:
            assert len(received_sampling_params_list) == 3
            for i, expected in enumerate(AR_LIST_SAMPLING_PARAMS):
                _assert_sampling_param_values(received_sampling_params_list[i], expected)
        elif sampling_case.kind is SamplingKind.MUSIC_NONE:
            assert len(received_sampling_params_list) == 2
            assert prompt["prompt_token_ids"] == [101, 102, 103]
            assert prompt["additional_information"]["max_audio_frames"] == [1512]
            assert received_sampling_params_list[0].seed == 7
        elif sampling_case.kind in {SamplingKind.TTS_NONE, SamplingKind.TTS_DIFFUSION_SINGLE}:
            assert len(received_sampling_params_list) == 1
        elif sampling_case.kind is SamplingKind.VIDEO_NONE:
            assert len(received_sampling_params_list) == 1
            _assert_sampling_param_values(
                received_sampling_params_list[0],
                {
                    "width": VIDEO_WIDTH,
                    "height": VIDEO_HEIGHT,
                    "num_frames": VIDEO_NUM_FRAMES,
                    "fps": VIDEO_FPS,
                },
            )
        elif sampling_case.kind is SamplingKind.VIDEO_DIFFUSION_SINGLE:
            assert len(received_sampling_params_list) == 1
            expected = DIFFUSION_VIDEO_SINGLE_SAMPLING_PARAMS.copy()
            # expected["num_outputs_per_prompt"] = expected.pop("n")  # convert from n to num_outputs_per_prompt
            _assert_sampling_param_values(
                received_sampling_params_list[0],
                {
                    "width": VIDEO_WIDTH,
                    "height": VIDEO_HEIGHT,
                    "num_frames": VIDEO_NUM_FRAMES,
                    "fps": VIDEO_FPS,
                    **expected,
                },
                LORA_PARAMS,
            )
            _assert_model_param_values(received_sampling_params_list[0], VIDEO_MODEL_PARAMS)
        elif sampling_case.kind is SamplingKind.VIDEO_RESTORATION:
            assert len(received_sampling_params_list) == 1
            _assert_sampling_param_values(
                received_sampling_params_list[0],
                {"width": 224, "height": 128, "num_inference_steps": 1, "guidance_scale": 1, "seed": 7723},
            )
            assert prompt["prompt"] == " "
            references = prompt["multi_modal_data"]["video"]
            assert len(references) == 1
            frames, source = read_video(references[0])
            # Keep input admission and output encoding real; replace GPU inference.
            yield OmniRequestOutput.from_diffusion(
                request_id="test_req_restoration",
                images=[torch.zeros((len(frames), 128, 224, 3))],
                multimodal_output={
                    "fps": float(source.fps),
                    "audio": source.audio,
                    "audio_sample_rate": source.audio_sample_rate,
                },
                final_output_type="video",
            )
            return
        elif sampling_case.kind is SamplingKind.VIDEO_FL2VA:
            assert len(received_sampling_params_list) == 1
            assert isinstance(prompt, dict)
            multi_modal_data = prompt.get("multi_modal_data")
            assert isinstance(multi_modal_data, dict)
            input_images = multi_modal_data.get("image")

            if isinstance(input_images, list):
                assert len(input_images) == 2
                assert input_images[0].getpixel((0, 0)) == (0, 0, 0)
                assert input_images[1].getpixel((0, 0)) == (255, 255, 255)
                expected_frame_indices = [0, -1]
            else:
                assert isinstance(input_images, Image.Image)
                pixel = input_images.getpixel((0, 0))
                assert pixel in {(0, 0, 0), (255, 255, 255)}
                is_first_frame = pixel == (0, 0, 0)
                expected_frame_indices = [0] if is_first_frame else [-1]

            _assert_model_param_values(
                received_sampling_params_list[0],
                {
                    "flow_shift": 12.0,
                    "task": "fl2va",
                    "audio_flow_shift": 3.0,
                    "frame_indices": expected_frame_indices,
                },
            )
        elif sampling_case.kind is SamplingKind.VIDEO_FASTH3:
            assert len(received_sampling_params_list) == 1
            received = received_sampling_params_list[0]
            _assert_sampling_param_values(
                received,
                {
                    "width": VIDEO_WIDTH,
                    "height": VIDEO_HEIGHT,
                    "num_frames": VIDEO_FASTH3_NUM_FRAMES,
                    "fps": 24,
                    "num_inference_steps": 4,
                },
            )
            assert received.lora_request is None
            # t2va is refused without an explicit ratio; 32x32 derives "1:1".
            _assert_model_param_values(received, {"task": "t2va", "aspect_ratio": "1:1"})
            assert "flow_shift" not in received.extra_args
            assert "audio_flow_shift" not in received.extra_args
        elif sampling_case.kind in (SamplingKind.VIDEO_REF2VA_IMAGE_AUDIO, SamplingKind.VIDEO_REF2VA_LOCK_SOURCE):
            assert len(received_sampling_params_list) == 1
            assert isinstance(prompt, dict)
            multi_modal_data = prompt.get("multi_modal_data")
            assert isinstance(multi_modal_data, dict)
            assert isinstance(multi_modal_data.get("image"), Image.Image)
            assert isinstance(multi_modal_data.get("audio"), str)
            assert "video" not in multi_modal_data
            _assert_sampling_param_values(
                received_sampling_params_list[0],
                {
                    "width": VIDEO_WIDTH,
                    "height": VIDEO_HEIGHT,
                    "num_frames": VIDEO_NUM_FRAMES,
                    "fps": VIDEO_FPS,
                },
            )
            _assert_model_param_values(
                received_sampling_params_list[0],
                {
                    "flow_shift": 12.0,
                    "task": "ref2va",
                    "audio_flow_shift": 3.0,
                    # The music-video workflow drives each shot with its slice of the track.
                    "audio_mode": (
                        "lock_source" if sampling_case.kind is SamplingKind.VIDEO_REF2VA_LOCK_SOURCE else None
                    ),
                },
            )
        elif sampling_case.kind in (SamplingKind.VIDEO_REF2VA_MULTI_VIDEO, SamplingKind.VIDEO_REF2VA_MIXED):
            assert len(received_sampling_params_list) == 1
            assert isinstance(prompt, dict)
            multi_modal_data = prompt.get("multi_modal_data")
            assert isinstance(multi_modal_data, dict)
            input_videos = multi_modal_data.get("video")
            assert isinstance(input_videos, list)
            assert all(isinstance(path, str) for path in input_videos)
            if sampling_case.kind is SamplingKind.VIDEO_REF2VA_MULTI_VIDEO:
                assert len(input_videos) == 2
                assert "image" not in multi_modal_data
                assert "audio" not in multi_modal_data
            else:
                assert [Path(path).read_bytes() for path in input_videos] == [b"video-1", b"video-2", b"video-3"]
                images = multi_modal_data.get("image")
                assert isinstance(images, list)
                assert len(images) == 6
                assert [image.getpixel((0, 0)) for image in images] == [(i * 40,) * 3 for i in range(1, 7)]
                audios = multi_modal_data.get("audio")
                assert isinstance(audios, list)
                assert len(audios) == 3
                for path, sample_rate in zip(audios, (24000, 32000, 48000)):
                    with av.open(path) as container:
                        assert container.streams.audio[0].sample_rate == sample_rate
            _assert_sampling_param_values(
                received_sampling_params_list[0],
                {
                    "width": VIDEO_WIDTH,
                    "height": VIDEO_HEIGHT,
                    "num_frames": VIDEO_NUM_FRAMES,
                    "fps": VIDEO_FPS,
                },
            )
            _assert_model_param_values(
                received_sampling_params_list[0],
                {
                    "flow_shift": 12.0,
                    "task": "ref2va",
                    "audio_flow_shift": 3.0,
                },
            )
        elif sampling_case.kind is SamplingKind.VIDEO_TIMELINE_GUIDES:
            assert len(received_sampling_params_list) == 1
            received = received_sampling_params_list[0]
            _assert_sampling_param_values(
                received,
                {"width": VIDEO_WIDTH, "height": VIDEO_HEIGHT, "num_frames": 124, "fps": 24, "quality": "lossless"},
            )
            # Guides do not reroute the request: a first frame stays FL2VA.
            _assert_model_param_values(received, {"task": "fl2va", "frame_indices": [0]})
            assert isinstance(prompt, dict)
            multi_modal_data = prompt["multi_modal_data"]
            # The keyframe stays the ordinary input image; guides never join it.
            assert multi_modal_data["image"].getpixel((0, 0)) == (0, 0, 0)
            guides = multi_modal_data["timeline_guides"]
            assert [guide["frame_index"] for guide in guides] == [72, 36, -22, -1]
            assert [sorted(set(guide) - {"frame_index"}) for guide in guides] == [
                ["image"],
                ["audio", "image"],
                ["audio", "video"],
                ["audio"],
            ]
            assert [guides[i]["image"].getpixel((0, 0)) for i in (0, 1)] == [(51, 51, 51), (204, 204, 204)]
            # Clips and audio are request-scoped files that exist while the job runs.
            assert Path(guides[2]["video"]).read_bytes() == b"guide-clip"
            for guide, sample_rate in ((guides[1], 16000), (guides[2], 24000), (guides[3], 48000)):
                assert guide["audio"].endswith(".flac")
                with av.open(guide["audio"]) as container:
                    stream = container.streams.audio[0]
                    assert (stream.codec_context.name, stream.sample_rate) == ("flac", sample_rate)
        elif sampling_case.kind is SamplingKind.VIDEO_H3_CONTROL:
            assert h3_control_case is not None
            assert h3_control_paths is not None
            assert len(received_sampling_params_list) == 1
            received = received_sampling_params_list[0]
            _assert_sampling_param_values(
                received,
                {"num_frames": VIDEO_NUM_FRAMES, "fps": 24 if h3_control_case.mode is not None else VIDEO_FPS},
            )
            expected_path_keys = {
                key
                for key, present in (
                    ("control_path", h3_control_case.has_control_video),
                    ("source_path", h3_control_case.has_source_video),
                    ("mask_path", h3_control_case.mask_kind is not None),
                )
                if present
            }
            assert isinstance(prompt, dict)
            # The server forwards persisted uploads in multi_modal_data, never in extra_args.
            control_media = (prompt.get("multi_modal_data") or {}).get("minimax_h3_control", {})
            if h3_control_case.mode is None:
                assert not expected_path_keys
                assert not control_media
                assert not {
                    "canny",
                    "depth",
                    "hed",
                    "mlsd",
                    "pose",
                    "inpaint",
                }.intersection(received.extra_args)
                captured_paths: tuple[str, ...] = ()
            else:
                control_config = received.extra_args[h3_control_case.mode]
                assert control_config["control_context_scale"] == h3_control_case.strength
                assert not any(key.endswith("_path") for key in control_config)
                assert set(control_media) == expected_path_keys
                captured_paths = tuple(control_media[key] for key in sorted(control_media))
                assert all(Path(path).is_file() and Path(path).stat().st_size > 0 for path in captured_paths)
                if mask_path := control_media.get("mask_path"):
                    expected_suffix = ".png" if h3_control_case.mask_kind == "static" else ".mp4"
                    assert Path(mask_path).suffix == expected_suffix
            assert received.extra_args["task"] == "t2va"
            assert not prompt.get("multi_modal_data", {}).get("video")
            h3_control_paths.put(captured_paths)
        else:
            raise AssertionError(f"Unknown sampling case: {sampling_case.kind}")

        for output in outputs:
            yield output

    return _mock_generate


@pytest.fixture
def server_case(request) -> ServerCase:
    return request.param


@pytest.fixture
def sampling_case(request) -> SamplingCase:
    return request.param


@pytest.fixture
def h3_control_case(request) -> H3ControlCase | None:
    return getattr(request, "param", None)


@pytest.fixture
def h3_control_paths(h3_control_case: H3ControlCase | None):
    if h3_control_case is None:
        yield None
        return
    paths: multiprocessing.Queue = multiprocessing.Queue()
    yield paths
    paths.close()
    paths.join_thread()


@pytest.fixture
def mock_async_omni(
    server_case: ServerCase,
    sampling_case: SamplingCase,
    h3_control_case: H3ControlCase | None,
    h3_control_paths: multiprocessing.Queue | None,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
):
    async def _mock_preprocess_chat(self, *args, **kwargs):
        return ([{"role": "user", "content": "test"}], [{"prompt": "test prompt"}])

    # Need to mock AsyncOmni itself (not only its generate method) because
    # 1. The API layer uses its stage_list and stage_configs attributes
    # 2. Its __init__ method has slow side effects (model & config loading).
    # These cases use the non-duplex mock engine without loading model configs.
    mocker.patch("vllm_omni.entrypoints.openai.api_server._should_serve_duplex", return_value=False)
    mock_async_omni_cls = mocker.patch("vllm_omni.entrypoints.openai.api_server.AsyncOmni")
    monkeypatch.setattr(
        "vllm_omni.entrypoints.openai.serving_chat.OmniOpenAIServingChat._preprocess_chat",
        _mock_preprocess_chat,
    )

    # Voice clone resolves inline ref_audio and estimates prompt length before
    # the mocked engine runs. Those steps must not fetch a checkpoint or decode
    # media: the client call has no deadline, so a stuck fetch holds the worker.
    async def _resolve_ref_audio_without_fetch(self, ref_audio_str: str):
        del self, ref_audio_str
        import numpy as np

        return np.zeros(24000, dtype=np.float32), 24000, "test-ref-audio"

    monkeypatch.setattr(
        "vllm_omni.entrypoints.openai.serving_speech.OmniOpenAIServingSpeech._resolve_ref_audio_array",
        _resolve_ref_audio_without_fetch,
    )

    def _fake_tokenizer(text, padding=False, **kwargs):
        del padding, kwargs
        return {"input_ids": [1] * max(len(text), 1)}

    mocker.patch(
        "transformers.AutoTokenizer.from_pretrained",
        return_value=server_case.tokenizer if server_case.tokenizer is not None else _fake_tokenizer,
    )

    import comfyui_vllm_omni.nodes as comfy_nodes

    class _DeadlineClient(comfy_nodes.VLLMOmniClient):
        def __init__(self, base_url: str, timeout: float | None = 60, **kwargs):
            super().__init__(base_url, timeout=60 if timeout is None else timeout, **kwargs)

    monkeypatch.setattr(comfy_nodes, "VLLMOmniClient", _DeadlineClient)

    mock_instance = mocker.AsyncMock(spec=RealAsyncOmni)
    mock_instance.generate = _build_mock_outputs(
        server_case.outputs,
        sampling_case,
        server_case,
        h3_control_case,
        h3_control_paths,
    )

    mock_instance.stage_list = server_case.stage_list
    mock_instance.stage_configs = server_case.stage_configs
    mock_instance.output_modalities = _build_output_modalities(server_case.stage_configs)
    mock_instance.default_sampling_params_list = [
        OmniDiffusionSamplingParams() if _stage_type(stage) == "diffusion" else SamplingParams()
        for stage in server_case.stage_configs
    ]
    mock_instance.errored = False
    mock_instance.dead_error = RuntimeError("Mock engine error")
    mock_instance.model_config = mocker.MagicMock(
        max_model_len=4096,
        io_processor_plugin=None,
        allowed_local_media_path=None,
        allowed_media_domains=None,
    )
    # Mimic Qwen3-TTS talker speaker config so CustomVoice validation passes.
    mock_instance.model_config.hf_config = mocker.MagicMock()
    mock_instance.model_config.hf_config.talker_config = mocker.MagicMock()
    mock_instance.model_config.hf_config.talker_config.speaker_id = {"Vivian": 0}
    mock_instance.io_processor = mocker.MagicMock()
    mock_instance.input_processor = mocker.MagicMock()
    mock_instance.shutdown = mocker.MagicMock()
    mock_instance.get_vllm_config = mocker.AsyncMock(return_value=None)
    mock_instance.get_supported_tasks = mocker.AsyncMock(return_value=server_case.supported_tasks)
    mock_instance.get_tokenizer = mocker.AsyncMock(return_value=server_case.tokenizer)
    mock_instance.get_diffusion_od_config.return_value.additional_config = {}

    mock_async_omni_cls.return_value = mock_instance
    yield mock_async_omni_cls


@pytest.fixture
def api_server(server_case: ServerCase, mock_async_omni, tmp_path, single_threaded_cpu):
    """Set up a API server in background process from command line with parametrized model name and mocked AsyncOmni."""
    # Override the STORAGE_MANAGER path to a writable temp directory before
    # forking the server subprocess.  The default /tmp/storage may be owned
    # by a different user (e.g. from a previous CI run) and cause
    # PermissionError when the server tries to save generated video files.
    from vllm_omni.entrypoints.openai.storage import STORAGE_MANAGER

    old_storage_path = STORAGE_MANAGER.storage_path
    new_storage_path = tmp_path / "omni_storage"
    new_storage_path.mkdir(exist_ok=True)
    STORAGE_MANAGER.storage_path = str(new_storage_path)

    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    cmd = OmniServeCommand()
    cmd.subparser_init(subparsers)

    port = get_open_port(host="0.0.0.0")
    args = parser.parse_args(["serve", server_case.served_model, "--omni", "--port", str(port)])

    def run_server():
        # libgomp is not fork-safe: once the parent has used OpenMP, a parallel
        # op in this forked child segfaults. Keep the child's torch ops inline.
        torch.set_num_threads(1)
        try:
            cmd.cmd(args)
        except Exception:
            traceback.print_exc()

    # The mocks live in this process, so the server must be forked, not spawned.
    # xdist workers may already have switched the global start method to spawn.
    # single_threaded_cpu caps the parent thread pools before this fork and
    # restores them after the test, so later tests on the worker are unaffected.
    del single_threaded_cpu
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("API server fixture forks so the child inherits the mocked engine")
    # typeshed types get_context() as BaseContext, which does not declare Process.
    fork_context = cast(Any, multiprocessing.get_context("fork"))
    server_process = fork_context.Process(target=run_server)
    server_process.start()

    # Wait for the server to be ready by polling the health endpoint.
    wait_time = 60
    # Each parametrized case starts a lightweight mocked server. Avoid adding
    # a full second to every startup while keeping the same request timeout.
    wait_poll_interval = 0.1
    deadline = time.monotonic() + wait_time
    while time.monotonic() < deadline:
        try:
            response = requests.get(f"http://127.0.0.1:{port}/health", timeout=1)
            if response.status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(wait_poll_interval)
    else:
        if server_process.is_alive():
            server_process.terminate()
            server_process.join(timeout=5)
            if server_process.is_alive():
                server_process.kill()
                server_process.join(timeout=5)
        pytest.fail(f"API server failed to start within {wait_time} seconds")

    yield f"http://127.0.0.1:{port}/v1"

    # Restore the original storage path after the test.
    STORAGE_MANAGER.storage_path = old_storage_path

    if server_process.is_alive():
        server_process.terminate()
    server_process.join(timeout=10)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case,model,image_input",
    [
        pytest.param(
            ServerCase(
                served_model="Tongyi-MAI/Z-Image-Turbo",
                stage_list=["diffusion"],
                stage_configs=[_make_stage_config("diffusion")],
                outputs=[_build_diffusion_image_output_for_images_endpoint()],
                supported_tasks=("x2i",),
            ),
            "Tongyi-MAI/Z-Image-Turbo",
            False,
            id="text-to-image-dalle-endpoint",
        ),
        pytest.param(
            ServerCase(
                served_model="ByteDance-Seed/BAGEL-7B-MoT",
                stage_list=["diffusion"],
                stage_configs=[_make_stage_config("diffusion")],
                outputs=[_build_diffusion_image_output_for_chat_endpoint()],
                supported_tasks=("x2i",),
            ),
            "ByteDance-Seed/BAGEL-7B-MoT",
            False,
            id="text-to-image-bagel-chat-endpoint",
        ),
        pytest.param(
            ServerCase(
                served_model="Qwen/Qwen-Image-Edit",
                stage_list=["diffusion"],
                stage_configs=[_make_stage_config("diffusion")],
                outputs=[_build_diffusion_image_output_for_images_endpoint()],
                supported_tasks=("x2i",),
            ),
            "Qwen/Qwen-Image-Edit",
            True,
            id="image-to-image-dalle-endpoint",
        ),
        pytest.param(
            ServerCase(
                served_model="ByteDance-Seed/BAGEL-7B-MoT",
                stage_list=["diffusion"],
                stage_configs=[_make_stage_config("diffusion")],
                outputs=[_build_diffusion_image_output_for_chat_endpoint()],
                supported_tasks=("x2i",),
            ),
            "ByteDance-Seed/BAGEL-7B-MoT",
            True,
            id="image-to-image-bagel-chat-endpoint",
        ),
    ],
    indirect=["server_case"],
)
@pytest.mark.parametrize(
    "sampling_case",
    [
        pytest.param(
            SamplingCase(kind=SamplingKind.IMAGE_NONE, sampling_params=None, lora=None), id="no-sampling-params"
        ),
        pytest.param(
            SamplingCase(
                kind=SamplingKind.IMAGE_DIFFUSION_SINGLE,
                sampling_params=DIFFUSION_SINGLE_SAMPLING_PARAMS,
                lora=LORA_PARAMS,
            ),
            id="single-diffusion-sampling-params",
        ),
    ],
    indirect=["sampling_case"],
)
async def test_image_generation_node(api_server: str, model: str, image_input: bool, sampling_case: SamplingCase):
    node = VLLMOmniGenerateImage()

    kwargs = {
        "url": api_server,
        "model": model,
        "prompt": "A beautiful sunset",
        "width": IMAGE_WIDTH,
        "height": IMAGE_HEIGHT,
    }
    if image_input:
        kwargs["image"] = torch.zeros((1, IMAGE_WIDTH, IMAGE_HEIGHT, 3), dtype=torch.float32)
    if sampling_case.sampling_params is not None:
        kwargs["sampling_params"] = sampling_case.sampling_params
    if sampling_case.lora:
        kwargs["lora"] = sampling_case.lora

    result = await node.generate(**kwargs)

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], torch.Tensor)
    assert result[0].shape == (1, IMAGE_WIDTH, IMAGE_HEIGHT, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case",
    [
        pytest.param(
            ServerCase(
                served_model="Qwen/Qwen2.5-Omni-7B",
                stage_list=[
                    SimpleNamespace(is_comprehension=True, model_stage="llm"),
                    SimpleNamespace(is_comprehension=False, model_stage="llm"),
                    SimpleNamespace(is_comprehension=False, model_stage="llm"),
                ],
                stage_configs=[
                    _make_stage_config("llm", is_comprehension=True, model_stage="thinker"),
                    _make_stage_config("llm", is_comprehension=False, model_stage="talker"),
                    _make_stage_config("llm", is_comprehension=False, model_stage="code2wav"),
                ],
                outputs=[_build_audio_chat_output(), _build_text_output("Understanding response")],
                supported_tasks=("generate", "speech"),
            ),
            id="multimodal-understanding",
        )
    ],
    indirect=["server_case"],
)
@pytest.mark.parametrize(
    "sampling_case",
    [
        pytest.param(SamplingCase(kind=SamplingKind.UNDERSTANDING_NONE, sampling_params=None), id="no-sampling-params"),
        pytest.param(
            SamplingCase(kind=SamplingKind.UNDERSTANDING_AR_LIST, sampling_params=AR_LIST_SAMPLING_PARAMS),
            id="ar-sampling-params-list",
        ),
    ],
    indirect=["sampling_case"],
)
async def test_understanding_node(api_server: str, sampling_case: SamplingCase):
    node = VLLMOmniUnderstanding()

    image = torch.zeros((1, IMAGE_WIDTH, IMAGE_HEIGHT, 3), dtype=torch.float32)
    video = VideoInput(b"mock_video_for_test")  # type: ignore[reportAbstractUsage]
    audio: AudioInput = {"waveform": torch.zeros((1, 1, 24000), dtype=torch.float32), "sample_rate": 24000}

    text_response, audio_response = await node.generate(
        url=api_server,
        model="Qwen/Qwen2.5-Omni-7B",
        prompt="Describe all modalities.",
        image=image,
        audio=audio,
        video=video,
        sampling_params=sampling_case.sampling_params,
        output_text=True,
        output_audio=True,
        use_audio_in_video=True,
    )

    assert text_response == "Understanding response"
    assert isinstance(audio_response, dict)
    assert audio_response["sample_rate"] == 24000
    assert isinstance(audio_response["waveform"], torch.Tensor)
    assert audio_response["waveform"].shape == (1, 1, 24000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case,node_cls,call_kwargs",
    [
        pytest.param(
            ServerCase(
                served_model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                stage_list=["llm"],
                stage_configs=[_make_stage_config("llm", model_stage="qwen3_tts")],
                outputs=[_build_audio_speech_output()],
                supported_tasks=("speech",),
            ),
            VLLMOmniTTS,
            {
                "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                "input": "Hello from TTS test",
                "voice": "Vivian",
                "response_format": "wav",
                "speed": 1.0,
                "model_specific_params": None,
            },
            id="tts",
        ),
        pytest.param(
            ServerCase(
                served_model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                stage_list=["llm"],
                stage_configs=[_make_stage_config("llm", model_stage="qwen3_tts")],
                outputs=[_build_audio_speech_output()],
                supported_tasks=("speech",),
            ),
            VLLMOmniVoiceClone,
            {
                "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                "input": "Hello from voice clone test",
                "voice": "Vivian",
                "response_format": "wav",
                "speed": 1.0,
                "ref_audio": {"waveform": torch.zeros((1, 1, 24000), dtype=torch.float32), "sample_rate": 24000},
                "ref_text": "Reference transcript",
                "x_vector_only_mode": False,
                "model_specific_params": None,
            },
            id="tts-voice-clone",
        ),
    ],
    indirect=["server_case"],
)
@pytest.mark.parametrize(
    "sampling_case",
    [
        pytest.param(SamplingCase(kind=SamplingKind.TTS_NONE, sampling_params=None), id="no-sampling-params"),
        pytest.param(
            SamplingCase(kind=SamplingKind.TTS_DIFFUSION_SINGLE, sampling_params=DIFFUSION_SINGLE_SAMPLING_PARAMS),
            id="single-diffusion-sampling-params",
        ),
    ],
    indirect=["sampling_case"],
)
async def test_tts_nodes(api_server: str, node_cls, call_kwargs: dict, sampling_case: SamplingCase):
    node = node_cls()
    actual_kwargs = dict(call_kwargs)
    if sampling_case.sampling_params is not None:
        actual_kwargs["model_specific_params"] = sampling_case.sampling_params
    result = await node.generate(url=api_server, **actual_kwargs)

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], dict)
    assert result[0]["sample_rate"] == 24000
    assert isinstance(result[0]["waveform"], torch.Tensor)
    assert result[0]["waveform"].shape == (1, 1, 24000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case,model,image_input",
    [
        pytest.param(
            ServerCase(
                served_model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                stage_list=["diffusion"],
                stage_configs=[{"stage_type": "diffusion", "final_output": True, "final_output_type": "video"}],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            False,
            id="text-to-video",
        ),
        pytest.param(
            ServerCase(
                served_model="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                stage_list=["diffusion"],
                stage_configs=[{"stage_type": "diffusion", "final_output": True, "final_output_type": "video"}],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            True,
            id="image-to-video",
        ),
    ],
    indirect=["server_case"],
)
@pytest.mark.parametrize(
    "sampling_case",
    [
        pytest.param(SamplingCase(kind=SamplingKind.VIDEO_NONE, sampling_params=None), id="no-sampling-params"),
        pytest.param(
            SamplingCase(
                kind=SamplingKind.VIDEO_DIFFUSION_SINGLE,
                sampling_params=DIFFUSION_VIDEO_SINGLE_SAMPLING_PARAMS,
                lora=LORA_PARAMS,
            ),
            id="single-diffusion-sampling-params",
        ),
    ],
    indirect=["sampling_case"],
)
async def test_video_generation_node(api_server: str, model: str, image_input: bool, sampling_case: SamplingCase):
    node = VLLMOmniGenerateVideo()

    kwargs = {
        "url": api_server,
        "model": model,
        "prompt": "A beautiful sunset timelapse",
        "negative_prompt": "",
        "width": VIDEO_WIDTH,
        "height": VIDEO_HEIGHT,
        "fps": VIDEO_FPS,
        "duration": VIDEO_DURATION,
        "model_params": VIDEO_MODEL_PARAMS,
    }
    if image_input:
        kwargs["frame"] = torch.zeros((1, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=torch.float32)
    if sampling_case.sampling_params is not None:
        kwargs["sampling_params"] = sampling_case.sampling_params
    if sampling_case.lora:
        kwargs["lora"] = sampling_case.lora

    result = await node.generate(**kwargs)

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], VideoInput)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case",
    [
        ServerCase(
            served_model="seedvr2-alias",
            stage_list=["diffusion"],
            stage_configs=[
                {
                    "stage_type": "diffusion",
                    "final_output": True,
                    "final_output_type": "video",
                    "engine_args": {"model_class_name": "SeedVR2Pipeline"},
                }
            ],
            outputs=[],
            supported_tasks=("x2v",),
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "sampling_case", [SamplingCase(kind=SamplingKind.VIDEO_RESTORATION, sampling_params=None)], indirect=True
)
async def test_seedvr2_restoration_node(api_server: str, monkeypatch: pytest.MonkeyPatch):
    """Exercise the restoration node against the real API with mocked GPU inference."""
    from comfyui_vllm_omni.nodes import VLLMOmniRestoreVideo

    sample = (Path(__file__).resolve().parents[4] / "apps/ComfyUI-vLLM-Omni/docs/assets/seedvr2-input.mp4").read_bytes()
    fps = Fraction(30000, 1001)
    monkeypatch.setattr(VideoInput, "get_frame_rate", lambda self: fps)
    node = VLLMOmniRestoreVideo()
    (result,) = await node.restore(VideoInput(sample), api_server, "seedvr2-alias", 224, 128, 7723, 30)

    with av.open(BytesIO(result._data)) as container:
        video = container.streams.video[0]
        frames = list(container.decode(video))
        assert (video.width, video.height) == (224, 128)
        assert len(frames) == 6
        assert video.average_rate == fps
        assert [frame.pts * frame.time_base for frame in frames] == [index / fps for index in range(6)]
        audio = container.streams.audio[0]
        assert audio.codec_context.name == "aac"
        assert audio.sample_rate == 48000
        assert len(audio.layout.channels) == 1
        container.seek(0)
        assert any(abs(frame.to_ndarray()).max() > 0.01 for frame in container.decode(audio))

    with pytest.raises(ValueError, match="status 400:.*Cannot decode SeedVR2 input video"):
        await node.restore(VideoInput(b"not a video"), api_server, "seedvr2-alias", 224, 128, 7723, 30)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case",
    [
        pytest.param(
            ServerCase(
                served_model="MiniMaxAI/MiniMax-H3",
                stage_list=["diffusion"],
                stage_configs=[H3_STAGE_CONFIG],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            id="minimax-h3",
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "sampling_case",
    [pytest.param(SamplingCase(kind=SamplingKind.VIDEO_FL2VA, sampling_params=None), id="fl2va")],
    indirect=True,
)
@pytest.mark.parametrize(
    "frame_selection",
    [
        pytest.param("first", id="first-frame"),
        pytest.param("last", id="last-frame"),
        pytest.param("both", id="first-and-last-frame"),
    ],
)
async def test_video_generation_node_minimax_h3_fl2va(
    api_server: str,
    sampling_case: SamplingCase,
    frame_selection: str,
):
    node = VLLMOmniGenerateVideo()
    first_frame = torch.zeros((1, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=torch.float32)
    last_frame = torch.ones((1, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=torch.float32)
    frame_inputs = {
        "first": {"first_frame": first_frame},
        "last": {"last_frame": last_frame},
        "both": {"first_frame": first_frame, "last_frame": last_frame},
    }[frame_selection]

    result = await node.generate(
        url=api_server,
        model="MiniMaxAI/MiniMax-H3",
        prompt="A cinematic transition between the supplied keyframes.",
        negative_prompt="",
        width=VIDEO_WIDTH,
        height=VIDEO_HEIGHT,
        fps=VIDEO_FPS,
        duration=VIDEO_DURATION,
        model_params=H3_MODEL_PARAMS,
        **frame_inputs,
    )

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], VideoInput)


def test_video_generation_node_exposes_explicit_keyframe_inputs():
    node_inputs = VLLMOmniGenerateVideo.INPUT_TYPES()
    optional_inputs = node_inputs["optional"]

    assert optional_inputs["first_frame"] == ("IMAGE",)
    assert optional_inputs["last_frame"] == ("IMAGE",)
    assert node_inputs["required"]["duration"][0] == "FLOAT"
    assert "num_frames" not in node_inputs["required"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"frame": object(), "first_frame": object()}, "frame or first_frame/last_frame"),
        ({"frame": object(), "last_frame": object()}, "frame or first_frame/last_frame"),
        ({"last_frame": object(), "references": {}}, "first_frame/last_frame or references"),
    ],
)
async def test_video_generation_node_rejects_conflicting_frame_inputs(kwargs: dict, message: str):
    node = VLLMOmniGenerateVideo()
    validation_result = node.VALIDATE_INPUTS(
        url="http://localhost:8000/v1",
        model="MiniMaxAI/MiniMax-H3",
        **kwargs,
    )

    assert isinstance(validation_result, str)
    assert message in validation_result

    with pytest.raises(ValueError, match=message):
        await node.generate(
            url="http://localhost:8000/v1",
            model="MiniMaxAI/MiniMax-H3",
            prompt="test",
            width=VIDEO_WIDTH,
            height=VIDEO_HEIGHT,
            fps=VIDEO_FPS,
            duration=VIDEO_DURATION,
            **kwargs,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("keyframe_name", ["first_frame", "last_frame"])
async def test_video_generation_node_rejects_keyframes_with_fast_h3(keyframe_name: str):
    node = VLLMOmniGenerateVideo()
    fast_h3 = {"url": "http://localhost:8000/v1", "model": "MiniMaxAI/MiniMax-H3"}
    keyframe = {keyframe_name: object()}

    validation_result = node.VALIDATE_INPUTS(
        url="http://ignored.invalid/v1",
        model="ignored-model",
        fast_h3=fast_h3,
        **keyframe,
    )

    assert isinstance(validation_result, str)
    assert "FastH3 Preview supports T2VA only" in validation_result

    with pytest.raises(ValueError, match="FastH3 Preview supports T2VA only"):
        await node.generate(
            url="http://ignored.invalid/v1",
            model="ignored-model",
            prompt="test",
            width=VIDEO_WIDTH,
            height=VIDEO_HEIGHT,
            fps=VIDEO_FPS,
            duration=VIDEO_DURATION,
            fast_h3=fast_h3,
            **keyframe,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keyframes",
    [
        {"first_frame": object()},
        {"last_frame": object()},
        {"first_frame": object(), "last_frame": object()},
    ],
)
async def test_video_generation_node_rejects_h3_keyframes_for_other_models(keyframes: dict):
    with pytest.raises(ValueError, match="supported only for MiniMax-H3; use frame"):
        await VLLMOmniGenerateVideo().generate(
            url="http://localhost:8000/v1",
            model="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            prompt="test",
            width=VIDEO_WIDTH,
            height=VIDEO_HEIGHT,
            fps=VIDEO_FPS,
            duration=VIDEO_DURATION,
            **keyframes,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case,deployment_model",
    [
        pytest.param(
            ServerCase(
                served_model="MiniMaxAI/MiniMax-H3",
                stage_list=["diffusion"],
                stage_configs=[{"stage_type": "diffusion", "final_output": True, "final_output_type": "video"}],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            "MiniMaxAI/MiniMax-H3",
            id="canonical_model_name",
        ),
        pytest.param(
            ServerCase(
                served_model="fasth3",
                stage_list=["diffusion"],
                stage_configs=[{"stage_type": "diffusion", "final_output": True, "final_output_type": "video"}],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            "fasth3",
            # A --served-model-name alias lookup_model_spec cannot resolve to H3. The
            # request must still be built by the H3 params builder, or it goes out
            # without the aspect_ratio (and task) a t2va request is refused without.
            id="served_model_alias",
        ),
    ],
    indirect=["server_case"],
)
@pytest.mark.parametrize(
    "sampling_case",
    [SamplingCase(kind=SamplingKind.VIDEO_FASTH3, sampling_params=DIFFUSION_VIDEO_SINGLE_SAMPLING_PARAMS)],
    indirect=True,
)
async def test_fast_h3_deployment_node(api_server: str, sampling_case: SamplingCase, deployment_model: str):
    deployment_node = VLLMOmniFastH3Deployment()
    (deployment,) = deployment_node.get_deployment(
        url=api_server,
        model=deployment_model,
    )

    result = await VLLMOmniGenerateVideo().generate(
        url="http://ignored.invalid/v1",
        model="ignored-model",
        prompt="A singer performs on a neon-lit stage.",
        negative_prompt="",
        width=VIDEO_WIDTH,
        height=VIDEO_HEIGHT,
        fps=VIDEO_FPS,
        duration=VIDEO_DURATION,
        sampling_params=sampling_case.sampling_params,
        model_params=H3_MODEL_PARAMS,
        fast_h3=deployment,
    )

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], VideoInput)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case,sampling_case,ref_mode",
    [
        pytest.param(
            ServerCase(
                served_model="MiniMaxAI/MiniMax-H3",
                stage_list=["diffusion"],
                stage_configs=[H3_STAGE_CONFIG],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            SamplingCase(kind=SamplingKind.VIDEO_REF2VA_IMAGE_AUDIO, sampling_params=None),
            "image_audio",
            id="ref2va-image-audio",
        ),
        pytest.param(
            ServerCase(
                served_model="MiniMaxAI/MiniMax-H3",
                stage_list=["diffusion"],
                stage_configs=[H3_STAGE_CONFIG],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            SamplingCase(kind=SamplingKind.VIDEO_REF2VA_LOCK_SOURCE, sampling_params=None),
            "image_audio_lock_source",
            id="ref2va-image-audio-lock-source",
        ),
        pytest.param(
            ServerCase(
                served_model="MiniMaxAI/MiniMax-H3",
                stage_list=["diffusion"],
                stage_configs=[H3_STAGE_CONFIG],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            SamplingCase(kind=SamplingKind.VIDEO_REF2VA_MULTI_VIDEO, sampling_params=None),
            "multi_video",
            id="ref2va-multi-video",
        ),
        pytest.param(
            ServerCase(
                served_model="MiniMaxAI/MiniMax-H3",
                stage_list=["diffusion"],
                stage_configs=[H3_STAGE_CONFIG],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            SamplingCase(kind=SamplingKind.VIDEO_REF2VA_MIXED, sampling_params=None),
            "mixed",
            id="ref2va-mixed-12-references",
        ),
    ],
    indirect=["server_case", "sampling_case"],
)
async def test_video_generation_node_minimax_h3_ref2va(
    api_server: str,
    sampling_case: SamplingCase,
    ref_mode: str,
):
    """MiniMax-H3 Ref2VA paths matching recipes/MiniMaxAI/MiniMax-H3.md."""
    node = VLLMOmniGenerateVideo()
    refs_node = VLLMOmniVideoReferences()

    model_params = H3_MODEL_PARAMS
    if ref_mode in ("image_audio", "image_audio_lock_source"):
        (references,) = refs_node.get_references(
            image_1=torch.zeros((1, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=torch.float32),
            audio_1={"waveform": torch.zeros((1, 1, 24000), dtype=torch.float32), "sample_rate": 24000},
        )
        prompt = (
            "A white cat with black mustache and eyebrow markings sits on a beige couch, "
            "lip-syncing precisely to the complete reference audio."
        )
        if ref_mode == "image_audio_lock_source":
            model_params = MiniMaxH3ModelSpecificParams({**H3_MODEL_PARAMS, "audio_mode": "lock_source"})
    elif ref_mode == "multi_video":
        (references,) = refs_node.get_references(
            video_1=VideoInput(b"subject-video"),  # type: ignore[reportAbstractUsage]
            video_2=VideoInput(b"background-video"),  # type: ignore[reportAbstractUsage]
        )
        prompt = (
            "Remove the green screen background of Video 1 and replace it with the fairytale environment from Video 2."
        )
    elif ref_mode == "mixed":
        inputs = {f"image_{i}": torch.full((1, VIDEO_HEIGHT, VIDEO_WIDTH, 3), i * 40 / 255) for i in range(1, 7)}
        inputs.update({f"video_{i}": VideoInput(f"video-{i}".encode()) for i in range(1, 4)})
        inputs.update(
            {
                f"audio_{i}": {"waveform": torch.zeros(1, 1, sample_rate), "sample_rate": sample_rate}
                for i, sample_rate in enumerate((24000, 32000, 48000), start=1)
            }
        )
        (references,) = refs_node.get_references(**inputs)
        prompt = "Combine the subjects from the images with the reference videos and audio clips."
    else:
        raise AssertionError(f"Unknown ref_mode: {ref_mode}")

    result = await node.generate(
        url=api_server,
        model="MiniMaxAI/MiniMax-H3",
        prompt=prompt,
        negative_prompt="",
        width=VIDEO_WIDTH,
        height=VIDEO_HEIGHT,
        fps=VIDEO_FPS,
        duration=VIDEO_DURATION,
        references=references,
        model_params=model_params,
    )

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], VideoInput)


def _build_music_tokenizer():
    # Checkpoint token IDs required by the API adapter's tokenizer validation.
    special_token_ids = {
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "<|audio_cfg|>": 151654,
        "<|audio_start|>": 151669,
        "<|audio_end|>": 151670,
        "<|caption_start|>": 151671,
        "<|caption_end|>": 151672,
        "<|lyrics_start|>": 151673,
        "<|lyrics_end|>": 151674,
    }

    def encode(prompt):
        assert prompt == (
            "<|im_start|><|caption_start|>Warm acoustic pop at 92 BPM"
            "<|caption_end|><|lyrics_start|>[start]\n[verse]\nThe morning light"
            "<|lyrics_end|><|im_end|><|audio_start|>"
        )
        return [101, 102, 103]

    return SimpleNamespace(encode=encode, convert_tokens_to_ids=special_token_ids.get)


@pytest.mark.parametrize("cot", ["off", "melody", "full"])
def test_yue2_params(cot: str) -> None:
    abc = "" if cot == "off" else "X:1\nK:C\nC D E F|"

    (params,) = VLLMOmniYuE2Params().get_params(cot=cot, abc=abc)

    expected = {"cot": cot}
    if abc:
        expected["abc"] = abc
    assert params == expected


@pytest.mark.parametrize(
    ("cot", "abc", "message"),
    [
        ("off", "X:1\nK:C\nC D E F|", "ABC requires cot=melody or full"),
        ("melody", "", "requires supplied ABC score text"),
        ("full", " ", "requires supplied ABC score text"),
    ],
)
def test_yue2_params_rejects_incompatible_abc(cot: str, abc: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        VLLMOmniYuE2Params().get_params(cot=cot, abc=abc)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case",
    [
        ServerCase(
            served_model="MiniMaxAI/MiniMax-Music3",
            stage_list=["llm", "llm"],
            stage_configs=[
                _make_stage_config("llm", model_stage="minimax_music3_ar"),
                _make_stage_config("llm", model_stage="minimax_music3_acoustic"),
            ],
            outputs=[_build_audio_speech_output()],
            supported_tasks=("speech",),
            tokenizer=_build_music_tokenizer(),
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "sampling_case",
    [SamplingCase(kind=SamplingKind.MUSIC_NONE, sampling_params=None)],
    indirect=True,
)
async def test_music_generation_node_minimax_music3(api_server: str, sampling_case: SamplingCase):
    result = await VLLMOmniGenerateMusic().generate(
        url=api_server,
        model="MiniMaxAI/MiniMax-Music3",
        lyrics="[Verse]\nThe morning light",
        instructions="Warm acoustic pop at 92 BPM",
        max_duration_seconds=60.5,
        seed=7,
        response_format="wav",
    )
    assert isinstance(result, tuple)
    assert len(result) == 1
    assert result[0]["sample_rate"] == 24000
    assert result[0]["waveform"].shape == (1, 1, 24000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case",
    [
        pytest.param(
            ServerCase(
                served_model="MiniMaxAI/MiniMax-H3",
                stage_list=["diffusion"],
                stage_configs=[H3_STAGE_CONFIG],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            id="minimax-h3",
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "sampling_case",
    [pytest.param(SamplingCase(kind=SamplingKind.VIDEO_NONE, sampling_params=None), id="latent-mask")],
    indirect=True,
)
async def test_video_generation_node_minimax_h3_latent_mask_editing(api_server: str, sampling_case: SamplingCase):
    """Latent-mask editing: the raw video/audio masks must be accepted by the real /v1/videos form parser."""
    mask_node = VLLMOmniLatentMaskEditing()
    (latent_edit,) = mask_node.get_latent_edit(
        source_video=VideoInput(b"mock-source-video"),
        video_mask=torch.zeros((VIDEO_HEIGHT, VIDEO_WIDTH), dtype=torch.float32),
        audio_mask=0.5,
    )

    node = VLLMOmniGenerateVideo()
    result = await node.generate(
        url=api_server,
        model="MiniMaxAI/MiniMax-H3",
        prompt="Restyle the clip.",
        negative_prompt="",
        width=VIDEO_WIDTH,
        height=VIDEO_HEIGHT,
        fps=VIDEO_FPS,
        duration=VIDEO_DURATION,
        model_params=H3_MODEL_PARAMS,
        latent_edit=latent_edit,
    )

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], VideoInput)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case",
    [
        pytest.param(
            ServerCase(
                served_model="MiniMaxAI/MiniMax-H3",
                stage_list=["diffusion"],
                stage_configs=[H3_STAGE_CONFIG],
                outputs=[_build_diffusion_video_output()],
                supported_tasks=("x2v",),
            ),
            id="minimax-h3",
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "sampling_case",
    [pytest.param(SamplingCase(kind=SamplingKind.VIDEO_TIMELINE_GUIDES, sampling_params=None), id="timeline-guides")],
    indirect=True,
)
async def test_video_generation_node_minimax_h3_timeline_guides(api_server: str, sampling_case: SamplingCase):
    """Chained Add Guide nodes reach the model in chain order through the real /v1/videos parser."""

    def audio(sample_rate: int) -> AudioInput:
        t = torch.arange(sample_rate // 10) / sample_rate
        return {"waveform": (0.5 * torch.sin(2 * torch.pi * 440 * t)).repeat(1, 2, 1), "sample_rate": sample_rate}

    guide = VLLMOmniMiniMaxH3Guide()
    (chain,) = guide.add_guide(frame_index=72, image=torch.full((1, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 0.2))
    (chain,) = guide.add_guide(
        frame_index=36,
        image=torch.full((1, VIDEO_HEIGHT, VIDEO_WIDTH, 3), 0.8),
        audio=audio(16000),
        timeline_guides=chain,
    )
    (chain,) = guide.add_guide(
        frame_index=-22,
        video=VideoInput(b"guide-clip"),  # type: ignore[reportAbstractUsage]
        audio=audio(24000),
        timeline_guides=chain,
    )
    (chain,) = guide.add_guide(frame_index=-1, audio=audio(48000), timeline_guides=chain)

    result = await VLLMOmniGenerateVideo().generate(
        url=api_server,
        model="MiniMaxAI/MiniMax-H3",
        prompt="Follow the timeline guides.",
        negative_prompt="",
        width=VIDEO_WIDTH,
        height=VIDEO_HEIGHT,
        fps=24,
        duration=5.167,
        first_frame=torch.zeros((1, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=torch.float32),
        model_params=H3_MODEL_PARAMS,
        timeline_guides=chain,
    )

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], VideoInput)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_case",
    [
        ServerCase(
            served_model="MiniMaxAI/MiniMax-H3",
            stage_list=["diffusion"],
            stage_configs=[
                {
                    "stage_type": "diffusion",
                    "final_output": True,
                    "final_output_type": "video",
                    "engine_args": {
                        "model_class_name": "MiniMaxH3Pipeline",
                        "controlnet_model_path": "/configured/control.safetensors",
                    },
                }
            ],
            outputs=[_build_diffusion_video_output()],
            supported_tasks=("x2v",),
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "sampling_case",
    [SamplingCase(kind=SamplingKind.VIDEO_H3_CONTROL, sampling_params=None)],
    indirect=True,
)
@pytest.mark.parametrize(
    "h3_control_case",
    [
        pytest.param(H3ControlCase(mode="pose", has_control_video=True, strength=0.75), id="pose"),
        pytest.param(
            H3ControlCase(mode="canny", has_control_video=True, mask_kind="static", strength=1.25),
            id="structure-static-mask-without-source",
        ),
        pytest.param(
            H3ControlCase(
                mode="depth",
                has_control_video=True,
                has_source_video=True,
                mask_kind="temporal",
                strength=0.5,
            ),
            id="structure-source-temporal-mask",
        ),
        pytest.param(
            H3ControlCase(mode="inpaint", has_control_video=True, mask_kind="static", strength=2.0),
            id="inpaint-optional-control",
        ),
        pytest.param(H3ControlCase(mode=None), id="legacy-no-control"),
    ],
    indirect=True,
)
async def test_video_generation_node_minimax_h3_control_route(
    api_server: str,
    h3_control_case: H3ControlCase,
    h3_control_paths: multiprocessing.Queue,
):
    """Exercise the production ComfyUI client through the real CTRL-01 route."""
    payload = _build_test_video_bytes()
    control = None
    if h3_control_case.mode is not None:
        kwargs: dict[str, Any] = {
            "control_type": h3_control_case.mode,
            "strength": h3_control_case.strength,
        }
        if h3_control_case.has_control_video:
            kwargs["control_video"] = _EncodedVideoInput(payload)
        if h3_control_case.has_source_video:
            kwargs["source_video"] = _EncodedVideoInput(payload)
        if h3_control_case.mask_kind == "static":
            kwargs["mask"] = torch.ones((VIDEO_HEIGHT, VIDEO_WIDTH), dtype=torch.float32)
        elif h3_control_case.mask_kind == "temporal":
            kwargs["mask_video"] = _EncodedVideoInput(payload)
        (control,) = VLLMOmniMiniMaxH3Control().get_control(**kwargs)

    fps = 24 if control is not None else VIDEO_FPS
    result = await VLLMOmniGenerateVideo().generate(
        url=api_server,
        model="MiniMaxAI/MiniMax-H3",
        prompt="Controlled scene.",
        negative_prompt="",
        width=VIDEO_WIDTH,
        height=VIDEO_HEIGHT,
        fps=fps,
        duration=VIDEO_NUM_FRAMES / fps,
        model_params=H3_MODEL_PARAMS,
        control=control,
    )

    assert isinstance(result, tuple)
    assert len(result) == 1
    assert isinstance(result[0], VideoInput)
    persisted_paths = h3_control_paths.get(timeout=5)
    assert all(not Path(path).exists() for path in persisted_paths)
