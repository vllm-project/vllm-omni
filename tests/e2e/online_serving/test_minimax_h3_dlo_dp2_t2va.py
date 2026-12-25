# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniMax-H3 official-weight online-serving smoke tests."""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import shutil

import av
import numpy as np
import pytest
import requests
from vllm.platforms import current_platform

from tests.helpers.assertions import assert_video_valid
from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServer, OmniServerParams, OpenAIClientHandler

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MODEL = os.environ.get("VLLM_TEST_MINIMAX_H3_MODEL", "MiniMaxAI/MiniMax-H3")
DEFAULT_PROMPT = (
    "In a snowy blue-purple forest, a traveler walks past a sleeping giant; "
    "footsteps crunch in the snow while the creature softly breathes."
)
WIDTH = 1344
HEIGHT = 768
FPS = 24
NUM_INFERENCE_STEPS = 4
REQUEST_TIMEOUT_SECONDS = 1800
TWO_CARD_MARKS = hardware_marks(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=2)
MI300_FOUR_CARD_MARKS = hardware_marks(res={"rocm": "MI325"}, num_cards=4)
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")

SERVER_ARGS = [
    "--trust-remote-code",
    "--task-type",
    "fl2va",
    "--num-gpus",
    "2",
    "--tensor-parallel-size",
    "1",
    "--data-parallel-size",
    "2",
    "--request-batch-max-wait-ms",
    "500",
    "--usp",
    "1",
    "--ring",
    "1",
    "--text-encoder-tp-size",
    "1",
    "--vae-patch-parallel-size",
    "1",
    "--vae-parallel-mode",
    "tile",
    "--vae-use-tiling",
    "--diffusion-offload-config",
    json.dumps(
        {
            "mode": "layer",
            "components": ["dit", "text_encoder"],
            "layer_options": {
                "dit": {"weight_transfer": "allgather"},
                "text_encoder": {"weight_transfer": "rank-local"},
            },
        },
        separators=(",", ":"),
    ),
]

_DP2_SERVER = pytest.param(
    OmniServerParams(
        model=MODEL,
        server_args=SERVER_ARGS,
        env_dict={"VLLM_LOGGING_STREAM": "ext://sys.stderr", "VLLM_LOGGING_LEVEL": "INFO"},
        stage_init_timeout=1800,
        init_timeout=1800,
    ),
    id="minimax_h3_dlo_dp2_t2va",
    marks=TWO_CARD_MARKS,
)

ROCM_SERVER_ARGS = [
    "--trust-remote-code",
    "--task-type",
    "fl2va",
    "--num-gpus",
    "4",
    "--usp",
    "4",
    "--ring",
    "1",
    "--text-encoder-tp-size",
    "4",
    "--vae-patch-parallel-size",
    "4",
    "--vae-parallel-mode",
    "tile",
    "--vae-use-tiling",
    "--diffusion-attention-backend",
    "FLASH_ATTN",
]


def _assert_audio_stream_present(video: bytes) -> None:
    """Assert that the generated MP4 contains decodable audio samples."""
    with av.open(io.BytesIO(video)) as container:
        audio_streams = [stream for stream in container.streams if stream.type == "audio"]
        assert audio_streams, "MiniMax-H3 MP4 has no audio stream"
        audio_frame = next(container.decode(audio=0), None)
        assert audio_frame is not None and audio_frame.samples > 0, "MiniMax-H3 MP4 audio stream is empty"


def _run_t2va_request(
    client: OpenAIClientHandler,
    seed: int,
    *,
    prompt: str = DEFAULT_PROMPT,
    width: int = WIDTH,
    height: int = HEIGHT,
    num_inference_steps: int = NUM_INFERENCE_STEPS,
) -> bytes:
    """Submit one synchronous T2VA request and return its MP4 body."""
    request_data = {
        "model": MODEL,
        "prompt": prompt,
        "width": str(width),
        "height": str(height),
        "fps": str(FPS),
        "num_inference_steps": str(num_inference_steps),
        "flow_shift": "12",
        "seed": str(seed),
        "extra_params": json.dumps(
            {
                "task": "t2va",
                "duration": 4.0,
                "aspect_ratio": "16:9",
                "audio_flow_shift": 3.0,
                "video_encoder_backend": "ffmpeg",
            },
            separators=(",", ":"),
        ),
    }
    response = requests.post(
        f"{client.base_url.rstrip('/')}/v1/videos/sync",
        data=request_data,
        headers={"Accept": "video/mp4"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    assert response.headers.get("content-type", "").startswith("video/mp4")
    assert response.content, "MiniMax-H3 returned an empty video body"
    return response.content


@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.diffusion
@pytest.mark.parametrize("omni_server", [_DP2_SERVER], indirect=True)
def test_minimax_h3_dlo_dp2_t2va(omni_server: OmniServer, openai_client: OpenAIClientHandler) -> None:
    """Validate one complete DLO all-gather DP2 wave with two T2VA jobs."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(_run_t2va_request, openai_client, seed) for seed in (1101, 1102)]
        videos = [future.result() for future in futures]

    for video in videos:
        assert_video_valid(video, width=WIDTH, height=HEIGHT, fps=FPS)
        _assert_audio_stream_present(video)


@pytest.mark.full_model
@pytest.mark.diffusion
@pytest.mark.skipif(not current_platform.is_cuda(), reason="MiniMax-H3 DP2 request isolation requires CUDA")
@pytest.mark.parametrize("omni_server", [_DP2_SERVER], indirect=True)
def test_minimax_h3_dlo_dp2_t2va_request_isolation(omni_server: OmniServer, openai_client: OpenAIClientHandler) -> None:
    """Each concurrent video should resemble its own isolated prompt in either submission order."""
    prompts = {
        "A": "A red sailboat crosses a calm sea under the bright blue sky.",
        "B": "A white rabbit hops across a snowy clearing in a pine forest.",
    }
    width, height = 512, 288

    def request_rgb(label: str) -> np.ndarray:
        video = _run_t2va_request(
            openai_client, seed=11598, prompt=prompts[label], width=width, height=height, num_inference_steps=2
        )
        _assert_audio_stream_present(video)
        with av.open(io.BytesIO(video)) as container:
            stream = container.streams.video[0]
            assert (stream.width, stream.height, stream.average_rate) == (width, height, FPS)
            frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        assert frames, f"No video frames for prompt {label}"
        return np.stack(frames, dtype=np.int16)

    controls = {label: request_rgb(label) for label in prompts}
    assert not np.array_equal(controls["A"], controls["B"]), "Isolated prompts produced identical videos"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        for order in ("AB", "BA"):
            with omni_server.capture_stderr_evidence(("waiting=2 max_batch=2",)) as admission:
                videos = list(executor.map(request_rgb, order))
                assert admission.wait(), f"{order} did not reach DP2 admission together"
            for label, other, rgb in zip(order, reversed(order), videos, strict=True):
                assert rgb.shape == controls[label].shape == controls[other].shape
                own_error = np.abs(rgb - controls[label]).mean()
                other_error = np.abs(rgb - controls[other]).mean()
                assert own_error < other_error, f"{order} prompt {label}: RGB MAE {own_error=} {other_error=}"


@pytest.mark.full_model
@pytest.mark.diffusion
@pytest.mark.parametrize(
    "omni_server",
    [
        pytest.param(
            OmniServerParams(
                model=MODEL,
                server_args=ROCM_SERVER_ARGS,
                stage_init_timeout=1800,
                init_timeout=1800,
            ),
            id="minimax_h3_rocm_t2va",
            marks=MI300_FOUR_CARD_MARKS,
        )
    ],
    indirect=True,
)
def test_minimax_h3_rocm_t2va(omni_server: OmniServer, openai_client: OpenAIClientHandler) -> None:
    """Validate one no-offload ROCm T2VA request with the official checkpoint."""
    video = _run_t2va_request(openai_client, 1101)
    assert_video_valid(video, width=WIDTH, height=HEIGHT, fps=FPS)
    _assert_audio_stream_present(video)
