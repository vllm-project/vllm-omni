# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from vllm_omni.entrypoints.openai.protocol.audio import (
    OpenAICreateSpeechRequest,
    StreamingSpeechSessionConfig,
)
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.entrypoints.openai.video.generation.helpers import _parse_video_form

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_NON_FINITE_VALUES = [math.inf, -math.inf, math.nan]


@pytest.mark.parametrize("bad_value", _NON_FINITE_VALUES)
def test_speech_request_rejects_non_finite_duration_seconds(bad_value: float) -> None:
    with pytest.raises(ValidationError):
        OpenAICreateSpeechRequest(input="hello", duration_seconds=bad_value)


def test_speech_request_accepts_valid_and_default_duration_seconds() -> None:
    assert OpenAICreateSpeechRequest(input="hello").duration_seconds is None
    assert OpenAICreateSpeechRequest(input="hello", duration_seconds=0.0).duration_seconds == 0.0
    assert OpenAICreateSpeechRequest(input="hello", duration_seconds=2.5).duration_seconds == 2.5


@pytest.mark.parametrize("bad_value", _NON_FINITE_VALUES)
def test_speech_session_config_rejects_non_finite_duration_seconds(bad_value: float) -> None:
    with pytest.raises(ValidationError):
        StreamingSpeechSessionConfig(duration_seconds=bad_value)


def test_speech_session_config_accepts_valid_and_default_duration_seconds() -> None:
    assert StreamingSpeechSessionConfig().duration_seconds is None
    assert StreamingSpeechSessionConfig(duration_seconds=0.0).duration_seconds == 0.0
    assert StreamingSpeechSessionConfig(duration_seconds=2.5).duration_seconds == 2.5


@pytest.mark.parametrize(
    "field_name",
    [
        "start_time_seconds",
        "guidance_scale",
        "guidance_scale_2",
        "boundary_ratio",
        "true_cfg_scale",
        "sound_duration",
        "frame_interpolation_scale",
    ],
)
@pytest.mark.parametrize("bad_value", _NON_FINITE_VALUES)
def test_video_request_rejects_non_finite_float_fields(field_name: str, bad_value: float) -> None:
    with pytest.raises(ValidationError):
        VideoGenerationRequest(prompt="a cat", **{field_name: bad_value})


def test_video_request_accepts_valid_and_default_float_fields() -> None:
    default_req = VideoGenerationRequest(prompt="a cat")
    assert default_req.start_time_seconds is None
    assert default_req.sound_duration is None
    assert default_req.frame_interpolation_scale == 1.0

    custom_req = VideoGenerationRequest(
        prompt="a cat",
        start_time_seconds=0.0,
        sound_duration=3.5,
        frame_interpolation_scale=0.5,
    )
    assert custom_req.start_time_seconds == 0.0
    assert custom_req.sound_duration == 3.5
    assert custom_req.frame_interpolation_scale == 0.5


@pytest.mark.parametrize(
    "field_name",
    [
        "start_time_seconds",
        "guidance_scale",
        "guidance_scale_2",
        "boundary_ratio",
        "true_cfg_scale",
        "sound_duration",
        "frame_interpolation_scale",
    ],
)
@pytest.mark.parametrize("bad_value", ["inf", "-inf", "nan"])
def test_parse_video_form_rejects_non_finite_float_fields(field_name: str, bad_value: str) -> None:
    app = FastAPI()

    @app.post("/v1/videos")
    async def create_video(_parsed=Depends(_parse_video_form)):
        return {"ok": True}

    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/v1/videos", data={"prompt": "a cat", field_name: bad_value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field_name]
