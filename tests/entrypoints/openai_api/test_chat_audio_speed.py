# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("diffusion", [False, True])
@pytest.mark.parametrize("speed", [False, True, 0, 0.249, 4.001, float("nan"), float("inf"), "2"])
def test_invalid_audio_speed_rejected_before_generation(speed, diffusion):
    chat = object.__new__(OmniOpenAIServingChat)
    chat._diffusion_mode = diffusion
    request = SimpleNamespace(audio={"speed": speed})

    response = asyncio.run(chat._create_chat_completion(request))

    assert response.error.code == 400
    assert "audio.speed" in response.error.message


@pytest.mark.parametrize(
    "audio, expected", [(None, 1.0), ({}, 1.0), ({"speed": 0.25}, 0.25), (SimpleNamespace(speed=4), 4.0)]
)
def test_audio_speed_defaults_and_bounds(audio, expected):
    assert OmniOpenAIServingChat._resolve_audio_speed(SimpleNamespace(audio=audio)) == expected
