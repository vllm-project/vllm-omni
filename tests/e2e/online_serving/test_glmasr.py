# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Upload speech through the real GLM-ASR transcription handler."""

import wave
from io import BytesIO

import pytest
import requests

from tests.helpers.mark import hardware_marks
from tests.helpers.media import get_asset_path
from tests.helpers.runtime import OmniServerParams

pytestmark = [pytest.mark.omni, pytest.mark.full_model, pytest.mark.slow]


@pytest.mark.parametrize(
    "omni_server",
    [
        pytest.param(
            OmniServerParams(model="zai-org/GLM-ASR-Nano-2512"),
            marks=hardware_marks(res={"cuda": "L4"}, num_cards=1),
            id="l4",
        ),
        pytest.param(
            OmniServerParams(model="zai-org/GLM-ASR-Nano-2512"),
            marks=hardware_marks(res={"cuda": "H100"}, num_cards=1),
            id="h100",
        ),
    ],
    indirect=True,
)
def test_glmasr_file_transcription(omni_server, openai_client):
    base_url = openai_client.base_url.rstrip("/")
    url = f"{base_url}/v1/audio/transcriptions"
    form = {"model": omni_server.model, "response_format": "json", "temperature": "0"}

    translation = requests.post(
        f"{base_url}/v1/audio/translations",
        data=form,
        files={"file": ("sample.wav", b"invalid", "audio/wav")},
        timeout=60,
    )
    assert translation.status_code == 400 and "/v1/audio/transcriptions" in translation.json()["error"]["message"]

    invalid = requests.post(url, data=form, files={"file": ("invalid.wav", b"invalid", "audio/wav")}, timeout=60)
    assert 400 <= invalid.status_code < 500, invalid.text

    short_clip = BytesIO()
    with wave.open(short_clip, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00")
    short = requests.post(url, data=form, files={"file": ("short.wav", short_clip.getvalue(), "audio/wav")}, timeout=60)
    assert short.status_code == 400 and "Audio is too short" in short.json()["error"]["message"], short.text

    with get_asset_path("glm_tts/jiayan_zh.wav").open("rb") as audio:
        result = requests.post(url, data=form, files={"file": ("sample.wav", audio, "audio/wav")}, timeout=180)
    assert result.status_code == 200, result.text
    assert result.json()["text"].count("吵架") == 1
