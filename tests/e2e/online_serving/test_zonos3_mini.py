# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import io
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

pytestmark = [pytest.mark.slow, pytest.mark.tts]

MODEL = "Zyphra/ZONOS3-Mini"
SERVER = OmniServerParams(model=MODEL, stage_config_path=get_deploy_config_path("zonos3.yaml"))


@pytest.mark.skipif(
    "config.getoption('--run-level') == 'core_model'",
    reason="core_model loads dummy weights, so the codec is not built",
)
@pytest.mark.parametrize("omni_server", [SERVER], indirect=True)
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_concurrent_speech_and_unsupported_requests(omni_server):
    url = f"http://{omni_server.host}:{omni_server.port}/v1/audio/speech"
    conditioning = [{}, {"voice": "rupert"}, {"speaker_embedding": [0.01] * 192}, {"voice": "imogen"}]
    prompts = (
        "Hello, welcome to the station.",
        "A gentle breeze drifted across the field.",
        "The clock struck eleven in the evening.",
        "Please keep the window open a little longer.",
    )

    def synthesize(index):
        response = httpx.post(
            url,
            json={
                "model": MODEL,
                "input": prompts[index],
                "seed": 11 + index,
                "response_format": "wav",
                **conditioning[index],
            },
            timeout=180,
        )
        response.raise_for_status()
        with wave.open(io.BytesIO(response.content)) as wav:
            assert wav.getframerate() == 44100
            assert wav.getnframes() > 4410
        return response.content

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(synthesize, range(4)))) == 4

    errors: list[tuple[dict[str, Any], str]] = [
        ({"max_new_tokens": 9}, "max_new_tokens must be at least 10"),
        ({"ref_audio": "https://example.test/voice.wav"}, "ref_audio"),
        ({"extra_params": {"reference_codes": [[1] * 10]}}, "reference-code"),
        ({"extra_params": {"steering": {}}}, "steering"),
        ({"extra_params": {"laci": True}}, "LACI"),
        ({"extra_params": {"cfg_scale": 2}}, "CFG"),
        ({"word_timestamps": True}, "timestamp"),
        ({"stream": True}, "stream"),
    ]
    for extra, message in errors:
        response = httpx.post(url, json={"model": MODEL, "input": prompts[0], **extra}, timeout=30)
        assert 400 <= response.status_code < 500
        assert message.lower() in response.text.lower()
