# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import io
import json
import os
import wave
from pathlib import Path

import pytest
import requests

from tests.helpers.mark import hardware_test
from tests.helpers.media import generate_synthetic_audio
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

MODEL = os.environ.get("STEP_AUDIO_R11_MODEL_PATH", "stepfun-ai/Step-Audio-R1.1")
CHAT_TEMPLATE = Path(__file__).resolve().parents[3] / "vllm_omni/transformers_utils/chat_templates/step_audio2.jinja"


@pytest.mark.advanced_model
@pytest.mark.slow
@pytest.mark.tts
@hardware_test(res={"cuda": "B200"}, num_cards=1)
@pytest.mark.parametrize(
    "omni_server",
    [
        OmniServerParams(
            model=MODEL,
            stage_config_path=get_deploy_config_path("step_audio_r11.yaml"),
            server_args=["--trust-remote-code", "--chat-template", str(CHAT_TEMPLATE)],
        )
    ],
    indirect=True,
)
def test_single_turn_streams_audio_after_disconnect(omni_server):
    audio = generate_synthetic_audio(
        5, 1, 16000, phrase_text="The weather is clear today. I would like to take a walk by the river before lunch."
    )["base64"]
    payload = {
        "model": omni_server.model,
        "messages": [
            {"role": "system", "content": "Listen to the caller and repeat the sentence in English."},
            {
                "role": "user",
                "content": [{"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio}"}}],
            },
            {"role": "assistant", "content": "<tts_start>"},
        ],
        "modalities": ["audio"],
        "audio": {"format": "wav", "voice": "default"},
        "continue_final_message": True,
        "add_generation_prompt": False,
        "stream": True,
        "sampling_params_list": [
            {"temperature": 0, "max_tokens": 256, "detokenize": True, "stop_token_ids": [151665, 151694]},
            {"temperature": 0, "max_tokens": 1, "detokenize": False},
        ],
    }
    url = f"http://{omni_server.host}:{omni_server.port}/v1/chat/completions"

    def stream_audio(*, disconnect=False):
        chunks = []
        finish_reasons: list[str] = []
        done = False
        with requests.post(url, json=payload, stream=True, timeout=180) as response:
            response.raise_for_status()
            assert "text/event-stream" in response.headers["content-type"]
            for line in response.iter_lines():
                if not line.startswith(b"data:"):
                    continue
                data = line.removeprefix(b"data:").strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                assert "error" not in event, event
                for choice in event["choices"]:
                    encoded = choice["delta"].get("content")
                    if event.get("modality") == "audio" and encoded:
                        with wave.open(io.BytesIO(base64.b64decode(encoded))) as wav:
                            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
                            if wav.getnframes():
                                assert not finish_reasons
                                if disconnect:
                                    assert choice.get("finish_reason") is None
                                    return []
                                chunks.append(wav.readframes(wav.getnframes()))
                    if choice.get("finish_reason"):
                        finish_reasons.append(choice["finish_reason"])
        assert not disconnect, "Disconnect must occur before the stream ends"
        assert len(chunks) >= 2 and any(any(chunk) for chunk in chunks)
        assert finish_reasons == ["stop"] and done
        return [len(chunk) for chunk in chunks]

    before = stream_audio()
    stream_audio(disconnect=True)
    assert stream_audio() == before
