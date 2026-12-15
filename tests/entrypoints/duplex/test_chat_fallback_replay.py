# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import struct

import pytest

from vllm_omni.engine.duplex.fallback import FALLBACK_AUDIO_PAYLOAD_KEY, DuplexFallbackRequest
from vllm_omni.entrypoints.duplex.chat_fallback import build_chat_request

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MARKER = {"type": "audio_url", "audio_url": {"url": "native-duplex:input-audio"}}


def _request(history):
    return DuplexFallbackRequest(
        session_id="test",
        request_id="request",
        response_id="response",
        epoch=0,
        history=tuple(history),
        response_config={"initial_user_text": "seed", "instructions": "instructions"},
        input_payload=None,
        policy_messages=({"role": "system", "content": "policy"},),
    )


def test_seed_survives_oldest_audio_turn_pruning():
    history = []
    for i in range(5):
        audio = base64.b64encode(struct.pack("<f", i / 8)).decode()
        payload = {"audio": audio, "sample_rate_hz": 16000}
        history.append({"role": "user", "content": [_MARKER], FALLBACK_AUDIO_PAYLOAD_KEY: payload})
        history.append({"role": "assistant", "content": f"answer {i}"})

    messages = build_chat_request(_request(history), model="qwen").messages
    assert [m["content"] for m in messages[:3]] == ["policy", "instructions", "seed"]
    assert [m["content"] for m in messages[4::2]] == [f"answer {i}" for i in range(1, 5)]
    assert len({m["content"][0]["audio_url"]["url"] for m in messages[3::2]}) == 4


def test_bare_audio_markers_do_not_reach_chat_or_remove_neighboring_text():
    text = {"type": "text", "text": "follow-up"}
    request = _request([{"role": "user", "content": [_MARKER]}, {"role": "user", "content": [_MARKER, text]}])
    messages = build_chat_request(request, model="qwen").messages
    assert [m["content"] for m in messages] == ["policy", "instructions", "seed", [text]]
