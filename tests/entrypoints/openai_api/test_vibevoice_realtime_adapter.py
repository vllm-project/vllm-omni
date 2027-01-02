# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.vibevoice_realtime import VibeVoiceRealtimeAdapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def request(**overrides):
    values = {
        "input": "Hello from VibeVoice realtime.",
        "stream": False,
        "ref_audio": None,
        "voice": None,
        "max_new_tokens": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_validate_and_build_cached_voice_request():
    adapter = VibeVoiceRealtimeAdapter(SpeechServingContext(server=SimpleNamespace()))

    assert adapter.validate(request()) is None
    prepared = asyncio.run(adapter.build(request(max_new_tokens=24), [], False))
    additional = prepared.prompt["additional_information"]
    assert additional == {
        "text": ["Hello from VibeVoice realtime."],
        "voice": "en-Carter_man",
        "max_new_tokens": 24,
    }
    assert prepared.output_policy.accumulate_nonstreaming


@pytest.mark.parametrize("overrides", [{"stream": True}, {"ref_audio": "reference.wav"}])
def test_validate_rejects_unsupported_inputs(overrides):
    adapter = VibeVoiceRealtimeAdapter(SpeechServingContext(server=SimpleNamespace()))

    assert adapter.validate(request(**overrides)) is not None
