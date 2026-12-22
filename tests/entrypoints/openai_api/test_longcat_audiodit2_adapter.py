# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.longcat_audiodit2 import LongCatAudioDiT2Adapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REFERENCE = "data:audio/wav;base64,UklGRg=="


@pytest.fixture
def adapter() -> LongCatAudioDiT2Adapter:
    server = Mock(spec=["_validate_ref_audio_format", "_resolve_ref_audio_array"])
    server._validate_ref_audio_format.return_value = None
    server._resolve_ref_audio_array = AsyncMock()
    return LongCatAudioDiT2Adapter(SpeechServingContext(server=server, engine_client=Mock()))


@pytest.mark.parametrize(
    ("fields", "key"),
    [
        ({"speaker_embedding": [0.2, 0.8]}, "speaker_embedding"),
        ({"extra_params": {"num_inference_steps": 4}}, "num_inference_steps"),
        ({"extra_params": {"guidance_scale": 0.0}}, "guidance_scale"),
    ],
)
def test_unsupported_controls_are_rejected(adapter: LongCatAudioDiT2Adapter, fields: dict, key: str) -> None:
    error = adapter.validate(OpenAICreateSpeechRequest(input="Hello", **fields))
    assert error is not None and key in error


def test_zero_seed_is_allowed(adapter: LongCatAudioDiT2Adapter) -> None:
    assert adapter.validate(OpenAICreateSpeechRequest(input="Hello", extra_params={"seed": 0})) is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"input": " "}, "Input text cannot be empty"),
        ({"voice": "alloy"}, "Use voice='default' or supply reference audio and its transcript"),
        ({"ref_audio": REFERENCE}, "Provide both ref_audio and ref_text for voice cloning"),
        ({"ref_text": "Reference"}, "Provide both ref_audio and ref_text for voice cloning"),
    ],
)
def test_invalid_request_is_rejected(adapter: LongCatAudioDiT2Adapter, fields: dict[str, str], message: str) -> None:
    request = OpenAICreateSpeechRequest(**{"input": "Hello", **fields})
    assert adapter.validate(request) == message
    adapter.ctx.server._validate_ref_audio_format.assert_not_called()


def test_build_passes_paired_reference_and_sample_rate(adapter: LongCatAudioDiT2Adapter) -> None:
    request = OpenAICreateSpeechRequest(input="Hello", voice="default", ref_audio=REFERENCE, ref_text="Reference")
    samples = np.arange(8, dtype=np.float64)[::2]
    adapter.ctx.server._resolve_ref_audio_array.return_value = (samples, 16000, None)

    assert adapter.validate(request) is None
    adapter.ctx.server._validate_ref_audio_format.assert_called_once_with(REFERENCE)

    prepared = asyncio.run(adapter.build(request, [], True))
    adapter.ctx.server._resolve_ref_audio_array.assert_awaited_once_with(REFERENCE)
    assert prepared.prompt["input"] == "Hello"
    assert prepared.prompt["ref_text"] == "Reference"
    reference, sample_rate = prepared.prompt["ref_audio"]
    assert sample_rate == 16000
    assert reference.dtype == np.float32 and reference.flags.c_contiguous
    np.testing.assert_array_equal(reference, samples)
