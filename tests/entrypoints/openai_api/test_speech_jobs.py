# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import io
import json
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from vllm_omni.entrypoints.openai import generation_jobs as jobs
from vllm_omni.entrypoints.openai import stores
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest, SpeechTokenUsage
from vllm_omni.entrypoints.openai.protocol.jobs import MediaJobResponse
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.entrypoints.openai.stores import AsyncDictStore
from vllm_omni.entrypoints.openai.tts_adapters import TTSGenerationError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def speech_handler(monkeypatch):
    handler = object.__new__(OmniOpenAIServingSpeech)
    handler._diffusion_mode = False
    handler._check_model = AsyncMock(return_value=None)
    handler._validate_speech_sample_rate = lambda request: None
    handler._log_request = lambda *args: None
    handler.forced_aligner_enabled = True
    monkeypatch.setattr(stores, "JOB_STORE", AsyncDictStore())
    return handler


@pytest.mark.asyncio
async def test_speech_job_retains_headers_and_tracks_retry(speech_handler):
    handler = speech_handler
    job = MediaJobResponse(id="speech-job", object="speech", model="test")
    await stores.JOB_STORE.upsert(job.id, job)
    seen = []

    async def generate(request, *, request_id, usage_out, collect, **kwargs):
        seen.append(request_id)
        assert (await stores.JOB_STORE.get(job.id)).engine_request_id == request_id
        if len(seen) == 1:
            raise TTSGenerationError("retry this generation", retryable=True)
        collect["audio_format"] = {"sample_rate": 24000, "channels": 1}
        collect["audio_duration_s"] = 1.5
        collect["word_timestamps"] = [{"word": "Hello", "start": 0.0, "end": 0.4}]
        usage_out.append(SpeechTokenUsage(input_tokens=2, output_tokens=4, total_tokens=6))
        return b"audio", "audio/wav"

    handler._generate_audio_bytes = generate
    response = await handler.create_speech(
        OpenAICreateSpeechRequest(input="Hello", word_timestamps=True), job_context=jobs.MediaJobContext(job.id)
    )
    assert response.body == b"audio"
    assert seen[0] == job.id
    assert seen[1] != seen[0]
    assert (await stores.JOB_STORE.get(job.id)).engine_request_id == seen[1]
    assert response.headers["x-audio-sample-rate"] == "24000"
    assert response.headers["x-audio-duration-seconds"] == "1.500"
    assert response.headers["x-vllm-omni-total-tokens"] == "6"
    assert json.loads(response.headers["x-word-timestamps"])[0]["word"] == "Hello"


@pytest.mark.asyncio
async def test_speech_job_propagates_cancellation(speech_handler):
    speech_handler._generate_audio_bytes = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await speech_handler.create_speech(
            OpenAICreateSpeechRequest(input="Hello"), job_context=jobs.MediaJobContext("speech-job")
        )


@pytest.mark.asyncio
async def test_synchronous_speech_uses_existing_generation_path(speech_handler):
    speech_handler._generate_audio_bytes = AsyncMock(return_value=(b"audio", "audio/wav"))
    response = await speech_handler.create_speech(OpenAICreateSpeechRequest(input="Hello"))
    assert response.body == b"audio"
    assert response.media_type == "audio/wav"


@pytest.mark.asyncio
async def test_diffusion_speech_job_uses_admission_event_and_existing_encoder(speech_handler):
    handler = speech_handler
    handler._diffusion_mode = True
    handler._diffusion_model_names = {"test"}
    handler._diffusion_model_name = "test"
    handler._audio_encode_speed = lambda request: 1.0
    defaults = [OmniDiffusionSamplingParams()]
    adapter = SimpleNamespace(
        normalize=lambda request: None,
        validate=lambda request: None,
        apply_sampling_overrides=lambda params, request, **kwargs: params,
        build=AsyncMock(return_value=SimpleNamespace(prompt={"prompt": "Hello"}, model_type="test")),
    )
    handler._get_tts_adapter = lambda: adapter
    job = MediaJobResponse(id="diffusion-speech", object="speech", model="test")
    await stores.JOB_STORE.upsert(job.id, job)

    async def generate(**kwargs):
        assert kwargs["request_id"] == job.id
        assert kwargs["sampling_params_list"][0].emit_request_lifecycle
        yield SimpleNamespace(custom_output={"_diffusion_request_lifecycle": "started"})
        assert (await stores.JOB_STORE.get(job.id)).status == "in_progress"
        yield SimpleNamespace(multimodal_output={"audio": np.zeros(2400, dtype=np.float32), "sr": 24000})

    handler._diffusion_engine = SimpleNamespace(default_sampling_params_list=defaults, generate=generate)
    response = await handler.create_speech(
        OpenAICreateSpeechRequest(input="Hello"), job_context=jobs.MediaJobContext(job.id)
    )
    assert response.status_code == 200
    assert not defaults[0].emit_request_lifecycle
    with wave.open(io.BytesIO(response.body)) as audio:
        assert audio.getframerate() == 24000
        assert audio.getnframes() == 2400
