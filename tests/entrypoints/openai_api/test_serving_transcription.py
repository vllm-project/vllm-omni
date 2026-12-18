# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import logging
import wave
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import UploadFile
from httpx import ASGITransport, AsyncClient
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionRequest
from vllm.entrypoints.speech_to_text.transcription.serving import OpenAIServingTranscription
from vllm.exceptions import VLLMError
from vllm.model_executor.models.interfaces import StreamingTranscriptionPostProcessor
from vllm.sampling_params import RequestOutputKind, SamplingParams

from tests.helpers.serving_chat import make_text_omni_output, parse_sse_chunks
from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.serving_transcription import (
    OmniServingTranscription,
    _ChunkedTranscriptionPrompt,
    _TranscriptionEngineClient,
)
from vllm_omni.entrypoints.transcription import (
    SameModelTranscriber,
    TranscriptionSettings,
    TranscriptionStage,
    resolve_transcription_stage,
)
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni import Qwen2_5OmniForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.utils.audio_resample import StreamingAudioResampler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def transcription_logs(caplog, monkeypatch):
    logger = logging.getLogger(f"{__name__}.transcription")
    monkeypatch.setattr("vllm_omni.entrypoints.openai.serving_transcription.logger", logger)
    caplog.set_level(logging.INFO, logger=logger.name)
    return caplog


def _output(**kwargs):
    output = make_text_omni_output(**kwargs)
    output.stage_id = 0
    return output


@pytest.fixture
def transcriber(mocker):
    model_cls = mocker.Mock()
    model_cls.supported_languages = {"de": "German", "en": "English", "ja": "Japanese"}
    model_cls.no_space_languages = {"ja", "zh"}
    model_cls.validate_language.side_effect = lambda language: language
    model_cls.supports_explicit_language_detection = False
    model_cls.get_speech_to_text_config.return_value = SimpleNamespace(sample_rate=16000, max_audio_clip_s=30)
    model_cls.post_process_output.side_effect = lambda text, model_config: text
    renderer = SimpleNamespace(render_cmpl_async=mocker.AsyncMock(return_value=[{"prompt_token_ids": [1, 2]}]))
    engine = SimpleNamespace(
        renderer=renderer,
        default_sampling_params_list=[SamplingParams(temperature=0.8, stop=["conversation-stop"])],
    )
    stage = TranscriptionStage(0, SimpleNamespace(max_model_len=100), model_cls)
    return SameModelTranscriber(engine, stage, {"zenith", "other-served-alias"})


@pytest.fixture
def chunked_transcriber(transcriber, monkeypatch):
    # Small real waveforms exercise the splitter without model weights.
    transcriber.config.sample_rate = 100
    transcriber.config.max_audio_clip_s = 2
    transcriber.config.min_energy_split_window_size = None
    transcriber.stage.model_cls.get_generation_prompt.return_value = {"prompt": "recognize"}
    monkeypatch.setattr("vllm_omni.entrypoints.transcription.parse_model_prompt", lambda config, prompt: prompt)
    return transcriber


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt, dtype, level", [("pcm_f32le", "<f4", 0.5), ("pcm16", "<i2", 16384)])
async def test_committed_stereo_respects_format_rate_and_prefixes(transcriber, monkeypatch, fmt, dtype, level):
    async def generate(**request):
        assert request["request_id"] == "private"
        yield _output(request_id=request["request_id"], text="result", finish_reason="stop")

    transcriber.engine.generate = generate
    transcriber.stage.model_cls.get_generation_prompt.return_value = {"prompt": "recognize"}
    monkeypatch.setattr("vllm_omni.entrypoints.transcription.parse_model_prompt", lambda config, prompt: prompt)
    stereo = np.array([[0, level], [level, level], [0, -level]], dtype=dtype)
    parts = [
        {"audio": frames.tobytes(), "sample_rate_hz": 16000, "format": fmt, "channels": 2}
        for frames in (stereo[:2], stereo[2:])
    ]
    assert await transcriber.transcribe_committed(parts, {"model": "zenith"}, "private") == ("result", 3 / 16000)
    params = transcriber.stage.model_cls.get_generation_prompt.call_args.args[0]
    np.testing.assert_array_equal(params.audio, np.array([0.25, 0.5, -0.25], dtype=np.float32))
    assert params.stt_config.sample_rate == 16000


@pytest.mark.asyncio
@pytest.mark.parametrize("language,separator", [("de", " "), ("ja", "")])
async def test_long_pcm_transcription_is_sequential_complete_and_request_local(
    chunked_transcriber, language, separator
):
    transcriber = chunked_transcriber
    submitted = []
    closed = []

    async def generate(**kwargs):
        assert len(closed) == len(submitted)
        submitted.append(kwargs)
        try:
            yield _output(text=f"part{len(submitted)}", finish_reason="stop")
        finally:
            closed.append(kwargs["request_id"])

    transcriber.engine.generate = generate
    recording = np.arange(650, dtype="<i2").tobytes()
    settings = TranscriptionSettings(model="zenith", language=language, prompt="Qwen")
    text = await transcriber.transcribe_pcm(recording, 100, settings, "asr-parent")
    assert len(submitted) >= 4
    assert text == separator.join(f"part{i + 1}" for i in range(len(submitted)))
    assert len({request["request_id"] for request in submitted}) == len(submitted)
    assert all(request["request_id"].startswith("asr-parent-") for request in submitted)
    assert all(request["output_modalities"] == ["text"] for request in submitted)
    assert closed == [request["request_id"] for request in submitted]
    params = [call.args[0] for call in transcriber.stage.model_cls.get_generation_prompt.call_args_list]
    assert all(0 < param.audio.size <= 200 for param in params)
    assert all(param.language == language and param.request_prompt == "Qwen" for param in params)
    np.testing.assert_array_equal(
        np.concatenate([param.audio for param in params]), np.arange(650, dtype=np.float32) / 32768.0
    )
    assert transcriber.config.max_audio_clip_s == 2
    assert transcriber.config.min_energy_split_window_size is None


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["length", "abort", None])
async def test_later_incomplete_chunk_fails_without_returning_prefix(chunked_transcriber, finish_reason):
    transcriber = chunked_transcriber
    submitted = []

    async def generate(**kwargs):
        submitted.append(kwargs["request_id"])
        reason = "stop" if len(submitted) == 1 else finish_reason
        yield _output(text="recognized prefix", finish_reason=reason)

    transcriber.engine.generate = generate
    with pytest.raises(ValueError, match="Transcription"):
        await transcriber.transcribe_pcm(b"\x01\x00" * 650, 100, TranscriptionSettings(model="zenith"), "asr-parent")
    assert len(submitted) == 2


@pytest.mark.asyncio
async def test_cancelling_later_chunk_closes_it_and_never_starts_remaining_chunks(chunked_transcriber):
    transcriber = chunked_transcriber
    started = asyncio.Event()
    closed = []
    submitted = []

    async def generate(**kwargs):
        submitted.append(kwargs["request_id"])
        try:
            if len(submitted) == 2:
                started.set()
                await asyncio.Event().wait()
            yield _output(text="prefix", finish_reason="stop")
        finally:
            closed.append(kwargs["request_id"])

    transcriber.engine.generate = generate
    task = asyncio.create_task(
        transcriber.transcribe_pcm(b"\x01\x00" * 650, 100, TranscriptionSettings(model="zenith"), "asr-parent")
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(submitted) == 2
    assert closed == submitted


@pytest.mark.parametrize("silence_at_boundary", [False, True])
def test_split_recording_preserves_samples_and_trailing_clip(chunked_transcriber, silence_at_boundary):
    waveform = np.ones(451, dtype=np.float32)
    if silence_at_boundary:
        waveform[150:160] = 0
    chunks = chunked_transcriber._split_recording(waveform, 100)
    np.testing.assert_array_equal(np.concatenate(chunks), waveform)
    assert all(0 < chunk.size <= 200 for chunk in chunks)
    assert chunks[-1].size < 200
    assert all(np.shares_memory(chunk, waveform) for chunk in chunks)
    if silence_at_boundary:
        assert chunks[0].size == 150


def test_long_recording_resamples_once_before_boundary_search(transcriber, mocker):
    transcriber.config.sample_rate = 16000.0
    transcriber.config.max_audio_clip_s = 1
    waveform = np.sin(np.arange(24000 * 3 + 3, dtype=np.float32) / 10)
    expected = StreamingAudioResampler(24000, 16000).process(waveform, final=True)
    resampler = mocker.spy(StreamingAudioResampler, "process")
    chunks = transcriber._split_recording(waveform, 24000)
    resampler.assert_called_once()
    assert all(0 < chunk.size <= 16000 for chunk in chunks)
    np.testing.assert_array_equal(np.concatenate(chunks), expected)


@pytest.mark.asyncio
async def test_short_recording_does_not_invoke_splitter_or_change_request_id(chunked_transcriber, mocker):
    transcriber = chunked_transcriber
    split = mocker.spy(transcriber, "_split_recording")
    submitted = []

    async def generate(**request):
        submitted.append(request["request_id"])
        yield _output(request_id=request["request_id"], text="short", finish_reason="stop")

    transcriber.engine.generate = generate
    assert (
        await transcriber.transcribe_pcm(b"\x01\x00" * 200, 100, TranscriptionSettings(model="zenith"), "parent")
        == "short"
    )
    split.assert_not_called()
    assert submitted == ["parent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [False, True])
async def test_empty_chunk_is_only_omitted_for_digital_silence(chunked_transcriber, silent):
    transcriber = chunked_transcriber

    async def generate(**kwargs):
        yield _output(text="", finish_reason="stop")

    transcriber.engine.generate = generate
    recording = (b"\x00\x00" if silent else b"\x01\x00") * 450
    operation = transcriber.transcribe_pcm(recording, 100, TranscriptionSettings(model="zenith"), "parent")
    if silent:
        assert await operation == ""
    else:
        with pytest.raises(ValueError, match="non-silent chunk"):
            await operation


def test_encoded_decode_uses_global_limits_not_per_clip_limit(transcriber, mocker, monkeypatch):
    monkeypatch.setattr("vllm_omni.entrypoints.transcription.envs.VLLM_MAX_AUDIO_DECODE_DURATION_S", 120)
    monkeypatch.setattr("vllm_omni.entrypoints.transcription.envs.VLLM_MAX_AUDIO_DECODE_BYTES", 123456)
    decoded = np.ones(16000 * 40, dtype=np.float32)
    load = mocker.patch("vllm_omni.entrypoints.transcription.load_audio", return_value=(decoded, 16000))
    waveform, sample_rate = transcriber._prepare_encoded(b"encoded")
    assert waveform is decoded
    assert sample_rate == 16000
    assert load.call_args.kwargs == {"sr": 16000, "mono": True, "max_duration_s": 120, "max_decode_bytes": 123456}
    transcriber.max_file_bytes = 1
    with pytest.raises(ValueError, match="upload size"):
        transcriber._prepare_encoded(b"too large")
    assert load.call_count == 1


def _wav(samples, rate):
    recording = BytesIO()
    with wave.open(recording, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(b"\x01\x00" * samples)
    return recording.getvalue()


@pytest.mark.asyncio
async def test_http_encoded_recording_returns_one_complete_transcript(chunked_transcriber, mocker):
    transcriber = chunked_transcriber
    recording = _wav(450, 100)

    async def generate(**kwargs):
        yield _output(text="words", finish_reason="stop")

    transcriber.engine.generate = generate
    handler = object.__new__(OmniServingTranscription)
    handler.transcriber = transcriber
    handler.model_cls = transcriber.stage.model_cls
    handler.asr_config = transcriber.config
    handler._decode_and_chunk_speech_async = mocker.AsyncMock(side_effect=handler._decode_and_chunk_speech)
    request = TranscriptionRequest(file=UploadFile(BytesIO(recording), filename="audio.wav"), model="zenith")
    prompts, duration, offsets = await handler._preprocess_speech_to_text(request, recording, "upload")
    assert len(prompts) == 1
    assert duration == 4.5
    assert offsets == [0.0]
    adapter = _TranscriptionEngineClient(transcriber)
    results = [result async for result in adapter.generate(prompts[0], SamplingParams(), "upload")]
    count = transcriber.stage.model_cls.get_generation_prompt.call_count
    assert count >= 3
    assert len(results) == 1
    assert results[0].request_id == "upload"
    assert results[0].finished
    assert results[0].outputs[0].text == " ".join(["words"] * count)


@pytest.mark.asyncio
async def test_http_encoded_decode_failure_never_starts_inference(transcriber, mocker):
    failure = ValueError("malformed recording")
    mocker.patch("vllm_omni.entrypoints.transcription.load_audio", side_effect=failure)
    handler = object.__new__(OmniServingTranscription)
    handler.transcriber = transcriber
    handler.model_cls = transcriber.stage.model_cls
    handler._decode_and_chunk_speech_async = mocker.AsyncMock(side_effect=handler._decode_and_chunk_speech)
    transcriber.engine.generate = mocker.Mock()
    request = TranscriptionRequest(file=UploadFile(BytesIO(b"recording"), filename="audio.wav"), model="zenith")
    with pytest.raises(ValueError) as caught:
        await handler._preprocess_speech_to_text(request, b"recording", "upload")
    assert caught.value is failure
    transcriber.renderer.render_cmpl_async.assert_not_awaited()
    transcriber.engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_long", [False, True])
async def test_http_preprocessing_never_renders_an_oversized_recording(chunked_transcriber, mocker, is_long):
    transcriber = chunked_transcriber
    handler = object.__new__(OmniServingTranscription)
    handler.transcriber = transcriber
    handler.model_cls = transcriber.stage.model_cls
    handler.model_config = transcriber.stage.model_config
    handler.asr_config = transcriber.config
    handler.renderer = transcriber.renderer
    handler.task_type = "transcribe"
    waveform = np.ones(450 if is_long else 100, dtype=np.float32)
    handler._decode_and_chunk_speech_async = mocker.AsyncMock(return_value=([waveform], waveform.size / 100))
    request = TranscriptionRequest(
        file=UploadFile(BytesIO(b"recording"), filename="audio.wav"), model="zenith", language="de", prompt="Qwen"
    )
    prompts, duration, offsets = await handler._preprocess_speech_to_text(request, b"recording", "upload")
    assert len(prompts) == 1
    assert duration == waveform.size / 100
    assert offsets == [0.0]
    if is_long:
        assert isinstance(prompts[0], _ChunkedTranscriptionPrompt)
        assert prompts[0].settings.language == "de"
        assert prompts[0].settings.prompt == "Qwen"
        np.testing.assert_array_equal(np.concatenate(prompts[0].chunks), waveform)
        assert all(chunk.size <= 200 for chunk in prompts[0].chunks)
        assert dict(prompts[0]) == {"type": "token", "prompt_token_ids": []}
        handler.renderer.render_cmpl_async.assert_not_awaited()
        handler.model_cls.get_generation_prompt.assert_not_called()
    else:
        assert prompts == [{"prompt_token_ids": [1, 2]}]
        handler.renderer.render_cmpl_async.assert_awaited_once()
        assert handler.model_cls.get_generation_prompt.call_args.args[0].audio is waveform


@pytest.mark.asyncio
@pytest.mark.parametrize("output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY])
@pytest.mark.parametrize("fail_late", [False, True])
async def test_http_chunk_adapter_emits_one_complete_result_or_no_prefix(chunked_transcriber, output_kind, fail_late):
    transcriber = chunked_transcriber
    submitted = []
    lora = object()
    headers = {"traceparent": "test"}

    async def generate(**kwargs):
        submitted.append(kwargs)
        if fail_late and len(submitted) == 2:
            raise RuntimeError("later clip failed")
        yield _output(text="partial")
        yield _output(text=f"part{len(submitted)}", finish_reason="stop")

    transcriber.engine.generate = generate
    adapter = _TranscriptionEngineClient(transcriber)
    prompt = _ChunkedTranscriptionPrompt(
        transcriber._split_recording(np.ones(450, dtype=np.float32), 100),
        TranscriptionSettings(model="zenith"),
    )
    params = SamplingParams(max_tokens=50, temperature=0.2, output_kind=output_kind)
    results = []

    async def consume():
        async for result in adapter.generate(
            prompt, params, "upload", lora_request=lora, trace_headers=headers, data_parallel_rank=1
        ):
            results.append(result)

    if fail_late:
        with pytest.raises(RuntimeError, match="later clip failed"):
            await consume()
        assert results == []
        assert len(submitted) == 2
    else:
        await consume()
        assert len(results) == 1
        assert results[0].request_id == "upload"
        assert results[0].finished
        assert results[0].outputs[0].text == " ".join(f"part{i + 1}" for i in range(len(submitted)))
        assert results[0].outputs[0].finish_reason == "stop"
        assert len(results[0].prompt_token_ids) == 2 * len(submitted)
        assert len(results[0].outputs[0].token_ids) == 3 * len(submitted)
    assert all(request["lora_request"] is lora and request["trace_headers"] is headers for request in submitted)
    assert all(request["data_parallel_rank"] == 1 for request in submitted)
    assert all(request["sampling_params_list"][0].temperature == 0.2 for request in submitted)
    assert all(request["sampling_params_list"][0].max_tokens == 50 for request in submitted)
    assert all(request["sampling_params_list"][0].output_kind == RequestOutputKind.CUMULATIVE for request in submitted)
    assert params.output_kind == output_kind


def test_transcription_settings_resolve_only_served_aliases(transcriber):
    assert transcriber.validate_settings({"model": "zenith", "language": "de"}).language == "de"
    assert transcriber.validate_settings({"model": "other-served-alias"}).language is None
    with pytest.raises(ValueError, match="served base model"):
        transcriber.validate_settings({"model": "whisper-1"})
    with pytest.raises(ValueError, match="language"):
        transcriber.validate_settings({"model": "zenith", "language": "unknown"})
    with pytest.raises(ValueError, match="settings"):
        transcriber.validate_settings({"model": "zenith", "timestamps": True})


@pytest.mark.parametrize("stage_id", [0, 1])
def test_capability_uses_first_reachable_transcribing_text_stage(mocker, stage_id):
    configs = [SimpleNamespace(model_config=object()) for _ in range(stage_id + 1)]
    stages = [SimpleNamespace(is_comprehension=True, final_output=True, final_output_type="text") for _ in configs]
    native = Qwen3OmniMoeForConditionalGeneration
    generic = Qwen2_5OmniForConditionalGeneration
    resolve = mocker.patch("vllm.model_executor.model_loader.get_model_cls", return_value=generic)
    engine = SimpleNamespace(
        output_modalities=["text", "audio"],
        _compute_final_output_stage_ids=lambda modalities: list(range(len(configs))) if modalities == ["text"] else [],
        engine=SimpleNamespace(stage_configs=stages, stage_vllm_configs=configs),
    )
    assert resolve_transcription_stage(engine) is None
    resolve.return_value = native
    assert resolve_transcription_stage(engine) == TranscriptionStage(0, configs[0].model_config, native)
    config = configs[stage_id].model_config
    resolve.side_effect = lambda candidate: native if candidate is config else generic
    assert resolve_transcription_stage(engine) == TranscriptionStage(stage_id, config, native)
    stages[stage_id].is_comprehension = False
    assert resolve_transcription_stage(engine) is None
    stages[stage_id].is_comprehension = True
    stages[stage_id].final_output = False
    assert resolve_transcription_stage(engine) is None
    stages[stage_id].final_output = True
    stages[stage_id].final_output_type = "audio"
    assert resolve_transcription_stage(engine) is None
    stages[stage_id].final_output_type = "text"
    configs[stage_id] = None
    assert resolve_transcription_stage(engine) is None


def test_pcm_preparation_resamples_without_mutating_recording(transcriber):
    waveform = np.ones(24000, dtype=np.float32) * 0.25
    original = waveform.copy()
    settings = TranscriptionSettings(model="zenith", language="de", prompt="Qwen")
    transcriber._prepare_audio(waveform, 24000, settings)
    params = transcriber.stage.model_cls.get_generation_prompt.call_args.args[0]
    assert params.task_type == "transcribe"
    assert params.language == "de"
    assert params.request_prompt == "Qwen"
    assert params.audio.size == 16000
    np.testing.assert_array_equal(waveform, original)
    with pytest.raises(ValueError, match="duration limit"):
        transcriber._prepare_audio(np.zeros(24000 * 31), 24000, settings)


@pytest.mark.parametrize("session_only,modalities", [(True, ["text"]), (False, ["audio"])])
def test_unavailable_transcription_does_not_inspect_model_classes(session_only, modalities):
    engine = SimpleNamespace(session_only=session_only, output_modalities=modalities)
    assert resolve_transcription_stage(engine) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("rate,frames", [(0, 1), (100, 101), (400, 201)])
async def test_pcm_decode_limits_precede_model_preparation(transcriber, monkeypatch, rate, frames):
    monkeypatch.setattr("vllm_omni.entrypoints.transcription.envs.VLLM_MAX_AUDIO_DECODE_DURATION_S", 1)
    monkeypatch.setattr("vllm_omni.entrypoints.transcription.envs.VLLM_MAX_AUDIO_DECODE_BYTES", 800)
    with pytest.raises(ValueError, match="recording"):
        await transcriber.transcribe_pcm(b"AA" * frames, rate, TranscriptionSettings(model="zenith"), "asr")
    transcriber.stage.model_cls.get_generation_prompt.assert_not_called()


@pytest.mark.asyncio
async def test_rejected_recording_does_not_prime_sender_cache(transcriber, mocker):
    prompt = {"prompt": "recognize", "multi_modal_data": {"audio": np.ones(16, dtype=np.float32)}}
    mocker.patch("vllm_omni.entrypoints.transcription.parse_model_prompt", return_value=prompt)
    transcriber.renderer.render_cmpl_async.return_value = [{"prompt_token_ids": [1] * 100}]
    transcriber.engine.generate = mocker.Mock()
    with pytest.raises(ValueError, match="context window"):
        await transcriber.transcribe_prompt(prompt, "rejected")
    transcriber.renderer.render_cmpl_async.assert_awaited_once_with([prompt], skip_mm_cache=True)
    transcriber.engine.generate.assert_not_called()


@pytest.mark.asyncio
async def test_no_context_left_rejects_before_submission(transcriber, mocker):
    transcriber.engine.generate = mocker.Mock()
    prompt = {"prompt_token_ids": [1] * transcriber.stage.model_config.max_model_len}
    with pytest.raises(ValueError, match="context window"):
        await anext(transcriber.generate(prompt, SamplingParams(), "full"))
    transcriber.engine.generate.assert_not_called()


@pytest.mark.asyncio
async def test_transcription_cumulative_output_and_fresh_text_only_sampling(transcriber, monkeypatch):
    submitted = []

    async def generate(**kwargs):
        submitted.append(kwargs)
        yield _output(text="Wie")
        yield _output(text="Wie geht es dir?", finish_reason="stop")

    transcriber.engine.generate = generate
    monkeypatch.setattr("vllm_omni.entrypoints.transcription.parse_model_prompt", lambda config, prompt: prompt)
    assert await transcriber.transcribe_prompt({"prompt": "recognize"}, "asr-item") == "Wie geht es dir?"
    request = submitted[0]
    assert request["entry_stage_id"] == 0
    assert request["final_stage_id"] == 0
    assert request["output_modalities"] == ["text"]
    assert request["request_id"] == "asr-item"
    params = request["sampling_params_list"][0]
    assert params.temperature == 0
    assert params.stop == []
    assert params.max_tokens == 98
    assert params.output_kind == RequestOutputKind.CUMULATIVE
    assert transcriber.engine.default_sampling_params_list[0].stop == ["conversation-stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["length", "abort", None])
async def test_incomplete_recognition_is_not_success(transcriber, finish_reason):
    async def generate(**kwargs):
        yield _output(text="prefix", finish_reason=finish_reason)

    transcriber.engine.generate = generate
    with pytest.raises(ValueError, match="Transcription"):
        async for _ in transcriber.generate({"prompt_token_ids": [1]}, SamplingParams(), "asr-limit"):
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_id,error", [(1, None), (0, "engine failed")])
async def test_unexpected_stage_or_error_cannot_publish_text(transcriber, stage_id, error):
    async def generate(**kwargs):
        output = _output(text="wrong transcript", finish_reason="stop")
        output.stage_id = stage_id
        output.error = error
        yield output

    transcriber.engine.generate = generate
    with pytest.raises(RuntimeError, match="Unexpected transcription stage output"):
        await anext(transcriber.generate({"prompt_token_ids": [1]}, SamplingParams(), "asr"))


@pytest.mark.asyncio
async def test_http_cancellation_closes_engine_generator(transcriber):
    started = asyncio.Event()
    closed = asyncio.Event()

    async def generate(**kwargs):
        try:
            started.set()
            await asyncio.Event().wait()
            yield _output()
        finally:
            closed.set()

    async def consume():
        adapter = _TranscriptionEngineClient(transcriber)
        async for _ in adapter.generate({"prompt_token_ids": [1]}, SamplingParams(), "asr-cancel"):
            pass

    transcriber.engine.generate = generate
    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_format,model,stage_id,seconds,stream",
    [
        ("json", None, 0, 1, False),
        ("text", "alias", 1, 1, False),
        ("json", "alias", 1, 31, False),
        ("json", "alias", 0, 31, True),
    ],
)
async def test_http_upload_dispatches_to_registered_text_stage(
    mocker, response_format, model, stage_id, seconds, stream
):
    # The full engine CLI probes for a device even though this app uses fake inference.
    args = SimpleNamespace(
        disable_fastapi_docs=True,
        enable_offline_docs=False,
        root_path="",
        allowed_origins=[],
        allow_credentials=False,
        allowed_methods=["*"],
        allowed_headers=["*"],
        api_key=None,
        enable_request_id_headers=False,
        middleware=[],
        enable_tokenizer_info_endpoint=False,
        enable_force_include_usage=False,
    )
    root = logging.getLogger()
    levels = [(logger, logger.level) for logger in (root, *root.handlers)]
    try:
        app = api_server.build_openai_app(args, ("transcription",))
    finally:
        for logger, level in levels:
            logger.setLevel(level)

    # Resolve a class, never instantiate a checkpoint, tokenizer or processor.
    native = Qwen3OmniMoeForConditionalGeneration
    # A model can remove a language prefix before a tab. Applying it again to
    # the joined transcript would remove a genuine word before the next tab.
    clean = mocker.patch.object(native, "post_process_output", side_effect=lambda text, config: text.split("\t", 1)[1])
    if stream:
        # The request-local handler must use an identity processor for the
        # already cleaned aggregate, not run the model's prefix cleaner again.
        model_processor = mocker.Mock()
        mocker.patch.object(native, "get_streaming_post_processor_cls", return_value=model_processor)
        aggregate_processor = mocker.patch(
            "vllm_omni.entrypoints.openai.serving_transcription.StreamingTranscriptionPostProcessor",
            wraps=StreamingTranscriptionPostProcessor,
        )
    config = mocker.MagicMock(model="zenith", max_model_len=4096, is_encoder_decoder=False, multimodal_config=None)
    config.architectures = [native.__name__]
    config.registry.resolve_model_cls.return_value = (native, native.__name__)
    config.get_diff_sampling_param.return_value = {}
    mocker.patch(
        "vllm.model_executor.model_loader.utils.get_model_architecture", return_value=(native, native.__name__)
    )
    processor = SimpleNamespace(
        feature_extractor=SimpleNamespace(chunk_length=30, sampling_rate=16000),
        apply_chat_template=lambda messages, **kwargs: messages[0]["content"],
    )
    mocker.patch(
        "vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker.cached_processor_from_config",
        return_value=processor,
    )
    renderer = mocker.Mock()
    renderer.render_cmpl_async = mocker.AsyncMock(return_value=[{"type": "token", "prompt_token_ids": [1, 2]}])
    engine = mocker.MagicMock(
        errored=False, session_only=False, transcription_stage=TranscriptionStage(stage_id, config, native)
    )
    if stage_id == 0:
        engine.renderer = renderer
    else:
        engine.get_stage_renderer.return_value = renderer
    engine.is_tracing_enabled = mocker.AsyncMock(return_value=False)
    engine.default_sampling_params_list = [SamplingParams(), SamplingParams()]
    requests = []

    async def generate(**request):
        requests.append(request)
        output = _output(request_id=request["request_id"], text="de\trecognized\twords", finish_reason="stop")
        output.stage_id = stage_id
        yield output

    engine.generate = generate
    paths = [BaseModelPath(name=name, model_path="zenith") for name in ("zenith", "alias")]
    state = app.state
    state.args = args
    state.supported_tasks = ("transcription",)
    state.engine_client = engine
    state.enable_server_load_tracking = False
    state.openai_serving_models = OpenAIServingModels(engine, paths)
    api_server._init_transcription_services(engine, state, args, paths, request_logger=None)
    handler = state.openai_serving_transcription
    if stage_id == 0:
        engine.get_stage_renderer.assert_not_called()
    else:
        engine.get_stage_renderer.assert_called_once_with(stage_id)
    assert isinstance(handler, OmniServingTranscription)
    assert handler.transcriber is state.same_model_transcriber
    assert handler.model_config is config and handler.renderer is renderer
    assert state.openai_serving_translation is None
    form = {"language": "de", "prompt": "Names: Anna", "response_format": response_format}
    if stream:
        form["stream"] = "true"
    if model is not None:
        form["model"] = model
    files = {"file": ("audio.wav", _wav(16000 * seconds, 16000), "audio/wav")}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/audio/transcriptions", data=form, files=files)
    assert response.status_code == 200, response.text
    expected_clips = 2 if seconds > 30 else 1
    assert len(requests) == clean.call_count == expected_clips
    assert handler.model_cls is native
    expected_text = " ".join(["recognized\twords"] * expected_clips)
    if stream:
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.text.rstrip().endswith("data: [DONE]")
        (chunk,) = parse_sse_chunks(response.text.splitlines())
        assert chunk["object"] == "transcription.chunk"
        (choice,) = chunk["choices"]
        assert choice["delta"]["content"] == expected_text
        assert choice["finish_reason"] == "stop"
        aggregate_processor.assert_called_once_with()
        assert handler.streaming_post_processor_cls is model_processor
        model_processor.assert_not_called()
    else:
        # vLLM serializes both non-streaming formats as JSON, even for response_format="text".
        payload = response.json()
        assert payload["text"] == expected_text
        assert payload["usage"] == {"type": "duration", "seconds": seconds}
    assert all(call.kwargs["skip_mm_cache"] for call in renderer.render_cmpl_async.await_args_list)
    (parsed,) = renderer.render_cmpl_async.await_args.args[0]
    assert "Transcribe this audio into German. Names: Anna" in parsed["prompt"]
    recordings = [call.args[0][0]["multi_modal_data"]["audio"] for call in renderer.render_cmpl_async.await_args_list]
    assert all(rate == 16000 and samples.size <= 30 * rate for samples, rate in recordings)
    assert sum(samples.size for samples, _ in recordings) == 16000 * seconds
    for request in requests:
        assert request["entry_stage_id"] == request["final_stage_id"] == stage_id
        assert request["output_modalities"] == ["text"]
        assert request["prompt"]["prompt_token_ids"] == [1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"response_format": "verbose_json"},
        {"timestamp_granularities[]": ["word"]},
        {"to_language": "en"},
        {"hotwords": "Qwen"},
        {"model": "whisper-1"},
        {"language": "xx"},
        {"use_beam_search": True},
        {"vllm_xargs": {"extra": "unsupported"}},
    ],
)
async def test_http_rejects_unavailable_transcription_options(transcriber, mocker, options):
    handler = object.__new__(OmniServingTranscription)
    handler.transcriber = transcriber
    upstream = mocker.patch.object(OpenAIServingTranscription, "create_transcription")
    request = TranscriptionRequest(
        file=UploadFile(BytesIO(b"recording"), filename="audio.wav"), **{"model": "zenith", **options}
    )
    response = await handler.create_transcription(b"recording", request)
    assert response.error.code == 400
    assert response.error.message
    upstream.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
async def test_http_internal_failure_logs_once_and_preserves_response(
    transcriber, monkeypatch, transcription_logs, error_type
):
    handler = object.__new__(OmniServingTranscription)
    handler.transcriber = transcriber
    failure = error_type("recognition failed inside renderer")

    async def upstream(self, audio_data, request, raw_request):
        raw_request.state.request_metadata = SimpleNamespace(request_id="transcribe-http-id")
        raise failure

    monkeypatch.setattr(OpenAIServingTranscription, "create_transcription", upstream)
    raw_request = SimpleNamespace(state=SimpleNamespace())
    request = TranscriptionRequest(file=UploadFile(BytesIO(b"recording"), filename="audio.wav"), model="zenith")
    if error_type is ValueError:
        response = await handler.create_transcription(b"recording", request, raw_request)
        assert response.error.code == 400
        assert "Input transcription failed" in response.error.message
        assert str(failure) not in response.error.message
    else:
        with pytest.raises(error_type) as caught:
            await handler.create_transcription(b"recording", request, raw_request)
        assert caught.value is failure
    assert len(transcription_logs.records) == 1
    record = transcription_logs.records[0]
    assert record.levelno == logging.ERROR
    assert record.exc_info[1] is failure
    assert record.exc_info[2] is not None
    assert "HTTP ASR failed request_id=transcribe-http-id" in record.getMessage()
    assert "recognition failed inside renderer" in transcription_logs.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [VLLMError("upstream-owned"), asyncio.CancelledError()])
async def test_http_upstream_errors_and_cancellation_remain_unlogged(transcriber, mocker, transcription_logs, failure):
    handler = object.__new__(OmniServingTranscription)
    handler.transcriber = transcriber
    mocker.patch.object(OpenAIServingTranscription, "create_transcription", side_effect=failure)
    request = TranscriptionRequest(file=UploadFile(BytesIO(b"recording"), filename="audio.wav"), model="zenith")
    with pytest.raises(type(failure)) as caught:
        await handler.create_transcription(b"recording", request)
    assert caught.value is failure
    assert not transcription_logs.records


@pytest.mark.asyncio
async def test_http_adapter_preserves_sampling_and_clamps_to_context(transcriber):
    submitted = []

    async def generate(**kwargs):
        submitted.append(kwargs)
        yield _output(text="recognized", finish_reason="stop")

    transcriber.engine.generate = generate
    adapter = _TranscriptionEngineClient(transcriber)
    assert adapter.renderer is transcriber.engine.renderer
    params = SamplingParams(max_tokens=150, temperature=0.1)
    outputs = [output async for output in adapter.generate({"prompt_token_ids": [1]}, params, "http-asr")]
    assert outputs[0].outputs[0].text == "recognized"
    assert params.max_tokens == 150
    (effective,) = submitted[0]["sampling_params_list"]
    assert effective.max_tokens == 99
    assert effective.temperature == 0.1
