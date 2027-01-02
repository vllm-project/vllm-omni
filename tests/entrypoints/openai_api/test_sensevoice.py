# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import io
import threading
import wave
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import Request, UploadFile
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.speech_to_text.transcription.protocol import TranscriptionRequest, TranscriptionResponse

from vllm_omni.entrypoints.openai.serving_sensevoice import SenseVoiceServing

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


def _wav(samples: int = 1600, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(bytes(2 * samples))
    return buf.getvalue()


@pytest.fixture
def serving():
    handler = SenseVoiceServing(Mock(), ["sensevoice"], max_batch_size=2)
    try:
        yield handler
    finally:
        handler.shutdown()


async def _submit(serving, data: bytes, model: str = "sensevoice", **options):
    request = TranscriptionRequest(file=UploadFile(io.BytesIO(data), filename="audio.wav"), model=model, **options)
    return await serving.create_transcription(data, request, Request({"type": "http"}))


@pytest.mark.parametrize(
    ("data", "options", "status"),
    [
        (_wav(), {"model": "other"}, 404),
        (_wav(), {"language": "fr"}, 400),
        (_wav(rate=16001), {}, 400),
        (_wav(), {"prompt": "hello"}, 400),
        (_wav(), {"max_completion_tokens": 1}, 400),
        (_wav(), {"stream": True}, 400),
        (_wav(), {"response_format": "text"}, 400),
        (b"invalid audio", {}, 400),
    ],
)
async def test_invalid_request_never_reaches_model(serving, data, options, status):
    response = await _submit(serving, data, **options)
    assert isinstance(response, ErrorResponse)
    assert response.error.code == status
    serving.model.transcribe_batch.assert_not_called()


async def test_cancelled_decodes_keep_capacity_until_workers_finish(serving, monkeypatch):
    serving.max_batch_size = 1
    loop = asyncio.get_running_loop()
    started: asyncio.Queue[None] = asyncio.Queue()
    release = threading.Event()

    def decode(data, language):
        if data == b"slow":
            loop.call_soon_threadsafe(started.put_nowait, None)
            assert release.wait(timeout=10)
        return np.zeros(1600, dtype=np.float32)

    async def wait_idle():
        while serving._active:
            await asyncio.sleep(0)

    monkeypatch.setattr("vllm_omni.entrypoints.openai.serving_sensevoice._decode", decode)
    serving.model.transcribe_batch.return_value = ["ok"]
    clients = [asyncio.create_task(_submit(serving, b"slow")) for _ in range(4)]
    try:
        for _ in clients:
            await asyncio.wait_for(started.get(), timeout=5)
        for client in clients:
            client.cancel()
        for client in clients:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(client, timeout=1)
        busy = await _submit(serving, b"fast")
        assert isinstance(busy, ErrorResponse) and busy.error.code == 503
    finally:
        release.set()
    await asyncio.wait_for(wait_idle(), timeout=5)
    assert (await _submit(serving, b"fast")).text == "ok"
    serving.model.transcribe_batch.assert_called_once()
    assert serving._active == 0


async def test_cancelled_inference_holds_slot_until_batch_returns(serving):
    serving.max_batch_size = 1
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def transcribe(audio, languages):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=10)
        return ["ok"]

    async def wait_for_queue():
        while len(serving._pending) < 3:
            await asyncio.sleep(0)

    serving.model.transcribe_batch.side_effect = transcribe
    first = asyncio.create_task(_submit(serving, _wav()))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, timeout=1)
        queued = [asyncio.create_task(_submit(serving, _wav())) for _ in range(3)]
        await asyncio.wait_for(wait_for_queue(), timeout=5)
        busy = await asyncio.wait_for(_submit(serving, _wav()), timeout=1)
        assert isinstance(busy, ErrorResponse) and busy.error.code == 503
    finally:
        release.set()
    assert all(result.text == "ok" for result in await asyncio.gather(*queued))
    assert (await _submit(serving, _wav())).text == "ok"
    assert serving._active == 0


async def test_overlapping_requests_keep_audio_and_language_paired_after_cancellation(serving):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def transcribe(audio: list[np.ndarray], languages: list[str | None]) -> list[str]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=10)
        return [f"{lang}-{row.size}" for row, lang in zip(audio, languages, strict=True)]

    async def wait_for_queue():
        while len(serving._pending) < 3:
            await asyncio.sleep(0)

    serving.model.transcribe_batch.side_effect = transcribe
    first = asyncio.create_task(_submit(serving, _wav()))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        en = asyncio.create_task(_submit(serving, _wav(3200), language="en"))
        cancelled = asyncio.create_task(_submit(serving, _wav(4800), language="ja"))
        zh = asyncio.create_task(_submit(serving, _wav(17000), language="zh"))
        await asyncio.wait_for(wait_for_queue(), timeout=5)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
    finally:
        release.set()

    results = await asyncio.wait_for(asyncio.gather(first, en, zh), timeout=5)
    assert all(isinstance(result, TranscriptionResponse) for result in results)
    assert [result.text for result in results] == ["None-1600", "en-3200", "zh-17000"]
    assert [result.usage.seconds for result in results] == [1, 1, 2]
    assert [len(call.args[0]) for call in serving.model.transcribe_batch.call_args_list] == [1, 2]


@pytest.mark.parametrize("failure", [RuntimeError("encoder failed"), []])
async def test_failed_batch_does_not_break_next_request(serving, failure):
    serving.model.transcribe_batch.side_effect = [failure, ["recovered"]]
    error = await asyncio.wait_for(_submit(serving, _wav()), timeout=10)
    assert isinstance(error, ErrorResponse)
    assert error.error.code == 500
    result = await asyncio.wait_for(_submit(serving, _wav()), timeout=5)
    assert isinstance(result, TranscriptionResponse)
    assert result.text == "recovered"


async def test_downsample_before_batching(serving):
    serving.model.transcribe_batch.return_value = ["hello"]
    result = await _submit(serving, _wav(4800, rate=48000))
    assert result.text == "hello"
    assert serving.model.transcribe_batch.call_args.args[0][0].shape == (1600,)
