# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import time
import wave

import numpy as np
import pybase64
import pytest

from examples.online_serving.cascaded_voice import audio_input as client
from vllm_omni.engine.duplex.vad import SileroStreamingVAD, SileroVADConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.example]


class Socket:
    def __init__(self, behavior):
        self.behavior = behavior
        self.messages = []
        self.closed = False
        self.incoming: asyncio.Queue[dict | Exception] = asyncio.Queue()
        self.incoming.put_nowait({"type": "session.created"})

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True

    async def recv(self):
        message = await self.incoming.get()
        if isinstance(message, Exception):
            raise message
        return json.dumps(message)

    async def send(self, data):
        message = json.loads(data)
        self.messages.append(message)
        if message["type"] == "session.update":
            if self.behavior == "early":
                self.incoming.put_nowait({"type": "transcription.done", "text": "too early"})
            if self.behavior == "disconnect":
                self.incoming.put_nowait(ConnectionError("disconnected"))
        if message["type"] == "input_audio_buffer.append":
            self.incoming.put_nowait({"type": "transcription.delta", "delta": "a"})
        if message.get("final") and self.behavior != "timeout":
            self.incoming.put_nowait({"type": "transcription.done", "text": "final"})


def make_wav(path, pcm):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "uncompressed"))
        wav.writeframes(pcm.tobytes())


def detector_for(scores=(), samples=None):
    scores = iter(scores)

    def score(frame):
        if samples is not None:
            samples.append(frame)
        return next(scores, 0.0)

    return SileroStreamingVAD(SileroVADConfig(silence_duration_ms=64, min_speech_duration_ms=32), frame_scorer=score)


def test_first_turn_endpoint_and_partial_delivery(monkeypatch, tmp_path):
    path = tmp_path / "turn.wav"
    pcm = np.full(7 * 512, -8192, dtype="<i2")
    make_wav(path, pcm)
    samples: list[np.ndarray] = []
    detector = detector_for([1.0, 0.1, 0.42, 0.8, 0.1, 0.1], samples)
    socket = Socket("normal")
    monkeypatch.setattr(client, "connect", lambda *a, **kw: socket)
    text: list[str] = []
    pauses: list[int] = []
    start = time.monotonic()
    final, last_speech, decision = asyncio.run(
        client.transcribe(path, "ws://local", "model", detector, text.append, pauses.append, 64)
    )

    assert final == "final"
    assert text == ["a" * n for n in range(1, 6)]
    assert pauses == [0, 32, 64, 0, 32]
    assert last_speech >= start + 0.128
    assert decision >= last_speech + 0.064 - 1e-6
    assert socket.closed and socket.messages[-1] == {"type": "input_audio_buffer.commit", "final": True}
    assert socket.messages[:2] == [
        {"type": "session.update", "model": "model"},
        {"type": "input_audio_buffer.commit", "final": False},
    ]
    sent = b"".join(pybase64.b64decode(msg["audio"]) for msg in socket.messages if "audio" in msg)
    assert sent == pcm[: 6 * 512].tobytes()
    assert np.array_equal(np.concatenate(samples), pcm[: 6 * 512].astype(np.float32) / 32768)


@pytest.mark.parametrize(
    "behavior,expected", [("early", RuntimeError), ("disconnect", ConnectionError), ("timeout", TimeoutError)]
)
def test_failures_close_socket(monkeypatch, tmp_path, behavior, expected):
    path = tmp_path / "short.wav"
    make_wav(path, np.ones(19, dtype="<i2"))
    socket = Socket(behavior)
    monkeypatch.setattr(client, "connect", lambda *a, **kw: socket)
    with pytest.raises(expected):
        asyncio.run(
            client.transcribe(path, "ws://local", "model", detector_for([1.0, 0.1, 0.1]), str, int, 64, timeout=0.1)
        )
    assert socket.closed
    if behavior == "timeout":
        sent = [pybase64.b64decode(msg["audio"]) for msg in socket.messages if "audio" in msg]
        assert sent == [np.ones(19, dtype="<i2").tobytes().ljust(1024, b"\0"), bytes(1024), bytes(1024)]


def test_no_endpoint_has_a_bounded_tail(monkeypatch, tmp_path):
    path = tmp_path / "quiet.wav"
    make_wav(path, np.zeros(512, dtype="<i2"))
    socket = Socket("normal")
    monkeypatch.setattr(client, "connect", lambda *a, **kw: socket)
    pauses: list[int] = []
    with pytest.raises(ValueError, match="no speech endpoint"):
        asyncio.run(client.transcribe(path, "ws://local", "model", detector_for(), str, pauses.append, 64))
    assert 0 < len(pauses) < 40 and not any(pauses)
    assert socket.closed and not any(m.get("final") for m in socket.messages)


def test_cancellation_closes_both_streams(monkeypatch, tmp_path):
    path = tmp_path / "long.wav"
    make_wav(path, np.ones(3 * 512, dtype="<i2"))
    socket = Socket("normal")
    monkeypatch.setattr(client, "connect", lambda *a, **kw: socket)

    async def cancel_after_first_frame():
        seen = asyncio.Event()
        task = asyncio.create_task(
            client.transcribe(path, "ws://local", "model", detector_for(), str, lambda _: seen.set(), 64)
        )
        await asyncio.wait_for(seen.wait(), 1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not (asyncio.all_tasks() - {asyncio.current_task()})

    asyncio.run(cancel_after_first_frame())
    assert socket.closed
