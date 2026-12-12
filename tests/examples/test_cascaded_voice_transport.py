# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio
import importlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/online_serving/cascaded_voice"))
    names = ("audio_input", "draft", "client")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        yield importlib.import_module("client")
    finally:
        for name in names:
            sys.modules.pop(name, None)


def test_chat_requires_done(client):
    token = json.dumps({"choices": [{"delta": {"content": "Wait"}}]})
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {token}\n\n")
    )

    async def check():
        async with httpx.AsyncClient(transport=transport) as http:
            with pytest.raises(ValueError, match="before"):
                _ = [phrase async for phrase in client.chat_phrases(http, "http://example.test/chat", {})]

    asyncio.run(check())


@pytest.mark.parametrize("after_ms", [0, 200])
def test_truncated_chat_never_releases_pending_text(client, after_ms):
    token = json.dumps({"choices": [{"delta": {"content": "Set the timer for"}}]})
    terminal = json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]})
    stream = f"data: {token}\n\ndata: {terminal}\n\ndata: [DONE]\n\n"
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream)
    )

    async def check():
        async with httpx.AsyncClient(transport=transport) as http:

            def phrases(body):
                return client.chat_phrases(http, "http://example.test/chat", body)

            drafts = client.Drafts(lambda text: {"input": text}, phrases, after_ms, 0)
            try:
                drafts.partial("How long?")
                drafts.frame(224)
                with pytest.raises(RuntimeError, match="length"):
                    async for phrase in drafts.commit("How long?"):
                        pytest.fail(f"Released truncated text: {phrase}")
            finally:
                await drafts.close()

    asyncio.run(check())


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


@pytest.mark.parametrize(
    "chunks,valid",
    [
        ([b"\x00\x00\x00", b"\x80"], True),
        ([b"\x00\x00"], True),
        ([b"\x00"], False),
        ([], False),
    ],
)
def test_pcm_arrival(client, chunks, valid):
    timings: dict[str, float] = {}
    dest = io.BytesIO()
    args = SimpleNamespace(tts_model="speech", voice="test", language=None, tts_url="http://example.test/speech")

    def respond(req):
        assert json.loads(req.content)["input"] == "Fifteen."
        return httpx.Response(200, headers={"content-type": "audio/pcm"}, stream=Chunks(chunks))

    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            await client.write_speech(http, args, "Fifteen.", dest, timings)

    if valid:
        asyncio.run(check())
        assert dest.getvalue() == b"".join(chunks)
        assert "first_pcm_ms" in timings
        assert ("first_non_silent_pcm_ms" in timings) == (len(chunks) == 2)
    else:
        with pytest.raises(ValueError, match="PCM"):
            asyncio.run(check())


@pytest.mark.parametrize("fail", [False, True])
def test_run_sends_only_the_corrected_reply(client, monkeypatch, tmp_path, fail):
    output = tmp_path / "answer.pcm"
    args = client.parse_args(
        [
            "request.wav",
            "--asr-url",
            "ws://test/asr",
            "--asr-model",
            "asr",
            "--chat-url",
            "http://test/chat",
            "--chat-model",
            "chat",
            "--tts-url",
            "http://test/tts",
            "--tts-model",
            "speech",
            "--voice",
            "test",
            "--draft-after-ms",
            "200",
            "--stable-ms",
            "0",
            "--vad-model",
            "vad.onnx",
            "--output",
            str(output),
        ]
    )
    calls: list[tuple[str, str]] = []
    private_seen = asyncio.Event()

    def respond(req):
        body = json.loads(req.content)
        if req.url.path == "/chat":
            text = body["messages"][-1]["content"]
            calls.append(("chat", text))
            private_seen.set()
            delta = json.dumps({"choices": [{"delta": {"content": text}}]})
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, text=f"data: {delta}\n\ndata: [DONE]\n\n"
            )
        calls.append(("tts", body["input"]))
        if fail:
            return httpx.Response(503)
        return httpx.Response(200, headers={"content-type": "audio/pcm"}, content=b"\x00\x02")

    async def corrected_turn(path, url, model, detector, partial, frame, endpoint_ms):
        partial("Five minutes.")
        frame(224)
        await asyncio.wait_for(private_seen.wait(), 1)
        assert calls == [("chat", "Five minutes.")]
        frame(0)
        partial("Fifteen minutes.")
        now = client.time.monotonic()
        return "Fifteen minutes.", now - 0.96, now

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        client.httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs)
    )
    monkeypatch.setattr(client, "transcribe", corrected_turn)
    if fail:
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(client.run(args, detector=object()))
        assert not output.exists()
    else:
        result = asyncio.run(client.run(args, detector=object()))
        assert result["spoken"] == ["Fifteen minutes."]
        assert (result["started"], result["discarded"], result["reused"]) == (1, 1, False)
        assert output.read_bytes() == b"\x00\x02"
    assert calls == [("chat", "Five minutes."), ("chat", "Fifteen minutes."), ("tts", "Fifteen minutes.")]


def test_detector_starts_with_its_own_recurrent_state(client, monkeypatch):
    import numpy as np

    from vllm_omni.engine.duplex.vad import SileroVADBackendProvider

    class Backend:
        frame_samples = 512

        def new_state(self):
            return object()

        def infer(self, frame, state):
            assert state is not None
            return 0.0, state

    cached = Backend()
    monkeypatch.setattr(SileroVADBackendProvider, "get", lambda self: cached)
    detector = client.new_detector(SimpleNamespace(vad_model="vad.onnx", endpoint_ms=960))
    assert not detector.process(np.zeros(512, dtype=np.float32)).speech_active
