# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from examples.online_serving.cascaded_voice import client

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("as_module", [False, True], ids=["script", "module"])
def test_client_help(as_module):
    entry = ["-m", client.__name__] if as_module else [client.__file__]
    result = subprocess.run(
        [sys.executable, *entry, "--help"],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "--draft-after-ms" in result.stdout


@pytest.mark.parametrize(
    "after_ms, terminal, error, message",
    [(0, False, ValueError, "before"), (0, True, RuntimeError, "length"), (200, True, RuntimeError, "length")],
)
async def test_incomplete_chat_never_releases_text(after_ms, terminal, error, message):
    stream = 'data: {"choices":[{"delta":{"content":"Set the timer for"}}]}\n\n'
    if terminal:
        stream += 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream)
    )
    async with httpx.AsyncClient(transport=transport) as http:

        def phrases(body):
            return client.chat_phrases(http, "http://example.test/chat", body)

        turn = client.Drafts(lambda text: {"input": text}, phrases, after_ms, 0)
        try:
            turn.partial("How long?")
            turn.frame(224)
            with pytest.raises(error, match=message):
                async for phrase in turn.commit("How long?"):
                    pytest.fail(f"Released truncated text: {phrase}")
        finally:
            await turn.close()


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
async def test_pcm_arrival(chunks, valid):
    timings: dict[str, float] = {}
    dest = io.BytesIO()
    args = SimpleNamespace(tts_model="speech", voice="test", language=None, tts_url="http://example.test/speech")

    def respond(req):
        assert json.loads(req.content)["input"] == "Fifteen."
        return httpx.Response(200, headers={"content-type": "audio/pcm"}, stream=Chunks(chunks))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        if not valid:
            with pytest.raises(ValueError, match="PCM"):
                await client.write_speech(http, args, "Fifteen.", dest, timings)
            return
        await client.write_speech(http, args, "Fifteen.", dest, timings)
    assert dest.getvalue() == b"".join(chunks)
    assert "first_pcm_ms" in timings
    assert ("first_non_silent_pcm_ms" in timings) == (len(chunks) == 2)


@pytest.mark.parametrize("fail", [False, True])
async def test_run_sends_only_the_corrected_reply(monkeypatch, tmp_path, fail):
    output = tmp_path / "answer.pcm"
    args = client.parse_args(
        "request.wav --asr-url ws://test/asr --asr-model asr --chat-url http://test/chat --chat-model chat "
        "--tts-url http://test/tts --tts-model speech --voice test --draft-after-ms 200 --stable-ms 0 "
        "--vad-model vad.onnx --output".split()
        + [str(output)]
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
            await client.run(args, detector=object())
        assert not output.exists()
    else:
        result = await client.run(args, detector=object())
        assert result["spoken"] == ["Fifteen minutes."]
        assert (result["started"], result["discarded"], result["reused"]) == (1, 1, False)
        assert output.read_bytes() == b"\x00\x02"
    assert calls == [("chat", "Five minutes."), ("chat", "Fifteen minutes."), ("tts", "Fifteen minutes.")]


def test_detector_starts_with_its_own_recurrent_state(monkeypatch):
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
