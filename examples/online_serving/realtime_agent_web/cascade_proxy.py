# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A speech recognizer and a vision language model behind the realtime events the test bench uses.

The page talks to this proxy as it talks to ``/v1/realtime?duplex=1``. The proxy finds sentences with the detector of
``server_vad``, sends each one to ``/v1/audio/transcriptions``, and answers each finished sentence (unless
``turn_detection.create_response`` is false) and each ``response.create`` with ``/v1/chat/completions`` over the
transcripts, screenshots and tool results the conversation held when the response was created. A response whose last
sentence cannot be heard ends ``failed`` without actions. The page's own question to ``/v1/chat/completions`` gets the
transcript in place of its audio. See the README for the servers it needs and how to start it.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import itertools
import json
import logging
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

import aiohttp
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from vllm_omni.engine.duplex.turn_detection import ServerTurnDetector, TurnDetectionConfig

logger = logging.getLogger(__name__)

SAMPLE_RATE_HZ = 16_000
BYTES_PER_MS = 32
KEPT_AUDIO_MS = 2_000
TRANSCRIPT_TIMEOUT_S = 5.0
CAPABILITIES = {"tool_mode": "declared", "supports_image_input": True}
UNHEARD = "The user said something that could not be heard."

Event = dict
Send = Callable[[Event], Awaitable[None]]
NewDetector = Callable[[TurnDetectionConfig], ServerTurnDetector]


class UpstreamError(Exception):
    """A model server failed or answered in a form the proxy cannot use."""


class Upstream(Protocol):
    async def transcribe(self, wav: bytes) -> str: ...

    async def chat(self, body: dict) -> dict: ...

    async def close(self) -> None: ...


def wav_of(pcm: bytes, rate: int = SAMPLE_RATE_HZ) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(pcm)
    return out.getvalue()


def chat_tool(tool: dict) -> dict:
    """A realtime session tool in the form ``/v1/chat/completions`` takes."""
    return {"type": "function", "function": {k: tool[k] for k in ("name", "description", "parameters") if k in tool}}


class Models:
    """The recognizer and the chat model, each on its own vLLM server."""

    def __init__(self, asr: str, llm: str, asr_model: str, llm_model: str) -> None:
        self.asr, self.llm, self.asr_model, self.llm_model = asr.rstrip("/"), llm.rstrip("/"), asr_model, llm_model
        self._http: aiohttp.ClientSession | None = None

    def _client(self) -> aiohttp.ClientSession:
        if self._http is None:
            self._http = aiohttp.ClientSession()
        return self._http

    async def transcribe(self, wav: bytes) -> str:
        form = aiohttp.FormData()
        form.add_field("file", wav, filename="speech.wav", content_type="audio/wav")
        form.add_field("model", self.asr_model)
        try:
            async with self._client().post(f"{self.asr}/v1/audio/transcriptions", data=form) as response:
                response.raise_for_status()
                return str((await response.json())["text"])
        except (aiohttp.ClientError, KeyError, TypeError, ValueError) as error:
            raise UpstreamError(f"transcription failed: {error}") from error

    async def chat(self, body: dict) -> dict:
        try:
            async with self._client().post(
                f"{self.llm}/v1/chat/completions", json={**body, "model": self.llm_model}
            ) as response:
                response.raise_for_status()
                return await response.json()
        except (aiohttp.ClientError, ValueError) as error:
            raise UpstreamError(f"chat failed: {error}") from error

    async def close(self) -> None:
        if self._http is not None:
            await self._http.close()


@dataclass
class Sentence:
    pcm: bytes
    task: asyncio.Task[None] | None = None
    text: str | None = None


@dataclass
class Answer:
    text: str | None
    calls: list[dict]


def read_answer(answer: dict, ids: Callable[[], int]) -> Answer:
    try:
        message = answer["choices"][0]["message"]
        calls = [
            {
                "type": "function_call",
                "id": f"item_{ids()}",
                "call_id": str(call.get("id") or f"call_{ids()}"),
                "name": str(call["function"]["name"]),
                "arguments": str(call["function"].get("arguments") or "{}"),
            }
            for call in message.get("tool_calls") or []
        ]
        text = message.get("content")
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        raise UpstreamError(f"unusable chat answer: {error!r}") from error
    if text is not None and not isinstance(text, str):
        raise UpstreamError("unusable chat answer: content is not text")
    return Answer(text or None, calls)


@dataclass
class Session:
    """One page connection. Mutated only on the event loop.

    ``entries`` holds the conversation in arrival order: ``("said", Sentence)``, ``("user", content)``,
    ``("calls", [call, ...])`` and ``("output", call_id, text)``.
    """

    upstream: Upstream
    send: Send
    new_detector: NewDetector
    config: dict = field(default_factory=dict)
    entries: list[tuple] = field(default_factory=list)
    closed: bool = False

    def __post_init__(self) -> None:
        self.detector: ServerTurnDetector | None = None
        self.turns = TurnDetectionConfig()
        self.pcm = bytearray()
        self.pcm_from_ms = 0
        self.speech_from: int | None = None
        self.response: asyncio.Task[None] | None = None
        self.response_id: str | None = None
        self.finished: set[str] = set()
        self._ids = itertools.count(1)

    @property
    def sentences(self) -> list[Sentence]:
        return [entry[1] for entry in self.entries if entry[0] == "said"]

    async def handle(self, event: Event) -> None:
        kind = event.get("type")
        if kind == "session.update":
            self._configure(event.get("session") or {})
            await self.send({"type": "session.created", "session": {"capabilities": CAPABILITIES}})
        elif kind == "input_audio_buffer.append":
            await self._audio(base64.b64decode(event["audio"]))
        elif kind == "conversation.item.create":
            await self._item(event["item"])
        elif kind == "response.create":
            await self._start()
        elif kind == "session.close":
            await self.close()
            await self.send({"type": "session.closed"})

    def _configure(self, update: dict) -> None:
        self.config.update(update)
        self.turns = TurnDetectionConfig.from_realtime(self.config.get("turn_detection") or {})
        if self.detector is None:
            self.detector = self.new_detector(self.turns)
        else:
            self.detector.reconfigure(self.turns)

    async def close(self) -> None:
        self.closed = True
        tasks = [task for task in [self.response, *(s.task for s in self.sentences)] if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _audio(self, pcm: bytes) -> None:
        self.pcm += pcm
        if self.detector is None:
            self._trim()
            return
        vad = self.detector.vad
        result = vad.process(vad.decode_audio(pcm, fmt="pcm16", sample_rate_hz=SAMPLE_RATE_HZ))
        if result.speech_started and result.speech_start_ms is not None:
            self.speech_from = result.speech_start_ms
            await self.send({"type": "input_audio_buffer.speech_started", "audio_start_ms": result.speech_start_ms})
            await self._cancel()
        if result.speech_stopped and self.speech_from is not None and result.speech_end_ms is not None:
            sentence = Sentence(self._audio_between(self.speech_from, result.speech_end_ms))
            self.entries.append(("said", sentence))
            self._hear(sentence)
            self.speech_from = None
            await self.send({"type": "input_audio_buffer.speech_stopped", "audio_end_ms": result.speech_end_ms})
            if self.turns.create_response:
                await self._start()
        if not (vad.speech_active or vad.speech_pending):
            self._trim()

    def _audio_between(self, start_ms: int, end_ms: int) -> bytes:
        start = max(0, start_ms - self.pcm_from_ms) * BYTES_PER_MS
        end = max(0, end_ms - self.pcm_from_ms) * BYTES_PER_MS
        return bytes(self.pcm[start:end])

    def _trim(self) -> None:
        extra_ms = len(self.pcm) // BYTES_PER_MS - KEPT_AUDIO_MS
        if extra_ms > 0:
            del self.pcm[: extra_ms * BYTES_PER_MS]
            self.pcm_from_ms += extra_ms

    def _hear(self, sentence: Sentence) -> None:
        sentence.task = asyncio.create_task(self._transcribe(sentence))

    async def _transcribe(self, sentence: Sentence) -> None:
        try:
            text = (await self.upstream.transcribe(wav_of(sentence.pcm))).strip()
        except UpstreamError:
            logger.exception("Could not transcribe a sentence")
            return
        sentence.text = text or None

    async def _item(self, item: dict) -> None:
        if item.get("type") == "function_call_output":
            self.entries.append(("output", item["call_id"], str(item.get("output", ""))))
        elif item.get("type") == "message":
            content = []
            for part in item.get("content") or []:
                if part.get("type") == "input_image":
                    content.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
                elif part.get("type") == "input_text":
                    content.append({"type": "text", "text": part["text"]})
            self.entries.append(("user", content))
        await self.send({"type": "conversation.item.created", "item": item})

    async def _start(self) -> None:
        await self._cancel()
        rid = f"resp_{next(self._ids)}"
        self.response_id = rid
        await self.send({"type": "response.created", "response": {"id": rid}})
        self.response = asyncio.create_task(self._respond(rid, len(self.entries)))

    async def _finish(self, rid: str, status: str, error: str | None = None) -> None:
        if rid in self.finished or self.closed:
            return
        self.finished.add(rid)
        response: dict = {"id": rid, "status": status}
        if error is not None:
            response["status_details"] = {"error": error}
        await self.send({"type": "response.done", "response": response})

    async def _cancel(self) -> None:
        task, rid = self.response, self.response_id
        self.response = None
        if task is None or rid is None or rid in self.finished:
            return
        task.cancel()
        await self._finish(rid, "cancelled")

    async def _respond(self, rid: str, upto: int) -> None:
        try:
            said = [entry[1] for entry in self.entries[:upto] if entry[0] == "said"]
            for sentence in said:
                if sentence.text is None and (sentence.task is None or sentence.task.done()):
                    self._hear(sentence)
            pending = [s.task for s in said if s.text is None and s.task is not None]
            if pending:
                await asyncio.wait(pending, timeout=TRANSCRIPT_TIMEOUT_S)
            if said and said[-1].text is None:
                raise UpstreamError("the last sentence could not be heard")
            answer = read_answer(await self.upstream.chat(self.request(upto)), lambda: next(self._ids))
            if self.closed or rid != self.response_id:
                return
            if answer.text:
                item = {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": answer.text}],
                }
                await self.send({"type": "response.output_item.done", "response_id": rid, "item": item})
            if answer.calls:
                self.entries.append(("calls", answer.calls))
            for call in answer.calls:
                await self.send({"type": "response.output_item.done", "response_id": rid, "item": call})
            await self._finish(rid, "completed")
        except UpstreamError as error:
            if rid == self.response_id:
                await self._finish(rid, "failed", str(error))
        finally:
            if rid == self.response_id:
                await self._finish(rid, "failed", "the response ended without an answer")

    def request(self, upto: int) -> dict:
        """The chat request for what was heard and seen before the response ``upto`` entries in."""
        entries = self.entries[:upto]
        messages: list[dict] = [{"role": "system", "content": self.config.get("instructions", "")}]
        outputs = {entry[1]: entry[2] for entry in entries if entry[0] == "output"}
        for entry in entries:
            if entry[0] == "said":
                content = [{"type": "text", "text": f"The user said: {entry[1].text}" if entry[1].text else UNHEARD}]
            elif entry[0] == "user":
                content = entry[1]
            elif entry[0] == "calls":
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": c["call_id"],
                                "type": "function",
                                "function": {"name": c["name"], "arguments": c["arguments"]},
                            }
                            for c in entry[1]
                        ],
                    }
                )
                messages += [
                    {"role": "tool", "tool_call_id": c["call_id"], "content": outputs.get(c["call_id"], "No result.")}
                    for c in entry[1]
                ]
                continue
            else:
                continue
            if content and messages[-1]["role"] == "user":
                messages[-1]["content"] += content
            elif content:
                messages.append({"role": "user", "content": list(content)})
        return {
            "messages": messages,
            "tools": [chat_tool(t) for t in self.config.get("tools") or []],
            "temperature": self.config.get("temperature", 0),
            "max_tokens": 512,
        }


async def heard_question(upstream: Upstream, body: dict) -> dict:
    """The page's question about the last request, with the recording replaced by its transcript."""
    messages = []
    for message in body.get("messages") or []:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "input_audio":
                    text = (await upstream.transcribe(base64.b64decode(part["input_audio"]["data"]))).strip()
                    parts.append({"type": "text", "text": f"The user said: {text}" if text else UNHEARD})
                else:
                    parts.append(part)
            message = {**message, "content": parts}
        messages.append(message)
    return await upstream.chat({**body, "messages": messages})


def build_app(upstream: Upstream, origins: list[str], new_detector: NewDetector) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await upstream.close()

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST"], allow_headers=["Content-Type"])

    @app.post("/v1/chat/completions")
    async def question(request: Request) -> dict:
        try:
            return await heard_question(upstream, await request.json())
        except UpstreamError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

    @app.websocket("/v1/realtime")
    async def realtime(socket: WebSocket) -> None:
        origin = socket.headers.get("origin")
        if origin is not None and origin not in origins:
            await socket.close(code=1008)
            return
        await socket.accept()
        session = Session(upstream, lambda event: socket.send_text(json.dumps(event)), new_detector)
        try:
            while not session.closed:
                await session.handle(json.loads(await socket.receive_text()))
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--asr", required=True, help="base URL of the server with /v1/audio/transcriptions")
    parser.add_argument("--llm", required=True, help="base URL of the server with /v1/chat/completions")
    parser.add_argument("--asr-model", required=True, help="model name the recognizer server was started with")
    parser.add_argument("--llm-model", required=True, help="model name the chat server was started with")
    parser.add_argument("--allowed-origins", nargs="+", required=True, help="pages that may connect")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()

    import uvicorn

    from vllm_omni.engine.duplex.vad import SileroVADBackendProvider

    provider = SileroVADBackendProvider()
    models = Models(args.asr, args.llm, args.asr_model, args.llm_model)
    app = build_app(models, args.allowed_origins, lambda turns: ServerTurnDetector(turns, backend_provider=provider))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
