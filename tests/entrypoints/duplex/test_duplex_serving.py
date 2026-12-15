# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The thin websocket handler: handshake, command translation, event pump, resume/takeover."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import pytest
from fastapi import FastAPI, WebSocketDisconnect

from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import (
    AudioDelta,
    DuplexEvent,
    ErrorEvent,
    SessionClosed,
    SessionCreated,
    SessionUpdated,
)
from vllm_omni.engine.duplex.fallback import DuplexFallbackRequest
from vllm_omni.engine.duplex.messages import (
    DuplexSessionError,
    DuplexSessionFallbackCancelMessage,
    DuplexSessionFallbackRequestMessage,
)
from vllm_omni.entrypoints.duplex.realtime_input import RealtimeEnvelope, parse_resume_request
from vllm_omni.entrypoints.duplex.serving import OmniDuplexSessionHandler
from vllm_omni.entrypoints.duplex.websocket import MAX_EVENT_BYTES

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DISCONNECT = object()


class FakeWebSocket:
    def __init__(self, query: dict[str, str] | None = None) -> None:
        self.app = FastAPI()
        self.query_params = dict(query or {})
        self.sent: list[dict[str, Any]] = []
        self.accepted = False
        self.closed: list[tuple[int, str]] = []
        self._send_failure: str | None = None
        self._inbound: asyncio.Queue[Any] = asyncio.Queue()

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self.closed or self._send_failure is not None:
            raise RuntimeError(
                self._send_failure or "Unexpected ASGI message 'websocket.send', after sending 'websocket.close'."
            )
        self.sent.append(json.loads(json.dumps(payload)))

    async def receive_text(self) -> str:
        item = await self._inbound.get()
        if item is _DISCONNECT:
            raise WebSocketDisconnect(code=1000)
        return item

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed.append((code, reason))
        # A closed socket ends the reader exactly like a client disconnect.
        self._inbound.put_nowait(_DISCONNECT)

    # ---- test helpers ----

    def feed(self, payload: dict[str, Any] | str) -> None:
        self._inbound.put_nowait(payload if isinstance(payload, str) else json.dumps(payload))

    def disconnect(self) -> None:
        self._inbound.put_nowait(_DISCONNECT)

    def break_sends(self) -> None:
        """Kill the write half only: the reader stays parked, as it does in practice."""
        self._send_failure = "Unexpected ASGI message 'websocket.send', after sending 'websocket.close'."

    def types(self) -> list[str]:
        return [payload["type"] for payload in self.sent]

    async def wait_for(self, wire_type: str, *, timeout_s: float = 2.0) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while loop.time() < deadline:
            for payload in self.sent:
                if payload["type"] == wire_type:
                    return payload
            await asyncio.sleep(0.005)
        raise AssertionError(f"no {wire_type!r} in {self.types()}")


class FakeHandle:
    def __init__(self, session_id: str, capabilities: DuplexCapabilities, *, idle_timeout_s: float = 300) -> None:
        self.session_id = session_id
        self.capabilities = capabilities
        self.public_session: dict[str, Any] = {"id": session_id, "idle_timeout_s": idle_timeout_s}
        self.lease_generation = 0
        self.closed = False
        self.close_reasons: list[str] = []
        self.commands: list[commands.DuplexCommand] = []
        self._outbox = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
        #: When set, ``events()`` waits before the first yield so a test can
        #: disconnect the reader before ``session.created`` is pumped.
        self.hold_events: asyncio.Event | None = None

    def deliver(self, event: DuplexEvent) -> None:
        self._outbox.put(event)

    def output_guard(self, event: DuplexEvent):
        return self._outbox.guard(event)

    def _latest_accepted_session(self) -> tuple[int, dict[str, object] | None]:
        return self._outbox.latest_accepted_session()

    def _observation_seq(self) -> int:
        return self._outbox.observation_seq()

    async def _wait_for_observation(self, seen: int) -> bool:
        return await self._outbox.wait_for_observation(seen)

    def _arm_observation_retention(self, after_seq: int, event_id: str) -> None:
        self._outbox.arm_observation_retention(after_seq, event_id)

    def _disarm_observation_retention(self) -> None:
        self._outbox.disarm_observation_retention()

    def _retained_observations_after(self, seq: int) -> tuple[DuplexEvent, ...]:
        return self._outbox.retained_observations_after(seq)

    async def submit(self, command: commands.DuplexCommand) -> None:
        if self.closed:
            raise DuplexSessionError("closed", code="session_closed", session_id=self.session_id)
        self.commands.append(command)

    async def events(self):
        if self.hold_events is not None:
            await self.hold_events.wait()
            self.hold_events = None
        while True:
            event = await self._outbox.get()
            if event is None:
                return
            if not self._outbox.is_valid(event):
                continue
            yield event
            if event.is_terminal:
                return

    async def close(self, *, reason: str = "client_close", timeout: float | None = None) -> None:
        self.close_reasons.append(reason)
        if self.closed:
            return
        self.closed = True
        self.deliver(SessionClosed(session_id=self.session_id, reason=reason))


class FakeOmni:
    def __init__(
        self, *, resumable: bool = True, replay_max_bytes: int = 64 * 1024, idle_timeout_s: float = 300
    ) -> None:
        self.engine = self
        self.model = "test-model"
        self.duplex_session_config = DuplexSessionRuntimeConfig(
            resume_replay_ttl_s=60.0, resume_replay_max_bytes_per_session=replay_max_bytes
        )
        self.capabilities = DuplexCapabilities(supports_session_resume=resumable)
        self.idle_timeout_s = idle_timeout_s
        self.opened: list[dict[str, Any]] = []
        self.handles: dict[str, FakeHandle] = {}
        self.resumed: list[tuple[str, int]] = []
        self.detached: list[str] = []
        #: Detaches the engine refused because the caller's lease generation was stale.
        self.detach_refused: list[tuple[str, int]] = []
        self.open_error: DuplexSessionError | None = None
        self.hold_events: asyncio.Event | None = None
        #: Gate a resume after the engine applies it, before the result arrives.
        self.resume_gate: asyncio.Event | None = None
        self.resume_started = asyncio.Event()
        self.compensations: list[asyncio.Task[None]] = []
        self.fallback_sink = None
        self.fallback_started: list[tuple[str, str, str, int]] = []
        self.fallback_outputs: list[tuple[str, str, str, int, dict[str, object]]] = []
        self.fallback_failures: list[tuple[str, str, str, int, str, str]] = []

    def set_fallback_sink(self, sink) -> None:
        self.fallback_sink = sink

    async def submit_fallback_started_async(
        self, session_id: str, request_id: str, response_id: str, epoch: int
    ) -> None:
        self.fallback_started.append((session_id, request_id, response_id, epoch))

    async def submit_fallback_output_async(
        self,
        session_id: str,
        request_id: str,
        response_id: str,
        epoch: int,
        output: dict[str, object],
    ) -> None:
        self.fallback_outputs.append((session_id, request_id, response_id, epoch, output))

    async def submit_fallback_failed_async(
        self,
        session_id: str,
        request_id: str,
        response_id: str,
        epoch: int,
        error: str,
        error_code: str,
    ) -> None:
        self.fallback_failures.append((session_id, request_id, response_id, epoch, error, error_code))

    async def open_session(self, config: Any) -> FakeHandle:
        self.opened.append(dict(config))
        if self.open_error is not None:
            raise self.open_error
        session_id = f"duplex-{len(self.handles) + 1:032x}"
        handle = FakeHandle(session_id, self.capabilities, idle_timeout_s=self.idle_timeout_s)
        handle.hold_events = self.hold_events
        self.handles[session_id] = handle
        handle.deliver(SessionCreated(session_id=session_id, session={"id": session_id, "model": config.get("model")}))
        return handle

    def get_session(self, session_id: str) -> FakeHandle | None:
        return self.handles.get(session_id)

    async def resume_session(
        self,
        session_id: str,
        *,
        expected_lease_generation: int,
        on_abandoned: Callable[[int], Awaitable[None]] | None = None,
    ) -> FakeHandle:
        self.resumed.append((session_id, expected_lease_generation))
        handle = self.handles[session_id]
        lease_generation = expected_lease_generation + 1
        handle.lease_generation = lease_generation
        if self.resume_gate is not None:
            self.resume_started.set()
            gate = self.resume_gate
            try:
                await gate.wait()
            except asyncio.CancelledError:
                # DuplexOmni's contract: the engine applied the resume; once
                # its answer arrives the landed generation is settled off the
                # cancelled task, through the caller's callback if it gave one.
                async def settle() -> None:
                    await gate.wait()
                    if on_abandoned is not None:
                        await on_abandoned(lease_generation)
                    else:
                        with suppress(DuplexSessionError):
                            await self.detach_session(session_id, expected_lease_generation=lease_generation)

                self.compensations.append(asyncio.create_task(settle()))
                raise
        return handle

    async def detach_session(self, session_id: str, *, expected_lease_generation: int | None = None) -> None:
        handle = self.handles[session_id]
        if expected_lease_generation is not None and expected_lease_generation != handle.lease_generation:
            # The engine's fence: a detach of a lease the caller no longer holds is refused.
            self.detach_refused.append((session_id, expected_lease_generation))
            raise DuplexSessionError(
                "duplex lease generation mismatch", code="session_resume_conflict", session_id=session_id
            )
        self.detached.append(session_id)


def _handler(omni: FakeOmni, **kwargs: Any) -> OmniDuplexSessionHandler:
    kwargs.setdefault("config_timeout_s", 1.0)
    kwargs.setdefault("idle_timeout_s", 5.0)
    return OmniDuplexSessionHandler(duplex_omni=omni, **kwargs)


class FakeChatService:
    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.requests: list[Any] = []

    async def create_chat_completion(self, request: Any, raw_request: Any = None):
        del raw_request
        self.requests.append(request)

        async def stream():
            for chunk in self.chunks:
                yield chunk

        return stream()


class BlockingChatService(FakeChatService):
    def __init__(self) -> None:
        super().__init__([])
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()

    async def create_chat_completion(self, request: Any, raw_request: Any = None):
        del raw_request
        self.requests.append(request)

        async def stream():
            self.started.set()
            try:
                await self.release.wait()
            finally:
                self.cancelled.set()
            if self.release.is_set():
                yield "data: [DONE]\n\n"

        return stream()


def _fallback_request() -> DuplexFallbackRequest:
    return DuplexFallbackRequest(
        session_id="sid",
        request_id="duplex-fallback-sid-0-1",
        response_id="resp-sid-0-1",
        epoch=0,
        history=({"role": "user", "content": "hello"},),
        response_config={"model": "qwen", "modalities": ["text"]},
        input_payload=None,
        policy_messages=(),
    )


def _session_update(**session: Any) -> dict[str, Any]:
    return {"type": "session.update", "session": {"model": "test-model", "modalities": ["audio", "text"], **session}}


@pytest.mark.asyncio
async def test_fallback_sink_runs_chat_stream_and_keeps_internal_messages_off_wire() -> None:
    omni = FakeOmni()
    chat_service = FakeChatService(
        [
            'data: {"choices": [{"delta": {"content": "hello"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
    )
    handler = _handler(omni, chat_service=chat_service)
    request = _fallback_request()

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(task, timeout=2.0)

    assert len(chat_service.requests) == 1
    assert chat_service.requests[0].request_id == request.request_id
    assert omni.fallback_started == [(request.session_id, request.request_id, request.response_id, request.epoch)]
    assert [output[4]["text"] for output in omni.fallback_outputs if "text" in output[4]] == ["hello"]
    assert omni.fallback_outputs[-1][4]["end_of_turn"] is True
    assert omni.fallback_failures == []


@pytest.mark.asyncio
async def test_fallback_streams_text_and_audio_independently_without_claiming_alignment() -> None:
    omni = FakeOmni()
    audio = base64.b64encode(b"\x00\x00" * 240).decode()
    chat_service = FakeChatService(
        [
            'data: {"choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}], "modality": "text"}\n\n',
            f'data: {{"choices": [{{"delta": {{"content": "{audio}"}}, "finish_reason": "stop"}}], "modality": "audio", "sample_rate_hz": 24000}}\n\n',
            "data: [DONE]\n\n",
        ]
    )
    handler = _handler(omni, chat_service=chat_service)
    request = replace(
        _fallback_request(),
        response_config={"model": "qwen", "modalities": ["text", "audio"], "response_format": "pcm"},
    )

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(task, timeout=2.0)

    assert omni.fallback_outputs == [
        (
            request.session_id,
            request.request_id,
            request.response_id,
            request.epoch,
            {
                "text": "hello",
                "data_plane_request_id": request.request_id,
                "audio_text_mark": False,
                "text_requires_complete_audio": True,
            },
        ),
        (
            request.session_id,
            request.request_id,
            request.response_id,
            request.epoch,
            {
                "audio": audio,
                "audio_format": "pcm",
                "data_plane_request_id": request.request_id,
                "sample_rate_hz": 24000,
                "audio_duration_ms": 10,
                "audio_text_mark": False,
                "text_requires_complete_audio": True,
            },
        ),
        (
            request.session_id,
            request.request_id,
            request.response_id,
            request.epoch,
            {
                "data_plane_request_id": request.request_id,
                "end_of_turn": True,
                "audio_text_mark": False,
                "text_requires_complete_audio": True,
                "audio_complete": True,
            },
        ),
    ]
    assert omni.fallback_failures == []


@pytest.mark.asyncio
async def test_fallback_submits_text_before_waiting_for_audio_and_audio_before_done() -> None:
    waiting_for_audio = asyncio.Event()
    release_audio = asyncio.Event()
    waiting_for_done = asyncio.Event()
    release_done = asyncio.Event()
    audio = base64.b64encode(b"\0\0" * 240).decode()

    class GatedChatService(FakeChatService):
        async def create_chat_completion(self, request: Any, raw_request: Any = None):
            del raw_request
            self.requests.append(request)

            async def stream():
                yield 'data: {"choices": [{"delta": {"content": "hello"}}], "modality": "text"}\n\n'
                yield 'data: {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}], "modality": "text"}\n\n'
                waiting_for_audio.set()
                await release_audio.wait()
                yield f'data: {{"choices": [{{"delta": {{"content": "{audio}"}}, "finish_reason": "stop"}}], "modality": "audio", "sample_rate_hz": 24000}}\n\n'
                waiting_for_done.set()
                await release_done.wait()
                yield "data: [DONE]\n\n"

            return stream()

    omni = FakeOmni()
    handler = _handler(omni, chat_service=GatedChatService([]))
    request = replace(
        _fallback_request(),
        response_config={"model": "qwen", "modalities": ["text", "audio"], "response_format": "pcm"},
    )
    try:
        assert omni.fallback_sink is not None
        omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
        task = handler._fallback_tasks[request.session_id]
        await asyncio.wait_for(waiting_for_audio.wait(), timeout=2.0)

        assert [output[4]["text"] for output in omni.fallback_outputs] == ["hello", " world"]
        assert not task.done()
        assert not any(output[4].get("audio_complete") for output in omni.fallback_outputs)
        release_audio.set()
        await asyncio.wait_for(waiting_for_done.wait(), timeout=2.0)

        assert omni.fallback_outputs[-1][4]["audio"] == audio
        assert "text" not in omni.fallback_outputs[-1][4]
        assert not task.done()
        assert not any(output[4].get("end_of_turn") for output in omni.fallback_outputs)
        assert not any(output[4].get("audio_complete") for output in omni.fallback_outputs)
        release_done.set()
        await asyncio.wait_for(task, timeout=2.0)

        assert omni.fallback_outputs[-1][4]["audio_complete"] is True
        assert omni.fallback_failures == []
    finally:
        await handler.close()


@pytest.mark.asyncio
async def test_fallback_buffers_multiple_tool_call_fragments_until_done() -> None:
    omni = FakeOmni()
    first_chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"city":"'},
                        },
                        {
                            "index": 1,
                            "id": "call-2",
                            "type": "function",
                            "function": {"name": "convert", "arguments": '{"unit":"'},
                        },
                    ]
                }
            }
        ]
    }
    second_chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 1, "function": {"arguments": 'c"}'}},
                        {"index": 0, "function": {"arguments": 'Paris"}'}},
                    ]
                }
            }
        ]
    }
    chat_service = FakeChatService(
        [f"data: {json.dumps(first_chunk)}\n\n", f"data: {json.dumps(second_chunk)}\n\n", "data: [DONE]\n\n"]
    )
    handler = _handler(omni, chat_service=chat_service)
    request = _fallback_request()

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(task, timeout=2.0)

    function_outputs = [output[4] for output in omni.fallback_outputs if output[4].get("function_call") is True]
    assert function_outputs == [
        {
            "function_call": True,
            "call_id": "call-1",
            "name": "lookup",
            "arguments": '{"city":"Paris"}',
            "data_plane_request_id": request.request_id,
        },
        {
            "function_call": True,
            "call_id": "call-2",
            "name": "convert",
            "arguments": '{"unit":"c"}',
            "data_plane_request_id": request.request_id,
        },
    ]
    assert omni.fallback_outputs[-1][4] == {
        "data_plane_request_id": request.request_id,
        "end_of_turn": True,
    }
    assert omni.fallback_failures == []


@pytest.mark.asyncio
async def test_fallback_discards_buffered_tool_calls_without_done() -> None:
    omni = FakeOmni()
    chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ]
                }
            }
        ]
    }
    chat_service = FakeChatService([f"data: {json.dumps(chunk)}\n\n"])
    handler = _handler(omni, chat_service=chat_service)
    request = _fallback_request()

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(task, timeout=2.0)

    assert not [output for output in omni.fallback_outputs if output[4].get("function_call") is True]
    assert not any(output[4].get("end_of_turn") is True for output in omni.fallback_outputs)
    assert omni.fallback_failures == [
        (
            request.session_id,
            request.request_id,
            request.response_id,
            request.epoch,
            "chat fallback stream ended before [DONE]",
            "fallback_stream_incomplete",
        )
    ]


@pytest.mark.asyncio
async def test_fallback_pcm_output_uses_negotiated_rate_for_duration() -> None:
    omni = FakeOmni()
    request = replace(
        _fallback_request(),
        response_config={
            "model": "qwen",
            "modalities": ["audio"],
            "response_format": "pcm",
            "extra_body": {
                "realtime_session_payload": {
                    "audio": {"output": {"format": "pcm16", "rate": 24_000}},
                },
            },
        },
    )
    audio = base64.b64encode(b"\x00\x00" * 240).decode()
    chat_service = FakeChatService(
        [
            f'data: {{"choices": [{{"delta": {{"audio": "{audio}"}}}}]}}\n\n',
            "data: [DONE]\n\n",
        ]
    )
    handler = _handler(omni, chat_service=chat_service)

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(task, timeout=2.0)

    audio_output = next(output[4] for output in omni.fallback_outputs if "audio" in output[4])
    assert audio_output["sample_rate_hz"] == 24_000
    assert audio_output["audio_duration_ms"] == 10


@pytest.mark.asyncio
async def test_fallback_ignores_records_after_done_marker() -> None:
    omni = FakeOmni()
    chat_service = FakeChatService(['data: [DONE]\n\ndata: {"choices": [{"delta": {"content": "late"}}]}\n\n'])
    handler = _handler(omni, chat_service=chat_service)
    request = _fallback_request()

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(task, timeout=2.0)

    assert omni.fallback_outputs == [
        (
            request.session_id,
            request.request_id,
            request.response_id,
            request.epoch,
            {"data_plane_request_id": request.request_id, "end_of_turn": True},
        )
    ]
    assert omni.fallback_failures == []


@pytest.mark.asyncio
async def test_fallback_stream_without_done_fails_instead_of_synthesizing_success() -> None:
    omni = FakeOmni()
    chat_service = FakeChatService(['data: {"choices": [{"delta": {"content": "partial"}}]}\n\n'])
    handler = _handler(omni, chat_service=chat_service)
    request = _fallback_request()

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(task, timeout=2.0)

    assert [output[4]["text"] for output in omni.fallback_outputs if "text" in output[4]] == ["partial"]
    assert not any(output[4].get("end_of_turn") for output in omni.fallback_outputs)
    assert omni.fallback_failures == [
        (
            request.session_id,
            request.request_id,
            request.response_id,
            request.epoch,
            "chat fallback stream ended before [DONE]",
            "fallback_stream_incomplete",
        )
    ]


@pytest.mark.asyncio
async def test_malformed_fallback_sse_fails_without_synthesizing_success() -> None:
    omni = FakeOmni()
    chat_service = FakeChatService(["data: {not-json}\n\n"])
    handler = _handler(omni, chat_service=chat_service)
    request = _fallback_request()

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(task, timeout=2.0)

    assert omni.fallback_outputs == []
    assert omni.fallback_failures == [
        (
            request.session_id,
            request.request_id,
            request.response_id,
            request.epoch,
            "malformed chat fallback SSE payload",
            "fallback_malformed_chunk",
        )
    ]


@pytest.mark.asyncio
async def test_fallback_cancel_stops_chat_stream_without_sending_late_output() -> None:
    omni = FakeOmni()
    chat_service = BlockingChatService()
    handler = _handler(omni, chat_service=chat_service)
    request = _fallback_request()

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(chat_service.started.wait(), timeout=2.0)

    omni.fallback_sink(
        DuplexSessionFallbackCancelMessage(
            session_id=request.session_id,
            request_id=request.request_id,
            response_id=request.response_id,
            epoch=request.epoch,
        )
    )
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    assert task.cancelled()
    assert chat_service.cancelled.is_set()
    assert omni.fallback_started == [(request.session_id, request.request_id, request.response_id, request.epoch)]
    assert omni.fallback_outputs == []
    assert omni.fallback_failures == []


@pytest.mark.asyncio
async def test_handler_close_is_idempotent_and_ignores_late_fallback_messages() -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    request = _fallback_request()
    sink = omni.fallback_sink

    assert sink is not None
    await handler.close()
    await handler.close()
    sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    await asyncio.sleep(0)

    assert handler._fallback_tasks == {}
    assert omni.fallback_failures == []


@pytest.mark.asyncio
async def test_stale_fallback_cancel_does_not_cancel_a_replacement_task() -> None:
    omni = FakeOmni()
    chat_service = BlockingChatService()
    handler = _handler(omni, chat_service=chat_service)
    request = _fallback_request()
    replacement = replace(request, request_id="duplex-fallback-sid-0-2", response_id="resp-sid-0-2")

    assert omni.fallback_sink is not None
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=request.session_id, request=request))
    first_task = handler._fallback_tasks[request.session_id]
    await asyncio.wait_for(chat_service.started.wait(), timeout=2.0)
    omni.fallback_sink(DuplexSessionFallbackRequestMessage(session_id=replacement.session_id, request=replacement))
    replacement_task = handler._fallback_tasks[request.session_id]
    await asyncio.sleep(0)

    omni.fallback_sink(
        DuplexSessionFallbackCancelMessage(
            session_id=request.session_id,
            request_id=request.request_id,
            response_id=request.response_id,
            epoch=request.epoch,
        )
    )
    await asyncio.sleep(0)

    assert first_task.cancelled() or first_task.done()
    assert not replacement_task.done()
    await handler.close()


async def _open(
    handler: OmniDuplexSessionHandler, omni: FakeOmni, **session: Any
) -> tuple[FakeWebSocket, FakeHandle, asyncio.Task]:
    ws = FakeWebSocket({"duplex": "1", "autostart": "0"})
    task = asyncio.create_task(handler.handle_realtime_session(ws))
    ws.feed(_session_update(**session))
    created = await ws.wait_for("session.created")
    handle = omni.handles[created["session"]["id"]]
    return ws, handle, task


# --------------------------------------------------------------------------- #
# Handshake and commands                                                      #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("route_name", ["realtime_websocket", "duplex_websocket"])
async def test_transport_accepts_before_warmup_but_session_open_waits(route_name: str) -> None:
    from vllm_omni.entrypoints.openai import api_server

    accepted = asyncio.Event()

    class HandshakeSocket(FakeWebSocket):
        async def accept(self) -> None:
            await super().accept()
            accepted.set()

    omni = FakeOmni()
    ws = HandshakeSocket({"duplex": "1", "autostart": "0"})
    warmup_done = asyncio.Event()
    ws.app.state.duplex_warmup_done = warmup_done
    ws.app.state.openai_serving_duplex = _handler(omni)
    ws.feed(_session_update())
    task = asyncio.create_task(getattr(api_server, route_name)(ws))
    try:
        await asyncio.wait_for(accepted.wait(), timeout=1.0)
        assert not omni.handles
        assert not ws.sent
        warmup_done.set()
        await ws.wait_for("session.created")
        assert len(omni.handles) == 1
    finally:
        warmup_done.set()
        ws.disconnect()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_session_update_opens_a_session_and_announces_the_server_id() -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni, session_id="mine", instructions="hi")

    assert ws.accepted
    created = ws.sent[0]
    assert created["type"] == "session.created"
    assert created["session"]["id"] == handle.session_id != "mine"
    assert created["attachment_generation"] == 1
    assert isinstance(created["resume_token"], str) and created["resume_token"]
    assert "incarnation" not in created
    assert "server_event_seq" not in created
    # The whole session object went to open_session; the id inside it is ignored there.
    assert omni.opened == [
        {"model": "test-model", "modalities": ["audio", "text"], "session_id": "mine", "instructions": "hi"}
    ]

    ws.feed({"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x00\x01" * 8).decode("ascii")})
    ws.feed({"type": "input_audio_buffer.commit", "event_id": "evt-c"})
    await asyncio.sleep(0.05)
    assert [type(command) for command in handle.commands] == [commands.AppendAudio, commands.Commit]
    assert handle.commands[1].event_id == "evt-c"

    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)
    # A resumable session is detached (engine-owned grace), not closed.
    assert omni.detached == [handle.session_id]
    assert handle.close_reasons == []


@pytest.mark.asyncio
async def test_session_events_are_journaled_and_sent_in_order() -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)

    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="aGk="))
    delta = await ws.wait_for("response.output_audio.delta")
    assert delta["delta"] == "aGk=" and delta["server_event_seq"] == 1

    ws.feed({"type": "session.event_ack", "server_event_seq": 1})
    ws.feed({"type": "session.event_ack", "server_event_seq": 9, "event_id": "evt-ack"})
    error = await ws.wait_for("error")
    assert error["error"]["code"] == "invalid_event_ack" and error["error"]["event_id"] == "evt-ack"

    await handle.close(reason="client_close")
    closed = await ws.wait_for("session.closed")
    assert closed["reason"] == "client_close"
    await asyncio.wait_for(task, timeout=2.0)
    assert ws.closed[0][1] == "client_close"


@pytest.mark.asyncio
async def test_envelope_errors_are_answered_locally_without_touching_the_session() -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)

    ws.feed("not json")
    ws.feed("x" * (MAX_EVENT_BYTES + 1))
    ws.feed({"type": "totally.unknown", "event_id": "evt-u"})
    ws.feed({"type": "session.resume", "event_id": "evt-r"})
    ws.feed({"type": "playback.ack", "event_id": "evt-p"})  # played_ms missing
    await asyncio.sleep(0.1)

    codes = [payload["error"]["code"] for payload in ws.sent if payload["type"] == "error"]
    assert codes == ["invalid_json", "event_too_large", "unknown_event", "unsupported_session_resume", "bad_event"]
    errors = [payload for payload in ws.sent if payload["type"] == "error"]
    assert errors[2]["error"]["event_id"] == "evt-u"
    assert errors[4]["error"]["event_id"] == "evt-p"
    assert handle.commands == []
    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "retryable", "error_type"),
    [("resource_exhausted", True, "rate_limit_error"), ("invalid_session_config", False, "invalid_request_error")],
)
async def test_open_rejection_reports_retryability_and_handler_returns(
    code: str, retryable: bool, error_type: str
) -> None:
    omni = FakeOmni()
    omni.open_error = DuplexSessionError("open rejected", code=code, retryable=retryable)
    handler = _handler(omni)
    ws = FakeWebSocket({"duplex": "1"})
    task = asyncio.create_task(handler.handle_realtime_session(ws))
    ws.feed(_session_update())
    await asyncio.wait_for(task, timeout=2.0)
    assert ws.types() == ["error"]
    assert ws.sent[0]["error"] == {
        "type": error_type,
        "code": code,
        "message": "open rejected",
        "retryable": retryable,
    }


def test_transport_error_without_retryable_preserves_existing_fields() -> None:
    payload = RealtimeEnvelope.error_payload("bad_event", "invalid input", event_id="client-event", param="audio")
    assert payload["type"] == "error"
    assert payload["error"] == {
        "type": "invalid_request_error",
        "code": "bad_event",
        "message": "invalid input",
        "event_id": "client-event",
        "param": "audio",
    }


@pytest.mark.asyncio
async def test_config_timeout_and_first_message_validation() -> None:
    omni = FakeOmni()
    handler = _handler(omni, config_timeout_s=0.05)
    ws = FakeWebSocket({"duplex": "1"})
    await asyncio.wait_for(handler.handle_realtime_session(ws), timeout=2.0)
    assert ws.sent[0]["error"]["code"] == "config_timeout"

    ws = FakeWebSocket({"duplex": "1"})
    task = asyncio.create_task(handler.handle_realtime_session(ws))
    ws.feed("{not json")
    await asyncio.wait_for(task, timeout=2.0)
    assert ws.sent[0]["error"]["code"] == "invalid_json"
    assert omni.opened == []


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1])
async def test_nonpositive_duplex_config_timeout_accepts_session_update(timeout):
    omni = FakeOmni()
    handler = _handler(omni, config_timeout_s=timeout)
    ws, handle, task = await _open(handler, omni)
    assert ws.types() == ["session.created"]
    ws.disconnect()
    await asyncio.wait_for(task, 2)
    assert omni.detached == [handle.session_id]


@pytest.mark.asyncio
async def test_idle_timeout_detaches_a_resumable_session_like_a_disconnect() -> None:
    omni = FakeOmni(idle_timeout_s=0.05)
    handler = _handler(omni, idle_timeout_s=0.05)
    ws, handle, task = await _open(handler, omni)

    await asyncio.wait_for(task, timeout=2.0)
    # Serving makes no session-lifetime decision: the engine lease decides
    # whether a silent, detached session expires.
    assert handle.close_reasons == []
    assert omni.detached == [handle.session_id]


@pytest.mark.asyncio
async def test_idle_timeout_closes_a_non_resumable_session() -> None:
    omni = FakeOmni(idle_timeout_s=0.05, resumable=False)
    handler = _handler(omni, idle_timeout_s=0.05)
    ws, handle, task = await _open(handler, omni)

    await asyncio.wait_for(task, timeout=2.0)
    assert handle.close_reasons == ["disconnect"]
    assert omni.detached == []


@pytest.mark.asyncio
async def test_transport_send_failure_detaches_the_session_instead_of_closing_it() -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)

    # Only the write half dies, so the pump's send is the one and only report
    # of the broken socket (the reader is still parked on receive).
    ws.break_sends()
    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="aGk="))
    await asyncio.sleep(0.05)

    # The engine session is alive and resumable, so this is a disconnect of
    # the current attachment, not a session close; the pump keeps journaling.
    assert handle.close_reasons == []
    assert omni.detached == [handle.session_id]
    assert not handler._pumps[handle.session_id].done()

    # The reader sees the same broken socket a moment later. The attachment is
    # already gone, so this must not detach a second time: another detach would
    # restart the engine's disconnect grace window.
    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)
    assert omni.detached == [handle.session_id]
    assert handle.close_reasons == []

    handle.deliver(SessionClosed(session_id=handle.session_id, reason="client_close"))
    await asyncio.sleep(0.05)
    assert handle.session_id not in handler._pumps


@pytest.mark.asyncio
async def test_control_reply_serializes_mapping(mocker) -> None:
    omni = FakeOmni()
    ws, handle, task = await _open(_handler(omni), omni)
    payload = {"type": "error", "code": "invalid_json"}
    mocker.patch.object(RealtimeEnvelope, "error_payload", return_value=MappingProxyType(payload))

    try:
        ws.feed("invalid json")
        assert await ws.wait_for("error") == payload
        assert handle.close_reasons == []
    finally:
        await handle.close()
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("response already completed"), BrokenPipeError()])
async def test_closed_control_reply_detaches_and_can_resume(mocker, failure: Exception) -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    send = mocker.patch.object(ws, "send_json", side_effect=failure)
    ws.feed("invalid json")
    await asyncio.wait_for(task, timeout=2.0)

    assert send.await_count == 1
    assert handle.close_reasons == []
    assert omni.detached == [handle.session_id]
    replacement, reader = await _resume(handler, handle.session_id, token)
    await replacement.wait_for("session.resumed")
    await handle.close()
    await replacement.wait_for("session.closed")
    await asyncio.wait_for(reader, timeout=2.0)


@pytest.mark.asyncio
async def test_session_created_send_failure_closes_instead_of_detaching() -> None:
    """If ``session.created`` never reaches the client, serving must close (#7636 #9).

    Covers the serving branch only (close vs detach). Production admission is
    released when ``handle.close()`` waits for ``session.closed`` after cleanup.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws = FakeWebSocket({"duplex": "1", "autostart": "0"})
    # Fail every wire send before ``session.created`` is pumped out.
    ws.break_sends()
    task = asyncio.create_task(handler.handle_realtime_session(ws))
    ws.feed(_session_update())
    await asyncio.wait_for(task, timeout=2.0)

    assert len(omni.handles) == 1
    handle = next(iter(omni.handles.values()))
    assert handle.closed
    assert handle.close_reasons == ["session_created_undelivered"]
    assert omni.detached == []
    assert "session.created" not in ws.types()


async def _wait_until(predicate, *, timeout_s: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("timed out waiting for condition")


@pytest.mark.asyncio
async def test_disconnect_before_session_created_closes_instead_of_staying_detached() -> None:
    """Reader drop before the pump sends ``session.created`` must close (#7636 #9).

    ``send_event`` does not raise when the attachment is already gone and the
    event is unjournaled. Delivery is the transport callback, not a journal write.
    """
    release = asyncio.Event()
    omni = FakeOmni()
    omni.hold_events = release
    handler = _handler(omni)
    ws = FakeWebSocket({"duplex": "1", "autostart": "0"})
    task = asyncio.create_task(handler.handle_realtime_session(ws))
    ws.feed(_session_update())
    await _wait_until(lambda: bool(omni.handles) and bool(handler._pumps))
    await asyncio.sleep(0.05)
    assert "session.created" not in ws.types()

    ws.disconnect()
    await _wait_until(lambda: bool(omni.detached))
    handle = next(iter(omni.handles.values()))
    # Detach alone would keep the admission slot. The pump has not run yet.
    assert handle.close_reasons == []
    assert not handle.closed

    release.set()
    # The websocket task ends on disconnect. The session pump is separate and
    # only then emits ``session.created`` into a detached registry.
    await _wait_until(lambda: handle.closed)
    if not task.done():
        await asyncio.wait_for(task, timeout=2.0)
    assert handle.closed
    assert handle.close_reasons == ["session_created_undelivered"]
    assert omni.detached == [handle.session_id]
    assert "session.created" not in ws.types()


@pytest.mark.asyncio
async def test_non_resumable_session_is_closed_on_disconnect() -> None:
    omni = FakeOmni(resumable=False)
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    assert "resume_token" not in ws.sent[0]

    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)
    assert handle.close_reasons == ["disconnect"]
    assert omni.detached == []


@pytest.mark.asyncio
async def test_a_client_close_still_delivers_session_closed_before_the_socket_goes() -> None:
    """The read loop must not outrun the pump's terminal event.

    ``DuplexSessionHandle._deliver`` queues ``SessionClosed`` and marks the
    handle closed in one synchronous step, so ``handle.closed`` is already true
    while the event is still sitting in the outbox. ``_read_loop`` loops on
    exactly that flag: it returned, the endpoint returned, and the ASGI server
    tore the socket down with ``session.closed`` unsent -- the client saw an
    abrupt close (no close frame) instead of the terminal event it was waiting
    for.

    The teardown is what makes this observable, so it is modelled here: a real
    connection stops accepting writes the moment the endpoint returns, which is
    why a pump that is merely *still scheduled* is already too late.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws = FakeWebSocket({"duplex": "1", "autostart": "0"})

    async def serve() -> None:
        try:
            await handler.handle_realtime_session(ws)
        finally:
            # The ASGI server drops the connection when the endpoint returns;
            # anything the pump writes after this never reaches the client.
            ws.break_sends()

    task = asyncio.create_task(serve())
    ws.feed(_session_update())
    created = await ws.wait_for("session.created")
    handle = omni.handles[created["session"]["id"]]
    submit = handle.submit

    async def closing_submit(command: commands.DuplexCommand) -> None:
        await submit(command)
        if isinstance(command, commands.CloseSession):
            # Same order as the real handle: queue the event, then flip the flag.
            handle.deliver(SessionClosed(session_id=handle.session_id, reason="client_close"))
            handle.closed = True

    handle.submit = closing_submit  # type: ignore[method-assign]

    ws.feed({"type": "session.close"})
    await asyncio.wait_for(task, timeout=2.0)

    assert ws.types()[-1] == "session.closed", f"terminal event never reached the wire: {ws.types()}"
    assert ws.closed and ws.closed[0][0] == 1000, "the socket must close with a normal close frame"


# --------------------------------------------------------------------------- #
# Resume and takeover                                                         #
# --------------------------------------------------------------------------- #


async def _resume(
    handler: OmniDuplexSessionHandler,
    session_id: str,
    token: str,
    *,
    last_seq: int = 0,
) -> tuple[FakeWebSocket, asyncio.Task]:
    ws = FakeWebSocket({"duplex": "1", "resume": "1"})
    task = asyncio.create_task(handler.handle_realtime_session(ws))
    ws.feed(
        {
            "type": "session.resume",
            "session_id": session_id,
            "resume_token": token,
            "last_received_server_event_seq": last_seq,
        }
    )
    return ws, task


@pytest.mark.asyncio
async def test_resume_after_disconnect_replays_missed_events_and_rotates_the_token() -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="one"))
    await ws.wait_for("response.output_audio.delta")
    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)
    assert omni.detached == [handle.session_id]
    # Emitted while detached: journaled for replay only.
    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="two"))
    await asyncio.sleep(0.05)

    ws2, task2 = await _resume(handler, handle.session_id, token, last_seq=1)
    resumed = await ws2.wait_for("session.resumed")
    assert resumed["session_id"] == handle.session_id
    assert resumed["attachment_generation"] == 2
    assert resumed["resume_token"] != token
    assert "incarnation" not in resumed
    replayed = await ws2.wait_for("response.output_audio.delta")
    assert replayed["delta"] == "two" and replayed["server_event_seq"] == 2
    assert omni.resumed == [(handle.session_id, 0)]

    # The old token is revoked by the rotation.
    ws3, task3 = await _resume(handler, handle.session_id, token)
    await asyncio.wait_for(task3, timeout=2.0)
    assert ws3.sent[0]["error"]["code"] == "invalid_resume_token"

    ws2.feed({"type": "session.close"})
    await asyncio.sleep(0.05)
    ws2.disconnect()
    await asyncio.wait_for(task2, timeout=2.0)


@pytest.mark.asyncio
async def test_resume_takes_over_a_live_attachment() -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]

    ws2, task2 = await _resume(handler, handle.session_id, token)
    await ws2.wait_for("session.resumed")
    replaced = await ws.wait_for("session.replaced")
    assert replaced["attachment_generation"] == 1
    assert ws.closed and ws.closed[0][1] == "session_replaced"
    # The replaced socket's later input is ignored; the new one drives the session.
    ws.feed({"type": "input_audio_buffer.clear"})
    ws2.feed({"type": "input_audio_buffer.clear", "event_id": "evt-new"})
    await asyncio.sleep(0.05)
    assert [command.event_id for command in handle.commands] == ["evt-new"]
    await asyncio.wait_for(task, timeout=2.0)

    ws2.disconnect()
    await asyncio.wait_for(task2, timeout=2.0)
    assert omni.detached == [handle.session_id]


@pytest.mark.asyncio
async def test_resume_validation_errors() -> None:
    omni = FakeOmni()
    handler = _handler(omni)
    ws = FakeWebSocket({"duplex": "1", "resume": "1"})
    task = asyncio.create_task(handler.handle_realtime_session(ws))
    ws.feed({"type": "session.resume", "session_id": "duplex-x"})
    await asyncio.wait_for(task, timeout=2.0)
    assert ws.sent[0]["error"]["code"] == "invalid_session_resume"

    ws, task = await _resume(handler, "duplex-unknown", "token")
    await asyncio.wait_for(task, timeout=2.0)
    assert ws.sent[0]["error"]["code"] == "session_resume_expired"


@pytest.mark.asyncio
async def test_journal_overflow_degrades_to_live_delivery_with_resync_required() -> None:
    omni = FakeOmni(replay_max_bytes=256)
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)

    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="x" * 400))
    resync = await ws.wait_for("session.resync_required")
    assert resync["reason"] == "journal_overflow"
    delta = await ws.wait_for("response.output_audio.delta")
    assert "server_event_seq" not in delta
    assert ws.types().index("session.resync_required") < ws.types().index("response.output_audio.delta")

    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)


# --------------------------------------------------------------------------- #
# Envelope helpers                                                            #
# --------------------------------------------------------------------------- #


def test_realtime_envelope_query_rules() -> None:
    envelope = RealtimeEnvelope.from_query_params({"model": "m"})
    assert envelope.initial_open_payload() == {"model": "m"}
    assert envelope.initial_open_payload() is None  # autostart happens once

    envelope = RealtimeEnvelope.from_query_params({"model": "m", "autostart": "0"})
    assert envelope.resume_only is True
    assert envelope.initial_open_payload() is None
    assert RealtimeEnvelope.from_query_params({"resume": "1"}).resume_only is True
    assert RealtimeEnvelope.from_query_params({"session_id": "mine"}).default_session_payload() == {"model": None}


def test_realtime_envelope_first_message_classification() -> None:
    envelope = RealtimeEnvelope.from_query_params({"model": "m", "autostart": "0"})
    resume = envelope.first_message({"type": "session.resume", "session_id": "s"})
    assert resume.kind == "resume" and resume.resume_payload["session_id"] == "s"

    envelope = RealtimeEnvelope.from_query_params({"model": "m", "autostart": "0"})
    opened = envelope.first_message({"type": "session.update", "session": {"model": "x", "instructions": "hi"}})
    assert opened.kind == "open" and opened.session_payload == {"model": "x", "instructions": "hi"}
    assert opened.pending_command_payload is None

    envelope = RealtimeEnvelope.from_query_params({"model": "m", "autostart": "0"})
    autostarted = envelope.first_message({"type": "input_audio_buffer.commit"})
    assert autostarted.kind == "open" and autostarted.session_payload == {"model": "m"}
    assert autostarted.pending_command_payload == {"type": "input_audio_buffer.commit"}


def test_session_update_does_not_mutate_defaults_until_accepted() -> None:
    """#7636 Issue 10: rejected session.update must not change append decode defaults."""
    envelope = RealtimeEnvelope.from_query_params({"model": "m"})
    assert envelope.defaults.input_audio_format == "pcm16"

    envelope.translate(
        {
            "type": "session.update",
            "session": {"model": "another-model", "input_audio_format": "pcm_f32le"},
        }
    )
    # Engine would reject the model change; wire defaults stay pcm16 until session.updated.
    assert envelope.defaults.input_audio_format == "pcm16"

    envelope.apply_accepted_session({"input_audio_format": "pcm_f32le"})
    assert envelope.defaults.input_audio_format == "pcm_f32le"


def _append(audio: bytes) -> dict[str, object]:
    return {"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode("ascii")}


def _decoded_audio_nbytes(command: commands.DuplexCommand) -> int:
    audio = command.audio
    if isinstance(audio, str):
        return len(base64.b64decode(audio))
    return len(audio)


@pytest.mark.asyncio
async def test_queued_session_updated_applies_before_next_append_while_send_is_delayed() -> None:
    """#7996 review: a blocked outbound send must not leave the next append on the old format.

    The engine has already queued ``session.updated``. The pump is still
    delivering an earlier event, so it has not applied the new defaults yet.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    release = asyncio.Event()
    sending = asyncio.Event()
    original_send = ws.send_json

    async def blocked_send(payload: dict[str, Any]) -> None:
        sending.set()
        await release.wait()
        await original_send(payload)

    ws.send_json = blocked_send  # type: ignore[method-assign]
    try:
        handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="aGk="))
        await asyncio.wait_for(sending.wait(), timeout=2.0)

        handle.deliver(SessionUpdated(session={"input_audio_format": "pcm_f32le"}))
        assert "session.updated" not in ws.types()
        ws.feed(_append(b"\x00" * 8))
        accepted = await _next_append(handle)
        # The queued session.updated is applied before this translate, so the
        # 8 float32 bytes are kept instead of being read as pcm16.
        assert accepted.format == "pcm_f32le"
        assert _decoded_audio_nbytes(accepted) == 8
    finally:
        release.set()
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


@pytest.mark.asyncio
async def test_append_waits_for_engine_session_update_before_translate() -> None:
    """A pipelined append waits until the engine accepts or rejects the update.

    ``submit`` only enqueues. Until ``session.updated`` or the matching error
    is enqueued, 8 bytes must not already have been decoded as pcm16.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    try:
        rejected_update = _session_update(input_audio_format="pcm_f32le")
        rejected_update["event_id"] = "upd-reject"
        ws.feed(rejected_update)
        ws.feed(_append(b"\x00" * 8))
        await _next_command(handle, commands.UpdateSession)
        await asyncio.sleep(0.05)
        assert not any(isinstance(command, commands.AppendAudio) for command in handle.commands)

        handle.deliver(ErrorEvent(code="model_update_unsupported", message="rejected", related_event_id="upd-reject"))
        rejected = await _next_append(handle)
        # pcm16 turns 8 bytes into 4 int16 samples, then 16 bytes of float32.
        assert _decoded_audio_nbytes(rejected) == 16

        accepted_update = _session_update(input_audio_format="pcm_f32le")
        accepted_update["event_id"] = "upd-ok"
        ws.feed(accepted_update)
        ws.feed(_append(b"\x00" * 8))
        await _next_command(handle, commands.UpdateSession, after=1)
        await asyncio.sleep(0.05)
        assert len([command for command in handle.commands if isinstance(command, commands.AppendAudio)]) == 1

        handle.deliver(SessionUpdated(session={"input_audio_format": "pcm_f32le"}))
        accepted = await _next_append(handle, after=1)
        assert accepted.format == "pcm_f32le"
        assert _decoded_audio_nbytes(accepted) == 8
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", ["turn.signal", "signal_turn"])
async def test_session_update_alias_waits_for_the_in_flight_update(alias: str) -> None:
    """A ``turn.signal`` session update must not skip an in-flight ``session.update``.

    U1 stays pending. U2 arrives as an alias. U1's acceptance must not release
    an append that is waiting for U2, or eight float32 bytes are decoded as pcm16.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    try:
        u1 = _session_update(input_audio_format="pcm16")
        u1["event_id"] = "u1"
        ws.feed(u1)
        await _next_command(handle, commands.UpdateSession)
        await asyncio.sleep(0.05)

        ws.feed(
            {
                "type": alias,
                "event": "session.update",
                "event_id": "u2",
                "payload": {"input_audio_format": "pcm_f32le"},
            }
        )
        ws.feed(_append(b"\x00" * 8))
        await asyncio.sleep(0.05)
        assert len([command for command in handle.commands if isinstance(command, commands.UpdateSession)]) == 1
        assert not any(isinstance(command, commands.AppendAudio) for command in handle.commands)

        handle.deliver(SessionUpdated(session={"input_audio_format": "pcm16"}))
        u2 = await _next_command(handle, commands.UpdateSession, after=1)
        assert u2.event_id == "u2"
        await asyncio.sleep(0.05)
        assert not any(isinstance(command, commands.AppendAudio) for command in handle.commands)

        handle.deliver(SessionUpdated(session={"input_audio_format": "pcm_f32le"}))
        accepted = await _next_append(handle)
        assert accepted.format == "pcm_f32le"
        assert _decoded_audio_nbytes(accepted) == 8
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


@pytest.mark.asyncio
async def test_unrelated_error_does_not_release_an_update_that_omitted_event_id() -> None:
    """An earlier error with no related id must not settle a session.update that also omitted one.

    The server stamps an id before submit. Only the error that echoes that id,
    or ``session.updated``, releases the following append.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    try:
        ws.feed(_session_update(input_audio_format="pcm_f32le"))
        ws.feed(_append(b"\x00" * 8))
        update = await _next_command(handle, commands.UpdateSession)
        assert isinstance(update.event_id, str) and update.event_id
        await asyncio.sleep(0.05)
        assert not any(isinstance(command, commands.AppendAudio) for command in handle.commands)

        handle.deliver(ErrorEvent(code="append_failed", message="earlier append", related_event_id=None))
        handle.deliver(ErrorEvent(code="other", message="unrelated", related_event_id="not-this-update"))
        await asyncio.sleep(0.05)
        assert not any(isinstance(command, commands.AppendAudio) for command in handle.commands)

        handle.deliver(
            ErrorEvent(code="model_update_unsupported", message="rejected", related_event_id=update.event_id)
        )
        rejected = await _next_append(handle)
        assert _decoded_audio_nbytes(rejected) == 16
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


@pytest.mark.asyncio
async def test_internal_error_for_this_update_releases_the_following_append() -> None:
    """An uncaught update failure is an ``internal_error`` stamped with that update's id.

    The format change was not accepted, so the following append still uses pcm16.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    try:
        ws.feed(_session_update(input_audio_format="pcm_f32le"))
        ws.feed(_append(b"\x00" * 8))
        update = await _next_command(handle, commands.UpdateSession)
        await asyncio.sleep(0.05)
        assert not any(isinstance(command, commands.AppendAudio) for command in handle.commands)

        handle.deliver(ErrorEvent(code="internal_error", message="update exploded", related_event_id=update.event_id))
        rejected = await _next_append(handle)
        assert _decoded_audio_nbytes(rejected) == 16
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


@pytest.mark.asyncio
async def test_takeover_during_session_update_does_not_submit_the_replaced_append() -> None:
    """A reader that resumes the session while this one waits must not submit the old append.

    The accepted defaults land on the new connection's envelope. The replaced
    socket already has the audio bytes, but it no longer owns the attachment.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    opened_generation = ws.sent[0]["attachment_generation"]
    ws2: FakeWebSocket | None = None
    task2: asyncio.Task | None = None
    try:
        update = _session_update(input_audio_format="pcm_f32le")
        update["event_id"] = "upd-takeover"
        ws.feed(update)
        ws.feed(_append(b"\x00" * 8))
        await _next_command(handle, commands.UpdateSession)
        await asyncio.sleep(0.05)
        assert not any(isinstance(command, commands.AppendAudio) for command in handle.commands)

        ws2, task2 = await _resume(handler, handle.session_id, token)
        await ws2.wait_for("session.resumed")
        assert not await handler._attachment_registry.is_current_attachment(handle.session_id, opened_generation)

        handle.deliver(SessionUpdated(session={"input_audio_format": "pcm_f32le"}))
        await asyncio.sleep(0.05)
        assert not any(isinstance(command, commands.AppendAudio) for command in handle.commands)

        ws2.feed(_append(b"\x00" * 8))
        accepted = await _next_append(handle)
        assert accepted.format == "pcm_f32le"
        assert _decoded_audio_nbytes(accepted) == 8
        assert len([command for command in handle.commands if isinstance(command, commands.AppendAudio)]) == 1
    finally:
        task.cancel()
        if task2 is not None:
            task2.cancel()
        for pending in (task, task2):
            if pending is not None:
                with suppress(asyncio.CancelledError, Exception):
                    await pending


@pytest.mark.asyncio
async def test_an_older_queued_session_updated_does_not_overwrite_a_newer_acceptance() -> None:
    """After A then B are accepted, dequeuing A must not put the wire defaults back on A.

    The reader applies B from the outbox's latest generation before the next
    append. The pump still has A's ``session.updated`` to send; applying that
    dequeued payload alone would revert pcm_f32le to pcm16.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    release = asyncio.Event()
    sending = asyncio.Event()
    original_send = ws.send_json

    async def blocked_send(payload: dict[str, Any]) -> None:
        sending.set()
        await release.wait()
        await original_send(payload)

    ws.send_json = blocked_send  # type: ignore[method-assign]
    try:
        handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="aGk="))
        await asyncio.wait_for(sending.wait(), timeout=2.0)

        handle.deliver(SessionUpdated(session={"input_audio_format": "pcm16", "temperature": 0.2}))
        handle.deliver(SessionUpdated(session={"input_audio_format": "pcm_f32le", "temperature": 0.3}))
        ws.feed(_append(b"\x00" * 8))
        accepted = await _next_append(handle)
        assert accepted.format == "pcm_f32le"
        assert _decoded_audio_nbytes(accepted) == 8

        # Let the pump drain A then B. Defaults must stay on B.
        release.set()
        await asyncio.sleep(0.05)
        ws.feed(_append(b"\x00" * 8))
        second = await _next_append(handle, after=1)
        assert second.format == "pcm_f32le"
        assert _decoded_audio_nbytes(second) == 8
    finally:
        release.set()
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


@pytest.mark.asyncio
async def test_session_update_outcome_survives_a_burst_of_later_errors() -> None:
    """Only the settling event is retained. Unrelated errors do not grow that list.

    The acceptance has to outlive a burst of later errors, or the next append
    waits for an outcome the pump may already have delivered.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    try:
        update = _session_update(input_audio_format="pcm_f32le")
        update["event_id"] = "upd-evict"
        ws.feed(update)
        await _next_command(handle, commands.UpdateSession)

        for index in range(8):
            handle.deliver(ErrorEvent(code="unrelated", message=f"before-{index}", related_event_id="other"))
        assert handle._outbox._retained == []

        handle.deliver(SessionUpdated(session={"input_audio_format": "pcm_f32le"}))
        for index in range(8):
            handle.deliver(ErrorEvent(code="unrelated", message=f"after-{index}", related_event_id="other"))
        assert len(handle._outbox._retained) == 1

        ws.feed(_append(b"\x00" * 8))
        accepted = await _next_append(handle)
        assert accepted.format == "pcm_f32le"
        assert _decoded_audio_nbytes(accepted) == 8
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


async def _next_command(handle: FakeHandle, command_type: type, *, after: int = 0) -> commands.DuplexCommand:
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        matched = [command for command in handle.commands if isinstance(command, command_type)]
        if len(matched) > after:
            return matched[after]
        await asyncio.sleep(0.01)
    raise AssertionError(f"timed out waiting for {command_type.__name__}; commands={handle.commands!r}")


async def _next_append(handle: FakeHandle, *, after: int = 0) -> commands.AppendAudio:
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        appends = [command for command in handle.commands if isinstance(command, commands.AppendAudio)]
        if len(appends) > after:
            return appends[after]
        await asyncio.sleep(0.01)
    raise AssertionError(f"timed out waiting for append; commands={handle.commands!r}")


def test_parse_resume_request_requires_the_three_fields_only() -> None:
    request = parse_resume_request({"session_id": "s", "resume_token": "t", "last_received_server_event_seq": 3})
    assert request is not None
    assert (request.session_id, request.resume_token, request.last_received_server_event_seq) == ("s", "t", 3)
    assert parse_resume_request({"session_id": "s", "resume_token": "t"}).last_received_server_event_seq == 0
    assert parse_resume_request({"session_id": "s", "resume_token": "t", "incarnation": 1}) is not None
    assert parse_resume_request({"session_id": "s"}) is None
    assert parse_resume_request({"session_id": "s", "resume_token": "t", "last_received_server_event_seq": -1}) is None


@pytest.mark.asyncio
async def test_a_resume_that_fails_to_activate_does_not_detach_the_live_attachment() -> None:
    """A rejected resume must roll back only what it owns.

    Two reconnects can both authenticate and both complete the engine resume;
    only one activates. The loser's activation raises, and the rollback used to
    detach the *session*, starting the engine's disconnect grace for the winner
    -- a grace ordinary heartbeats do not clear.

    The activation failure is injected rather than raced for: what is under test
    is the rollback's precondition, not the window that produces it.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    registry = handler._attachment_registry
    try:
        assert await registry.has_attachment(handle.session_id), "the opener is attached"
        detached_before = list(omni.detached)

        async def failing_resume(*args, **kwargs):
            raise RuntimeError("transport activation lost the race")

        original_resume = registry.resume
        registry.resume = failing_resume  # type: ignore[method-assign]
        try:
            ws_lose, task_lose = await _resume(handler, handle.session_id, token)
            error = await ws_lose.wait_for("error")
        finally:
            registry.resume = original_resume  # type: ignore[method-assign]

        assert error["error"]["code"] == "session_resume_conflict"
        assert omni.detached == detached_before, "the loser must not detach the winner"
        assert await registry.has_attachment(handle.session_id), "the winner is still attached"
    finally:
        for pending in (task, locals().get("task_lose")):
            if pending is not None:
                pending.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await pending


# --------------------------------------------------------------------------- #
# Cancelled resume and the engine disconnect grace (#7636 Issue 3)            #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_a_resume_cancelled_during_activation_puts_the_engine_lease_back_into_grace() -> None:
    """``_resume`` resumes the engine lease first; a cancel mid-activation must detach it again.

    The rollback used to catch ``Exception`` only. A handler task cancelled
    while sending ``session.resumed`` or a replay entry left the engine with
    ``detached_at=None`` and the outer handler with no attachment to clean up:
    the reaper reclaimed nothing after the grace, and with one slot the next
    open was refused with ``resource_exhausted``.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)
    assert omni.detached == [handle.session_id]
    registry = handler._attachment_registry

    activating = asyncio.Event()

    async def parked_resume(*args, **kwargs):
        activating.set()
        await asyncio.Event().wait()

    original_resume = registry.resume
    registry.resume = parked_resume  # type: ignore[method-assign]
    try:
        ws2, task2 = await _resume(handler, handle.session_id, token)
        await asyncio.wait_for(activating.wait(), timeout=2.0)
        assert omni.resumed == [(handle.session_id, 0)], "the engine lease was resumed before activation"

        task2.cancel()
        with suppress(asyncio.CancelledError):
            await task2
    finally:
        registry.resume = original_resume  # type: ignore[method-assign]

    # The lease is detached again, so the disconnect grace runs for it.
    assert omni.detached == [handle.session_id, handle.session_id]
    assert not await registry.has_attachment(handle.session_id)
    assert handle.close_reasons == []
    # And the session is still resumable with the token the cancelled attempt presented.
    ws3, task3 = await _resume(handler, handle.session_id, token)
    resumed = await ws3.wait_for("session.resumed")
    assert resumed["session_id"] == handle.session_id
    ws3.disconnect()
    await asyncio.wait_for(task3, timeout=2.0)


@pytest.mark.asyncio
async def test_a_resume_cancelled_after_activation_detaches_the_attachment_it_made() -> None:
    """A cancel after the registry activated the new attachment must undo that attachment too.

    Otherwise the session stays attached to a socket nobody serves, with the
    engine lease resumed: no grace, no expiry, until the idle TTL.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    registry = handler._attachment_registry

    # The takeover notifies the replaced socket after activation; park there.
    notifying = asyncio.Event()

    async def parked_send(payload: dict[str, Any]) -> None:
        notifying.set()
        await asyncio.Event().wait()

    ws.send_json = parked_send  # type: ignore[method-assign]
    ws2, task2 = await _resume(handler, handle.session_id, token)
    await asyncio.wait_for(notifying.wait(), timeout=2.0)
    assert await registry.is_current_attachment(handle.session_id, 2), "the new socket is attached"

    task2.cancel()
    with suppress(asyncio.CancelledError):
        await task2

    assert not await registry.has_attachment(handle.session_id)
    assert omni.detached == [handle.session_id]
    assert handle.close_reasons == []

    task.cancel()
    with suppress(asyncio.CancelledError, Exception):
        await task


@pytest.mark.asyncio
async def test_an_abandoned_resume_never_detaches_the_lease_a_later_resume_owns() -> None:
    """Two connections resuming the same session: the loser's rollback must not touch the winner's lease.

    Interleaving: A has activated and is notifying the socket it replaced; B,
    holding A's rotated token, has completed its engine resume but its RPC
    result has not reached the handler yet, so nothing is attached for B.
    Cancelling A detaches A's registry generation, which used to make the
    engine detach unconditional: it landed on the lease B had just resumed,
    and the reaper expired B after the grace even though it heartbeats. The
    engine now refuses a detach fenced on a generation it has moved past.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    registry = handler._attachment_registry

    # A takes over and parks while notifying the replaced socket (after activation).
    notifying = asyncio.Event()

    async def parked_send(payload: dict[str, Any]) -> None:
        notifying.set()
        await asyncio.Event().wait()

    ws.send_json = parked_send  # type: ignore[method-assign]
    ws_a, task_a = await _resume(handler, handle.session_id, token)
    await asyncio.wait_for(notifying.wait(), timeout=2.0)
    resumed_a = await ws_a.wait_for("session.resumed")
    assert handle.lease_generation == 1

    # B resumes with A's rotated token: the engine applies it, the result is still in flight.
    omni.resume_gate = asyncio.Event()
    ws_b, task_b = await _resume(handler, handle.session_id, resumed_a["resume_token"])
    await asyncio.wait_for(omni.resume_started.wait(), timeout=2.0)
    assert handle.lease_generation == 2

    task_a.cancel()
    with suppress(asyncio.CancelledError):
        await task_a
    assert omni.detached == [], "A's rollback must not detach the lease B resumed"
    assert omni.detach_refused == [(handle.session_id, 1)]
    assert not await registry.has_attachment(handle.session_id), "A's attachment is gone"

    omni.resume_gate.set()
    resumed_b = await ws_b.wait_for("session.resumed")
    assert resumed_b["attachment_generation"] == 3
    assert await registry.is_current_attachment(handle.session_id, 3)
    assert omni.detached == []

    # B's own disconnect detaches the lease B holds.
    ws_b.disconnect()
    await asyncio.wait_for(task_b, timeout=2.0)
    assert omni.detached == [handle.session_id]
    assert omni.detach_refused == [(handle.session_id, 1)]
    task.cancel()
    with suppress(asyncio.CancelledError, Exception):
        await task


@pytest.mark.asyncio
async def test_an_abandoned_takeover_leaves_the_live_connection_serving_and_owning_the_lease() -> None:
    """A takeover cancelled mid-RPC must not put the connection it never replaced into disconnect grace.

    A is attached at generation 0. B's engine resume lands generation 1 and B
    is cancelled before it reaches the registry, so A stays the current
    attachment. Settling B's generation must hand it to A rather than detach
    it: A keeps serving, and A's own disconnect later detaches generation 1,
    which is the lease the engine actually holds.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    registry = handler._attachment_registry

    omni.resume_gate = asyncio.Event()
    ws_b, task_b = await _resume(handler, handle.session_id, token)
    await asyncio.wait_for(omni.resume_started.wait(), timeout=2.0)
    assert handle.lease_generation == 1

    task_b.cancel()
    with suppress(asyncio.CancelledError):
        await task_b
    omni.resume_gate.set()
    await asyncio.gather(*omni.compensations)

    assert omni.detached == [], "A is still serving: its lease must not enter disconnect grace"
    assert omni.detach_refused == []
    assert await registry.is_current_attachment(handle.session_id, 1), "A is still the attachment"
    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="aGk="))
    await ws.wait_for("response.output_audio.delta")

    # A now owns generation 1: its disconnect detaches the lease the engine holds.
    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)
    assert omni.detached == [handle.session_id]
    assert omni.detach_refused == []


@pytest.mark.asyncio
async def test_a_send_failure_detaches_the_failed_sockets_own_lease_not_a_pending_resumes() -> None:
    """The pump's detach is fenced on the lease of the socket whose send failed, captured with it.

    The pump holds the registry's outbound lock while sending to A. B's
    engine resume lands generation 1 meanwhile and B waits for that lock to
    activate. When A's send fails, the pump drops A and must detach A's
    generation 0, which the engine refuses, not B's generation 1, which would
    put B into disconnect grace the moment it activates.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    registry = handler._attachment_registry

    sending = asyncio.Event()
    fail_send = asyncio.Event()

    async def parked_failing_send(payload: dict[str, Any]) -> None:
        sending.set()
        await fail_send.wait()
        raise RuntimeError("socket closed")

    ws.send_json = parked_failing_send  # type: ignore[method-assign]
    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="aGk="))
    await asyncio.wait_for(sending.wait(), timeout=2.0)

    # B: the engine resume lands; activation waits for the outbound lock the pump holds.
    ws_b, task_b = await _resume(handler, handle.session_id, token)
    await asyncio.sleep(0.05)
    assert omni.resumed == [(handle.session_id, 0)]
    assert handle.lease_generation == 1
    assert await registry.is_current_attachment(handle.session_id, 1), "B has not activated yet"

    fail_send.set()
    resumed_b = await ws_b.wait_for("session.resumed")
    assert resumed_b["attachment_generation"] == 2
    assert omni.detached == [], "A's lease (generation 0) is refused, B's lease is untouched"
    assert omni.detach_refused == [(handle.session_id, 0)]
    assert await registry.is_current_attachment(handle.session_id, 2)

    # B serves; its own disconnect detaches the lease it resumed.
    ws_b.disconnect()
    await asyncio.wait_for(task_b, timeout=2.0)
    assert omni.detached == [handle.session_id]
    ws.disconnect()
    with suppress(asyncio.CancelledError, Exception):
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_an_abandoned_resume_goes_to_the_resume_waiting_to_activate_not_the_socket_it_replaces() -> None:
    """Three connections: A sending, B resumed and waiting for the outbound lock, C abandoned mid-RPC.

    C's generation 2 must be parked for B's activation. If it were handed to
    A instead, A's send failure would detach generation 2 (accepted by the
    engine), and B would then activate on a lease already in disconnect grace
    and expire despite heartbeating.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    registry = handler._attachment_registry

    sending = asyncio.Event()
    fail_send = asyncio.Event()

    async def parked_failing_send(payload: dict[str, Any]) -> None:
        sending.set()
        await fail_send.wait()
        raise RuntimeError("socket closed")

    ws.send_json = parked_failing_send  # type: ignore[method-assign]
    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="aGk="))
    await asyncio.wait_for(sending.wait(), timeout=2.0)

    # B: engine resume lands generation 1; activation waits for the lock the pump holds.
    ws_b, task_b = await _resume(handler, handle.session_id, token)
    await asyncio.sleep(0.05)
    assert handle.lease_generation == 1

    # C: same unrotated token, engine resume lands generation 2, cancelled mid-RPC.
    omni.resume_gate = asyncio.Event()
    ws_c, task_c = await _resume(handler, handle.session_id, token)
    await asyncio.wait_for(omni.resume_started.wait(), timeout=2.0)
    assert handle.lease_generation == 2
    task_c.cancel()
    with suppress(asyncio.CancelledError):
        await task_c
    omni.resume_gate.set()
    await asyncio.gather(*omni.compensations)
    assert omni.detached == [] and omni.detach_refused == [], "generation 2 is parked for B"

    # A's send fails: the pump drops A and detaches A's own generation 0, refused.
    fail_send.set()
    resumed_b = await ws_b.wait_for("session.resumed")
    assert resumed_b["attachment_generation"] == 2
    assert omni.detach_refused == [(handle.session_id, 0)]
    assert omni.detached == [], "the lease B serves is untouched"
    assert await registry.is_current_attachment(handle.session_id, 2)

    # B serves generation 2 (inherited from C): its disconnect detaches that lease.
    ws_b.disconnect()
    await asyncio.wait_for(task_b, timeout=2.0)
    assert omni.detached == [handle.session_id]
    assert omni.detach_refused == [(handle.session_id, 0)]
    ws.disconnect()
    with suppress(asyncio.CancelledError, Exception):
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_a_resume_cancelled_during_replay_settles_the_newer_lease_it_was_handed() -> None:
    """Activation rollback must give back the lease the provisional attachment actually owned.

    A resumed generation 1, delivered ``session.resumed`` and is blocked
    replaying events. B, with A's rotated token, resumed generation 2 and was
    cancelled mid-RPC; its settlement handed 2 to A. When A is then cancelled
    during replay, the registry rolls A back; detaching A's own generation 1
    would be refused and generation 2 would never enter disconnect grace.
    """
    omni = FakeOmni()
    handler = _handler(omni)
    ws, handle, task = await _open(handler, omni)
    token = ws.sent[0]["resume_token"]
    registry = handler._attachment_registry
    ws.disconnect()
    await asyncio.wait_for(task, timeout=2.0)
    assert omni.detached == [handle.session_id]
    # Journaled while detached: A's activation has something to replay.
    handle.deliver(AudioDelta(session_id=handle.session_id, response_id="r1", delta="one"))
    await asyncio.sleep(0.05)

    # A: session.resumed goes out, the replay entry parks.
    ws_a = FakeWebSocket({"duplex": "1", "resume": "1"})
    replaying = asyncio.Event()
    sends = 0
    original_send = ws_a.send_json

    async def send_parking_on_replay(payload: dict[str, Any]) -> None:
        nonlocal sends
        sends += 1
        if sends == 2:
            replaying.set()
            await asyncio.Event().wait()
        await original_send(payload)

    ws_a.send_json = send_parking_on_replay  # type: ignore[method-assign]
    task_a = asyncio.create_task(handler.handle_realtime_session(ws_a))
    ws_a.feed(
        {
            "type": "session.resume",
            "session_id": handle.session_id,
            "resume_token": token,
            "last_received_server_event_seq": 0,
        }
    )
    await asyncio.wait_for(replaying.wait(), timeout=2.0)
    resumed_a = await ws_a.wait_for("session.resumed")
    assert handle.lease_generation == 1

    # B: A's rotated token, engine resume lands generation 2, cancelled mid-RPC.
    omni.resume_gate = asyncio.Event()
    ws_b, task_b = await _resume(handler, handle.session_id, resumed_a["resume_token"])
    await asyncio.wait_for(omni.resume_started.wait(), timeout=2.0)
    assert handle.lease_generation == 2
    task_b.cancel()
    with suppress(asyncio.CancelledError):
        await task_b
    omni.resume_gate.set()
    await asyncio.gather(*omni.compensations)
    assert omni.detached == [handle.session_id], "generation 2 went to A's pending activation"

    # A is cancelled during replay: its rollback settles generation 2, the lease A owned.
    task_a.cancel()
    with suppress(asyncio.CancelledError):
        await task_a
    assert not await registry.has_attachment(handle.session_id)
    assert omni.detached == [handle.session_id, handle.session_id]
    assert omni.detach_refused == [], "generation 1 was never detached: the engine would refuse it"
