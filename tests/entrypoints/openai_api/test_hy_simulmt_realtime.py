# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import queue
from uuid import uuid4

import pybase64
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from starlette.websockets import WebSocketDisconnect

from vllm_omni.entrypoints.hy_simulmt import InferenceRequest
from vllm_omni.entrypoints.openai.hy_simulmt_realtime import HySimulMTRealtimeConnection

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_reports_delivered_revision_and_closed_session_metrics(transport):
    client, backend, _ = transport
    names = [
        ("vllm_omni:hy_simulmt_queue_s_count", {"status": "final"}),
        ("vllm_omni:hy_simulmt_inference_s_count", {"status": "final"}),
        ("vllm_omni:hy_simulmt_delivery_s_count", {"status": "final"}),
        ("vllm_omni:hy_simulmt_session_pending_high_water_count", {}),
        ("vllm_omni:hy_simulmt_work_total", {"outcome": "completed"}),
    ]
    before = [REGISTRY.get_sample_value(name, labels) or 0 for name, labels in names]
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        append(ws, samples=1)
        command(ws, {"type": "input_audio_buffer.commit", "final": True})
        assert ws.receive_json()["type"] == "input_audio_buffer.committed"
        request = backend.started.get(timeout=5)
        client.portal.call(backend.finish, request.request_id, "final translation")
        assert ws.receive_json()["status"] == "final"
        assert ws.receive_json()["type"] == "transcription.done"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    after = [REGISTRY.get_sample_value(name, labels) or 0 for name, labels in names]
    assert after == [count + 1 for count in before]


def command(ws, event):
    ws.send_json({"event_id": uuid4().hex, **event})


def test_peer_disconnect_during_server_close(monkeypatch, transport):
    client, _, _ = transport
    close = WebSocket.close

    async def peer_closed(ws, *args, **kwargs):
        await close(ws, *args, **kwargs)
        raise WebSocketDisconnect(code=1006)

    monkeypatch.setattr(WebSocket, "close", peer_closed)
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        command(ws, {"type": "input_audio_buffer.commit", "final": True})
        assert ws.receive_json()["type"] == "transcription.done"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_stalled_append_acknowledgement_aborts_backend(monkeypatch, transport):
    client, backend, _ = transport
    send_json = WebSocket.send_json

    async def stall_acknowledgement(ws, data, mode="text"):
        if data["type"] == "input_audio_buffer.appended":
            await asyncio.Event().wait()
        await send_json(ws, data, mode)

    monkeypatch.setattr(WebSocket, "send_json", stall_acknowledgement)
    monkeypatch.setattr(HySimulMTRealtimeConnection, "SEND_TIMEOUT_SECONDS", 0.2)
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        command(ws, {"type": "input_audio_buffer.append", "audio": pybase64.b64encode(bytes(32)).decode()})
        request = backend.started.get(timeout=5)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert backend.cancelled == [request.request_id]
    assert not backend.pending


class Backend:
    def __init__(self):
        self.started: queue.Queue[InferenceRequest] = queue.Queue()
        self.cancelled = []
        self.pending = {}

    async def infer(self, request: InferenceRequest) -> str:
        future = asyncio.get_running_loop().create_future()
        self.pending[request.request_id] = future
        self.started.put(request)
        return await future

    async def finish(self, request_id, text="translated", error=None):
        future = self.pending.pop(request_id)
        if error:
            future.set_exception(error)
        else:
            future.set_result(text)

    async def cancel(self, request_id):
        self.cancelled.append(request_id)
        future = self.pending.pop(request_id, None)
        if future is not None:
            future.cancel()


@pytest.fixture
def transport():
    backend = Backend()
    app = FastAPI()
    connections = []

    @app.websocket("/v1/realtime")
    async def realtime(ws: WebSocket):
        connection = HySimulMTRealtimeConnection(ws, backend, lambda name: name == "test-model")
        connections.append(connection)
        await connection.handle_connection()

    with TestClient(app) as client:
        yield client, backend, connections


def configure(ws, language="zh", **options):
    assert ws.receive_json()["type"] == "session.created"
    command(
        ws,
        {
            "type": "session.update",
            "session": {
                "model": "test-model",
                "translation": {"language": language, "cadence_ms": 1, **options},
            },
        },
    )
    assert ws.receive_json()["type"] == "session.updated"


def append(ws, samples=16, event_id="audio-1"):
    command(
        ws,
        {
            "type": "input_audio_buffer.append",
            "event_id": event_id,
            "audio": pybase64.b64encode(b"\x00\x01" * samples).decode(),
        },
    )
    event = ws.receive_json()
    assert event["type"] == "input_audio_buffer.appended", event
    assert event["accepted_samples"] == samples
    assert event["request_event_id"] == event_id
    return event


@pytest.mark.parametrize("language", ["zh", "en"])
def test_replacement_final_and_graceful_completion(transport, language):
    client, backend, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws, language)
        append(ws)
        request = backend.started.get(timeout=5)
        assert request.language == language
        client.portal.call(backend.finish, request.request_id, "earlier")
        partial = ws.receive_json()
        assert partial["type"] == "transcription.segment"
        assert partial["text_mode"] == "replacement"
        assert partial["status"] == "partial"
        command(ws, {"type": "input_audio_buffer.commit", "final": True})
        assert ws.receive_json()["type"] == "input_audio_buffer.committed"
        final_request = backend.started.get(timeout=5)
        assert final_request.pcm16 == request.pcm16
        assert final_request.context == "earlier"
        client.portal.call(backend.finish, final_request.request_id, "rewritten")
        final = ws.receive_json()
        assert final["status"] == "final"
        assert final["text"] == "rewritten"
        assert final["segment_id"] == partial["segment_id"]
        assert final["revision_id"] > partial["revision_id"]
        assert ws.receive_json()["text"] == "rewritten"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_commit_race_suppresses_partial_and_preserves_barrier(transport):
    client, backend, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        append(ws)
        partial = backend.started.get(timeout=5)
        command(ws, {"type": "input_audio_buffer.commit"})
        assert ws.receive_json()["type"] == "input_audio_buffer.committed"
        command(ws, {"type": "input_audio_buffer.append", "audio": "AAA="})
        assert ws.receive_json()["type"] == "error"
        client.portal.call(backend.finish, partial.request_id, "obsolete")
        final = backend.started.get(timeout=5)
        client.portal.call(backend.finish, final.request_id, "authoritative")
        event = ws.receive_json()
        assert event["status"] == "final"
        assert event["text"] == "authoritative"
        append(ws)
        next_request = backend.started.get(timeout=5)
        assert next_request.revision.segment_id == 1
        assert next_request.context == "authoritative"


def test_backpressured_final_is_retryable(transport):
    client, backend, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws, max_pending_requests=1)
        append(ws)
        partial = backend.started.get(timeout=5)
        command(ws, {"type": "input_audio_buffer.commit", "final": True})
        assert ws.receive_json()["code"] == "backpressure"
        client.portal.call(backend.finish, partial.request_id, "partial")
        assert ws.receive_json()["status"] == "partial"
        command(ws, {"type": "input_audio_buffer.commit", "final": True})
        assert ws.receive_json()["type"] == "input_audio_buffer.committed"
        final = backend.started.get(timeout=5)
        client.portal.call(backend.finish, final.request_id, "")
        assert ws.receive_json()["text"] == ""
        assert ws.receive_json()["type"] == "transcription.done"


@pytest.mark.parametrize("cancel", [False, True])
def test_cancel_and_disconnect_release_backend_and_buffers(transport, cancel):
    client, backend, connections = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        append(ws)
        request = backend.started.get(timeout=5)
        if cancel:
            command(ws, {"type": "response.cancel"})
            assert ws.receive_json()["response"]["status"] == "cancelled"
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
    assert request.request_id in backend.cancelled
    assert not backend.pending
    assert connections[0]._controller.audio_bytes == 0
    assert connections[0]._controller.context == ""


def test_backend_failure_is_not_success(transport):
    client, backend, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        append(ws, samples=1)
        command(ws, {"type": "input_audio_buffer.commit", "final": True})
        assert ws.receive_json()["type"] == "input_audio_buffer.committed"
        request = backend.started.get(timeout=5)
        client.portal.call(backend.finish, request.request_id, "", RuntimeError("private engine detail"))
        event = ws.receive_json()
        assert event["code"] == "processing_error"
        assert "private" not in event["error"]
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


@pytest.mark.parametrize(
    "translation",
    [
        {},
        {"language": "fr"},
        {"language": "en", "cadence_ms": True},
        {"language": "zh", "reset_ms": 30_001},
        {"language": "zh", "max_pending_requests": 0},
        {"language": "zh", "cadence_ms": 1700, "reset_ms": 1600},
    ],
)
def test_invalid_configuration_does_not_enable_audio(transport, translation):
    client, backend, _ = transport
    with client.websocket_connect("/v1/realtime?model=test-model") as ws:
        ws.receive_json()
        command(ws, {"type": "session.update", "session": {"translation": translation}})
        assert ws.receive_json()["type"] == "error"
        command(ws, {"type": "input_audio_buffer.append", "audio": "AAA="})
        assert ws.receive_json()["type"] == "error"
    assert backend.started.empty()


@pytest.mark.parametrize("audio", ["!@#", "AA==", "", 123, None, "é"])
def test_malformed_pcm_does_not_close_connection(transport, audio):
    client, _, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        command(ws, {"type": "input_audio_buffer.append", "audio": audio})
        assert ws.receive_json()["type"] == "error"
        command(ws, {"type": "input_audio_buffer.commit", "final": True})
        assert ws.receive_json()["text"] == ""


def test_reset_boundary_and_atomic_crossing_rejection(transport):
    client, backend, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws, reset_ms=2)
        command(ws, {"type": "input_audio_buffer.append", "audio": pybase64.b64encode(b"\0" * 66).decode()})
        rejected = ws.receive_json()
        assert rejected["type"] == "error"
        assert rejected["remaining_samples"] == 32
        append(ws, samples=32)
        assert backend.started.empty()  # Boundary takes precedence over partial.
        command(ws, {"type": "input_audio_buffer.commit"})
        assert ws.receive_json()["type"] == "input_audio_buffer.committed"
        request = backend.started.get(timeout=5)
        client.portal.call(backend.finish, request.request_id, "old epoch")
        assert ws.receive_json()["epoch"] == 0
        append(ws)
        request = backend.started.get(timeout=5)
        assert request.revision.epoch == 1
        assert request.context == ""


def test_settings_freeze_and_json_errors(transport):
    client, _, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        ws.send_bytes(b"\0\0")
        assert ws.receive_json()["type"] == "error"
        for payload in ("{", "[]", '"text"'):
            ws.send_text(payload)
            assert ws.receive_json()["type"] == "error"
        append(ws, samples=1)
        command(ws, {"type": "session.update", "session": {}})
        assert "frozen" in ws.receive_json()["error"]


@pytest.mark.parametrize("event_id", [None, "", "x" * 65, 12])
def test_audio_command_id_validated_before_consuming(transport, event_id):
    client, backend, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        ws.send_json({"type": "input_audio_buffer.append", "event_id": event_id, "audio": "AAA="})
        event = ws.receive_json()
        assert event["type"] == "error"
        assert event["request_event_id"] is None
        assert not event["retryable"]
        assert event["remaining_samples"] == 480000
        assert backend.started.empty()
        command(ws, {"type": "input_audio_buffer.commit", "final": True, "event_id": "finish"})
        done = ws.receive_json()
        assert done["type"] == "transcription.done"
        assert done["request_event_id"] == "finish"


@pytest.mark.parametrize(
    "settings",
    [
        {"audio": {"input": {"format": {"rate": 24000}}}},
        {"audio": {"input": {"format": {"channels": True}}}},
        {"audio": {"input": {"format": {"type": "audio/pcmu"}}}},
        {"audio": {"input": {"turn_detection": {"type": "server_vad"}}}},
        {"output_modalities": ["audio"]},
        {"model": "unknown"},
    ],
)
def test_unsupported_session_options(transport, settings):
    client, _, _ = transport
    with client.websocket_connect("/v1/realtime?model=test-model") as ws:
        ws.receive_json()
        command(ws, {"type": "session.update", "session": {"translation": {"language": "en"}, **settings}})
        assert ws.receive_json()["type"] == "error"


def test_oversized_message_and_strict_commit_flag(transport):
    client, _, _ = transport
    with client.websocket_connect("/v1/realtime") as ws:
        configure(ws)
        ws.send_text(" " * (HySimulMTRealtimeConnection.MAX_MESSAGE_CHARS + 1))
        assert ws.receive_json()["type"] == "error"
        command(ws, {"type": "input_audio_buffer.commit", "final": 1})
        assert ws.receive_json()["type"] == "error"
        command(ws, {"type": "input_audio_buffer.commit"})
        assert ws.receive_json()["type"] == "error"


def test_connections_have_independent_lifecycles(transport):
    client, backend, _ = transport
    with client.websocket_connect("/v1/realtime") as first, client.websocket_connect("/v1/realtime") as second:
        configure(first, "en")
        configure(second, "zh")
        append(first)
        request1 = backend.started.get(timeout=5)
        append(second)
        request2 = backend.started.get(timeout=5)
        assert request1.request_id != request2.request_id
        first.send_json({"type": "response.cancel"})
        assert first.receive_json()["response"]["status"] == "cancelled"
        client.portal.call(backend.finish, request2.request_id, "still alive")
        assert second.receive_json()["text"] == "still alive"


@pytest.mark.asyncio
@pytest.mark.parametrize("final", [False, True])
async def test_revision_revalidated_after_transport_write_wait(final):
    """Hold a command write while inference finishes and new work is admitted."""
    from vllm_omni.entrypoints.hy_simulmt import StreamingConfig
    from vllm_omni.entrypoints.hy_simulmt_controller import StreamingSessionController

    delivered = []
    blocked = asyncio.Event()
    emitted = asyncio.Event()

    class Connection(HySimulMTRealtimeConnection):
        async def _send(self, event):
            delivered.append(event)
            emitted.set()

        async def _emit(self, event):
            blocked.set()
            await super()._emit(event)

    backend = Backend()
    connection = Connection(None, backend, lambda _: True)
    controller = StreamingSessionController(StreamingConfig("en", cadence_ms=1), backend, connection._emit)
    connection._controller = controller
    async with connection._writes:
        controller.append_pcm(b"\0" * 32)
        request = await asyncio.to_thread(backend.started.get, True, 5)
        await backend.finish(request.request_id, "stale")
        await asyncio.wait_for(blocked.wait(), 5)
        if final:
            controller.commit()
        else:
            controller.append_pcm(b"\0" * 32)
    newer = await asyncio.to_thread(backend.started.get, True, 5)
    assert [event["text"] for event in delivered] == ([] if final else ["stale"])
    emitted.clear()
    await backend.finish(newer.request_id, "new")
    await asyncio.wait_for(emitted.wait(), 5)
    assert [event["text"] for event in delivered] == (["new"] if final else ["stale", "new"])
    await controller.close()
