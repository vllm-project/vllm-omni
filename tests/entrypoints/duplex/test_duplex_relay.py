# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial

import pytest
from fastapi import WebSocket
from opentelemetry import trace
from starlette.types import Message
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.frames import Frame, Opcode

from tests.engine.duplex.test_session_manager import Harness, PlacementStagePort
from tests.entrypoints.duplex.test_duplex_serving import FakeOmni, _handler
from vllm_omni.engine.duplex.messages import DuplexSessionError
from vllm_omni.engine.duplex.session import manager as session_manager
from vllm_omni.entrypoints.duplex import relay
from vllm_omni.entrypoints.openai.realtime.duplex.realtime_input import RealtimeEnvelope
from vllm_omni.tracing import capture_trace_headers

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class Owner:
    def __init__(self, index):
        self.index = index
        self.active = 0
        self.report = 1
        self.opens = 0
        self.ready = True
        self.reachable = True
        self.trace_headers = {}
        self.gate = None
        self.close = None
        self.suppress_reply = False
        self.started = asyncio.Event()
        self.released = asyncio.Event()
        self.fail_after_open = False

    async def capacity(self):
        return self.report

    async def handle(self, websocket, *, relay_refusal):
        await websocket.accept()
        envelope = RealtimeEnvelope.from_query_params(websocket.query_params)
        settings = envelope.initial_open_payload()
        if settings is None:
            settings = envelope.first_message(await websocket.receive_json()).session_payload
        self.opens += 1
        self.trace_headers = capture_trace_headers()
        if settings["model"] == "invalid":
            await websocket.send_json(envelope.error_payload("invalid_session_config", "Invalid model"))
            return
        if self.active:
            await relay_refusal(envelope.error_payload("resource_exhausted", "Full", retryable=True))
            return
        self.active += 1
        self.started.set()
        try:
            if self.gate:
                await self.gate.wait()
            if self.fail_after_open:
                await websocket.close(code=1011)
                return
            if self.suppress_reply:
                await asyncio.Event().wait()
            await websocket.send_json({"type": "session.created", "owner": self.index})
            if self.close:
                await websocket.close(*self.close)
                return
            while True:
                frame = await websocket.receive()
                if frame["type"] == "websocket.disconnect":
                    return
                await websocket.send_text(frame["text"])
        finally:
            self.active -= 1
            self.released.set()


class Client:
    def __init__(self, query):
        self.incoming: asyncio.Queue[Message] = asyncio.Queue()
        self.outgoing: asyncio.Queue[Message] = asyncio.Queue()
        self.incoming.put_nowait({"type": "websocket.connect"})
        self.socket = WebSocket(
            {"type": "websocket", "scheme": "ws", "path": "/v1/realtime", "query_string": query.encode()},
            self.incoming.get,
            self.outgoing.put,
        )

    def send(self, payload):
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(payload)})

    async def receive(self):
        while True:
            message = await asyncio.wait_for(self.outgoing.get(), timeout=3)
            if message["type"] == "websocket.send":
                return json.loads(message["text"])
            assert message["type"] == "websocket.accept", message

    def close(self):
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})


@pytest.fixture
def topology(monkeypatch):
    @asynccontextmanager
    async def start(*, timeout=2, index=0):
        owners = [Owner(0), Owner(1)]
        async with AsyncExitStack() as stack:
            paths = []
            for owner in owners:
                peer = partial(
                    relay.serve_relay_peer, capacity=owner.capacity, ready=lambda o=owner: o.ready, handle=owner.handle
                )
                server = await stack.enter_async_context(serve(peer, "127.0.0.1", 0, compression=None))
                port = server.sockets[0].getsockname()[1]
                paths.append(f"ws://127.0.0.1:{port}")

            def dial(path, target, *, headers=None):
                assert path != paths[index], "The accepting worker should never connect to itself"
                if not owners[paths.index(path)].reachable:
                    raise OSError("owner unavailable")
                return connect(path + target, compression=None, proxy=None, additional_headers=headers)

            monkeypatch.setattr(relay, "_connect", dial)
            router = relay.DuplexRelay(
                paths,
                index,
                ready=lambda: owners[index].ready,
                capacity=owners[index].capacity,
                handle=owners[index].handle,
                admission_timeout=timeout,
            )

            @asynccontextmanager
            async def open_client(*, autostart=True, model="fake"):
                query = f"duplex=1&model={model}" if autostart else "duplex=1&autostart=0"
                client = Client(query)
                task = asyncio.create_task(router.handle(client.socket))
                if not autostart:
                    client.send({"type": "session.update", "session": {"model": model}})
                try:
                    yield client
                finally:
                    client.close()
                    await asyncio.wait_for(task, timeout=3)

            yield owners, open_client

    return start


@pytest.mark.asyncio
@pytest.mark.parametrize("autostart", [True, False])
async def test_stale_full_report_still_reaches_free_owner(topology, autostart):
    async with topology() as (owners, open_client):
        owners[1].report = 0
        async with open_client(autostart=autostart) as first, open_client(autostart=autostart) as second:
            replies = await asyncio.gather(first.receive(), second.receive())
            assert sorted(reply["owner"] for reply in replies) == [0, 1]
            async with open_client(autostart=autostart) as full:
                assert (await full.receive())["error"]["code"] == "resource_exhausted"
            second.send({"type": "audio", "delta": "ordered"})
            assert await second.receive() == {"type": "audio", "delta": "ordered"}
        await asyncio.gather(*(asyncio.wait_for(owner.released.wait(), 3) for owner in owners))
        async with open_client(autostart=autostart) as reused:
            assert (await reused.receive())["type"] == "session.created"


@pytest.mark.asyncio
async def test_two_opens_race_for_one_slot(topology):
    async with topology() as (owners, open_client):
        async with open_client() as existing:
            assert (await existing.receive())["owner"] == 0
            owners[0].report = 0
            async with open_client() as first, open_client() as second:
                replies = await asyncio.gather(first.receive(), second.receive())
                accepted = [reply for reply in replies if reply["type"] == "session.created"]
                rejected = [reply for reply in replies if reply["type"] == "error"]
                assert accepted == [{"type": "session.created", "owner": 1}]
                assert len(rejected) == 1 and rejected[0]["error"]["code"] == "resource_exhausted"


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("interrupt", ["timeout", "disconnect", "pipelined_disconnect", "owner_close"])
async def test_interrupted_open_cleans_up_without_a_second_open(topology, interrupt, index):
    async with topology(timeout=0.5 if interrupt == "timeout" else 2) as (owners, open_client):
        owners[index].report = 2
        owners[index].suppress_reply = True
        owners[index].fail_after_open = interrupt == "owner_close"
        async with open_client() as client:
            await asyncio.wait_for(owners[index].started.wait(), 3)
            if interrupt == "pipelined_disconnect":
                client.send({"type": "input_audio_buffer.append", "audio": "AAAA"})
                client.close()
                await asyncio.wait_for(owners[index].released.wait(), 1)
            elif interrupt != "disconnect":
                assert (await client.receive())["error"]["code"] == "timeout"
        await asyncio.wait_for(owners[index].released.wait(), 3)
        assert owners[index].active == 0
        assert owners[1 - index].opens == 0
        owners[index].suppress_reply = owners[index].fail_after_open = False
        async with open_client() as next_client:
            assert (await next_client.receive())["owner"] == index


@pytest.mark.asyncio
async def test_validation_error_does_not_fall_back(topology):
    async with topology() as (owners, open_client):
        async with open_client(autostart=False, model="invalid") as client:
            assert (await client.receive())["error"]["code"] == "invalid_session_config"
        assert [owner.opens for owner in owners] == [1, 0]


@pytest.mark.asyncio
async def test_equal_capacity_prefers_local_owner_over_lower_index(topology):
    async with topology(index=1) as (owners, open_client):
        async with open_client() as client:
            assert (await client.receive())["owner"] == 1
            assert [owner.opens for owner in owners] == [0, 1]


@pytest.mark.asyncio
async def test_warming_local_owner_cannot_accept_after_peer_refuses(topology):
    async with topology() as (owners, open_client):
        owners[0].ready = False
        owners[1].active = 1
        async with open_client() as client:
            assert (await client.receive())["error"]["code"] == "resource_exhausted"
            assert [owner.opens for owner in owners] == [0, 1]


@pytest.mark.asyncio
async def test_local_concurrent_send_cannot_overtake_session_created(topology, monkeypatch):
    async def handle(owner, websocket, *, relay_refusal):
        await websocket.accept()
        # The router holds the first reply until admission completes. A second
        # sender must wait even if it runs before that reply reaches the client.
        await asyncio.gather(
            websocket.send_json({"type": "session.created"}),
            websocket.send_json({"type": "session.updated"}),
        )

    monkeypatch.setattr(Owner, "handle", handle)
    async with topology() as (_, open_client):
        async with open_client() as client:
            assert (await client.receive())["type"] == "session.created"
            assert (await client.receive())["type"] == "session.updated"


@pytest.mark.asyncio
async def test_warming_owner_is_skipped(topology):
    async with topology() as (owners, open_client):
        owners[0].ready = False
        async with open_client() as client:
            assert (await client.receive())["owner"] == 1
        assert owners[0].opens == 0


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="asyncio Unix sockets require Unix")
async def test_unix_listener_lifecycle():
    with tempfile.TemporaryDirectory(prefix="omni-relay-", dir="/tmp") as directory:
        owner = Owner(0)
        async with relay.start_duplex_relay(
            shared_dir=directory,
            count=1,
            index=0,
            warmup_done=None,
            capacity=owner.capacity,
            handle=owner.handle,
        ) as router:
            client = Client("duplex=1&model=fake")
            task = asyncio.create_task(router.handle(client.socket))
            try:
                assert (await client.receive())["owner"] == 0
            finally:
                client.close()
                await asyncio.wait_for(task, timeout=3)
    assert owner.active == 0


@pytest.mark.asyncio
async def test_warming_worker_does_not_mask_confirmed_capacity_refusal(topology):
    async with topology() as (owners, open_client):
        async with open_client() as existing:
            assert (await existing.receive())["owner"] == 0
            owners[1].ready = False
            async with open_client() as full:
                assert (await full.receive())["error"]["code"] == "resource_exhausted"
            assert owners[1].opens == 0


@pytest.mark.asyncio
async def test_early_input_is_bounded_and_cleans_up_the_open(topology):
    async with topology() as (owners, open_client):
        owners[0].suppress_reply = True
        async with open_client() as client:
            await asyncio.wait_for(owners[0].started.wait(), 3)
            for _ in range(relay._MAX_EARLY_FRAMES + 1):
                client.send({"type": "input_audio_buffer.append", "audio": "AAAA"})
            reply = await client.receive()
            assert reply["error"]["code"] == "resource_exhausted"
        await asyncio.wait_for(owners[0].released.wait(), 3)
        assert owners[1].opens == 0


@pytest.mark.asyncio
async def test_routes_around_owner_with_cleanup_still_running(topology, monkeypatch):
    monkeypatch.setattr(session_manager, "_CLOSING_ADMISSION_WAIT_S", 30)
    port = PlacementStagePort(capacity=1)
    async with Harness.create(stage_port=port, max_sessions=1) as harness:
        assert (await harness.open("closing")).ok
        port.cleanup_gate = asyncio.Event()
        closing = asyncio.create_task(harness.close("closing"))
        try:
            await asyncio.wait_for(port.cleanup_started.wait(), 1)
            assert harness.manager.free_session_slots == 0

            class ClosingOwnerOmni(FakeOmni):
                async def open_session(self, config, *, wait_for_closing_slot=True):
                    assert not wait_for_closing_slot
                    result = await harness.open("routed", wait_for_closing_slot=wait_for_closing_slot)
                    assert not result.ok
                    raise DuplexSessionError(
                        result.error_message, code=result.error_code, retryable=result.error_retryable
                    )

            handler = _handler(ClosingOwnerOmni(resumable=False))
            handle_owner = Owner.handle

            async def handle(owner, websocket, *, relay_refusal):
                if owner.index == 0:
                    owner.opens += 1
                    await handler.handle_realtime_session(websocket, relay_refusal=relay_refusal)
                else:
                    await handle_owner(owner, websocket, relay_refusal=relay_refusal)

            monkeypatch.setattr(Owner, "handle", handle)
            async with topology() as (owners, open_client):
                async with open_client(autostart=False) as client:
                    assert (await client.receive())["owner"] == 1
                    assert owners[0].opens == owners[1].opens == 1
                    assert not closing.done()
                    assert harness.manager.free_session_slots == 0
                    assert port.reserve_calls == ["closing"]
        finally:
            port.cleanup_gate.set()
            assert (await closing).ok
        assert harness.manager.free_session_slots == 1


@pytest.mark.asyncio
async def test_capacity_ranking_skips_full_local_owner(topology):
    async with topology() as (owners, open_client):
        owners[0].active = 1
        owners[0].report = 0
        async with open_client() as client:
            assert (await client.receive())["owner"] == 1
            assert [owner.opens for owner in owners] == [0, 1]


@pytest.mark.asyncio
async def test_pending_open_breaks_capacity_tie(topology):
    async with topology() as (owners, open_client):
        owners[0].gate = asyncio.Event()
        async with open_client() as first:
            await asyncio.wait_for(owners[0].started.wait(), 1)
            async with open_client() as second:
                assert (await second.receive())["owner"] == 1
                owners[0].gate.set()
                assert (await first.receive())["owner"] == 0
                assert [owner.opens for owner in owners] == [1, 1]


@pytest.mark.asyncio
async def test_unreachable_owner_prevents_all_full_reply(topology):
    async with topology() as (owners, open_client):
        owners[0].active = 1
        owners[1].reachable = False
        async with open_client() as client:
            assert (await client.receive())["error"]["code"] == "replica_unavailable"
            assert owners[0].opens == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1])
async def test_routed_disconnect_releases_handle_before_idle_timeout(topology, monkeypatch, index):
    class RoutedOmni(FakeOmni):
        async def open_session(self, config, *, wait_for_closing_slot=True):
            return await super().open_session(config)

    omni = RoutedOmni(resumable=False)
    handler = _handler(omni, idle_timeout_s=300)
    finished = asyncio.Event()

    async def handle(owner, websocket, *, relay_refusal):
        assert owner.index == index
        try:
            await handler.handle_realtime_session(websocket, relay_refusal=relay_refusal)
        finally:
            finished.set()

    monkeypatch.setattr(Owner, "handle", handle)
    async with topology() as (owners, open_client):
        owners[index].report = 2
        async with open_client(autostart=False) as client:
            assert (await client.receive())["type"] == "session.created"
            (session,) = omni.handles.values()
            assert not session.closed
        await asyncio.wait_for(finished.wait(), 1)
        assert session.close_reasons == ["disconnect"]


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1])
async def test_owner_inherits_ingress_trace(topology, index):
    async with topology() as (owners, open_client):
        owners[index].report = 2
        span = trace.NonRecordingSpan(trace.SpanContext(123, 456, is_remote=False))
        with trace.use_span(span):
            async with open_client() as client:
                assert (await client.receive())["owner"] == index
                assert owners[index].trace_headers["traceparent"] == capture_trace_headers()["traceparent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("code, reason", [(1000, "idle_ttl_expired"), (1011, "owner failed")])
async def test_client_receives_owner_close(topology, index, code, reason):
    async with topology() as (owners, open_client):
        owners[index].report = 2
        owners[index].close = (code, reason)
        async with open_client() as client:
            assert (await client.receive())["owner"] == index
            assert await asyncio.wait_for(client.outgoing.get(), 1) == {
                "type": "websocket.close",
                "code": code,
                "reason": reason,
            }


@pytest.mark.asyncio
@pytest.mark.parametrize("abort, expected", [(True, 1011), (False, 1000)])
async def test_remote_owner_missing_close_code(topology, monkeypatch, abort, expected):
    original = relay.serve_relay_peer

    async def peer(connection, **kwargs):
        if connection.request.path == "/capacity":
            return await original(connection, **kwargs)
        await connection.recv()
        await connection.send(json.dumps({"type": "session.created"}))
        if abort:
            connection.transport.abort()
        else:
            connection.transport.write(Frame(Opcode.CLOSE, b"").serialize(mask=False))
            await connection.wait_closed()

    monkeypatch.setattr(relay, "serve_relay_peer", peer)
    async with topology() as (owners, open_client):
        owners[0].report = 0
        async with open_client() as client:
            assert (await client.receive())["type"] == "session.created"
            message = await asyncio.wait_for(client.outgoing.get(), 1)
            assert message["type"] == "websocket.close" and message["code"] == expected
