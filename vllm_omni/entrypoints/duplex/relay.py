# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Capacity-aware admission for the shared, single-host duplex endpoint."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from functools import partial
from pathlib import Path
from typing import Protocol
from urllib.parse import urlencode, urlsplit

from fastapi import WebSocket, WebSocketDisconnect
from starlette.types import Message, Send
from websockets.asyncio.client import ClientConnection, unix_connect
from websockets.asyncio.server import ServerConnection, unix_serve
from websockets.exceptions import ConnectionClosed, WebSocketException

from vllm_omni.entrypoints.openai.realtime.duplex.realtime_input import RealtimeEnvelope
from vllm_omni.entrypoints.openai.realtime.duplex.websocket import MAX_EVENT_BYTES, SendJson
from vllm_omni.tracing import capture_trace_headers, use_trace_headers

_ADMISSION_TIMEOUT = 60.0
_CONFIG_TIMEOUT = 10.0
_REPORT_TTL = 0.25
_REPORT_TIMEOUT = 0.5
_REFUSAL = "duplex.relay.refused"
_MAX_EARLY_FRAMES = 8


class _EarlyInputOverflowError(Exception):
    pass


class _SessionHandler(Protocol):
    async def __call__(self, websocket: WebSocket, *, relay_refusal: SendJson) -> None: ...


def _connect(path: str, target: str, *, headers: dict[str, str] | None = None) -> Awaitable[ClientConnection]:
    return unix_connect(
        path,
        uri=f"ws://localhost{target}",
        additional_headers=headers,
        compression=None,
        max_size=None,
        close_timeout=0.5,
    )


async def _receive_frame(websocket: WebSocket) -> str | bytes:
    message = await websocket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message["code"])
    return message["text"] if message.get("text") is not None else message["bytes"]


async def _send_frame(websocket: WebSocket, frame: str | bytes) -> None:
    if isinstance(frame, str):
        await websocket.send_text(frame)
    else:
        await websocket.send_bytes(frame)


class DuplexRelay:
    """One ingress per API worker. Reports are hints; the owner admits sessions."""

    def __init__(
        self,
        paths: Sequence[str],
        index: int,
        *,
        ready: Callable[[], bool],
        capacity: Callable[[], Awaitable[int]],
        handle: _SessionHandler,
        admission_timeout: float = _ADMISSION_TIMEOUT,
    ) -> None:
        self._ready = ready
        self._capacity = capacity
        self._handle = handle
        self._paths = paths
        self._index = index
        self._admission_timeout = admission_timeout
        self._pending = [0] * len(paths)
        self._reports = [-1] * len(paths)
        self._report_expires = 0.0
        self._report_lock = asyncio.Lock()

    async def _read_report(self, index: int) -> int:
        try:
            async with asyncio.timeout(_REPORT_TIMEOUT):  # type: ignore[attr-defined]
                if index == self._index:
                    return await self._capacity() if self._ready() else -1
                owner = await _connect(self._paths[index], "/capacity")
                try:
                    return int(await owner.recv())
                finally:
                    await owner.close()
        except (OSError, WebSocketException, TimeoutError):
            return -1

    async def _refresh_reports(self) -> None:
        async with self._report_lock:
            loop = asyncio.get_running_loop()
            if loop.time() >= self._report_expires:
                self._reports = await asyncio.gather(*(self._read_report(i) for i in range(len(self._paths))))
                self._report_expires = loop.time() + _REPORT_TTL

    async def handle(self, websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            envelope = RealtimeEnvelope.from_query_params(websocket.query_params)
            first = None
            if envelope.initial_open_payload() is None:
                try:
                    async with asyncio.timeout(_CONFIG_TIMEOUT):  # type: ignore[attr-defined]
                        first = await _receive_frame(websocket)
                except TimeoutError:
                    await websocket.send_json(
                        envelope.error_payload("config_timeout", "Timeout waiting for session.update")
                    )
                    return
            await self._route(websocket, first)
        except (WebSocketDisconnect, OSError):
            return
        finally:
            with suppress(WebSocketDisconnect, OSError, RuntimeError):
                await websocket.close()

    async def _route(self, websocket: WebSocket, first: str | bytes | None) -> None:
        query = urlencode(websocket.query_params.multi_items())
        target = f"/session?{query}" if query else "/session"
        frames: asyncio.Queue[str | bytes] = asyncio.Queue(_MAX_EARLY_FRAMES)
        admitted = asyncio.Event()

        async def read_client() -> None:
            buffered_bytes = 0
            while True:
                frame = await _receive_frame(websocket)
                if not admitted.is_set():
                    buffered_bytes += len(frame.encode("utf-8")) if isinstance(frame, str) else len(frame)
                    if frames.full() or buffered_bytes > MAX_EVENT_BYTES:
                        raise _EarlyInputOverflowError
                await frames.put(frame)

        reader = asyncio.create_task(read_client())
        try:
            async with AsyncExitStack() as connections:
                async with asyncio.timeout(self._admission_timeout):  # type: ignore[attr-defined]
                    admission = asyncio.create_task(
                        self._admit(connections, websocket, target, first, frames, admitted)
                    )
                    try:
                        done, _ = await asyncio.wait({admission, reader}, return_when=asyncio.FIRST_COMPLETED)
                        if reader in done:
                            reader.result()
                        owner, reply = await admission
                    finally:
                        if not admission.done():
                            admission.cancel()
                        await asyncio.gather(admission, return_exceptions=True)
                await _send_frame(websocket, reply)
                admitted.set()
                if isinstance(owner, asyncio.Task):
                    done, _ = await asyncio.wait({owner, reader}, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                elif owner is not None:
                    await self._stream(websocket, owner, frames, reader)
        except _EarlyInputOverflowError:
            await websocket.send_json(
                RealtimeEnvelope.error_payload(
                    "resource_exhausted", "Wait for session.created before sending more input", retryable=True
                )
            )
        except (ConnectionClosed, TimeoutError):
            await websocket.send_json(
                RealtimeEnvelope.error_payload("timeout", "Duplex admission did not complete", retryable=True)
            )
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    async def _open_local(
        self,
        connections: AsyncExitStack,
        client: WebSocket,
        first: str | bytes | None,
        frames: asyncio.Queue[str | bytes],
        admitted: asyncio.Event,
    ) -> tuple[asyncio.Task[None], str | bytes]:
        # Hold the first reply for the router. Subsequent frames go directly
        # to the client once that reply has been delivered.
        reply: asyncio.Future[str | bytes] = asyncio.get_running_loop().create_future()

        async def refuse(payload: dict[str, object]) -> None:
            reply.set_result(json.dumps({"type": _REFUSAL, "reply": payload}))

        async def send(message: Message) -> None:
            if message["type"] == "websocket.accept":
                return
            if not reply.done():
                if message["type"] == "websocket.close":
                    return
                reply.set_result(message["text"] if message.get("text") is not None else message["bytes"])
                await admitted.wait()
            else:
                await admitted.wait()
                await client.send(message)

        socket = _owner_socket(client.scope["query_string"], first, frames.get, send)
        serving = asyncio.create_task(self._handle(socket, relay_refusal=refuse))

        async def stop() -> None:
            if not serving.done():
                serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)

        connections.push_async_callback(stop)
        pending: set[asyncio.Task[None] | asyncio.Future[str | bytes]] = {serving, reply}
        await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        if not reply.done():
            serving.result()
            raise TimeoutError("Local owner returned without an admission reply")
        return serving, reply.result()

    async def _admit(
        self,
        connections: AsyncExitStack,
        client: WebSocket,
        target: str,
        first: str | bytes | None,
        frames: asyncio.Queue[str | bytes],
        admitted: asyncio.Event,
    ) -> tuple[ClientConnection | asyncio.Task[None] | None, str | bytes]:
        await self._refresh_reports()
        remaining = set(range(len(self._paths)))
        full_reply = None
        unreachable = False
        while remaining:
            index = max(
                remaining,
                key=lambda i: (self._reports[i] >= 0, self._reports[i] - self._pending[i], i == self._index, -i),
            )
            remaining.remove(index)
            self._pending[index] += 1
            try:
                owner: ClientConnection | asyncio.Task[None]
                if index == self._index:
                    if not self._ready():
                        continue
                    owner, reply = await self._open_local(connections, client, first, frames, admitted)
                else:
                    try:
                        owner = await _connect(self._paths[index], target, headers=capture_trace_headers())
                    except (OSError, WebSocketException, TimeoutError):
                        unreachable = True
                        continue
                    connections.push_async_callback(owner.close)
                    await owner.send("open_config" if first is not None else "open")
                    if first is not None:
                        await owner.send(first)
                    reply = await owner.recv()
                event = json.loads(reply)
                if event["type"] != _REFUSAL:
                    return owner, reply
                if isinstance(owner, ClientConnection):
                    await owner.close()
                refusal = event["reply"]
                if refusal["error"]["code"] == "resource_exhausted":
                    self._reports[index] = 0
                    full_reply = json.dumps(refusal)
                else:
                    self._reports[index] = -1
            finally:
                self._pending[index] -= 1
        if full_reply is not None and not unreachable:
            return None, full_reply
        return None, json.dumps(
            RealtimeEnvelope.error_payload("replica_unavailable", "A duplex frontend is unavailable", retryable=True)
        )

    @staticmethod
    async def _stream(
        websocket: WebSocket,
        owner: ClientConnection,
        frames: asyncio.Queue[str | bytes],
        reader: asyncio.Task[None],
    ) -> None:
        async def send_to_owner() -> None:
            while True:
                await owner.send(await frames.get())

        async def send_to_client() -> None:
            async for frame in owner:
                await _send_frame(websocket, frame)

        pumps = {asyncio.create_task(send_to_owner()), asyncio.create_task(send_to_client())}
        try:
            done, _ = await asyncio.wait(pumps | {reader}, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                with suppress(ConnectionClosed):
                    task.result()
        finally:
            for task in pumps:
                task.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
        # 1005 and 1006 describe missing close information and cannot be sent.
        await owner.wait_closed()
        code = owner.close_code
        if code is not None:
            await websocket.close({1005: 1000, 1006: 1011}.get(code, code), owner.close_reason or "")


def _owner_socket(
    query: bytes, first: str | bytes | None, recv: Callable[[], Awaitable[str | bytes]], send: Send
) -> WebSocket:
    """Replay the opening frame once for either owner path."""
    connected = False

    async def receive() -> Message:
        nonlocal connected, first
        if not connected:
            connected = True
            return {"type": "websocket.connect"}
        try:
            if first is not None:
                frame, first = first, None
            else:
                frame = await recv()
        except ConnectionClosed as exc:
            return {"type": "websocket.disconnect", "code": exc.rcvd.code if exc.rcvd else 1006}
        if isinstance(frame, str):
            return {"type": "websocket.receive", "text": frame}
        return {"type": "websocket.receive", "bytes": frame}

    return WebSocket({"type": "websocket", "query_string": query}, receive, send)


async def serve_relay_peer(
    connection: ServerConnection,
    *,
    ready: Callable[[], bool],
    capacity: Callable[[], Awaitable[int]],
    handle: _SessionHandler,
) -> None:
    """Run the owner side of the private WebSocket protocol."""
    assert connection.request is not None
    url = urlsplit(connection.request.path)
    if url.path == "/capacity":
        with suppress(ConnectionClosed, TimeoutError):
            async with asyncio.timeout(_REPORT_TIMEOUT):  # type: ignore[attr-defined]
                await connection.send(str(await capacity() if ready() else -1))
        return
    if url.path != "/session":
        return
    try:
        async with asyncio.timeout(_CONFIG_TIMEOUT):  # type: ignore[attr-defined]
            opening = await connection.recv()
            if opening not in {"open", "open_config"}:
                return
            first = await connection.recv() if opening == "open_config" else None
    except (ConnectionClosed, TimeoutError):
        return

    async def refuse(payload: dict[str, object]) -> None:
        with suppress(ConnectionClosed):
            await connection.send(json.dumps({"type": _REFUSAL, "reply": payload}))

    if not ready():
        await refuse(
            RealtimeEnvelope.error_payload("replica_unavailable", "Duplex warmup is in progress", retryable=True)
        )
        return

    received_disconnect = False

    async def recv() -> str | bytes:
        nonlocal received_disconnect
        try:
            return await connection.recv()
        except ConnectionClosed:
            received_disconnect = True
            raise

    async def send(message: Message) -> None:
        try:
            if message["type"] == "websocket.send":
                await connection.send(message["text"] if message.get("text") is not None else message["bytes"])
            elif message["type"] == "websocket.close":
                await connection.close(message["code"], message.get("reason", ""))
        except ConnectionClosed as exc:
            raise WebSocketDisconnect(1006) from exc

    socket = _owner_socket(url.query.encode("ascii"), first, recv, send)
    with use_trace_headers(connection.request.headers):
        serving = asyncio.create_task(handle(socket, relay_refusal=refuse))
    disconnected = asyncio.create_task(connection.wait_closed())
    try:
        await asyncio.wait({serving, disconnected}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        if not serving.done() and not received_disconnect:
            serving.cancel()
        disconnected.cancel()
        await asyncio.gather(disconnected, return_exceptions=True)
        with suppress(asyncio.CancelledError):
            await serving


@asynccontextmanager
async def start_duplex_relay(
    *,
    shared_dir: str,
    count: int,
    index: int,
    warmup_done: asyncio.Event | None,
    capacity: Callable[[], Awaitable[int]],
    handle: _SessionHandler,
) -> AsyncIterator[DuplexRelay]:
    paths = [str(Path(shared_dir) / f"duplex-{i}.sock") for i in range(count)]

    def ready() -> bool:
        return warmup_done is None or warmup_done.is_set()

    peer = partial(serve_relay_peer, ready=ready, capacity=capacity, handle=handle)
    async with unix_serve(peer, paths[index], compression=None, max_size=None, close_timeout=0.5):
        yield DuplexRelay(paths, index, ready=ready, capacity=capacity, handle=handle)
