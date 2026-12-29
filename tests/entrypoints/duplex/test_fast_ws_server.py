# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import base64
import math
import os
import socket
import struct
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from uvicorn.server import ServerState

from vllm_omni.clients.fast_ws import FastAsyncWebSocket
from vllm_omni.entrypoints.duplex.fast_ws_server import FastWebSocketProtocol, _encode_server_frame

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _masked_client_frame(opcode: int, payload: bytes, *, fin: bool = True, rsv: int = 0) -> bytes:
    b0 = (0x80 if fin else 0x00) | (rsv << 4) | (opcode & 0x0F)
    n = len(payload)
    mask = b"\x12\x34\x56\x78"
    if n < 126:
        hdr = bytes((b0, 0x80 | n))
    elif n < 65536:
        hdr = struct.pack("!BBH", b0, 0x80 | 126, n)
    else:
        hdr = struct.pack("!BBQ", b0, 0x80 | 127, n)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return hdr + mask + masked


async def _start_uvicorn(app, *, max_size: int = 16 * 1024 * 1024):
    port = _free_port()
    cfg = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
        ws=FastWebSocketProtocol,
        ws_per_message_deflate=False,
        ws_max_size=max_size,
    )
    server = uvicorn.Server(cfg)
    task = asyncio.create_task(server.serve())
    async with asyncio.timeout(5):  # type: ignore[attr-defined]
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("Uvicorn exited before startup")
            await asyncio.sleep(0.01)
    return server, task, port


async def _stop_uvicorn(server, task):
    server.should_exit = True
    await task


@pytest.mark.asyncio
async def test_fast_ws_server_echo_large_and_binary():
    app = FastAPI()

    @app.websocket("/echo")
    async def echo(ws: WebSocket):
        await ws.accept(headers=[(b"x-test", b"ok")])
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    await ws.send_text(msg["text"])
                elif msg.get("bytes") is not None:
                    await ws.send_bytes(msg["bytes"])
        except WebSocketDisconnect:
            pass

    server, task, port = await _start_uvicorn(app)
    try:
        ws = await FastAsyncWebSocket.connect(f"ws://127.0.0.1:{port}/echo")
        try:
            big_text = "A" * (300 * 1024)
            await ws.send(big_text)
            assert await ws.recv() == big_text

            big_bin = os.urandom(200 * 1024)
            await ws.send(big_bin)
            assert await ws.recv() == big_bin
        finally:
            await ws.close()
    finally:
        await _stop_uvicorn(server, task)


@pytest.mark.asyncio
async def test_fast_ws_server_fragmented_pipelined_and_ping_pong():
    app = FastAPI()

    @app.websocket("/echo")
    async def echo(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                txt = await ws.receive_text()
                await ws.send_text(f"got:{txt}")
        except WebSocketDisconnect:
            pass

    server, task, port = await _start_uvicorn(app)
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET /echo?duplex=1 HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            writer.write(req)
            await writer.drain()

            resp = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            assert resp.startswith(b"HTTP/1.1 101 ")

            ping = _masked_client_frame(0x9, b"hi")
            frag1 = _masked_client_frame(0x1, b"hello-", fin=False)
            frag2 = _masked_client_frame(0x0, b"world", fin=True)
            writer.write(frag1 + ping + frag2)
            await writer.drain()

            # Expect Pong("hi") then Text("got:hello-world")
            pong_hdr = await asyncio.wait_for(reader.readexactly(2), timeout=5.0)
            assert pong_hdr[0] == 0x8A and pong_hdr[1] == 2
            assert await reader.readexactly(2) == b"hi"

            txt_hdr = await asyncio.wait_for(reader.readexactly(2), timeout=5.0)
            assert txt_hdr[0] == 0x81
            payload = await reader.readexactly(txt_hdr[1])
            assert payload == b"got:hello-world"
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
    finally:
        await _stop_uvicorn(server, task)


@pytest.mark.asyncio
async def test_fast_ws_server_protocol_errors_and_max_size():
    app = FastAPI()

    @app.websocket("/echo")
    async def echo(ws: WebSocket):
        await ws.accept()
        with suppress(WebSocketDisconnect):
            await ws.receive_text()

    server, task, port = await _start_uvicorn(app, max_size=64)
    try:
        for frame, code in [
            (_encode_server_frame(1, b"unmasked"), 1002),
            (_masked_client_frame(1, b"x" * 100), 1009),
            (_masked_client_frame(1, b"\xff\xfe"), 1007),
        ]:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                async with asyncio.timeout(5):  # type: ignore[attr-defined]
                    writer.write(_upgrade_request())
                    await reader.readuntil(b"\r\n\r\n")
                    writer.write(frame)
                    assert (await _read_close(reader))[:2] == struct.pack("!H", code)
            finally:
                writer.close()
                await writer.wait_closed()
    finally:
        await _stop_uvicorn(server, task)


@pytest.mark.asyncio
async def test_fast_ws_server_pre_accept_denial():
    async def deny_app(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        await receive()
        await send({"type": "websocket.http.response.start", "status": 401, "headers": [(b"x-denied", b"1")]})
        await send({"type": "websocket.http.response.body", "body": b"unauthorized", "more_body": False})

    server, task, port = await _start_uvicorn(deny_app)
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            writer.write(
                (
                    f"GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                    f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
            )
            raw = await asyncio.wait_for(reader.read(4096), timeout=5.0)
            assert raw.startswith(b"HTTP/1.1 401 ")
            assert b"x-denied: 1\r\n" in raw
            assert raw.endswith(b"unauthorized")
        finally:
            writer.close()
    finally:
        await _stop_uvicorn(server, task)


def _upgrade_request(*, extra: bytes = b"", target: bytes = b"/echo") -> bytes:
    return (
        b"GET " + target + b" HTTP/1.1\r\nHost: localhost\r\n"
        b"Upgrade: WebSocket\r\nConnection: keep-alive, UpGrAdE\r\n"
        b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n" + extra + b"\r\n"
    )


@asynccontextmanager
async def _protocol_connection(app, **options):
    """Drive Uvicorn's upgrade handoff over a real asyncio transport."""
    cfg = uvicorn.Config(app, interface="asgi3", log_config=None, ws_per_message_deflate=False, **options)
    cfg.load()
    state = ServerState()
    state.default_headers = [(b"x-default", b"yes")]
    protocol = FastWebSocketProtocol(cfg, state, {})
    server, peer = socket.socketpair()
    transport, _ = await asyncio.get_running_loop().create_connection(lambda: protocol, sock=server)
    reader, writer = await asyncio.open_connection(sock=peer)
    try:
        async with asyncio.timeout(5):  # type: ignore[attr-defined]
            assert protocol in state.connections
            yield protocol, reader, writer
    finally:
        writer.close()
        transport.close()
        await writer.wait_closed()
        if state.tasks:
            await asyncio.wait_for(asyncio.gather(*state.tasks), 2)
        await asyncio.sleep(0)
        assert not state.tasks and not state.connections
        assert protocol.ping_timer is protocol.pong_timer is getattr(protocol, "close_timer", None) is None


async def _read_close(reader):
    opcode, size = await reader.readexactly(2)
    assert opcode == 0x88 and size <= 125
    return await reader.readexactly(size)


@pytest.mark.asyncio
async def test_fast_ws_server_upgrade_scope_and_buffered_frames():
    events = []
    scopes = []

    async def app(scope, receive, send):
        scopes.append(scope)
        events.append(await receive())
        await send({"type": "websocket.accept", "subprotocol": "chat"})
        while True:
            events.append(await receive())
            if events[-1]["type"] == "websocket.disconnect":
                return

    extra = b"Sec-WebSocket-Protocol: first, chat\r\nSEC-WebSocket-Protocol: last\r\nX-A: 1\r\nx-a: 2\r\n"
    req = _upgrade_request(extra=extra, target=b"/a%20b?x=%3F&x=")
    close = struct.pack("!H", 3001) + "再见".encode()
    async with _protocol_connection(app, root_path="/base", ws_max_queue=2) as (protocol, reader, _):
        protocol.data_received(req[:-2])
        protocol.data_received(
            req[-2:]
            + b"".join(_masked_client_frame(1, str(i).encode()) for i in range(8))
            + _masked_client_frame(8, close)
        )
        response = await reader.readuntil(b"\r\n\r\n")
        assert b"Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" in response
        assert b"Sec-WebSocket-Protocol: chat\r\n" in response
        assert b"x-default: yes\r\n" in response
        assert await _read_close(reader) == close
        assert await reader.read() == b""
    (scope,) = scopes
    assert scope["path"] == "/base/a b" and scope["raw_path"] == b"/base/a%20b"
    assert scope["root_path"] == "/base" and scope["query_string"] == b"x=%3F&x="
    assert scope["subprotocols"] == ["first", "chat", "last"]
    assert scope["headers"][-2:] == [(b"x-a", b"1"), (b"x-a", b"2")]
    assert events[0] == {"type": "websocket.connect"}
    assert [e["text"] for e in events[1:-1]] == list("01234567")
    assert events[-1] == {"type": "websocket.disconnect", "code": 3001, "reason": "再见"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_bytes", "status"),
    [
        (_upgrade_request().replace(b"1.1", b"1.0"), 400),
        (_upgrade_request(target=b"/\xff"), 400),
        (_upgrade_request().replace(b"Host: localhost\r\n", b""), 400),
        (_upgrade_request(extra=b"Host: example.org\r\n"), 400),
        (_upgrade_request(extra=b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"), 400),
        (_upgrade_request().replace(b"dGhl", b"!!!?"), 400),
        (_upgrade_request(extra=b"Sec-WebSocket-Version: 13\r\n"), 400),
        (_upgrade_request().replace(b"Version: 13", b"Version: 12"), 426),
        (_upgrade_request(extra=b"Sec-WebSocket-Protocol: chat, chat\r\n"), 400),
        (_upgrade_request(extra=b"Sec-WebSocket-Protocol: bad name\r\n"), 400),
        (_upgrade_request(extra=b"Sec-WebSocket-Extensions: bad extension\r\n"), 400),
        (_upgrade_request(extra=b"Name : value\r\n"), 400),
        (_upgrade_request(extra=b"X-Test: bad\x01\r\n"), 400),
        (_upgrade_request(extra=b"X-Test: " + b"a" * 65536 + b"\r\n"), 431),
        (b"x" * 65537, 431),
    ],
    ids=[
        "version",
        "path",
        "host",
        "duplicate-host",
        "duplicate-key",
        "key",
        "duplicate-version",
        "ws-version",
        "duplicate-protocol",
        "protocol",
        "extension",
        "header-name",
        "header-value",
        "large",
        "incomplete",
    ],
)
async def test_fast_ws_server_upgrade_rejections(request_bytes, status):
    async with _protocol_connection(FastAPI()) as (protocol, reader, _):
        protocol.data_received(request_bytes)
        response = await reader.read()
        assert response.startswith(f"HTTP/1.1 {status} ".encode())
        if status == 426:
            assert b"Sec-WebSocket-Version: 13\r\n" in response
        assert not protocol.tasks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame", "code"),
    [
        (b"\x81\xfe\x00\x01", 1002),
        (b"\x82\xff" + struct.pack("!Q", 65535), 1002),
        (b"\x82\xff" + struct.pack("!Q", 1 << 63), 1002),
        (_masked_client_frame(1, b"", rsv=1), 1002),
        (_masked_client_frame(3, b""), 1002),
        (_masked_client_frame(0, b""), 1002),
        (_masked_client_frame(9, b"", fin=False), 1002),
        (_masked_client_frame(9, b"x" * 126), 1002),
        (_masked_client_frame(1, b"a", fin=False) + _masked_client_frame(2, b""), 1002),
        (_masked_client_frame(1, b"123", fin=False) + _masked_client_frame(0, b"45"), 1009),
        (_masked_client_frame(1, b"\xe2", fin=False) + _masked_client_frame(0, b"x"), 1007),
        (_masked_client_frame(8, b"x"), 1002),
        (_masked_client_frame(8, struct.pack("!H", 1006)), 1002),
        (_masked_client_frame(8, struct.pack("!H", 1000) + b"\xff"), 1007),
    ],
)
async def test_fast_ws_server_bad_frames(frame, code):
    received = []

    async def app(scope, receive, send):
        await receive()
        await send({"type": "websocket.accept"})
        received.append(await receive())

    async with _protocol_connection(app, ws_max_size=4) as (protocol, reader, writer):
        protocol.data_received(_upgrade_request())
        await reader.readuntil(b"\r\n\r\n")
        writer.write(frame)
        assert (await _read_close(reader))[:2] == struct.pack("!H", code)
    assert received[0]["code"] == code and protocol.queue.empty()


@pytest.mark.asyncio
async def test_fast_ws_server_local_close_waits_for_peer_and_resumes_reads():
    closed = asyncio.Event()

    async def app(scope, receive, send):
        await receive()
        await send({"type": "websocket.accept"})
        await send({"type": "websocket.close", "code": 1000, "reason": "ok"})
        closed.set()

    async with _protocol_connection(app, ws_max_queue=1) as (protocol, reader, writer):
        protocol.data_received(_upgrade_request() + _masked_client_frame(1, b"first"))
        await closed.wait()
        await reader.readuntil(b"\r\n\r\n")
        close = await _read_close(reader)
        assert close == struct.pack("!H", 1000) + b"ok"
        assert not protocol.transport.is_closing()
        assert not protocol.read_paused and protocol.close_timer is not None
        writer.write(_masked_client_frame(1, b"late") + _masked_client_frame(8, close))
        assert await reader.read() == b""
    assert (await protocol.receive())["text"] == "first"
    assert (await protocol.receive())["code"] == 1000
    assert protocol.queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_fast_ws_server_disconnect_wakes_paused_send(shutdown):
    blocked = asyncio.Event()
    errors: list[Exception] = []
    events: list[dict[str, object]] = []

    async def app(scope, receive, send):
        await receive()
        await send({"type": "websocket.accept"})
        protocol.pause_writing()
        blocked.set()
        try:
            await send({"type": "websocket.send", "text": "waiting"})
        except OSError as exc:
            errors.append(exc)
        events.append(await receive())

    async with _protocol_connection(app) as (protocol, reader, writer):
        protocol.data_received(_upgrade_request())
        await blocked.wait()
        await reader.readuntil(b"\r\n\r\n")
        protocol.retire(within=1)
        if shutdown:
            protocol.shutdown()
            assert await _read_close(reader) == struct.pack("!H", 1012)
        else:
            writer.close()
        await asyncio.wait_for(asyncio.gather(*protocol.tasks), 1)
    assert len(errors) == 1
    assert events[0]["code"] == (1012 if shutdown else 1006)
    assert protocol.queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("accept", [False, True])
@pytest.mark.parametrize("raises", [False, True])
async def test_fast_ws_server_app_exit(accept, raises):
    async def app(scope, receive, send):
        await receive()
        if accept:
            await send({"type": "websocket.accept"})
        if raises:
            raise ValueError("application error")

    async with _protocol_connection(app) as (protocol, reader, writer):
        protocol.data_received(_upgrade_request())
        response = await reader.readuntil(b"\r\n\r\n")
        if accept:
            close = await _read_close(reader)
            assert close == struct.pack("!H", 1011 if raises else 1000)
            if not raises:
                writer.write(_masked_client_frame(8, close))
        else:
            assert response.startswith(b"HTTP/1.1 500 ")
        await reader.read()


@pytest.mark.asyncio
async def test_fast_ws_server_asgi_validation_and_denial_sequence():
    events = []

    async def app(scope, receive, send):
        await receive()
        for message in [
            {"type": "websocket.accept", "subprotocol": "unoffered"},
            {"type": "websocket.accept", "headers": [(b"sec-websocket-protocol", b"chat")]},
            {"type": "websocket.accept", "headers": [(b"x", b"bad\r\nvalue")]},
            {"type": "websocket.accept", "headers": [(b"x", b"bad\x7f")]},
            {"type": "websocket.http.response.start", "status": 101},
        ]:
            with pytest.raises(ValueError):
                await send(message)
        start = {"type": "websocket.http.response.start", "status": 401, "headers": [(b"content-length", b"1")]}
        await send(start)
        for message in [start, {"type": "websocket.accept"}, {"type": "websocket.close"}]:
            with pytest.raises(RuntimeError):
                await send(message)
        await send({"type": "websocket.http.response.body", "body": b"a", "more_body": True})
        await send({"type": "websocket.http.response.body", "body": b"b"})
        events.append(await receive())

    async with _protocol_connection(app) as (protocol, reader, _):
        protocol.data_received(_upgrade_request())
        response = await reader.read()
        assert response.startswith(b"HTTP/1.1 401 ")
        assert response.lower().count(b"content-length:") == 1 and b"Content-Length: 2" in response
        assert response.endswith(b"\r\n\r\nab")
    assert events[0]["code"] == 1006


@pytest.mark.asyncio
async def test_fast_ws_server_keepalive_without_timeout_and_write_resume():
    async def app(scope, receive, send):
        await receive()
        await send({"type": "websocket.accept"})
        await receive()

    async with _protocol_connection(app, ws_ping_interval=60, ws_ping_timeout=None) as (protocol, reader, writer):
        protocol.data_received(_upgrade_request())
        await reader.readuntil(b"\r\n\r\n")
        protocol.ping_timer.cancel()
        protocol._send_ping()
        assert await reader.readexactly(2) == b"\x89\x04"
        ping = await reader.readexactly(4)
        timer = protocol.ping_timer
        protocol.data_received(_masked_client_frame(10, b"other"))
        assert protocol.pending_ping_payload == ping
        protocol.data_received(_masked_client_frame(10, ping))
        assert protocol.pending_ping_payload is None and protocol.ping_timer is timer
        protocol.pause_writing()
        protocol.data_received(_masked_client_frame(9, b"a") + _masked_client_frame(9, b"b"))
        task = asyncio.create_task(protocol.send({"type": "websocket.send", "bytes": b"x"}))
        await asyncio.sleep(0)
        assert not task.done()
        protocol.resume_writing()
        await task
        assert await reader.readexactly(6) == b"\x8a\x01b\x82\x01x"
        writer.write(_masked_client_frame(8, b""))
        assert await _read_close(reader) == b""
        assert timer.cancelled()


@pytest.mark.asyncio
async def test_fast_ws_server_outbound_validation_and_close_timeout(monkeypatch):
    from vllm_omni.entrypoints.duplex import fast_ws_server

    monkeypatch.setattr(fast_ws_server, "_CLOSE_TIMEOUT", 0.01)

    async def app(scope, receive, send):
        await receive()
        await send({"type": "websocket.accept"})
        with pytest.raises(RuntimeError):
            await send({"type": "websocket.send", "bytes": b"", "text": ""})
        with pytest.raises(ValueError):
            await send({"type": "websocket.close", "code": 1006})
        with pytest.raises(ValueError):
            await send({"type": "websocket.close", "code": 1000, "reason": "声" * 42})
        await send({"type": "websocket.close", "code": 1000})

    async with _protocol_connection(app) as (protocol, reader, _):
        protocol.data_received(_upgrade_request())
        await reader.readuntil(b"\r\n\r\n")
        assert await _read_close(reader) == struct.pack("!H", 1000)
        assert await reader.read() == b""


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [0, 125, 126, 65535, 65536])
async def test_fast_ws_server_length_boundaries(size):
    payload = b"x" * size
    events = []

    async def app(scope, receive, send):
        await receive()
        await send({"type": "websocket.accept"})
        events.append(await receive())
        await send({"type": "websocket.send", "bytes": events[-1]["bytes"]})
        await receive()

    async with _protocol_connection(app, ws_max_size=size) as (protocol, reader, writer):
        protocol.data_received(_upgrade_request())
        await reader.readuntil(b"\r\n\r\n")
        frame = _masked_client_frame(2, payload)
        for part in (frame[:2], frame[2:5], frame[5:10], frame[10:]):
            protocol.data_received(part)
        expected = bytes([0x82, frame[1] & 127]) + frame[2 : len(frame) - size - 4] + payload
        assert await reader.readexactly(len(expected)) == expected
        oversized = _masked_client_frame(2, payload + b"x")
        writer.write(oversized[: len(oversized) - size - 1])
        assert (await _read_close(reader))[:2] == struct.pack("!H", 1009)
    assert events == [{"type": "websocket.receive", "bytes": payload}]


def test_duplex_ws_selection():
    from vllm_omni.entrypoints.openai.api_server import _configure_duplex_ws

    options: dict[str, object] = {}
    _configure_duplex_ws(options)
    assert options == {"ws_per_message_deflate": False, "ws": FastWebSocketProtocol}
    for explicit in (None, "auto", "wsproto"):
        options = {"ws": explicit}
        _configure_duplex_ws(options)
        assert options["ws"] == explicit
    for deflate in (None, True):
        options = {"ws_per_message_deflate": deflate}
        _configure_duplex_ws(options)
        assert options.get("ws") is not FastWebSocketProtocol


def test_direct_realtime_route_guards(monkeypatch):
    from argparse import Namespace

    from fastapi import Depends
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    from vllm_omni.entrypoints.openai import api_server

    monkeypatch.setitem(vars(api_server.envs), "VLLM_API_KEY", None)
    app = FastAPI()
    app.state.openai_serving_duplex = object()
    app.add_api_websocket_route("/v1/realtime", api_server.realtime_websocket)
    route = app.routes[-1]
    original = route.app
    for count in (None, True, 1.0, 2):
        app.state.api_server_count = count
        api_server._enable_direct_realtime(app, Namespace(), None)
        assert route.app is original
    app.state.api_server_count = 1
    for args, tracer in [
        (Namespace(api_key=["test"]), None),
        (Namespace(middleware=["custom"]), None),
        (Namespace(), object()),
    ]:
        api_server._enable_direct_realtime(app, args, tracer)
        assert route.app is original
    monkeypatch.setitem(vars(api_server.envs), "VLLM_API_KEY", "test")
    api_server._enable_direct_realtime(app, Namespace(), None)
    assert route.app is original
    monkeypatch.setitem(vars(api_server.envs), "VLLM_API_KEY", None)
    app.add_middleware(TrustedHostMiddleware)
    api_server._enable_direct_realtime(app, Namespace(), None)
    assert route.app is original

    app = FastAPI(dependencies=[Depends(lambda: None)])
    app.state.api_server_count = 1
    app.state.openai_serving_duplex = object()
    app.add_api_websocket_route("/v1/realtime", api_server.realtime_websocket)
    route = app.routes[-1]
    original = route.app
    api_server._enable_direct_realtime(app, Namespace(), None)
    assert route.app is original


def test_direct_realtime_route_uses_live_fastapi_dispatch(monkeypatch):
    from argparse import Namespace

    from fastapi.testclient import TestClient
    from starlette.testclient import WebSocketDenialResponse
    from vllm.entrypoints.serve.middleware.authenticate import AuthenticationMiddleware

    from vllm_omni.entrypoints.openai import api_server

    async def handle(websocket):
        await websocket.accept()
        await websocket.send_json(dict(websocket.query_params))
        await websocket.close()

    monkeypatch.setitem(vars(api_server.envs), "VLLM_API_KEY", None)
    app = FastAPI(root_path="/base")
    app.state.openai_serving_duplex = SimpleNamespace(handle_realtime_session=handle)
    app.state.api_server_count = 1
    app.add_api_websocket_route("/v1/realtime", api_server.realtime_websocket)
    route = app.routes[-1]
    original = route.app
    api_server._enable_direct_realtime(app, Namespace(), None)
    assert route.app is not original
    app.add_middleware(AuthenticationMiddleware, tokens=["test"])
    with TestClient(app) as client:
        with pytest.raises(WebSocketDenialResponse) as denial, client.websocket_connect("/base/v1/realtime"):
            pytest.fail("Late middleware was skipped")
        assert denial.value.status_code == 401
        client.headers["Authorization"] = "Bearer test"
        with client.websocket_connect("/base/v1/realtime?duplex=&duplex=On&name=a%20b") as ws:
            assert ws.receive_json() == {"duplex": "On", "name": "a b"}
        with client.websocket_connect("/base/v1/realtime?duplex=1&duplex=") as ws:
            assert ws.receive_json()["code"] == "unsupported"
        app.state.api_server_count = 2
        with client.websocket_connect("/base/v1/realtime") as ws:
            assert ws.receive_json()["code"] == "multi_api_duplex_unsupported"
        app.router.routes.remove(route)
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/base/v1/realtime"):
            pytest.fail("Removed route accepted a WebSocket")


@pytest.mark.asyncio
async def test_manager_sampling_params_cache_isolation():
    from vllm import SamplingParams

    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
    from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
    from vllm_omni.engine.duplex.session.lease import DuplexLeaseConfig, DuplexLeaseState
    from vllm_omni.engine.duplex.session.manager import DuplexSessionManager

    calls = 0

    class DummyPlugin:
        cache_sampling_params_across_sessions = True

        def configure_server(self, cfg):
            pass

        def configure_sampling_params(self, *, runtime_config, defaults):
            nonlocal calls
            calls += 1
            p0 = defaults[0]
            p0.temperature = float(runtime_config.get("temp", 0.5))
            return (p0,)

    class DummyPort:
        def __init__(self):
            self.max_tokens = 16
            self.nested = [0.0]

        def sampling_defaults(self):
            return (SamplingParams(max_tokens=self.max_tokens, extra_args={"nested": self.nested}),)

    class DummySink:
        async def put(self, item):
            pass

    port = DummyPort()
    mgr = DuplexSessionManager(
        plugin=DummyPlugin(),  # type: ignore[arg-type]
        stage_port=port,  # type: ignore[arg-type]
        output_sink=DummySink(),  # type: ignore[arg-type]
        result_sink=DummySink(),  # type: ignore[arg-type]
        runtime_config=DuplexSessionRuntimeConfig(max_sessions=16),
        model_config=None,
    )
    caps = DuplexCapabilities()
    lcfg = DuplexLeaseConfig()

    def make_session(sid: str, temp: float):
        return DuplexEngineSession(
            session_id=sid,
            created_monotonic=0.0,
            config=DuplexSessionConfig(model="m"),
            capabilities=caps,
            lease=DuplexLeaseState(config=lcfg, generation=0, last_activity=0.0),
            _runtime_config={"temp": temp},
            num_stages=1,
        )

    calls = 0
    s1 = make_session("s1", 0.0)
    s2 = make_session("s2", 0.0)
    p1 = mgr.sampling_params_for(s1)
    p2 = mgr.sampling_params_for(s2)
    assert calls == 1  # Cross-session cache hit!
    assert p1[0] is not p2[0]
    p1[0].temperature = 9.9
    p1[0].extra_args["nested"].append(3)
    assert mgr.sampling_params_for(s2)[0].extra_args == {"nested": [0.0]}
    assert port.nested == [0.0]
    p3 = mgr.sampling_params_for(make_session("s3", 0.0))
    assert p3[0].temperature == 0.0
    assert calls == 1

    # Different defaults invalidate cache cleanly
    port.max_tokens = 32
    p4 = mgr.sampling_params_for(make_session("s4", 0.0))
    assert p4[0].max_tokens == 32
    assert calls == 2
    assert mgr.sampling_params_for(s1)[0].max_tokens == 32
    assert calls == 2
    port.nested[0] = -0.0
    assert math.copysign(1, mgr.sampling_params_for(s2)[0].extra_args["nested"][0]) < 0
    assert calls == 3
    for value in (True, 1, 1.0, -0.0):
        mgr.sampling_params_for(make_session("typed", value))
    assert calls == 7
    s1.replace_runtime_config({"temp": 0.5})
    assert mgr.sampling_params_for(s1)[0].temperature == 0.5
    for uncached_value in (float("nan"), {1, 2}, object()):
        session = make_session("uncached", 0.5)
        session.replace_runtime_config({"temp": 0.5, "extra": uncached_value})
        mgr.sampling_params_for(session)
        assert session._cached_sampling_params is None
    for i in range(40):
        mgr.sampling_params_for(make_session(str(i), 0.5 + i / 100))
    assert len(mgr._configured_sampling_cache) == 32
    mgr.plugin.cache_sampling_params_across_sessions = False
    before = calls
    mgr.sampling_params_for(make_session("one", 0.8))
    mgr.sampling_params_for(make_session("two", 0.8))
    assert calls == before + 2
    await mgr.shutdown()
    assert not mgr._configured_sampling_cache


def test_minicpmo55_options_cache_isolation():
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import (
        _apply_options,
        _options_cache_key,
        _parse_options_bundle,
    )

    cfg = DuplexSessionConfig(model="m", temperature=0.0, extra_body={"sliding_window_mode": "off"})
    opts1, full1, samp1 = _parse_options_bundle(cfg, {"slot_protocol": True})
    rt1 = _apply_options({"duplex_window_config": {}}, opts1, full_dump=full1, sampling_dump=samp1)
    rt1["duplex_stage_sampling_params"]["0"]["temperature"] = 99.0
    full1["temperature"] = 23.0
    samp1.clear()
    opts2, full2, samp2 = _parse_options_bundle(cfg, {"slot_protocol": True})
    rt2 = _apply_options({"duplex_window_config": {}}, opts2, full_dump=full2, sampling_dump=samp2)
    assert rt2["duplex_stage_sampling_params"]["0"]["temperature"] == full2["temperature"] == 0.0
    assert _options_cache_key({"top_k": True}) != _options_cache_key({"top_k": 1})
    assert _options_cache_key({"top_k": []}) is None
    opts3, _, _ = _parse_options_bundle(cfg, {"slot_protocol": False})
    assert not opts3.slot_protocol
    negzero = DuplexSessionConfig(model="m", temperature=-0.0)
    assert math.copysign(1, _parse_options_bundle(negzero, {"slot_protocol": True})[0].temperature) < 0
    with pytest.raises(DuplexRuntimeConfigError):
        _parse_options_bundle(DuplexSessionConfig(temperature=float("nan")), {})


@pytest.mark.asyncio
async def test_minicpmo55_bundled_zh_ref_cache_invalidation(tmp_path: Path):
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin

    assets = tmp_path / "assets"
    assets.mkdir()
    zh = assets / "ref_audio_zh.wav"
    zh.write_bytes(b"RIFF1111")

    plugin = MiniCPMO55DuplexPlugin(lambda *a, **k: b"")

    async def fake_super(self, config, *, model_config=None):
        return {"ref_seen": config.ref_audio, "duplex_window_config": {}}

    monkey = pytest.MonkeyPatch()
    monkey.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.MiniCPMO45DuplexPlugin.prepare_runtime_config",
        fake_super,
    )
    try:
        mc = SimpleNamespace(model=str(tmp_path), hf_config=SimpleNamespace(downsample_mode="16x"))
        cfg = DuplexSessionConfig(model=str(tmp_path), modalities=("audio", "text"))
        r1 = await plugin.prepare_runtime_config(cfg, model_config=mc)
        r2 = await plugin.prepare_runtime_config(cfg, model_config=mc)
        assert r1["ref_seen"] == r2["ref_seen"]
        assert r1["ref_seen"].endswith(base64.b64encode(b"RIFF1111").decode("ascii"))

        # Update file size/content on disk -> cache MUST refresh!
        zh.write_bytes(b"RIFF22223333")
        r3 = await plugin.prepare_runtime_config(cfg, model_config=mc)
        assert r3["ref_seen"].endswith(base64.b64encode(b"RIFF22223333").decode("ascii"))
        old_stat = zh.stat()
        replacement = assets / "replacement.wav"
        replacement.write_bytes(b"RIFF44445555")
        os.utime(replacement, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
        replacement.replace(zh)
        results = await asyncio.gather(*(plugin.prepare_runtime_config(cfg, model_config=mc) for _ in range(4)))
        assert all(r["ref_seen"].endswith(base64.b64encode(b"RIFF44445555").decode("ascii")) for r in results)
        ht = assets / "HT_ref_audio.wav"
        ht.write_bytes(b"RIFF")
        assert (await plugin.prepare_runtime_config(cfg, model_config=mc))["ref_seen"] is None
        assert not plugin._bundled_zh_ref_cache
        ht.unlink()
        assert (await plugin.prepare_runtime_config(cfg, model_config=mc))["ref_seen"] == results[0]["ref_seen"]
        zh.unlink()
        assert (await plugin.prepare_runtime_config(cfg, model_config=mc))["ref_seen"] is None
        assert not plugin._bundled_zh_ref_cache
    finally:
        monkey.undo()
