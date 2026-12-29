# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import base64
import hashlib
import struct
from contextlib import asynccontextmanager

import pytest
import websockets
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, ConnectionClosedOK

from vllm_omni.clients.fast_ws import FastAsyncWebSocket, _mask_payload
from vllm_omni.clients.realtime import RealtimeDuplexClient

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _pack_server_frame(opcode: int, payload: bytes, *, fin: bool = True) -> bytes:
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        return struct.pack("!BB", b0, n) + payload
    if n < 65536:
        return struct.pack("!BBH", b0, 126, n) + payload
    return struct.pack("!BBQ", b0, 127, n) + payload


async def _read_client_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    hdr = await reader.readexactly(2)
    assert hdr[0] & 0xF0 == 0x80
    assert hdr[1] & 0x80
    opcode = hdr[0] & 0x0F
    masked = bool(hdr[1] & 0x80)
    plen = hdr[1] & 0x7F
    if plen == 126:
        plen = struct.unpack("!H", await reader.readexactly(2))[0]
    elif plen == 127:
        plen = struct.unpack("!Q", await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if masked else b""
    payload = await reader.readexactly(plen) if plen else b""
    if masked:
        payload = _mask_payload(payload, mask)
    return opcode, payload


@pytest.mark.asyncio
async def test_fast_ws_roundtrip_large_fragmented_and_ping():
    seen_headers: list[bytes] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raw_req = await reader.readuntil(b"\r\n\r\n")
        seen_headers.append(raw_req)
        key = b""
        for line in raw_req.split(b"\r\n"):
            if line.lower().startswith(b"sec-websocket-key:"):
                key = line.split(b":", 1)[1].strip()
                break
        accept = base64.b64encode(hashlib.sha1(key + _WS_GUID).digest())
        writer.write(
            b"HTTP/1.1 101 Switching Protocols\r\n"
            b"Upgrade: websocket\r\n"
            b"Connection: Upgrade\r\n"
            b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n"
        )
        await writer.drain()

        # 1. Echo a >70 KB text frame
        op, data = await _read_client_frame(reader)
        assert op == 0x1
        writer.write(_pack_server_frame(0x1, data))
        await writer.drain()

        # 2. Send fragmented text with an interleaved ping
        writer.write(_pack_server_frame(0x1, b"hello ", fin=False))
        writer.write(_pack_server_frame(0x9, b"hb", fin=True))
        writer.write(_pack_server_frame(0x0, b"world", fin=True))
        await writer.drain()

        # Expect pong from client
        pong_op, pong_payload = await _read_client_frame(reader)
        assert pong_op == 0xA
        assert pong_payload == b"hb"

        # 3. Binary echo
        op_b, data_b = await _read_client_frame(reader)
        assert op_b == 0x2
        writer.write(_pack_server_frame(0x2, data_b))
        await writer.drain()

        # 4. Server close
        writer.write(_pack_server_frame(0x8, struct.pack("!H", 1000)))
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        ws = await FastAsyncWebSocket.connect(
            f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            additional_headers={"X-Test": "ok", "Host": "ignored.invalid"},
        )
        big = "A" * 70_000
        await ws.send(big)
        assert await ws.recv() == big
        assert await ws.recv() == "hello world"
        await ws.send(b"\x00\x01\x02\xff")
        assert await ws.recv() == b"\x00\x01\x02\xff"
        with pytest.raises(ConnectionClosed):
            await ws.recv()
        await ws.close()
        assert b"X-Test: ok\r\n" in seen_headers[0]
        assert b"ignored.invalid" not in seen_headers[0]
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_fast_ws_rejects_bad_accept():
    async def bad_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 101 Switching Protocols\r\n"
            b"Upgrade: websocket\r\n"
            b"Connection: Upgrade\r\n"
            b"Sec-WebSocket-Accept: badaccept==\r\n\r\n"
        )
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(bad_handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        with pytest.raises(ConnectionError, match="Sec-WebSocket-Accept"):
            await FastAsyncWebSocket.connect(f"ws://127.0.0.1:{port}/v1/realtime")
    finally:
        server.close()
        await server.wait_closed()


@asynccontextmanager
async def _raw_peer(*, max_size=64, status=b"HTTP/1.1 101 Switching Protocols", headers=None):
    """Run server assertions in the test task so handler failures cannot pass silently."""
    peer = asyncio.get_running_loop().create_future()

    def connected(reader, writer):
        peer.set_result((reader, writer))

    async with asyncio.timeout(5), await asyncio.start_server(connected, "127.0.0.1", 0) as server:  # type: ignore[attr-defined]
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
        task = asyncio.create_task(FastAsyncWebSocket.connect(url, max_size=max_size))
        reader, writer = await peer
        try:
            req = await reader.readuntil(b"\r\n\r\n")
            key = next(
                line.split(b":", 1)[1].strip() for line in req.splitlines() if line.startswith(b"Sec-WebSocket-Key:")
            )
            accept = base64.b64encode(hashlib.sha1(key + _WS_GUID).digest())
            if headers is None:
                headers = b"Upgrade: WebSocket\r\nConnection: keep-alive, Upgrade"
            writer.write(status + b"\r\n" + headers + b"\r\nSec-WebSocket-Accept: " + accept + b"\r\n\r\n")
            await writer.drain()
            yield task, reader, writer
        finally:
            writer.close()
            await writer.wait_closed()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        {"status": b"HTTP/1.1 200 101 Switching Protocols"},
        {"status": b"HTTP/1.0 101 Switching Protocols"},
        {"headers": b"Upgrade: websocket"},
        {"headers": b"Connection: Upgrade"},
        {"headers": b"Upgrade: websocket\r\nConnection: not-upgrade"},
        {"headers": b"Upgrade: other\r\nConnection: Upgrade"},
        {"headers": b"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: duplicate"},
        {"headers": b"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Extensions: permessage-deflate"},
        {"headers": b"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Protocol: unsolicited"},
    ],
)
async def test_invalid_upgrade_closes_socket(response):
    async with _raw_peer(**response) as (connecting, peer, _):
        with pytest.raises(ConnectionError):
            await connecting
        assert await peer.read() == b""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,headers",
    [
        ("ws://localhost/\r\nX-Test: forged", {}),
        ("ws://localhost/?x=\n", {}),
        ("ws://localhost/path HTTP/1.1", {}),
        ("ws://localhost/", {"X-Name\r\nX-Forged": "value"}),
        ("ws://localhost/", {"Authorization": "Bearer a\r\nX-Forged: b"}),
        ("ws://localhost/", {"Sec-WebSocket-Key": "duplicate"}),
        ("wss://localhost/", {}),
    ],
)
async def test_reject_invalid_request_before_connect(url, headers):
    with pytest.raises(ValueError):
        await FastAsyncWebSocket.connect(url, additional_headers=headers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "wire,code",
    [
        (b"\x81\x80", 1002),
        (b"\xc1\x00", 1002),
        (b"\x83\x00", 1002),
        (b"\x8b\x00", 1002),
        (b"\x09\x00", 1002),
        (b"\x8a\x7e", 1002),
        (b"\x80\x00", 1002),
        (b"\x01\x00\x82\x00", 1002),
        (b"\x81\x7e\x00\x01", 1002),
        (b"\x82\x7f" + struct.pack("!Q", 65535), 1002),
        (b"\x82\x7f" + struct.pack("!Q", 1 << 63), 1002),
        (_pack_server_frame(8, b"x"), 1002),
        (_pack_server_frame(8, struct.pack("!H", 1006)), 1002),
        (_pack_server_frame(8, struct.pack("!H", 1000) + b"\xff"), 1007),
        (_pack_server_frame(1, b"\xff"), 1007),
        (_pack_server_frame(1, b"\xff", fin=False), 1007),
        (b"\x01\x01\xc2\x80\x01x", 1007),
        (b"\x82\x05", 1009),
        (b"\x02\x03abc\x80\x02", 1009),
    ],
)
async def test_protocol_failure_closes_before_reading_invalid_payload(wire, code):
    async with _raw_peer(max_size=4) as (connecting, peer, writer):
        ws = await connecting
        writer.write(wire)
        with pytest.raises(ConnectionClosedError) as error:
            await ws.recv()
        assert error.value.sent.code == code
        assert await _read_client_frame(peer) == (8, struct.pack("!H", code))
        assert await peer.read() == b""
        await ws.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [b"", struct.pack("!H", 1000) + "再见".encode()])
async def test_control_frames_do_not_count_toward_fragment_limit(payload):
    async with _raw_peer(max_size=3) as (connecting, peer, writer):
        ws = await connecting
        text = "猫".encode()
        writer.write(_pack_server_frame(1, text[:1], fin=False))
        writer.write(_pack_server_frame(10, b"pong"))
        writer.write(_pack_server_frame(9, b"ping"))
        writer.write(_pack_server_frame(0, text[1:]))
        writer.write(_pack_server_frame(8, payload))
        assert await ws.recv() == "猫"
        assert await _read_client_frame(peer) == (10, b"ping")
        with pytest.raises(ConnectionClosedOK) as error:
            await ws.recv()
        assert error.value.rcvd == error.value.sent
        assert error.value.rcvd_then_sent
        assert await _read_client_frame(peer) == (8, payload)
        assert await peer.read() == b""
        with pytest.raises(ConnectionClosedOK):
            await ws.send("too late")
        await ws.close()


@pytest.mark.asyncio
async def test_close_during_recv_rejects_late_send_and_waits_for_peer():
    async with _raw_peer() as (connecting, peer, writer):
        ws = await connecting
        reading = asyncio.create_task(ws.recv())
        closing = asyncio.gather(ws.close(), ws.close())
        assert await _read_client_frame(peer) == (8, struct.pack("!H", 1000))
        assert not closing.done()
        with pytest.raises(ConnectionClosed):
            await ws.send("too late")
        writer.write(_pack_server_frame(8, struct.pack("!H", 1000)))
        await closing
        with pytest.raises(ConnectionClosedOK) as error:
            await reading
        assert error.value.rcvd_then_sent is False
        assert await peer.read() == b""


@pytest.mark.asyncio
async def test_exact_size_binary_fragments_and_cancelled_reader():
    async with _raw_peer(max_size=256) as (connecting, peer, writer):
        ws = await connecting
        payload = bytes(range(256))
        writer.write(_pack_server_frame(2, payload[:128], fin=False) + _pack_server_frame(0, payload[128:]))
        assert await ws.recv() == payload
        await ws.send(payload)
        assert await _read_client_frame(peer) == (2, payload)
        writer.write(_pack_server_frame(9, b"ready") + b"\x81\x05a")
        task = asyncio.create_task(ws.recv())
        assert await _read_client_frame(peer) == (10, b"ready")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await peer.read() == b""
        await ws.close()


@pytest.mark.asyncio
async def test_eof_mid_frame_releases_writer():
    async with _raw_peer() as (connecting, peer, writer):
        ws = await connecting
        writer.write(b"\x81\x05ab")
        writer.write_eof()
        with pytest.raises(ConnectionClosedError):
            await ws.recv()
        assert await peer.read() == b""
        await ws.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["ws", "wss"])
async def test_realtime_transport_dispatch_and_json(monkeypatch, scheme):
    async def echo(ws):
        await ws.send(await ws.recv())

    connect = websockets.connect
    calls = []

    async def record_secure_dispatch(url, **kwargs):
        calls.append((url, kwargs))
        return await connect(url.replace("wss://", "ws://"), **kwargs)

    monkeypatch.setattr(websockets, "connect", record_secure_dispatch)
    async with websockets.serve(echo, "127.0.0.1", 0) as server:
        url = f"{scheme}://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
        async with RealtimeDuplexClient(url, max_size=256) as client:
            assert isinstance(client._ws, FastAsyncWebSocket) == (scheme == "ws")
            await client.send({"type": "session.created", "session": {"id": "测试"}})
            await asyncio.wait_for(asyncio.shield(client._reader_task), 5)
            assert client.events.events[0]["session"]["id"] == "测试"
        assert calls == (
            [] if scheme == "ws" else [(url, {"max_size": 256, "additional_headers": None, "compression": None})]
        )
