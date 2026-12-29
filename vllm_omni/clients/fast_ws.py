# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Low-overhead RFC 6455 async WebSocket client transport over ``asyncio``."""

from __future__ import annotations

import asyncio
import codecs
import os
import socket
import struct
from collections.abc import Mapping
from contextlib import suppress
from io import StringIO

import regex as re
from websockets.client import ClientProtocol
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, ConnectionClosedOK, ProtocolError
from websockets.frames import Close
from websockets.protocol import OPEN
from websockets.uri import parse_uri

try:
    from websockets.speedups import apply_mask as _mask_payload
except ImportError:  # pragma: no cover - pure-Python fallback
    from websockets.utils import apply_mask as _mask_payload

_CLOSE_TIMEOUT = 2.0
_INVALID_WS_URL_RE = re.compile(r"[\x00-\x20\x7f#]")
_VALID_WS_HEADER_NAME_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_INVALID_WS_HEADER_VAL_RE = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
_FORBIDDEN_WS_HEADERS = frozenset({"upgrade", "connection", "content-length", "transfer-encoding"})


def validate_websocket_request(url: str, headers: Mapping[str, str] | None) -> None:
    """Reject control characters before URL parsing can silently strip them."""
    if _INVALID_WS_URL_RE.search(url):
        raise ValueError("Invalid WebSocket URL")
    if not headers:
        return
    for name, value in headers.items():
        if not name or _VALID_WS_HEADER_NAME_RE.fullmatch(name) is None:
            raise ValueError("Invalid WebSocket header name")
        if _INVALID_WS_HEADER_VAL_RE.search(value):
            raise ValueError("Invalid WebSocket header value")
        lower = name.lower()
        if lower in _FORBIDDEN_WS_HEADERS or lower.startswith("sec-websocket-"):
            raise ValueError("Cannot override WebSocket handshake headers")


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    """Release the transport even on handshake failure, timeout, EOF, or cancellation."""
    writer.close()
    try:
        async with asyncio.timeout(_CLOSE_TIMEOUT):  # type: ignore[attr-defined]
            await writer.wait_closed()
    except (OSError, TimeoutError, asyncio.CancelledError) as exc:
        writer.transport.abort()
        if isinstance(exc, asyncio.CancelledError):
            raise


class FastAsyncWebSocket:
    """Uncompressed ``ws://`` transport with a Sans-I/O handshake and direct frame I/O."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        max_size: int | None,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._max_size = max_size
        self._read_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._read_in_progress = False
        self._closed = False
        self._sent: Close | None = None
        self._received: Close | None = None
        self._received_first: bool | None = None

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        max_size: int | None = 64 * 1024 * 1024,
        additional_headers: Mapping[str, str] | None = None,
    ) -> FastAsyncWebSocket:
        """Upgrade a plaintext socket, validating the HTTP response before reading frames."""
        validate_websocket_request(url, additional_headers)
        uri = parse_uri(url)
        if uri.secure:
            raise ValueError("FastAsyncWebSocket requires ws://")
        protocol = ClientProtocol(uri)
        request = protocol.connect()
        for name, value in (additional_headers or {}).items():
            if name.lower() != "host":
                request.headers[name] = value
        req = request.serialize()
        async with asyncio.timeout(10):  # type: ignore[attr-defined]
            reader, writer = await asyncio.open_connection(uri.host, uri.port)
            try:
                sock = writer.get_extra_info("socket")
                if sock is not None:
                    with suppress(OSError):
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                writer.write(req)
                await writer.drain()
                try:
                    raw_resp = await reader.readuntil(b"\r\n\r\n")
                except (EOFError, asyncio.LimitOverrunError) as exc:
                    raise ConnectionError("Incomplete or oversized WebSocket handshake") from exc
                if not raw_resp.startswith(b"HTTP/1.1 101 "):
                    raise ConnectionError("WebSocket handshake rejected")
                protocol.receive_data(raw_resp)
                if protocol.state is not OPEN:
                    raise ConnectionError(
                        f"Invalid WebSocket handshake: {protocol.handshake_exc}"
                    ) from protocol.handshake_exc
            except BaseException:
                await _close_writer(writer)
                raise
        return cls(reader, writer, max_size=max_size)

    def _pack_frame(self, opcode: int, payload: bytes) -> bytes:
        mask = os.urandom(4)
        n = len(payload)
        b0 = 0x80 | opcode
        if n < 126:
            header = struct.pack("!BB4s", b0, 0x80 | n, mask)
        elif n < 65536:
            header = struct.pack("!BBH4s", b0, 0x80 | 126, n, mask)
        else:
            header = struct.pack("!BBQ4s", b0, 0x80 | 127, n, mask)
        return header + _mask_payload(payload, mask)

    def _closed_error(self) -> ConnectionClosed:
        clean = self._received is not None and self._sent is not None and self._received.code in (1000, 1001, 1005)
        error = ConnectionClosedOK if clean else ConnectionClosedError
        return error(self._received, self._sent, self._received_first)

    async def _shutdown(self) -> None:
        if not self._closed:
            self._closed = True
            await _close_writer(self._writer)

    async def _write(self, opcode: int, payload: bytes) -> None:
        async with self._write_lock:
            if self._closed or (self._sent is not None and opcode < 8):
                raise self._closed_error()
            try:
                self._writer.write(self._pack_frame(opcode, payload))
                await self._writer.drain()
            except OSError as exc:
                await self._shutdown()
                raise self._closed_error() from exc

    async def send(self, data: str | bytes) -> None:
        """Send one masked text or binary message."""
        if isinstance(data, str):
            await self._write(0x1, data.encode("utf-8"))
        else:
            await self._write(0x2, data)

    async def _send_close(self, payload: bytes) -> None:
        if self._sent is None and not self._closed:
            self._sent = Close.parse(payload)
            if self._received is not None:
                self._received_first = True
            await self._write(0x8, payload)

    async def _fail(self, code: int) -> None:
        try:
            with suppress(ConnectionClosed, TimeoutError):
                async with asyncio.timeout(_CLOSE_TIMEOUT):  # type: ignore[attr-defined]
                    await self._send_close(struct.pack("!H", code))
        finally:
            await self._shutdown()

    async def recv(self) -> str | bytes:
        """Read one complete message. Protocol failures close the transport."""
        async with self._read_lock:
            if self._closed:
                raise self._closed_error()
            try:
                return await self._read_message()
            except (ProtocolError, UnicodeDecodeError) as exc:
                await self._fail(1007 if isinstance(exc, UnicodeDecodeError) else 1002)
                raise self._closed_error() from exc
            except (EOFError, OSError) as exc:
                await self._shutdown()
                raise self._closed_error() from exc
            except asyncio.CancelledError:
                if self._read_in_progress:
                    await self._shutdown()
                raise

    async def _read_message(self) -> str | bytes:
        size = 0
        fragments = None
        decoder = None
        text = None
        while True:
            # Cancellation is safe only at a message boundary. A continuation
            # still needs the fragments or UTF-8 decoder local to this call.
            self._read_in_progress = fragments is not None or decoder is not None
            b0, b1 = await self._reader.readexactly(2)
            self._read_in_progress = True
            fin, opcode, length = bool(b0 & 0x80), b0 & 0x0F, b1 & 0x7F
            if b0 & 0x70 or b1 & 0x80 or opcode not in (0, 1, 2, 8, 9, 10):
                raise ProtocolError("Invalid server frame header")
            if opcode >= 8:
                if not fin or length > 125:
                    raise ProtocolError("Invalid control frame")
                payload = await self._reader.readexactly(length)
                if opcode == 8:
                    self._received = Close.parse(payload)
                    if self._sent is not None:
                        self._received_first = False
                    try:
                        async with asyncio.timeout(_CLOSE_TIMEOUT):  # type: ignore[attr-defined]
                            await self._send_close(payload)
                    finally:
                        await self._shutdown()
                    raise self._closed_error()
                if opcode == 9:
                    await self._write(0xA, payload)
                continue
            if (opcode == 0) != (fragments is not None or decoder is not None):
                raise ProtocolError("Unexpected data frame or continuation")
            if length == 126:
                length = struct.unpack("!H", await self._reader.readexactly(2))[0]
                if length < 126:
                    raise ProtocolError("Non-minimal frame length")
            elif length == 127:
                length = struct.unpack("!Q", await self._reader.readexactly(8))[0]
                if not 65536 <= length < 1 << 63:
                    raise ProtocolError("Invalid frame length")
            size += length
            if self._max_size is not None and size > self._max_size:
                await self._fail(1009)
                raise self._closed_error()
            payload = await self._reader.readexactly(length)
            if opcode and fin:
                return payload.decode("utf-8") if opcode == 1 else payload
            if opcode == 1:
                decoder = codecs.getincrementaldecoder("utf-8")()
                text = StringIO()
            elif opcode == 2:
                fragments = bytearray()
            if decoder is not None:
                assert text is not None
                text.write(decoder.decode(payload, final=fin))
                if fin:
                    return text.getvalue()
            else:
                assert fragments is not None
                fragments.extend(payload)
                if fin:
                    return bytes(fragments)

    async def close(self) -> None:
        """Send Close once and let an active reader finish the bounded handshake."""
        try:
            with suppress(ConnectionClosed, TimeoutError):
                async with asyncio.timeout(_CLOSE_TIMEOUT):  # type: ignore[attr-defined]
                    await self._send_close(struct.pack("!H", 1000))
                    while not self._closed:
                        await self.recv()
        finally:
            await self._shutdown()
