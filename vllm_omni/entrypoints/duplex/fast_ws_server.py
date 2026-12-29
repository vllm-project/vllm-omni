# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Low-overhead RFC 6455 Uvicorn WebSocket protocol for high-concurrency duplex serving.

Implements Uvicorn's ``ws`` protocol interface (``asyncio.Protocol`` + ASGI 3.0
``websocket.*`` events) directly over ``bytearray`` buffers without the per-frame
Sans-I/O state machine overhead of ``websockets.sansio``. Uses ``TCP_NODELAY``
and C-accelerated frame unmasking (``websockets.speedups.apply_mask`` when
available, with a pure-Python fallback).
"""

from __future__ import annotations

import asyncio
import binascii
import hashlib
import http
import logging
import socket
import struct
from contextlib import suppress
from typing import Any, cast
from urllib.parse import unquote

import pybase64 as base64
import regex as re
from uvicorn.config import Config
from uvicorn.protocols.utils import ClientDisconnected, get_local_addr, get_remote_addr, is_ssl
from uvicorn.server import ServerState
from websockets.exceptions import InvalidHeader
from websockets.headers import parse_connection, parse_extension, parse_upgrade

try:
    from websockets.speedups import apply_mask as _apply_mask
except ImportError:  # pragma: no cover - fallback when C extension unavailable
    from websockets.utils import apply_mask as _python_apply_mask

    def _apply_mask(data: memoryview, mask: bytes) -> bytes:
        return _python_apply_mask(data.tobytes(), mask)


_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_HANDSHAKE_BYTES = 64 * 1024
_BUF_COMPACT_THRESHOLD = 65536
_CLOSE_TIMEOUT = 10.0
_TOKEN = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_INVALID_HEADER_VALUE = re.compile(rb"[\x00-\x08\x0a-\x1f\x7f]")
_TARGET = re.compile(rb"/[\x21-\x22\x24-\x7e]*")
_FRAMING_HEADERS = frozenset((b"connection", b"upgrade", b"content-length", b"transfer-encoding"))

_OP_CONT = 0x0
_OP_TEXT = 0x1
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA

_VALID_OPCODES = frozenset((_OP_CONT, _OP_TEXT, _OP_BINARY, _OP_CLOSE, _OP_PING, _OP_PONG))
_INVALID_CLOSE_CODES = frozenset((1004, 1005, 1006, 1015))


def _is_valid_close_code(code: int) -> bool:
    if code < 1000 or code >= 5000:
        return False
    if 1016 <= code <= 2999:
        return False
    return code not in _INVALID_CLOSE_CODES


def _encode_server_frame(opcode: int, payload: bytes) -> bytes:
    """Encode a single unmasked FIN=1 server RFC 6455 frame."""
    first = 0x80 | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        return bytes((first, n)) + payload
    if n < 65536:
        return struct.pack("!BBH", first, 126, n) + payload
    return struct.pack("!BBQ", first, 127, n) + payload


def _encode_close_payload(code: int, reason: str = "") -> bytes:
    if not isinstance(code, int) or not _is_valid_close_code(code):
        raise ValueError("Invalid WebSocket close code")
    reason_bytes = reason.encode("utf-8") if reason else b""
    if len(reason_bytes) > 123:
        raise ValueError("WebSocket close reason exceeds 123 bytes")
    return struct.pack("!H", code) + reason_bytes


def _http_error_response(status: int, body: bytes = b"") -> bytes:
    try:
        phrase = http.HTTPStatus(status).phrase
    except ValueError:
        phrase = "Error"
    version = "Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n" if status == 426 else ""
    return (
        f"HTTP/1.1 {status} {phrase}\r\n"
        f"{version}"
        f"Content-Type: text/plain; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body


def _response_headers(headers: list[tuple[bytes, bytes]], *, upgrade: bool) -> list[bytes]:
    """Validate application headers and keep framing under protocol control."""
    lines = []
    for name, value in headers:
        if not _TOKEN.fullmatch(name) or _INVALID_HEADER_VALUE.search(value):
            raise ValueError("Invalid WebSocket response header")
        lower = name.lower()
        if lower in _FRAMING_HEADERS:
            if upgrade:
                raise ValueError("Cannot override WebSocket upgrade headers")
            continue
        if upgrade and lower.startswith(b"sec-websocket-"):
            raise ValueError("Use websocket.accept subprotocol for negotiation")
        lines.append(name + b": " + value + b"\r\n")
    return lines


class FastWebSocketProtocol(asyncio.Protocol):
    """Direct RFC 6455 Uvicorn WebSocket protocol optimized for low-latency handshakes."""

    def __init__(
        self,
        config: Config,
        server_state: ServerState,
        app_state: dict[str, Any],
        _loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        if not config.loaded:
            config.load()
        self.config = config
        self.app = config.loaded_app
        self.loop = _loop or asyncio.get_event_loop()
        self.logger = logging.getLogger("uvicorn.error")
        self.default_headers = server_state.default_headers
        self.root_path = config.root_path
        self.app_state = app_state

        # Shared server state
        self.connections = server_state.connections
        self.tasks = server_state.tasks

        # Connection state
        self.transport: asyncio.Transport = None  # type: ignore[assignment]
        self.server: tuple[str, int | None] | None = None
        self.client: tuple[str, int] | None = None
        self.scheme: str = "ws"
        self.scope: dict[str, Any] = {}

        self.max_size = config.ws_max_size
        self.queue_limit = max(1, config.ws_max_queue or 64)
        self.close_timer: asyncio.TimerHandle | None = None
        self._ping_id = 0
        self._pending_pong: bytes | None = None
        self.ping_interval = config.ws_ping_interval
        self.ping_timeout = config.ws_ping_timeout
        self.ping_timer: asyncio.TimerHandle | None = None
        self.pong_timer: asyncio.TimerHandle | None = None
        self.pending_ping_payload: bytes | None = None

        self.handshake_initiated = False
        self.handshake_complete = False
        self.close_sent = False
        self.disconnected = False
        self.initial_response: tuple[int, list[tuple[bytes, bytes]], bytearray] | None = None
        self.read_paused = False

        self.writable = asyncio.Event()
        self.writable.set()
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        self._ws_accept_key: bytes = b""
        self._buf = bytearray()
        self._buf_pos = 0

        # Fragmented message reassembly state
        self._frag_opcode: int | None = None
        self._fragment = bytearray()

    # ---- asyncio.Protocol ----

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = cast(asyncio.Transport, transport)
        self.connections.add(self)
        sock = self.transport.get_extra_info("socket")
        if sock is not None:
            with suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.server = get_local_addr(self.transport)
        self.client = get_remote_addr(self.transport)
        self.scheme = "wss" if is_ssl(self.transport) else "ws"

    def _disconnect(self, code: int, reason: str = "") -> None:
        """Notify ASGI exactly once and wake writers even on a paused transport."""
        self._stop_keepalive()
        if not self.disconnected:
            self.disconnected = True
            self.queue.put_nowait({"type": "websocket.disconnect", "code": code, "reason": reason})
        self.writable.set()

    def _finish_close(self) -> None:
        if not self.transport.is_closing():
            self.transport.close()
            if self.close_timer is None and self.transport.get_write_buffer_size():
                self.close_timer = self.loop.call_later(_CLOSE_TIMEOUT, self.transport.abort)

    def connection_lost(self, exc: Exception | None) -> None:
        self._disconnect(1006)
        self.connections.discard(self)
        if self.close_timer is not None:
            self.close_timer.cancel()
            self.close_timer = None

    def eof_received(self) -> None:
        self._disconnect(1006)
        self._finish_close()

    def pause_writing(self) -> None:
        self.writable.clear()

    def resume_writing(self) -> None:
        self.writable.set()
        if self._pending_pong is not None and not self.transport.is_closing():
            payload, self._pending_pong = self._pending_pong, None
            self.transport.write(_encode_server_frame(_OP_PONG, payload))

    def retire(self, within: float) -> None:
        """Like Uvicorn Sans-I/O, keep established sockets until shutdown."""

    def shutdown(self) -> None:
        if self.disconnected:
            self._finish_close()
        elif self.handshake_complete:
            self._protocol_error(1012, "")
        else:
            self._reject_handshake(500, b"Server shutting down")

    def data_received(self, data: bytes) -> None:
        if not data or (self.disconnected and (self.close_timer is None or self.transport.is_closing())):
            return
        self._buf.extend(data)
        if not self.handshake_initiated:
            self._process_handshake()
        elif self.handshake_complete:
            self._parse_frames()
        elif len(self._buf) - self._buf_pos >= _BUF_COMPACT_THRESHOLD and not self.read_paused:
            self.read_paused = True
            self.transport.pause_reading()

    # ---- Handshake ----

    def _process_handshake(self) -> None:
        end_idx = self._buf.find(b"\r\n\r\n", self._buf_pos)
        if end_idx == -1:
            if len(self._buf) - self._buf_pos >= _MAX_HANDSHAKE_BYTES:
                self._reject_handshake(431, b"Request Header Fields Too Large")
            return
        if end_idx + 4 - self._buf_pos > _MAX_HANDSHAKE_BYTES:
            self._reject_handshake(431, b"Request Header Fields Too Large")
            return

        head = bytes(self._buf[self._buf_pos : end_idx])
        self._buf_pos = end_idx + 4
        self._maybe_compact_buf()

        lines = head.split(b"\r\n")
        parts = lines[0].split(b" ")
        if len(parts) != 3 or parts[0] != b"GET" or parts[2] != b"HTTP/1.1" or not _TARGET.fullmatch(parts[1]):
            self._reject_handshake(400, b"Bad Request")
            return

        raw_path, _, query_string = parts[1].partition(b"?")
        path = unquote(raw_path.decode("ascii"))
        headers: list[tuple[bytes, bytes]] = []
        upgrade_ok = connection_upgrade = False
        singletons: dict[bytes, bytes] = {}
        subprotocols: list[str] = []
        seen_protocols: set[bytes] = set()

        for raw_line in lines[1:]:
            name, colon, value = raw_line.partition(b":")
            if not colon or not _TOKEN.fullmatch(name) or _INVALID_HEADER_VALUE.search(value):
                self._reject_handshake(400, b"Invalid header")
                return
            name = name.lower()
            value = value.strip(b" \t")
            headers.append((name, value))
            if name in (b"host", b"sec-websocket-version", b"sec-websocket-key"):
                if not value or name in singletons:
                    self._reject_handshake(400, b"Invalid WebSocket upgrade headers")
                    return
                singletons[name] = value
            elif name in (b"upgrade", b"connection", b"sec-websocket-extensions"):
                try:
                    if name == b"upgrade":
                        upgrade_ok |= value.lower() == b"websocket" or "websocket" in parse_upgrade(
                            value.decode("ascii").lower()
                        )
                    elif name == b"connection":
                        connection_upgrade |= value.lower() == b"upgrade" or "upgrade" in parse_connection(
                            value.decode("ascii").lower()
                        )
                    else:
                        parse_extension(value.decode("ascii"))
                except (InvalidHeader, UnicodeDecodeError):
                    self._reject_handshake(400, b"Invalid WebSocket upgrade headers")
                    return
            elif name == b"sec-websocket-protocol":
                for token in value.split(b","):
                    token = token.strip()
                    if not _TOKEN.fullmatch(token) or token in seen_protocols:
                        self._reject_handshake(400, b"Invalid WebSocket subprotocol")
                        return
                    seen_protocols.add(token)
                    subprotocols.append(token.decode("ascii"))
            elif name == b"transfer-encoding" or (name == b"content-length" and value != b"0"):
                self._reject_handshake(400, b"Unexpected WebSocket request body")
                return

        ws_key = singletons.get(b"sec-websocket-key")
        if not (upgrade_ok and connection_upgrade and ws_key and b"host" in singletons):
            self._reject_handshake(400, b"Invalid WebSocket upgrade headers")
            return
        if singletons.get(b"sec-websocket-version") != b"13":
            self._reject_handshake(426, b"Unsupported WebSocket version")
            return
        try:
            decoded_key = base64.b64decode(ws_key, validate=True)
        except (binascii.Error, ValueError):
            self._reject_handshake(400, b"Invalid Sec-WebSocket-Key")
            return
        if len(decoded_key) != 16 or base64.b64encode(decoded_key) != ws_key:
            self._reject_handshake(400, b"Invalid Sec-WebSocket-Key")
            return

        self._ws_accept_key = base64.b64encode(hashlib.sha1(ws_key + _WS_GUID).digest())
        self.handshake_initiated = True

        self.scope = {
            "type": "websocket",
            "asgi": {"version": self.config.asgi_version, "spec_version": "2.5"},
            "http_version": "1.1",
            "scheme": self.scheme,
            "server": self.server,
            "client": self.client,
            "root_path": self.root_path,
            "path": self.root_path + path,
            "raw_path": self.root_path.encode("utf-8") + raw_path,
            "query_string": query_string,
            "headers": headers,
            "subprotocols": subprotocols,
            "state": self.app_state.copy(),
            "extensions": {"websocket.http.response": {}},
        }
        self.queue.put_nowait({"type": "websocket.connect"})
        task = self.loop.create_task(self._run_asgi())
        self.tasks.add(task)
        task.add_done_callback(self._on_task_complete)

    def _reject_handshake(self, status: int, body: bytes) -> None:
        self.handshake_initiated = True
        self.close_sent = True
        self._disconnect(1006)
        self._write_and_close(_http_error_response(status, body))

    def _write_and_close(self, payload: bytes) -> None:
        if self.transport is not None and not self.transport.is_closing():
            self.transport.write(payload)
            self._finish_close()

    # ---- Frame Parser ----

    def _maybe_compact_buf(self) -> None:
        if self._buf_pos >= len(self._buf):
            self._buf.clear()
            self._buf_pos = 0
        elif self._buf_pos >= _BUF_COMPACT_THRESHOLD:
            del self._buf[: self._buf_pos]
            self._buf_pos = 0

    def _parse_frames(self) -> None:
        buf = self._buf
        max_size = self.max_size
        while not self.read_paused and (not self.disconnected or self.close_timer is not None):
            pos = self._buf_pos
            avail = len(buf) - pos
            if avail < 2:
                break
            b0 = buf[pos]
            b1 = buf[pos + 1]
            if b0 & 0x70:  # RSV1/RSV2/RSV3 must be 0 (no extensions negotiated)
                self._protocol_error(1002, "Unsupported RSV bits")
                return
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            if opcode not in _VALID_OPCODES:
                self._protocol_error(1002, "Unsupported opcode")
                return
            masked = bool(b1 & 0x80)
            if not masked:
                self._protocol_error(1002, "Client frame must be masked")
                return

            length = b1 & 0x7F
            hdr_len = 2
            if length == 126:
                if avail < 4:
                    break
                length = (buf[pos + 2] << 8) | buf[pos + 3]
                if length < 126:
                    self._protocol_error(1002, "Non-minimal frame length")
                    return
                hdr_len = 4
            elif length == 127:
                if avail < 10:
                    break
                length = struct.unpack_from("!Q", buf, pos + 2)[0]
                if length < 65536 or length & (1 << 63):
                    self._protocol_error(1002, "Invalid 64-bit length")
                    return
                hdr_len = 10

            is_control = opcode >= 0x8
            if is_control and (not fin or length > 125):
                self._protocol_error(1002, "Invalid control frame")
                return
            if not is_control:
                if (opcode == _OP_CONT) != (self._frag_opcode is not None):
                    self._protocol_error(1002, "Invalid fragmentation sequence")
                    return
                if max_size is not None and len(self._fragment) + length > max_size:
                    self._protocol_error(1009, "Message too big")
                    return

            frame_end = pos + hdr_len + 4 + length
            if len(buf) < frame_end:
                break

            mask_start = pos + hdr_len
            mask = bytes(buf[mask_start : mask_start + 4])
            payload_start = mask_start + 4
            self._buf_pos = frame_end
            if length:
                with memoryview(buf)[payload_start:frame_end] as view:
                    payload = _apply_mask(view, mask)
            else:
                payload = b""

            if is_control:
                if opcode == _OP_CLOSE:
                    self._handle_close_frame(payload)
                    return
                if opcode == _OP_PING:
                    if not self.writable.is_set():
                        self._pending_pong = payload
                    elif not self.transport.is_closing():
                        self.transport.write(_encode_server_frame(_OP_PONG, payload))
                elif opcode == _OP_PONG:
                    self._handle_pong_frame(payload)
                continue

            if not fin:
                if opcode != _OP_CONT:
                    self._frag_opcode = opcode
                self._fragment.extend(payload)
                continue
            if self._frag_opcode is not None:
                opcode = self._frag_opcode
                self._fragment.extend(payload)
                payload = bytes(self._fragment)
                self._fragment.clear()
                self._frag_opcode = None
            if not self.close_sent and not self._deliver_data_message(opcode, payload):
                return

        self._maybe_compact_buf()

    def _deliver_data_message(self, opcode: int, payload: bytes) -> bool:
        if opcode == _OP_TEXT:
            try:
                text = payload.decode("utf-8")
            except UnicodeDecodeError:
                self._protocol_error(1007, "Invalid UTF-8")
                return False
            self.queue.put_nowait({"type": "websocket.receive", "text": text})
        else:
            self.queue.put_nowait({"type": "websocket.receive", "bytes": payload})
        if self.queue.qsize() >= self.queue_limit:
            self._stop_keepalive()
            self.read_paused = True
            self.transport.pause_reading()
        return True

    def _handle_close_frame(self, payload: bytes) -> None:
        code = 1005
        reason = ""
        if len(payload) == 1:
            self._protocol_error(1002, "Invalid close frame")
            return
        if len(payload) >= 2:
            code = struct.unpack_from("!H", payload, 0)[0]
            if not _is_valid_close_code(code):
                self._protocol_error(1002, "Invalid close code")
                return
            if len(payload) > 2:
                try:
                    reason = payload[2:].decode("utf-8")
                except UnicodeDecodeError:
                    self._protocol_error(1007, "Invalid UTF-8 in close reason")
                    return
        self._disconnect(code, reason)
        if not self.close_sent:
            self.close_sent = True
            self.transport.write(_encode_server_frame(_OP_CLOSE, payload))
        self._finish_close()

    def _protocol_error(self, code: int, reason: str) -> None:
        self._disconnect(code, reason)
        if not self.close_sent and not self.transport.is_closing():
            self.close_sent = True
            self.transport.write(_encode_server_frame(_OP_CLOSE, _encode_close_payload(code, reason)))
        self._finish_close()

    def _send_close_frame(self, code: int, reason: str) -> None:
        """Wait for the peer's Close, with a deadline even if the app has returned."""
        payload = _encode_close_payload(code, reason)
        self.close_sent = True
        self._disconnect(code, reason)
        self.transport.write(_encode_server_frame(_OP_CLOSE, payload))
        self.close_timer = self.loop.call_later(_CLOSE_TIMEOUT, self.transport.abort)
        self._resume_reading()

    # ---- Keepalive ----

    def _start_keepalive(self) -> None:
        if self.ping_interval is not None and self.ping_interval > 0:
            self.ping_timer = self.loop.call_later(self.ping_interval, self._send_ping)

    def _stop_keepalive(self) -> None:
        if self.ping_timer is not None:
            self.ping_timer.cancel()
            self.ping_timer = None
        if self.pong_timer is not None:
            self.pong_timer.cancel()
            self.pong_timer = None
        self.pending_ping_payload = None

    def _send_ping(self) -> None:
        self.ping_timer = None
        if self.disconnected or self.close_sent or self.transport is None or self.transport.is_closing():
            return
        if not self.writable.is_set():
            self._start_keepalive()
            return
        self._ping_id = (self._ping_id + 1) & 0xFFFFFFFF
        payload = struct.pack("!I", self._ping_id)
        self.pending_ping_payload = payload
        self.transport.write(_encode_server_frame(_OP_PING, payload))
        if self.ping_timeout is not None:
            self.pong_timer = self.loop.call_later(self.ping_timeout, self._on_pong_timeout)
        elif self.ping_interval is not None and self.ping_interval > 0:
            self.ping_timer = self.loop.call_later(self.ping_interval, self._send_ping)

    def _handle_pong_frame(self, payload: bytes) -> None:
        if self.pending_ping_payload is not None and payload == self.pending_ping_payload:
            self.pending_ping_payload = None
            if self.pong_timer is not None:
                self.pong_timer.cancel()
                self.pong_timer = None
                self._start_keepalive()

    def _on_pong_timeout(self) -> None:
        self.pong_timer = None
        self._protocol_error(1011, "Keepalive ping timeout")

    # ---- ASGI Interface ----

    async def _run_asgi(self) -> None:
        try:
            result = await self.app(self.scope, self.receive, self.send)
        except ClientDisconnected:
            if not self.disconnected:
                self._finish_close()
        except BaseException as exc:
            if not self.disconnected:
                if self.handshake_complete:
                    self._protocol_error(1011, "")
                else:
                    self._reject_handshake(500, b"Internal Server Error")
            if isinstance(exc, asyncio.CancelledError):
                raise
            self.logger.exception("Exception in ASGI WebSocket application")
        else:
            if result is not None:
                self.logger.error("ASGI WebSocket callable should return None")
            if not self.disconnected:
                if not self.handshake_complete:
                    self._reject_handshake(500, b"ASGI application returned without completing handshake")
                else:
                    self._send_close_frame(1000, "")

    def _on_task_complete(self, task: asyncio.Task[None]) -> None:
        self.tasks.discard(task)

    def _resume_reading(self) -> None:
        if self.read_paused and not self.transport.is_closing():
            self.read_paused = False
            self.transport.resume_reading()
            if not self.disconnected:
                self._start_keepalive()
            if self._buf_pos < len(self._buf):
                self._parse_frames()

    async def receive(self) -> dict[str, Any]:
        msg = await self.queue.get()
        if self.read_paused and self.handshake_complete and self.queue.qsize() <= max(1, self.queue_limit // 2):
            self._resume_reading()
        return msg

    async def send(self, message: dict[str, Any]) -> None:
        mtype = message["type"]
        while not self.writable.is_set() and not self.disconnected and mtype != "websocket.close":
            await self.writable.wait()
        if self.disconnected or self.transport.is_closing():
            raise ClientDisconnected()

        if self.initial_response is not None:
            if mtype != "websocket.http.response.body":
                raise RuntimeError("Expected 'websocket.http.response.body' after denial start")
            status, raw_headers, body = self.initial_response
            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                self._send_http_denial(status, raw_headers, bytes(body))
            return

        if not self.handshake_complete:
            if mtype == "websocket.accept":
                self._accept(message)
                return
            if mtype == "websocket.close":
                self._reject_handshake(403, b"Forbidden")
                return
            if mtype == "websocket.http.response.start":
                status = message["status"]
                if not isinstance(status, int) or not 200 <= status <= 599:
                    raise ValueError("Invalid WebSocket denial status")
                self.initial_response = (int(status), list(message.get("headers", ())), bytearray())
                return
            raise RuntimeError(f"Unexpected ASGI message before WebSocket accept: {mtype!r}")

        if mtype == "websocket.send":
            text = message.get("text")
            data = message.get("bytes")
            if (text is None) == (data is None):
                raise RuntimeError("ASGI 'websocket.send' requires exactly one of 'text' or 'bytes'")
            if text is not None:
                frame = _encode_server_frame(_OP_TEXT, text.encode("utf-8"))
            else:
                assert data is not None
                frame = _encode_server_frame(_OP_BINARY, bytes(data))
            self.transport.write(frame)
            return

        if mtype == "websocket.close":
            self._send_close_frame(message.get("code", 1000), message.get("reason") or "")
            return

        raise RuntimeError(f"Unexpected ASGI WebSocket message type: {mtype!r}")

    def _accept(self, message: dict[str, Any]) -> None:
        lines = [
            b"HTTP/1.1 101 Switching Protocols\r\n",
            b"Upgrade: websocket\r\n",
            b"Connection: Upgrade\r\n",
            b"Sec-WebSocket-Accept: ",
            self._ws_accept_key,
            b"\r\n",
        ]
        subprotocol = message.get("subprotocol")
        if subprotocol is not None:
            if subprotocol not in self.scope["subprotocols"]:
                raise ValueError("Unrequested WebSocket subprotocol")
            sp_bytes = subprotocol.encode("ascii")
            if not _TOKEN.fullmatch(sp_bytes):
                raise ValueError("Invalid WebSocket subprotocol")
            lines.extend((b"Sec-WebSocket-Protocol: ", sp_bytes, b"\r\n"))
        lines.extend(_response_headers(self.default_headers + list(message.get("headers", ())), upgrade=True))
        lines.append(b"\r\n")
        self.handshake_complete = True
        self.transport.write(b"".join(lines))
        if self.read_paused:
            self._resume_reading()
        else:
            self._start_keepalive()
            if self._buf_pos < len(self._buf):
                self._parse_frames()

    def _send_http_denial(self, status: int, headers: list[tuple[bytes, bytes]], body: bytes) -> None:
        try:
            phrase = http.HTTPStatus(status).phrase
        except ValueError:
            phrase = "Error"
        lines = [f"HTTP/1.1 {status} {phrase}\r\n".encode("ascii")]
        lines.extend(_response_headers(self.default_headers + headers, upgrade=False))
        if status not in (204, 304):
            lines.append(f"Content-Length: {len(body)}\r\n".encode("ascii"))
        elif body:
            raise ValueError("Response status does not allow a body")
        lines.extend((b"Connection: close\r\n\r\n", body))
        self.close_sent = True
        self._disconnect(1006)
        self._write_and_close(b"".join(lines))


__all__ = ["FastWebSocketProtocol"]
