# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared WebSocket transport for streaming endpoints."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Protocol

from fastapi import WebSocket, WebSocketDisconnect


class StreamingSessionHandler(Protocol):
    async def handle_session(self, websocket: WebSocket) -> None: ...


async def serve_streaming_session(websocket: WebSocket, handler: StreamingSessionHandler | None, service: str) -> None:
    if handler is None:
        await websocket.accept()
        await websocket.send_json({"type": "error", "message": f"{service} is not available"})
        await websocket.close()
        return
    await handler.handle_session(websocket)


class WebSocketTransport:
    """Remember a disconnect across all readers and writers on one connection."""

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._disconnected = False

    async def receive_text(self) -> str:
        try:
            return await self._websocket.receive_text()
        except WebSocketDisconnect:
            self._disconnected = True
            raise

    async def receive_bytes(self) -> bytes:
        try:
            return await self._websocket.receive_bytes()
        except WebSocketDisconnect:
            self._disconnected = True
            raise

    @contextmanager
    def _sending(self) -> Iterator[None]:
        if self._disconnected:
            raise WebSocketDisconnect(code=1006)
        try:
            yield
        except WebSocketDisconnect:
            self._disconnected = True
            raise
        except TimeoutError:
            raise
        except OSError as exc:
            self._disconnected = True
            raise WebSocketDisconnect(code=1006) from exc
        except RuntimeError as exc:
            message = str(exc)
            if not (
                "after sending 'websocket.close'" in message
                or "response already completed" in message
                or 'Cannot call "send" once a close message has been sent' in message
            ):
                raise
            self._disconnected = True
            raise WebSocketDisconnect(code=1006) from exc

    async def send_json(
        self, payload: dict[str, object], *, encode_text: Callable[[object], str] | None = None
    ) -> None:
        with self._sending():
            websocket = self._websocket
            if (
                encode_text is not None
                and isinstance(websocket, WebSocket)
                and type(websocket).send_json is WebSocket.send_json
            ):
                await websocket.send_text(encode_text(payload))
            else:
                await websocket.send_json(payload)

    async def send_text(self, payload: str) -> None:
        with self._sending():
            await self._websocket.send_text(payload)

    async def send_bytes(self, payload: bytes) -> None:
        with self._sending():
            await self._websocket.send_bytes(payload)

    async def close(self, *, code: int, reason: str) -> None:
        """Close the socket even if a failed send already marked it disconnected."""
        self._disconnected = True
        await self._websocket.close(code=code, reason=reason)


async def receive_text_with_timeout(websocket: WebSocket | WebSocketTransport, timeout_s: float | None) -> str | None:
    """Return None on timeout. None as a deadline waits indefinitely."""
    if timeout_s is None:
        return await websocket.receive_text()
    try:
        return await asyncio.wait_for(websocket.receive_text(), timeout=timeout_s)
    except (asyncio.TimeoutError, TimeoutError):
        return None
