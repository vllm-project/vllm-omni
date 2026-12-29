# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""WebSocket transport helpers for the duplex Realtime handler.

The ordered session mailbox and the per-session task handles that used to be
defined here now live engine-side (``vllm_omni.engine.duplex.session.runner``).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import suppress

from fastapi import WebSocket

from vllm_omni.engine.duplex.json_utils import json_dumps_text
from vllm_omni.entrypoints.websocket import WebSocketTransport
from vllm_omni.entrypoints.websocket import receive_text_with_timeout as timed_receive

#: Largest client frame accepted before it is parsed (base64 audio + video frames).
MAX_EVENT_BYTES = 15 * 1024 * 1024

SendJson = Callable[[dict[str, object]], Awaitable[None]]
CloseFn = Callable[[str], Awaitable[None]]


async def receive_text_with_timeout(websocket: WebSocket | WebSocketTransport, timeout_s: float | None) -> str | None:
    """Duplex treats a nonpositive timeout as an unlimited wait."""
    return await timed_receive(websocket, None if timeout_s is None or timeout_s <= 0 else timeout_s)


def attachment_callbacks(transport: WebSocketTransport) -> tuple[SendJson, CloseFn]:
    """Bind the attachment to the same connection as its control replies."""

    async def attachment_send(payload: dict[str, object]) -> None:
        if isinstance(transport, WebSocketTransport) and transport.can_send_encoded_json() is True:
            await transport.send_text(json_dumps_text(payload))
        else:
            await transport.send_json(payload)

    if isinstance(transport, WebSocketTransport) and transport.can_send_encoded_json() is True:

        async def attachment_send_text(text: str) -> bool:
            if transport.can_send_encoded_json() is not True:
                return False
            await transport.send_text(text)
            return True

        attachment_send._send_text = attachment_send_text  # type: ignore[attr-defined]

    async def attachment_close(reason: str) -> None:
        with suppress(Exception):
            await transport.close(code=1000, reason=reason)

    return attachment_send, attachment_close


__all__ = ["MAX_EVENT_BYTES", "CloseFn", "SendJson", "attachment_callbacks", "receive_text_with_timeout"]
