# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

from fastapi import WebSocket, WebSocketDisconnect

_T = TypeVar("_T")


async def await_policy(operation: Awaitable[_T], receive: asyncio.Task, websocket: WebSocket) -> _T:
    """Cancel in-flight policy work when the peer closes its socket."""
    work = asyncio.ensure_future(operation)
    try:
        done, _ = await asyncio.wait((work, receive), return_when=asyncio.FIRST_COMPLETED)
        if work not in done:
            if receive.exception() is None and receive.result()["type"] != "websocket.disconnect":
                await websocket.close(code=1008, reason="Wait for the policy reply before sending another request")
            raise WebSocketDisconnect()
        return await work
    finally:
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
