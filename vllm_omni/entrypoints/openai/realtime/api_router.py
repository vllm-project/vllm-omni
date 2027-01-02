# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OpenAI Realtime WebSocket entrypoint."""

from fastapi import APIRouter, WebSocket

from vllm_omni.entrypoints.openai.realtime.serving import serve_realtime

router = APIRouter()


@router.websocket("/v1/realtime")
async def realtime_websocket(websocket: WebSocket) -> None:
    await serve_realtime(websocket)
