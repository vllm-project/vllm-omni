# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compatibility imports for the Realtime API."""

from typing import TYPE_CHECKING

from fastapi import WebSocket

if TYPE_CHECKING:
    from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing

from vllm_omni.entrypoints.openai.realtime.adapters.hy_simulmt import (
    HySimulMTRealtimeConnection,
    HySimulMTRealtimeHandler,
    is_hy_simulmt_model,
)

__all__ = ["HySimulMTRealtimeConnection", "handle_hy_simulmt_realtime", "is_hy_simulmt_model"]


async def handle_hy_simulmt_realtime(websocket: WebSocket, serving: "SpeechToTextBaseServing | None") -> bool:
    handler = HySimulMTRealtimeHandler.for_serving(serving)
    if handler is None:
        return False
    await handler.handle_websocket(websocket)
    return True
