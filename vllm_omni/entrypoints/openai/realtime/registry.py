# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ordered Realtime adapters for deployments serving turn-based requests."""

from collections.abc import Callable
from typing import Protocol

from fastapi import WebSocket
from starlette.datastructures import State


class RealtimeHandler(Protocol):
    """The selected handler owns the handshake and the connection lifetime."""

    async def handle_websocket(self, websocket: WebSocket) -> None: ...


def _translation(state: State) -> RealtimeHandler | None:
    from vllm_omni.entrypoints.openai.realtime.adapters.hy_simulmt import HySimulMTRealtimeHandler

    return HySimulMTRealtimeHandler.for_serving(getattr(state, "openai_serving_transcription", None))


def _ming3(state: State) -> RealtimeHandler | None:
    chat = getattr(state, "openai_serving_chat", None)
    if chat is None or getattr(chat, "_ming3_speech_service", None) is None:
        return None
    from vllm_omni.entrypoints.openai.realtime.adapters.ming3 import Ming3RealtimeHandler

    return Ming3RealtimeHandler(chat)


TURN_ADAPTERS: tuple[Callable[[State], RealtimeHandler | None], ...] = (_translation, _ming3)


def resolve_turn_handler(state: State) -> RealtimeHandler | None:
    """Use the first matching model adapter, falling back to the deployment's turn service."""
    for factory in TURN_ADAPTERS:
        handler = factory(state)
        if handler is not None:
            return handler
    return getattr(state, "openai_realtime_handler", None)
