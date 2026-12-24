# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Select a Realtime session implementation before accepting a socket."""

from typing import Protocol

from fastapi import WebSocket

from vllm_omni.entrypoints.openai.realtime.adapters.hy_simulmt import HySimulMTRealtimeHandler, is_hy_simulmt_model
from vllm_omni.entrypoints.openai.realtime.turn.serving import _reject_unavailable_realtime_websocket


class RealtimeHandler(Protocol):
    """The selected handler owns the handshake and the connection lifetime."""

    async def handle_websocket(self, websocket: WebSocket) -> None: ...


def _turn_handler(websocket: WebSocket) -> RealtimeHandler | None:
    state = websocket.app.state
    transcription = getattr(state, "openai_serving_transcription", None)
    if transcription is not None and is_hy_simulmt_model(transcription.model_config):
        return HySimulMTRealtimeHandler(transcription)

    chat = getattr(state, "openai_serving_chat", None)
    if chat is not None and getattr(chat, "_ming3_speech_service", None) is not None:
        from vllm_omni.entrypoints.openai.realtime.adapters.ming3 import Ming3RealtimeHandler

        return Ming3RealtimeHandler(chat)

    return getattr(state, "openai_realtime_handler", None)


async def serve_realtime(websocket: WebSocket) -> None:
    handler: RealtimeHandler | None = getattr(websocket.app.state, "openai_serving_duplex", None)
    flag = websocket.query_params.get("duplex")
    require_duplex = isinstance(flag, str) and flag.lower() in {"1", "true", "on"}
    if require_duplex or (flag is None and handler is not None):
        if handler is None:
            await websocket.accept()
            await websocket.send_json({"type": "error", "code": "unsupported", "error": "VAD realtime is not enabled"})
            await websocket.close(code=1008)
            return
        if await _reject_multi_api_duplex(websocket):
            return
        relay = getattr(websocket.app.state, "duplex_relay", None)
        if relay is not None:
            await relay.handle(websocket)
            return
    else:
        handler = _turn_handler(websocket)
        if handler is None:
            await _reject_unavailable_realtime_websocket(websocket)
            return
    await handler.handle_websocket(websocket)


async def _reject_multi_api_duplex(websocket: WebSocket) -> bool:
    count = getattr(websocket.app.state, "api_server_count", None)
    if count is None or (type(count) is int and count == 1):
        return False
    error = "Duplex sessions require initialized API worker topology."
    if type(count) is int and count > 1:
        engine_client = getattr(websocket.app.state, "engine_client", None)
        config = getattr(engine_client, "duplex_session_config", None)
        capabilities = getattr(engine_client, "duplex_capabilities", None)
        if getattr(config, "replica_policy", None) != "least_sessions":
            error = "Duplex sessions with multiple API workers require replica_policy=least_sessions."
        elif getattr(capabilities, "supports_session_resume", None) is not False:
            # Session credentials and replay state are local to each frontend;
            # the shared socket cannot route reconnects back to their owner.
            error = "Duplex session resume routing across API workers is not supported."
        else:
            return False
    await websocket.accept()
    await websocket.send_json(
        {
            "type": "error",
            "error": error,
            "code": "multi_api_duplex_unsupported",
        }
    )
    await websocket.close(code=1008)
    return True
