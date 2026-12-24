# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OpenAI Realtime WebSocket entrypoint."""

from fastapi import APIRouter, WebSocket

from vllm_omni.entrypoints.openai.realtime.turn.serving import _reject_unavailable_realtime_websocket

router = APIRouter()


@router.websocket("/v1/realtime")
async def realtime_websocket(websocket: WebSocket):
    """WebSocket endpoint for OpenAI-style realtime interactions."""
    duplex_handler = getattr(websocket.app.state, "openai_serving_duplex", None)
    duplex_query = websocket.query_params.get("duplex")
    use_duplex_realtime = duplex_handler is not None and (
        duplex_query is None or (isinstance(duplex_query, str) and duplex_query.lower() in {"1", "true", "on"})
    )
    if use_duplex_realtime and duplex_handler is not None:
        if await _reject_multi_api_duplex(websocket):
            return
        relay = getattr(websocket.app.state, "duplex_relay", None)
        if relay is None:
            await duplex_handler.handle_realtime_session(websocket)
        else:
            await relay.handle(websocket)
        return

    if isinstance(duplex_query, str) and duplex_query.lower() in {"1", "true", "on"}:
        await websocket.accept()
        await websocket.send_json({"type": "error", "code": "unsupported", "error": "VAD realtime is not enabled"})
        await websocket.close(code=1008)
        return

    from vllm_omni.entrypoints.openai.realtime.adapters.hy_simulmt import handle_hy_simulmt_realtime

    if await handle_hy_simulmt_realtime(websocket, getattr(websocket.app.state, "openai_serving_transcription", None)):
        return

    chat = getattr(websocket.app.state, "openai_serving_chat", None)
    if chat is not None and getattr(chat, "_ming3_speech_service", None) is not None:
        from vllm_omni.entrypoints.openai.realtime.adapters.ming3 import Ming3RealtimeConnection

        await Ming3RealtimeConnection(websocket, chat).handle_connection()
        return

    realtime_handler = getattr(websocket.app.state, "openai_realtime_handler", None)
    if realtime_handler is None:
        await _reject_unavailable_realtime_websocket(websocket)
        return

    await realtime_handler.handle_websocket(websocket)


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
