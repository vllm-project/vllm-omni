# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import Any

from fastapi import WebSocket
from vllm.logger import init_logger
from vllm.utils import random_uuid

from vllm_omni.engine.duplex.turn_detection import SileroVADBackendProvider, SmartTurnBackendProvider
from vllm_omni.entrypoints.duplex.warmup import wait_for_duplex_warmup

logger = init_logger(__name__)

# Keep OpenAI connection imports in the handlers: openai/__init__.py imports
# api_server, which imports this module.


async def reject_realtime_websocket(websocket: WebSocket, message: str) -> None:
    await websocket.accept()
    await websocket.send_json(
        {
            "event_id": f"evt_{random_uuid()}",
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": "unsupported_model",
                "message": message,
                "param": "model",
                "event_id": None,
            },
        }
    )
    await websocket.close(code=1008)


async def _reject_unavailable_realtime_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_json({"type": "error", "error": "Realtime API is not available", "code": "unsupported"})
    await websocket.close()


class OpenAIRealtimeHandler:
    """App-scoped OpenAI Realtime handler with shared VAD backend providers."""

    def __init__(
        self,
        *,
        server_model_path: str | None = None,
        semantic_model_path: str | None = None,
    ) -> None:
        self._vad_backend_provider = SileroVADBackendProvider(model_path=server_model_path)
        self._semantic_vad_backend_provider = SmartTurnBackendProvider(model_path=semantic_model_path)

    @classmethod
    def from_engine_client(cls, engine_client: Any) -> OpenAIRealtimeHandler:
        backend_engine = getattr(engine_client, "engine", engine_client)
        duplex_session_config = getattr(backend_engine, "duplex_session_config", None)
        return cls(
            server_model_path=getattr(duplex_session_config, "server_vad_model_path", None),
            semantic_model_path=getattr(duplex_session_config, "semantic_vad_model_path", None),
        )

    async def handle_websocket(self, websocket: WebSocket) -> None:
        state = websocket.app.state
        if (
            getattr(state, "diffusion_engine", None) is not None
            or getattr(state, "engine_client", None) is None
            or getattr(state, "openai_serving_chat", None) is None
        ):
            await _reject_unavailable_realtime_websocket(websocket)
            return

        model_names = [path.name for path in state.openai_serving_models.base_model_paths]
        # Some OpenAI-compatible clients always send ``model=`` even when the
        # caller leaves model selection to this single-model Omni server.
        requested_model = websocket.query_params.get("model")
        if requested_model and requested_model not in model_names:
            await reject_realtime_websocket(websocket, f"Model '{requested_model}' is not available")
            return

        await wait_for_duplex_warmup(websocket)

        from vllm_omni.entrypoints.openai.realtime.connection import OpenAIFullDuplexConnection

        connection = OpenAIFullDuplexConnection(
            websocket=websocket,
            engine=state.engine_client,
            model_name=requested_model or model_names[0],
            transcriber=getattr(state, "same_model_transcriber", None),
            chat_handler=state.openai_serving_chat,
            vad_backend_provider=self._vad_backend_provider,
            semantic_vad_backend_provider=self._semantic_vad_backend_provider,
        )
        await connection.handle_connection()
