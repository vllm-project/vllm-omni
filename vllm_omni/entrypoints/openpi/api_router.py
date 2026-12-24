# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from fastapi import APIRouter, WebSocket
from vllm.logger import init_logger

router = APIRouter()
logger = init_logger(__name__)


@router.websocket("/v1/realtime/robot/openpi")
async def realtime_robot_openpi(websocket: WebSocket):
    """WebSocket endpoint for robot policy inference via OpenPI messages."""
    from vllm_omni.entrypoints.openpi.connection import (
        RobotRealtimeConnection,
    )

    serving = getattr(websocket.app.state, "openai_serving_realtime_robot", None)
    if serving is None:
        logger.warning(
            "Rejecting robot OpenPI WebSocket: policy serving is disabled. "
            "The diffusion stage must provide model_config.policy_server_config."
        )
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "error",
                "error": "Robot policy not available",
                "code": "unsupported",
            }
        )
        await websocket.close()
        return
    state_args = getattr(websocket.app.state, "args", None)
    configured_timeout = getattr(state_args, "robot_openpi_idle_timeout", 30.0)
    idle_timeout = None if configured_timeout == 0 else configured_timeout
    connection = RobotRealtimeConnection(websocket, serving, idle_timeout=idle_timeout)
    await connection.handle_connection()
