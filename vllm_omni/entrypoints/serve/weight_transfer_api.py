# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight transfer API router for vLLM-Omni.

Exposes HTTP endpoints for dynamic weight updates during RL training.
Mirrors the upstream vLLM RLHF dev API (``vllm/entrypoints/serve/dev/rlhf``)
but drives AsyncOmni's multi-stage orchestrator. The router is mounted only
when ``weight_transfer_config`` is enabled.

Payloads are backend-specific and are built by the trainer-side engine
(``WeightTransferTrainerFactory`` + ``HTTPVLLMWeightSyncClient`` in upstream
vLLM); callers should not hand-craft them. For the IPC backend the init
handshake is ``{"init_info": {"packed": false}}`` and update payloads carry
CUDA IPC handles (see ``IPCWeightTransferUpdateInfo``).
"""

import json
from http import HTTPStatus

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from vllm.logger import init_logger

from vllm_omni.errors import OmniClientError

logger = init_logger(__name__)

router = APIRouter()


def _get_engine_client(request: Request):
    """Extract the AsyncOmni engine client from app state."""
    return request.app.state.engine_client


@router.post("/init_weight_transfer_engine")
async def init_weight_transfer_engine(request: Request):
    """Initialize the weight transfer engine across all stages.

    Request body: ``{"init_info": <backend-specific handshake>}``, e.g.
    ``{"init_info": {"packed": false}}`` for the IPC backend (the payload
    ``IPCTrainerWeightTransferEngine.trainer_init`` ships).
    """
    try:
        body = await request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Invalid JSON format",
        ) from e

    if not isinstance(body, dict):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a JSON object",
        )

    init_info = body.get("init_info")
    if init_info is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Missing 'init_info' in request body",
        )

    try:
        engine = _get_engine_client(request)
        await engine.init_weight_transfer_engine(init_info)
        return JSONResponse(content={"message": "Weight transfer initialized"})
    except Exception as err:
        logger.exception("Failed to initialize weight transfer engine")
        return JSONResponse(
            content={"error": f"Failed to initialize: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.post("/start_weight_update")
async def start_weight_update(request: Request):
    """Start a new weight update session across all stages.

    Accepts either an empty body (standard upstream ``HTTPVLLMWeightSyncClient``)
    or a JSON object ``{"update_id": "<token>"}`` for session-scoped abort recovery.
    Include ``"require_update_id_on_finish": true`` to protect the tagged session
    from empty-body finish retries.
    """
    update_id: str | None = None
    require_update_id_on_finish = False
    raw_body = await request.body()
    if raw_body and raw_body.strip():
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST,
                detail="Invalid JSON format",
            ) from e
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST,
                detail="Request body must be a JSON object",
            )
        raw_update_id = body.get("update_id")
        if raw_update_id is not None:
            if not isinstance(raw_update_id, str) or not raw_update_id.strip():
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST,
                    detail="'update_id' must be a non-empty string",
                )
            update_id = raw_update_id
        require_update_id_on_finish = body.get("require_update_id_on_finish", False)
        if not isinstance(require_update_id_on_finish, bool):
            raise HTTPException(HTTPStatus.BAD_REQUEST, detail="'require_update_id_on_finish' must be a boolean")
        if require_update_id_on_finish and update_id is None:
            raise HTTPException(HTTPStatus.BAD_REQUEST, detail="'require_update_id_on_finish' requires an update_id")

    try:
        engine = _get_engine_client(request)
        if require_update_id_on_finish:
            await engine.start_weight_update(update_id=update_id, require_update_id_on_finish=True)
        elif update_id is not None:
            await engine.start_weight_update(update_id=update_id)
        else:
            await engine.start_weight_update()
        return JSONResponse(content={"message": "Weight update started"})
    except Exception as err:
        logger.exception("Failed to start weight update")
        return JSONResponse(
            content={"error": f"Failed to start weight update: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.post("/update_weights")
async def update_weights(request: Request):
    """Send one weight update chunk to all configured stages.

    Request body: ``{"update_info": <backend-specific payload>}``. The payload
    is produced by the trainer-side engine (e.g. ``IPCWeightTransferUpdateInfo``
    fields for IPC: names, dtype_names, shapes, ipc_handles) — see upstream
    ``HTTPVLLMWeightSyncClient`` for the reference client.
    """
    try:
        body = await request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Invalid JSON format",
        ) from e

    if not isinstance(body, dict):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a JSON object",
        )

    update_info = body.get("update_info")
    if update_info is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Missing 'update_info' in request body",
        )

    try:
        engine = _get_engine_client(request)
        await engine.update_weights(update_info)
        return JSONResponse(content={"message": "Weights updated"})
    except Exception as err:
        logger.exception("Failed to update weights")
        return JSONResponse(
            content={"error": f"Failed to update weights: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.post("/finish_weight_update")
async def finish_weight_update(request: Request):
    """Finish the current weight update session across all stages."""
    raw_body = await request.body()
    try:
        body = json.loads(raw_body) if raw_body.strip() else {}
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise HTTPException(HTTPStatus.BAD_REQUEST, detail="Invalid JSON format") from err
    if not isinstance(body, dict):
        raise HTTPException(HTTPStatus.BAD_REQUEST, detail="Request body must be a JSON object")
    version = body.get("weight_version")
    update_id = body.get("update_id")
    if version is not None and (not isinstance(version, str) or not version.strip()):
        raise HTTPException(HTTPStatus.BAD_REQUEST, detail="'weight_version' must be a non-empty string")
    if update_id is not None and (not isinstance(update_id, str) or not update_id.strip()):
        raise HTTPException(HTTPStatus.BAD_REQUEST, detail="'update_id' must be a non-empty string")
    if version is None and update_id is not None:
        raise HTTPException(HTTPStatus.BAD_REQUEST, detail="Finishing by update_id requires weight_version")

    try:
        engine = _get_engine_client(request)
        response = {"message": "Weight update finished"}
        if version is None:
            await engine.finish_weight_update()
        elif update_id is None:
            await engine.finish_weight_update(weight_version=version)
        else:
            await engine.finish_weight_update(weight_version=version, update_id=update_id)
            response["weight_version"] = version
        return JSONResponse(content=response)
    except OmniClientError as err:
        raise HTTPException(err.status_code, detail=err.message) from err
    except Exception:
        logger.exception("Failed to finish weight update")
        return JSONResponse(
            content={"error": "Failed to finish weight update"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )
