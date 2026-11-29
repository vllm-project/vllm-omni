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
    """
    update_id: str | None = None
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

    try:
        engine = _get_engine_client(request)
        if update_id is not None:
            info = await engine.start_weight_update(update_id=update_id)
        else:
            info = await engine.start_weight_update()
        resp = {"message": "Weight update started"}
        if isinstance(info, dict):
            resp.update(info)
        return JSONResponse(content=resp)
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
    """Finish the current weight update session across all stages and echo committed weight_version."""
    weight_version: str | None = None
    update_id: str | None = None
    raw_body = await request.body()
    if raw_body and raw_body.strip():
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="Invalid JSON format") from e
        if not isinstance(body, dict):
            raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="Request body must be a JSON object")
        if body.get("weight_version") is not None:
            weight_version = str(body["weight_version"])
        if body.get("update_id") is not None:
            update_id = str(body["update_id"])

    try:
        engine = _get_engine_client(request)
        info = await engine.finish_weight_update(weight_version=weight_version, update_id=update_id)
        resp = {"message": "Weight update finished"}
        if isinstance(info, dict):
            resp.update(info)
        return JSONResponse(content=resp)
    except Exception as err:
        logger.exception("Failed to finish weight update")
        return JSONResponse(
            content={"error": f"Failed to finish weight update: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.post("/abort_weight_update")
async def abort_weight_update(request: Request):
    """Abort an in-progress weight update session without advancing weight_version."""
    update_id: str | None = None
    raw_body = await request.body()
    if raw_body and raw_body.strip():
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="Invalid JSON format") from e
        if isinstance(body, dict) and body.get("update_id") is not None:
            update_id = str(body["update_id"])
    try:
        engine = _get_engine_client(request)
        info = await engine.abort_weight_update(update_id=update_id)
        resp = {"message": "Weight update aborted"}
        if isinstance(info, dict):
            resp.update(info)
        return JSONResponse(content=resp)
    except Exception as err:
        logger.exception("Failed to abort weight update")
        return JSONResponse(
            content={"error": f"Failed to abort weight update: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.get("/get_weight_version")
async def get_weight_version(request: Request):
    """Return the currently active committed policy weight version."""
    engine = _get_engine_client(request)
    getter = getattr(engine, "get_weight_version", None)
    ver = str(getter()) if callable(getter) else str(getattr(engine, "_weight_version", "0"))
    return JSONResponse(content={"weight_version": ver})
