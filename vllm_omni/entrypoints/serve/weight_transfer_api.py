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

Named sessions use update_id for ownership and weight_version for publication.
Query /get_weight_version for the committed version and inference readiness.
"""

import json
from http import HTTPStatus
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from vllm.entrypoints.rl.online.api_router import is_paused, pause_generation, resume_generation
from vllm.logger import init_logger

from vllm_omni.entrypoints.serve.utils.routes import remove_route_from_app
from vllm_omni.errors import WeightUpdateConflictError, WeightUpdateUnavailableError

logger = init_logger(__name__)

router = APIRouter()

# Trainer engines pause generation around every update through these routes, which
# vLLM itself mounts only in dev mode.
router.add_api_route("/pause", pause_generation, methods=["POST"])
router.add_api_route("/resume", resume_generation, methods=["POST"])
router.add_api_route("/is_paused", is_paused, methods=["GET"])

RESERVED_UPDATE_ID = "__unnamed__"


def register_routes(app: FastAPI, api_server_count: int) -> None:
    """Weight versions and rollout admission are local to one frontend."""
    if api_server_count != 1:
        raise ValueError("Weight transfer requires a single API server. Set --api-server-count 1.")
    logger.warning(
        "SECURITY WARNING: weight transfer endpoints are enabled! "
        "These mutate model weights and must not be exposed in "
        "untrusted environments."
    )
    for path in (
        "/weight_checker",
        "/update_weight_version",
        "/stage_weights",
        "/start_draft_weight_update",
        "/shutdown_weight_transfer_engine",
    ):
        remove_route_from_app(app, path, {"POST"})
    for route in router.routes:
        if isinstance(route, APIRoute):
            remove_route_from_app(app, route.path, route.methods)
    app.include_router(router)


def _get_engine_client(request: Request):
    """Extract the AsyncOmni engine client from app state."""
    return request.app.state.engine_client


async def _json_object_body(request: Request, *, required: bool) -> dict[str, Any] | None:
    """Parse a JSON object body, allowing an empty body when ``required`` is False."""
    raw_body = await request.body()
    if not raw_body or not raw_body.strip():
        if not required:
            return None
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a JSON object",
        )
    try:
        body = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="Invalid JSON format") from e
    if not isinstance(body, dict):
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="Request body must be a JSON object")
    return body


def _update_id_from_body(body: dict[str, Any] | None) -> str | None:
    """Reject invalid IDs before dispatching an RPC."""
    if body is None:
        return None
    value = body.get("update_id")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value == RESERVED_UPDATE_ID:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="'update_id' must be a non-empty string")
    return value


def _weight_version_from_body(body: dict[str, Any] | None) -> str | None:
    if body is None:
        return None
    value = body.get("weight_version")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="'weight_version' must be a non-empty string or an integer",
        )
    return str(value)


def _engine_error(message: str, err: Exception) -> JSONResponse:
    """Keep worker diagnostics, including IPC handles, in the server log."""
    if isinstance(err, (WeightUpdateConflictError, WeightUpdateUnavailableError, TimeoutError)):
        logger.warning("%s: %s", message, err)
    if isinstance(err, WeightUpdateConflictError):
        return JSONResponse(content={"error": "Weight update conflict"}, status_code=HTTPStatus.CONFLICT)
    if isinstance(err, (WeightUpdateUnavailableError, TimeoutError)):
        return JSONResponse(
            content={"error": "Weight transfer unavailable"}, status_code=HTTPStatus.SERVICE_UNAVAILABLE
        )
    logger.exception(message)
    return JSONResponse(content={"error": message}, status_code=HTTPStatus.INTERNAL_SERVER_ERROR)


@router.post("/init_weight_transfer_engine")
async def init_weight_transfer_engine(request: Request):
    """Initialize the weight transfer engine across all stages.

    Request body: ``{"init_info": <backend-specific handshake>}``, e.g.
    ``{"init_info": {"packed": false}}`` for the IPC backend (the payload
    ``IPCTrainerWeightTransferEngine.trainer_init`` ships).
    """
    body = await _json_object_body(request, required=True)
    assert body is not None

    init_info = body.get("init_info")
    if not isinstance(init_info, dict):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Missing 'init_info' in request body",
        )

    try:
        engine = _get_engine_client(request)
        await engine.init_weight_transfer_engine(init_info)
        return JSONResponse(content={"message": "Weight transfer initialized"})
    except Exception as err:
        return _engine_error("Failed to initialize weight transfer engine", err)


@router.post("/start_weight_update")
async def start_weight_update(request: Request):
    """Start a new weight update session across all stages.

    Accepts either an empty body (standard upstream ``HTTPVLLMWeightSyncClient``)
    or a JSON object ``{"update_id": "<token>"}`` for session-scoped abort recovery.
    A second session is rejected with 409 while another one is active.
    """
    update_id = _update_id_from_body(await _json_object_body(request, required=False))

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
        return _engine_error("Failed to start weight update", err)


@router.post("/update_weights")
async def update_weights(request: Request):
    """Send one weight update chunk to all configured stages.

    Request body: ``{"update_info": <backend-specific payload>}``. The payload
    is produced by the trainer-side engine (e.g. ``IPCWeightTransferUpdateInfo``
    fields for IPC: names, dtype_names, shapes, ipc_handles) — see upstream
    ``HTTPVLLMWeightSyncClient`` for the reference client.
    """
    body = await _json_object_body(request, required=True)
    assert body is not None

    update_info = body.get("update_info")
    if update_info is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Missing 'update_info' in request body",
        )

    if not isinstance(update_info, dict):
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="'update_info' must be a JSON object")
    _update_id_from_body(update_info)
    try:
        engine = _get_engine_client(request)
        await engine.update_weights(update_info)
        return JSONResponse(content={"message": "Weights updated"})
    except Exception as err:
        return _engine_error("Failed to update weights", err)


@router.post("/finish_weight_update")
async def finish_weight_update(request: Request):
    """Finish the current weight update session across all stages and echo committed weight_version."""
    body = await _json_object_body(request, required=False)
    weight_version = _weight_version_from_body(body)
    update_id = _update_id_from_body(body)

    try:
        engine = _get_engine_client(request)
        info = await engine.finish_weight_update(weight_version=weight_version, update_id=update_id)
        resp = {"message": "Weight update finished"}
        if isinstance(info, dict):
            resp.update(info)
        return JSONResponse(content=resp)
    except Exception as err:
        return _engine_error("Failed to finish weight update", err)


@router.post("/abort_weight_update")
async def abort_weight_update(request: Request):
    """Abort an in-progress weight update session without advancing weight_version.

    A mismatching ``update_id`` is rejected and leaves the active session intact;
    an already aborted ID is reported idempotently.
    """
    update_id = _update_id_from_body(await _json_object_body(request, required=False))

    try:
        engine = _get_engine_client(request)
        info = await engine.abort_weight_update(update_id=update_id)
        resp = {"message": "Weight update abort processed"}
        if isinstance(info, dict):
            resp.update(info)
        return JSONResponse(content=resp)
    except Exception as err:
        return _engine_error("Failed to abort weight update", err)


@router.get("/get_weight_version")
async def get_weight_version(request: Request):
    """Return the committed weight version plus whether rollouts may continue."""
    try:
        engine = _get_engine_client(request)
        return JSONResponse(content=engine.weight_transfer_status())
    except Exception as err:
        return _engine_error("Failed to get weight version", err)
