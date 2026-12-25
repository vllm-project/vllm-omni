# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""HTTP session lifecycle and step responses for RL rollouts."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from vllm_omni.entrypoints.openai.protocol.rollout import (
    CreateSessionRequest,
    RolloutStepRequest,
)
from vllm_omni.entrypoints.openai.rollout_session import (
    RolloutSessionCapacityError,
    RolloutSessionClosedError,
    RolloutSessionNotFoundError,
)
from vllm_omni.entrypoints.openai.serving_rl_rollout import ServingRLRollout

router = APIRouter()


def _rl_rollout_serving(request: Request) -> ServingRLRollout:
    serving = getattr(request.app.state, "rl_rollout_serving", None)
    if serving is None:
        raise HTTPException(status_code=501, detail="RL rollout serving not available for this model.")
    return serving


@router.post("/v1/realtime/sessions")
async def create_rollout_session(body: CreateSessionRequest, request: Request):
    serving = _rl_rollout_serving(request)
    try:
        return (await serving.create_session(body)).model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RolloutSessionCapacityError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/v1/realtime/sessions/{session_id}/step")
async def rollout_step(session_id: str, body: RolloutStepRequest, request: Request):
    serving = _rl_rollout_serving(request)
    response = await serving.step(session_id, body)
    if response.error is not None:
        status_code = None
        if response.error.code == "session_not_found":
            status_code = 404
        elif response.error.code == "session_closed":
            status_code = 410
        elif response.error.code in {"invalid_request", "step_already_committed", "step_out_of_order"}:
            status_code = 400
        if status_code is not None:
            return JSONResponse(content=response.model_dump(), status_code=status_code)
    return response.model_dump()


@router.post("/v1/realtime/sessions/{session_id}/reset")
async def reset_rollout_session(session_id: str, request: Request):
    serving = _rl_rollout_serving(request)
    try:
        return (await serving.reset_session(session_id)).model_dump()
    except RolloutSessionNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found.")
    except RolloutSessionClosedError:
        raise HTTPException(status_code=410, detail=f"Session {session_id!r} is closed.")


@router.post("/v1/realtime/sessions/{session_id}/close")
async def close_rollout_session(session_id: str, request: Request):
    serving = _rl_rollout_serving(request)
    try:
        await serving.close_session(session_id)
    except RolloutSessionNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found.")
    except RolloutSessionClosedError:
        pass
    return {"session_id": session_id, "closed": True}


@router.get("/v1/realtime/sessions/{session_id}/status")
async def rollout_session_status(session_id: str, request: Request):
    serving = _rl_rollout_serving(request)
    try:
        return (await serving.get_status(session_id)).model_dump()
    except RolloutSessionNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found.")
    except RolloutSessionClosedError:
        raise HTTPException(status_code=410, detail=f"Session {session_id!r} is closed.")
