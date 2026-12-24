# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HTTP profiling controls for stages with profiling enabled."""

from http import HTTPStatus

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from vllm.logger import init_logger

from vllm_omni.entrypoints.serve.profile.protocol import ProfileRequest
from vllm_omni.entrypoints.serve.profile.utils import raise_for_profile_rpc_failures, resolve_profile_stage_ids

logger = init_logger(__name__)
router = APIRouter()
_START_PROFILE_OVERRIDE_FIELDS = frozenset({"profile_prefix", "delay_iterations", "max_iterations", "profiler_kwargs"})


@router.post("/start_profile")
async def start_profile(raw_request: Request, request: ProfileRequest | None = None):
    """Start profiling for the engine.

    Args:
        request: Optional request body with stages to profile.
            - stages: List of stage IDs to profile. Defaults to configured stages.

    Example:
        POST /start_profile
        {"stages": [0, 1]}  # Profile only stages 0 and 1
    """
    try:
        engine_client = raw_request.app.state.engine_client
        stages = resolve_profile_stage_ids(
            getattr(engine_client, "stage_configs", None), request.stages if request else None
        )
        logger.info("Starting profiler for stages: %s", stages if stages is not None else "all")
        profile_kwargs = (
            request.model_dump(include=_START_PROFILE_OVERRIDE_FIELDS, exclude_none=True) if request else {}
        )
        results = await engine_client.start_profile(stages=stages, **profile_kwargs)
        raise_for_profile_rpc_failures(results)
        logger.info("Profiler started.")
        return JSONResponse(content={"status": "SUCCESS"})
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to start profiler: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Failed to start profiler: {str(e)}"
        )


@router.post("/stop_profile")
async def stop_profile(raw_request: Request, request: ProfileRequest | None = None):
    """Stop profiling for the engine.

    Args:
        request: Optional request body with stages to stop profiling.
            - stages: List of stage IDs to stop profiling. Defaults to configured stages.

    Example:
        POST /stop_profile
        {"stages": [0, 1]}  # Stop profiling only stages 0 and 1
    """
    try:
        engine_client = raw_request.app.state.engine_client
        stages = resolve_profile_stage_ids(
            getattr(engine_client, "stage_configs", None), request.stages if request else None
        )
        logger.info("Stopping profiler for stages: %s", stages if stages is not None else "all")
        results = await engine_client.stop_profile(stages=stages)
        raise_for_profile_rpc_failures(results)
        logger.info("Profiler stopped.")
        return JSONResponse(content={"status": "SUCCESS"})
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to stop profiler: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Failed to stop profiler: {str(e)}"
        )
