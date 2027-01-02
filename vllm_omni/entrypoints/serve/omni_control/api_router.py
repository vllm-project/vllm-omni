# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HTTP controls for manual Omni stage sleep and wakeup."""

import dataclasses
from collections.abc import Iterable
from http import HTTPStatus

from fastapi import APIRouter, HTTPException, Request

from vllm_omni.entrypoints.serve.omni_control.protocol import OmniSleepRequest, OmniWakeupRequest
from vllm_omni.entrypoints.serve.utils.guards import reject_process_local_state_with_multiple_api_workers
from vllm_omni.errors import client_error_metadata

router = APIRouter()


def _control_response(acks: Iterable[object]) -> dict[str, object]:
    """Serialize stage acknowledgements returned by either lifecycle operation."""
    return {
        "status": "SUCCESS",
        "acks": [dataclasses.asdict(a) if dataclasses.is_dataclass(a) and not isinstance(a, type) else a for a in acks],
    }


@router.post("/v1/omni/sleep")
async def omni_sleep(request: OmniSleepRequest, raw_request: Request):
    reject_process_local_state_with_multiple_api_workers(raw_request, "Sleep")
    engine_client = raw_request.app.state.engine_client
    if not hasattr(engine_client, "sleep"):
        raise HTTPException(status_code=501, detail="Engine does not support sleep")
    try:
        acks = await engine_client.sleep(stage_ids=request.stage_ids, level=request.level)
    except ValueError as e:
        status_code, _ = client_error_metadata(e)
        raise HTTPException(status_code=status_code or HTTPStatus.BAD_REQUEST.value, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Failed to sleep: {e}") from e
    return _control_response(acks)


@router.post("/v1/omni/wakeup")
async def omni_wakeup(request: OmniWakeupRequest, raw_request: Request):
    reject_process_local_state_with_multiple_api_workers(raw_request, "Wakeup")
    engine_client = raw_request.app.state.engine_client
    if not hasattr(engine_client, "wake_up"):
        raise HTTPException(status_code=501, detail="Engine does not support wake_up")
    try:
        acks = await engine_client.wake_up(stage_ids=request.stage_ids)
        if not acks:
            return {"status": "SKIPPED", "reason": "Target stages are not sleeping."}
    except NotImplementedError:
        raise
    except ValueError as e:
        status_code, _ = client_error_metadata(e)
        raise HTTPException(status_code=status_code or HTTPStatus.BAD_REQUEST.value, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Failed to wake up: {e}") from e
    return _control_response(acks)
