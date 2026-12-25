# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request guards shared across server control and media routes."""

from http import HTTPStatus

from fastapi import HTTPException, Request


def reject_process_local_state_with_multiple_api_workers(raw_request: Request, operation: str) -> None:
    """Reject access to frontend state that is not shared across API workers."""
    api_server_count = getattr(raw_request.app.state, "api_server_count", None)
    if type(api_server_count) is not int or api_server_count < 1:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
            detail="API worker topology is not initialized.",
        )
    if api_server_count > 1:
        raise HTTPException(
            status_code=HTTPStatus.CONFLICT.value,
            detail=(
                f"{operation} is not supported with --api-server-count > 1 because "
                "the operation uses process-local frontend state"
            ),
        )


_reject_process_local_state_with_multiple_api_workers = reject_process_local_state_with_multiple_api_workers
