# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""OpenAI endpoint error helpers.

This module owns helpers that are specific to OpenAI-compatible response
shapes. Server-level exception handling belongs in
``vllm_omni.entrypoints.serve.utils.errors``."""

from http import HTTPStatus

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from vllm.entrypoints.serve import create_error_response
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

from vllm_omni.entrypoints.serve.utils.errors import _create_engine_error_json_response
from vllm_omni.errors import OmniClientError

logger = init_logger(__name__)


class InvalidInputReferenceError(ValueError):
    def __init__(self, message: str = "Invalid input reference.") -> None:
        super().__init__(message)


class InvalidVoiceReferenceError(ValueError):
    def __init__(self, message: str = "Reference to non existent voice.") -> None:
        super().__init__(message)


class InvalidPresetVoiceReferenceError(InvalidVoiceReferenceError):
    def __init__(self, message: str = "Invalid reference to built-in voice.") -> None:
        super().__init__(message)


def _error_response_to_json_response(
    err: ErrorResponse,
    *,
    status_code: HTTPStatus | int | None = None,
    default_status_code: HTTPStatus | int = HTTPStatus.BAD_REQUEST,
) -> JSONResponse:
    resolved_status = int(
        status_code
        if status_code is not None
        else (err.error.code if err.error and err.error.code is not None else default_status_code)
    )
    payload = err.model_dump()
    if err.error:
        payload["error"]["code"] = resolved_status
    return JSONResponse(content=payload, status_code=resolved_status)


def _create_speech_error_json_response(
    message: str,
    *,
    err_type: str = "BadRequestError",
    status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
) -> JSONResponse:
    err = create_error_response(
        message=message,
        err_type=err_type,
        status_code=status_code,
    )
    return _error_response_to_json_response(err, status_code=status_code)


def _unsupported_api_response(raw_request: Request, api_name: str) -> JSONResponse:
    """404 for a route whose serving handler is not configured on this server."""
    message = f"The model does not support {api_name}"
    base_server = getattr(raw_request.app.state, "serving_tokenization", None)
    if base_server is None:
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND.value, detail=message)
    err = base_server.create_error_response(
        message=message,
        err_type="NotFoundError",
        status_code=HTTPStatus.NOT_FOUND,
    )
    return _error_response_to_json_response(err, status_code=HTTPStatus.NOT_FOUND)


def _media_analysis_error(raw_request: Request, exc: Exception, operation: str) -> JSONResponse:
    if isinstance(exc, (EngineGenerateError, EngineDeadError)):
        return _create_engine_error_json_response(raw_request, exc)
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, OmniClientError):
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
    logger.exception("%s failed: %s", operation, exc)
    raise HTTPException(
        status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"{operation} failed: {exc}"
    ) from exc
