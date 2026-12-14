# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared lifecycle, storage, and access helpers for media generation jobs."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, TypeVar

from fastapi import HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from vllm.entrypoints.launchers.launcher import terminate_if_errored
from vllm.entrypoints.serve import create_error_response
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

from vllm_omni.diffusion.data import is_diffusion_request_started_output
from vllm_omni.entrypoints.openai import stores
from vllm_omni.entrypoints.openai.protocol.jobs import (
    ImageJobDeleteResponse,
    ImageJobListResponse,
    ImageJobResponse,
)
from vllm_omni.entrypoints.openai.protocol.videos import (
    VideoDeleteResponse,
    VideoError,
    VideoGenerationStatus,
    VideoListResponse,
    VideoResponse,
    file_extension,
)
from vllm_omni.entrypoints.openai.storage import STORAGE_MANAGER, FileStorageHandle, SaveContext, StorageBaseManager
from vllm_omni.errors import OmniClientError
from vllm_omni.metrics.utils import iter_request_output_items

logger = init_logger(__name__)
MEDIA_ABORT_TIMEOUT_S = 2.0
MEDIA_DELETE_TIMEOUT_S = 2.0
JobKind = Literal["image", "video"]
Job: TypeAlias = ImageJobResponse | VideoResponse
JobT = TypeVar("JobT", bound=Job)


def status_code_for_generation_failure(error: VideoError | None) -> int:
    if error is None:
        return 500
    if isinstance(error.code, int):
        return error.code if 400 <= error.code < 600 else 500
    if error.code == "HTTPException":
        status_text, _, _ = error.message.partition(":")
        try:
            status_code = int(status_text)
        except ValueError:
            return 500
        return status_code if 400 <= status_code < 600 else 500
    return 500


def generation_error_from_exception(exc: Exception) -> VideoError:
    if isinstance(exc, HTTPException):
        return VideoError(code=exc.status_code, message=str(exc.detail) if exc.detail else str(exc))
    if isinstance(exc, OmniClientError):
        return VideoError(code=exc.status_code, message=exc.message)
    if isinstance(exc, (EngineGenerateError, EngineDeadError)):
        error = create_error_response(exc).error
        return VideoError(code=error.code, message=error.message)
    return VideoError(code=500, message=str(exc))


@dataclass
class MediaJobContext:
    job_id: str
    _started: bool = False

    async def mark_started(self) -> None:
        if self._started:
            return
        await stores.JOB_STORE.update_fields(self.job_id, {"status": VideoGenerationStatus.IN_PROGRESS})
        self._started = True

    async def consume_lifecycle(self, output: Any) -> bool:
        if is_diffusion_request_started_output(output):
            await self.mark_started()
            return True
        if getattr(output, "finished", False) and any(
            getattr(item, "finish_reason", None) == "abort" for item in iter_request_output_items(output)
        ):
            raise HTTPException(500, "Image generation was aborted.")
        return False


async def submit_media_job(
    job: ImageJobResponse,
    generate: Callable[[], Awaitable[Response | ErrorResponse]],
    app_state: Any,
) -> ImageJobResponse:
    return await register_job(job, lambda: _run_media_job(job, generate, app_state))


async def register_job(
    job: JobT,
    run: Callable[[], Coroutine[Any, Any, None]],
    cleanup: Callable[[], None] | None = None,
) -> JobT:
    """Register a background job, including cleanup if it never starts."""
    task = None
    try:
        await stores.JOB_STORE.upsert(job.id, job)
        task = asyncio.create_task(run())
        if cleanup is not None:
            task.add_done_callback(lambda _: cleanup())
        await stores.JOB_TASKS.upsert(job.id, task)
    except BaseException:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        if cleanup is not None:
            cleanup()
        await stores.JOB_STORE.pop(job.id)
        raise
    return job


async def save_job_output(storage: StorageBaseManager[FileStorageHandle], data: bytes, key: str) -> SaveContext:
    """Let a running file write finish before cancellation removes its output."""
    task = asyncio.create_task(storage.save(data, key))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(Exception):
            await asyncio.shield(task)
        raise


async def run_generation_job(
    job: Job,
    generate_and_save: Callable[[], Awaitable[dict[str, Any]]],
    cleanup_output: Callable[[str], Awaitable[bool]],
    app_state: Any = None,
    cleanup_resources: Callable[[], None] | None = None,
) -> None:
    """Own terminal status and cleanup for all media generation jobs."""
    started_at = time.perf_counter()
    try:
        if await stores.JOB_STORE.get(job.id) is None:
            return
        fields = await generate_and_save()
        await stores.JOB_STORE.update_fields(
            job.id,
            {
                **fields,
                "status": VideoGenerationStatus.COMPLETED,
                "progress": 100,
                "inference_time_s": time.perf_counter() - started_at,
            },
        )
    except asyncio.CancelledError:
        # Keep the record for a DELETE retry if persisted output could not be removed.
        if await cleanup_output(job.id):
            await stores.JOB_STORE.pop(job.id)
        raise
    except Exception as exc:
        logger.exception("Media generation failed for id=%s", job.id)
        await cleanup_output(job.id)
        await stores.JOB_STORE.update_fields(
            job.id,
            {
                "status": VideoGenerationStatus.FAILED,
                "completed_at": int(time.time()),
                "error": generation_error_from_exception(exc),
                "inference_time_s": time.perf_counter() - started_at,
            },
        )
        if app_state is not None and isinstance(exc, EngineDeadError):
            terminate_if_errored(server=app_state.server, engine=app_state.engine_client)
    finally:
        if cleanup_resources is not None:
            cleanup_resources()


async def _run_media_job(
    job: ImageJobResponse,
    generate: Callable[[], Awaitable[Response | ErrorResponse]],
    app_state: Any,
) -> None:
    async def generate_and_save() -> dict[str, Any]:
        result = await generate()
        if isinstance(result, ErrorResponse):
            raise HTTPException(status_code=result.error.code, detail=result.error.message)
        if result.status_code >= 400:
            payload = json.loads(result.body)
            error = payload.get("error", payload)
            raise HTTPException(result.status_code, error.get("message", error))
        if isinstance(result, StreamingResponse):
            chunks = [chunk async for chunk in result.body_iterator]
            data = b"".join(chunks)
        else:
            data = bytes(result.body)
        if not data:
            raise ValueError("Generation produced an empty file.")
        media_type = result.media_type or "application/octet-stream"
        extension = file_extension(media_type)
        saved = await save_job_output(STORAGE_MANAGER, data, job.id)
        return {
            "completed_at": saved.created_at,
            "expires_at": saved.expires_at,
            "file_name": f"{job.id}.{extension}",
            "media_type": media_type,
            "output_headers": {
                name: value
                for name, value in result.headers.items()
                if name.startswith("x-") or name == "access-control-expose-headers"
            },
        }

    await run_generation_job(job, generate_and_save, _cleanup_media_job, app_state)


async def _cleanup_media_job(job_id: str) -> bool:
    try:
        await STORAGE_MANAGER.delete(job_id)
        return True
    except Exception:
        logger.exception("Could not clean up media job %s", job_id)
        return False


async def get_media_job(
    job_id: str,
    kind: JobKind,
) -> Job:
    job = await stores.JOB_STORE.get(job_id)
    if job is None or job.object != kind:
        raise HTTPException(404, f"{kind.capitalize()} not found")
    return job


async def retrieve_media_job(
    job_id: str,
    kind: JobKind,
) -> Job | JSONResponse:
    job = await get_media_job(job_id, kind)
    if job.status == VideoGenerationStatus.FAILED:
        code = status_code_for_generation_failure(job.error)
        content = job.model_dump(mode="json")
        if content["error"] is not None:
            content["error"]["code"] = code
        return JSONResponse(content, status_code=code)
    return job


async def list_media_jobs(
    kind: JobKind,
    after: str | None,
    limit: int | None,
    order: Literal["asc", "desc"],
) -> ImageJobListResponse | VideoListResponse:
    jobs = [job for job in await stores.JOB_STORE.list_values() if job.object == kind]
    jobs.sort(key=lambda job: job.created_at, reverse=order == "desc")
    if after is not None:
        index = next((i for i, job in enumerate(jobs) if job.id == after), None)
        jobs = [] if index is None else jobs[index + 1 :]
    has_more = limit is not None and len(jobs) > limit
    if limit is not None:
        jobs = jobs[:limit]
    response: type[VideoListResponse] | type[ImageJobListResponse] = (
        VideoListResponse if kind == "video" else ImageJobListResponse
    )
    return response(
        data=jobs,
        has_more=has_more,
        first_id=jobs[0].id if jobs else None,
        last_id=jobs[-1].id if jobs else None,
    )


@dataclass
class JobOutput:
    storage_key: str
    media_type: str | None
    file_name: str | None
    headers: dict[str, str] | None = None
    missing_message: str = "Generated file not found on disk"
    unsupported_message: str = "Unsupported file storage handle"


async def download_media_job(
    job_id: str,
    kind: JobKind,
    *,
    storage: StorageBaseManager[FileStorageHandle] | None = None,
    select_output: Callable[[Any], JobOutput] | None = None,
) -> FileResponse:
    job = await get_media_job(job_id, kind)
    if job.status == VideoGenerationStatus.FAILED:
        raise HTTPException(422, f"{kind.capitalize()} generation failed. Check job status for error details.")
    if job.status != VideoGenerationStatus.COMPLETED:
        raise HTTPException(404, "Generation is still in-progress")
    output = (
        select_output(job)
        if select_output is not None
        else JobOutput(
            job_id,
            job.media_type,
            job.file_name,
            job.output_headers if isinstance(job, ImageJobResponse) else None,
        )
    )
    storage = STORAGE_MANAGER if storage is None else storage
    handle = await storage.open(output.storage_key)
    if handle is None:
        raise HTTPException(404, output.missing_message)
    if not isinstance(handle, FileStorageHandle):
        raise HTTPException(500, output.unsupported_message)
    return FileResponse(handle.path, media_type=output.media_type, filename=output.file_name, headers=output.headers)


async def delete_media_job(
    job_id: str,
    kind: JobKind,
    engine: Any = None,
    *,
    abort_timeout: float | None = None,
    delete_timeout: float | None = None,
    abort_request: Callable[[str], Awaitable[None]] | None = None,
    delete_output: Callable[[Any], Awaitable[None]] | None = None,
) -> ImageJobDeleteResponse | VideoDeleteResponse:
    """Abort, cancel, and delete a job, allowing video-specific output cleanup.

    All job types use the same store and task registry. Video callbacks keep
    its partial-output handling and response contract in the video endpoint.
    """
    abort_timeout = MEDIA_ABORT_TIMEOUT_S if abort_timeout is None else abort_timeout
    delete_timeout = MEDIA_DELETE_TIMEOUT_S if delete_timeout is None else delete_timeout
    job = await stores.JOB_STORE.get(job_id)
    if job is None or job.object != kind:
        raise HTTPException(404, f"{kind.capitalize()} not found")
    active = (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS)
    if job.status in active:
        try:
            if abort_request is not None:
                abort = abort_request(job_id)
            else:
                abort = engine.abort(job_id, timeout=abort_timeout)
            await asyncio.wait_for(abort, timeout=abort_timeout)
        except Exception:
            logger.warning("Could not confirm engine abort for %s", job_id, exc_info=True)
            # Keep the live request available for a retry. Video retains its best-effort abort contract.
            if kind == "image":
                current = await stores.JOB_STORE.get(job_id)
                if current is not None and current.status in active:
                    raise HTTPException(409, "Could not confirm cancellation. Please retry deletion.") from None
        task = await stores.JOB_TASKS.get(job_id)
        if task is not None:
            # Retried deletions must let an existing cancellation finish cleanup.
            if not hasattr(task, "cancelling") or not task.cancelling():
                task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=abort_timeout + delete_timeout)
            except asyncio.TimeoutError:
                raise HTTPException(409, "Cancellation in progress. Please try again later.") from None
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
        # Generation can complete or remove its record while abort is awaited.
        job = await stores.JOB_STORE.get(job_id)
    if delete_output is not None:
        await delete_output(job)
    else:
        await STORAGE_MANAGER.delete(job_id)
    await stores.JOB_STORE.pop(job_id)
    if kind == "video":
        return VideoDeleteResponse(id=job_id, deleted=True)
    return ImageJobDeleteResponse(id=job_id)
