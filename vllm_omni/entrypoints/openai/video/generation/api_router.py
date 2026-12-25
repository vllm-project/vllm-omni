# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import time
from contextlib import suppress
from http import HTTPStatus
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.logger import init_logger
from vllm.utils import random_uuid
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

from vllm_omni.entrypoints.async_omni import ABORT_TIMEOUT_S
from vllm_omni.entrypoints.openai.protocol.videos import (
    VideoDeleteResponse,
    VideoGenerationRequest,
    VideoGenerationStatus,
    VideoListResponse,
    VideoResponse,
)
from vllm_omni.entrypoints.openai.serving_video import (
    LatentEditInput,
    OmniOpenAIServingVideo,
    ReferenceAudio,
    ReferenceImage,
    ReferenceVideo,
)
from vllm_omni.entrypoints.openai.storage import STORAGE_MANAGER, FileStorageHandle
from vllm_omni.entrypoints.openai.stores import VIDEO_STORE, VIDEO_TASKS
from vllm_omni.entrypoints.openai.video.generation.helpers import (
    VIDEO_DELETE_TIMEOUT_S,
    VIDEO_SYNC_TIMEOUT_S,
    VideoRequestResources,
    _cleanup_video,
    _delete_latent_source,
    _lidar_storage_key,
    _parse_video_form,
    _run_video_generation_job,
    _status_code_for_video_failure,
    validate_latent_continuation_source,
    video_response_from_request,
)
from vllm_omni.entrypoints.serve.utils.errors import _create_engine_error_json_response
from vllm_omni.entrypoints.serve.utils.guards import reject_process_local_state_with_multiple_api_workers
from vllm_omni.errors import OmniClientError

logger = init_logger(__name__)
router = APIRouter()


VIDEO_ABORT_TIMEOUT_S = ABORT_TIMEOUT_S


async def _require_single_api_video_store(raw_request: Request) -> None:
    # VIDEO_STORE and VIDEO_TASKS are process-local, including reads and
    # cancellation. Keep this independent of the temporary diffusion launch
    # restriction: enabling multi-API diffusion alone cannot make jobs shared.
    reject_process_local_state_with_multiple_api_workers(raw_request, "Asynchronous video jobs")


@router.post(
    "/v1/videos",
    dependencies=[Depends(_require_single_api_video_store)],
    responses={
        HTTPStatus.OK.value: {"model": VideoResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def create_video(
    raw_request: Request,
    ctx: tuple[
        VideoGenerationRequest,
        OmniOpenAIServingVideo,
        str,
        ReferenceImage | None,
        ReferenceVideo | None,
        ReferenceAudio | None,
        VideoRequestResources,
        LatentEditInput | None,
    ] = Depends(_parse_video_form),
) -> VideoResponse:
    """Create an asynchronous video generation job.

    Accepts multipart form-data (see ``_parse_video_form`` for parameters),
    persists a queued job record, and starts generation in the background.
    """
    (
        request,
        handler,
        effective_model_name,
        reference_image,
        reference_video,
        reference_audio,
        resources,
        latent_edit_input,
    ) = ctx

    task: asyncio.Task[None] | None = None
    ref = None
    try:
        continue_from = await validate_latent_continuation_source(handler, request)
        ref = video_response_from_request(effective_model_name, request, handler.resolve_video_params(request))
        ref.remixed_from_video_id = continue_from
        await VIDEO_STORE.upsert(ref.id, ref)
        task = asyncio.create_task(
            _run_video_generation_job(
                handler,
                request,
                ref.id,
                reference_image,
                reference_video,
                reference_audio,
                resources=resources,
                app_state=raw_request.app.state,
                latent_edit_input=latent_edit_input,
            )
        )
        # A task cancelled before its first step never enters its finally block.
        task.add_done_callback(lambda _: resources.cleanup())
        await VIDEO_TASKS.upsert(ref.id, task)
    except BaseException:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        resources.cleanup()
        if ref is not None:
            await VIDEO_STORE.pop(ref.id)
        raise
    return ref


@router.post(
    "/v1/videos/sync",
    responses={
        HTTPStatus.OK.value: {"content": {"video/mp4": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def create_video_sync(
    raw_request: Request,
    ctx: tuple[
        VideoGenerationRequest,
        OmniOpenAIServingVideo,
        str,
        ReferenceImage | None,
        ReferenceVideo | None,
        ReferenceAudio | None,
        VideoRequestResources,
        LatentEditInput | None,
    ] = Depends(_parse_video_form),
) -> Response:
    """Synchronous video generation endpoint.

    Accepts the same form parameters as ``POST /v1/videos`` but blocks until
    generation completes and returns raw video bytes (``video/mp4``) directly.
    Designed for benchmark and testing scenarios.

    Metadata is returned via response headers ``X-Request-Id``,
    ``X-Model``, and ``X-Inference-Time-S``.
    """
    (
        request,
        handler,
        effective_model_name,
        reference_image,
        reference_video,
        reference_audio,
        resources,
        latent_edit_input,
    ) = ctx
    request_id = f"video_sync-{random_uuid()}"
    raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
    started_at = time.perf_counter()
    try:
        handler.reject_async_only_outputs(request)
        await validate_latent_continuation_source(handler, request)
        result = await asyncio.wait_for(
            handler.generate_video_bytes(
                request,
                request_id,
                reference_image=reference_image,
                reference_video=reference_video,
                reference_audio=reference_audio,
                latent_edit_input=latent_edit_input,
                cache_latents=False,
            ),
            timeout=VIDEO_SYNC_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=HTTPStatus.GATEWAY_TIMEOUT.value,
            detail=f"Video generation timed out after {VIDEO_SYNC_TIMEOUT_S}s.",
        )
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as exc:
        logger.info("Client error during sync video generation: %s", exc)
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        logger.exception("Sync video generation failed for request_id=%s", request_id)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
            detail=f"Video generation failed: {str(exc)}",
        ) from exc
    finally:
        resources.cleanup()
    inference_time_s = time.perf_counter() - started_at

    return Response(
        content=result.video_bytes,
        media_type="video/mp4",
        headers={
            "X-Request-Id": request_id,
            "X-Model": effective_model_name,
            "X-Inference-Time-S": f"{inference_time_s:.3f}",
            "X-Stage-Durations": json.dumps(result.stage_durations, separators=(",", ":")),
            "X-Peak-Memory-MB": f"{result.peak_memory_mb:.3f}",
        },
    )


@router.get("/v1/videos", response_model=VideoListResponse, dependencies=[Depends(_require_single_api_video_store)])
async def list_videos(
    after: str | None = None,
    limit: int | None = Query(None, ge=0, le=100),
    order: Annotated[Literal["asc", "desc"], Query()] = "desc",
):
    """List stored video generation jobs.

    Args:
        after: Optional cursor indicating the last seen video ID.
        limit: Optional maximum number of jobs to return.
        order: Sort order for the returned jobs by creation time.

    Returns:
        A ``VideoListResponse`` containing paginated job metadata and cursor
        information.
    """
    jobs = await VIDEO_STORE.list_values()
    jobs.sort(key=lambda j: j.created_at, reverse=order == "desc")

    if after is not None:
        idx = next((i for i, job in enumerate(jobs) if job.id == after), None)
        jobs = [] if idx is None else jobs[idx + 1 :]

    has_more = False
    if limit is not None:
        has_more = len(jobs) > limit
        jobs = jobs[:limit]

    first_id, last_id = None, None
    if len(jobs) > 0:
        first_id = jobs[0].id
        last_id = jobs[-1].id

    return VideoListResponse(data=jobs, has_more=has_more, first_id=first_id, last_id=last_id)


@router.get("/v1/videos/{video_id}", response_model=None, dependencies=[Depends(_require_single_api_video_store)])
async def retrieve_video(video_id: str) -> VideoResponse | JSONResponse:
    """Retrieve metadata for a previously created video job.

    Args:
        video_id: Identifier returned by ``POST /v1/videos``.

    Returns:
        The stored ``VideoResponse`` for the requested job.

    Raises:
        HTTPException: If the video job does not exist.
    """
    job = await VIDEO_STORE.get(video_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video not found")
    if job.status == VideoGenerationStatus.FAILED:
        status_code = _status_code_for_video_failure(job.error)
        content = job.model_dump(mode="json")
        if content.get("error") is not None:
            content["error"]["code"] = status_code
        return JSONResponse(
            content=content,
            status_code=status_code,
        )
    return job


@router.delete("/v1/videos/{video_id}", dependencies=[Depends(_require_single_api_video_store)])
async def delete_video(video_id: str, raw_request: Request) -> VideoDeleteResponse:
    """Delete a stored video job and any generated output.

    In-flight jobs get a bounded engine abort, then frontend cancel. The job
    is re-read afterwards so a completed save is not orphaned.

    Args:
        video_id: Identifier of the video job to delete.

    Returns:
        A ``VideoDeleteResponse`` confirming the job was removed.

    Raises:
        HTTPException: If the video job does not exist, cancellation is still
        in progress, or output is not yet ready for a completed job.
    """
    job = await VIDEO_STORE.get(video_id)
    if job is None:
        if await _delete_latent_source(raw_request.app.state.openai_serving_video, video_id, marked_only=True):
            return VideoDeleteResponse(id=video_id, deleted=True)
        raise HTTPException(status_code=404, detail="Video not found")

    if job.status in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS):
        handler = raw_request.app.state.openai_serving_video
        try:
            await asyncio.wait_for(handler.abort_request(video_id), timeout=VIDEO_ABORT_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning(
                "Timed out aborting video request %s after %.1fs; "
                "engine abort is best-effort until the current batch drains",
                video_id,
                VIDEO_ABORT_TIMEOUT_S,
            )
        except Exception:
            logger.exception("Failed to abort in-flight video request %s", video_id)
        task = await VIDEO_TASKS.get(video_id)
        if task is not None:
            task.cancel()
            try:
                # Allow the abort budget while shielding artifact cleanup from a second cancellation.
                await asyncio.wait_for(asyncio.shield(task), timeout=VIDEO_ABORT_TIMEOUT_S + VIDEO_DELETE_TIMEOUT_S)
            except asyncio.TimeoutError:
                raise HTTPException(status_code=409, detail="Cancellation in progress. Please try again later.")
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise

        job = await VIDEO_STORE.get(video_id)
        if job is None:
            await _delete_latent_source(handler, video_id)
            return VideoDeleteResponse(id=video_id, deleted=True)
        if job.status in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS):
            await _delete_latent_source(handler, video_id)
            await VIDEO_STORE.pop(video_id)
            return VideoDeleteResponse(id=job.id, deleted=True)

    if job.status is VideoGenerationStatus.FAILED:
        # Partial artifacts may exist before their descriptors are published.
        await _cleanup_video(video_id)
        await _delete_latent_source(raw_request.app.state.openai_serving_video, video_id)
        await VIDEO_STORE.pop(video_id)
        return VideoDeleteResponse(id=job.id, deleted=True)

    if job.file_name is None:
        raise HTTPException(status_code=409, detail="Video output not yet available. Please try again later.")

    await _delete_latent_source(raw_request.app.state.openai_serving_video, video_id)
    if job.lidar is not None:
        await STORAGE_MANAGER.delete(_lidar_storage_key(video_id))
    await STORAGE_MANAGER.delete(video_id)
    await VIDEO_STORE.pop(video_id)
    return VideoDeleteResponse(id=job.id, deleted=True)


@router.get("/v1/videos/{video_id}/content", dependencies=[Depends(_require_single_api_video_store)])
async def download_video(video_id: str, variant: Literal["video", "lidar"] = "video") -> Response:
    """Download a generated file for a completed video job.

    Args:
        video_id: Identifier of the video job whose output should be returned.
        variant: Which downloadable asset to return. ``video`` (default) is the
            MP4; ``lidar`` is the numeric LiDAR file of a joint generation job.

    Returns:
        A ``FileResponse`` streaming the requested file from local storage.

    Raises:
        HTTPException: If the job does not exist, failed, is still in progress,
        has no asset of that variant, or the file is missing from disk.
    """
    job = await VIDEO_STORE.get(video_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video not found")

    if job.status == VideoGenerationStatus.FAILED:
        raise HTTPException(status_code=422, detail="Video generation failed. Check job status for error details.")
    if job.status != VideoGenerationStatus.COMPLETED:
        raise HTTPException(status_code=404, detail="Generation is still in-progress")

    media_type: str
    if variant == "lidar":
        if job.lidar is None:
            raise HTTPException(status_code=404, detail="This job has no LiDAR output")
        storage_key, media_type, file_name = _lidar_storage_key(video_id), job.lidar.media_type, job.lidar.file_name
    else:
        storage_key, media_type = video_id, job.media_type
        file_name = job.file_name or f"{video_id}.{job.file_extension}"

    file_handle = await STORAGE_MANAGER.open(storage_key)
    if file_handle is None:
        raise HTTPException(status_code=404, detail=f"Generated {variant} file not found on disk")
    if not isinstance(file_handle, FileStorageHandle):
        raise HTTPException(
            status_code=500, detail=f"Server generated an unsupported file storage handle for file id {video_id}"
        )
    return FileResponse(path=file_handle.path, media_type=media_type, filename=file_name)
