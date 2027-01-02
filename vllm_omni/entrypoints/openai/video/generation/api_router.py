# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import time
from http import HTTPStatus
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import with_cancellation
from vllm.logger import init_logger
from vllm.utils import random_uuid
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

from vllm_omni.entrypoints.async_omni import ABORT_TIMEOUT_S
from vllm_omni.entrypoints.openai import stores
from vllm_omni.entrypoints.openai.generation_jobs import (
    JobOutput,
    delete_media_job,
    download_media_job,
    list_media_jobs,
    register_job,
    retrieve_media_job,
)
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
from vllm_omni.entrypoints.openai.storage import STORAGE_MANAGER
from vllm_omni.entrypoints.openai.video.generation.helpers import (
    VIDEO_DELETE_TIMEOUT_S,
    VIDEO_SYNC_TIMEOUT_S,
    VideoRequestResources,
    _cleanup_video,
    _delete_latent_source,
    _hold_continue_into_source,
    _lidar_storage_key,
    _parse_video_form,
    _release_continue_into_source,
    _run_video_generation_job,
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
    # stores.JOB_STORE and stores.JOB_TASKS are process-local, including reads and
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

    ref: VideoResponse | None = None
    try:
        continue_from = await validate_latent_continuation_source(handler, request)
        ref = video_response_from_request(effective_model_name, request, handler.resolve_video_params(request))
        ref.remixed_from_video_id = continue_from
        video_id = ref.id
        _hold_continue_into_source(video_id, request)

        def cleanup() -> None:
            resources.cleanup()
            _release_continue_into_source(video_id)

        await register_job(
            ref,
            lambda: _run_video_generation_job(
                handler,
                request,
                video_id,
                reference_image,
                reference_video,
                reference_audio,
                resources=resources,
                app_state=raw_request.app.state,
                latent_edit_input=latent_edit_input,
            ),
            cleanup,
        )
    except BaseException:
        resources.cleanup()
        if ref is not None:
            _release_continue_into_source(ref.id)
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
@with_cancellation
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
    return await list_media_jobs("video", after, limit, order)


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
    result = await retrieve_media_job(video_id, "video")
    return cast(VideoResponse | JSONResponse, result)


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

    handler = getattr(raw_request.app.state, "openai_serving_video", None)
    if await stores.JOB_STORE.get(video_id) is None:
        # A completed continuation source can outlive the process-local job.
        if await _delete_latent_source(handler, video_id, marked_only=True):
            return VideoDeleteResponse(id=video_id, deleted=True)
        raise HTTPException(404, "Video not found")

    async def abort_request(request_id: str) -> None:
        if handler is not None:
            await handler.abort_request(request_id)

    async def delete_output(job: VideoResponse | None) -> None:
        if job is None or job.status in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS):
            await _delete_latent_source(handler, video_id)
            return
        if job.status is VideoGenerationStatus.FAILED:
            # Partial artifacts may exist before their descriptors are published.
            await _cleanup_video(video_id)
            await _delete_latent_source(handler, video_id)
            return
        if job.file_name is None:
            raise HTTPException(status_code=409, detail="Video output not yet available. Please try again later.")
        await _delete_latent_source(handler, video_id)
        if job.lidar is not None:
            await STORAGE_MANAGER.delete(_lidar_storage_key(video_id))
        await STORAGE_MANAGER.delete(video_id)

    result = await delete_media_job(
        video_id,
        "video",
        abort_timeout=VIDEO_ABORT_TIMEOUT_S,
        delete_timeout=VIDEO_DELETE_TIMEOUT_S,
        abort_request=abort_request,
        delete_output=delete_output,
    )
    return cast(VideoDeleteResponse, result)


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

    def select_output(job: VideoResponse) -> JobOutput:
        if variant == "lidar":
            if job.lidar is None:
                raise HTTPException(404, "This job has no LiDAR output")
            output = JobOutput(_lidar_storage_key(video_id), job.lidar.media_type, job.lidar.file_name)
        else:
            output = JobOutput(video_id, job.media_type, job.file_name or f"{video_id}.{job.file_extension}")
        output.missing_message = f"Generated {variant} file not found on disk"
        output.unsupported_message = f"Server generated an unsupported file storage handle for file id {video_id}"
        return output

    return await download_media_job(
        video_id,
        "video",
        storage=STORAGE_MANAGER,
        select_output=select_output,
    )
