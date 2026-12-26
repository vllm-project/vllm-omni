# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``/v1/videos*`` endpoint helpers peeled from ``api_server.py``.

PUT HERE:
  - Multipart form parsing, upload limits, job run/cleanup, response factories,
    app-state runtime context, and other route-adjacent ``/v1/videos*`` logic
    that used to live in ``api_server.py``.
  - May import ``video_api_utils`` for decode/encode (helpers → utils OK).

DO NOT PUT HERE:
  - Shared media encode/decode backends — keep those in ``video_api_utils``.

LONGEVITY:
  - This package ``helpers.py`` is the **longer home** for video generation
    endpoint logic through the helper (P0.2) + router (P0.3) stages.
  - The later P1.3 video modality PR (#5227) may further split this file (e.g. form /
    jobs) and move ``video_api_utils`` into ``media.py`` here; until then keep
    growing here, not in root utils.

See ``video/generation/README.md`` (utils vs helpers, no overlap).
"""

import asyncio
import dataclasses
import functools
import io
import json
import math
import os
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from http import HTTPStatus
from numbers import Integral
from pathlib import Path
from typing import Any, Literal, NoReturn, TypeVar, cast

import regex as re
from fastapi import File, Form, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import TypeAdapter, ValidationError
from vllm.entrypoints.launchers.launcher import terminate_if_errored
from vllm.entrypoints.serve import create_error_response
from vllm.logger import init_logger
from vllm.multimodal.image import open_image
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

from vllm_omni.diffusion.models.interface import ReferenceVideoDecodeSpec
from vllm_omni.entrypoints.openai.app_state import Omnivideo
from vllm_omni.entrypoints.openai.errors import InvalidInputReferenceError
from vllm_omni.entrypoints.openai.protocol.videos import (
    SecondStr,
    SizeStr,
    TimelineGuide,
    VideoError,
    VideoGenerationRequest,
    VideoGenerationStatus,
    VideoLidarArtifact,
    VideoParams,
    VideoResponse,
)
from vllm_omni.entrypoints.openai.serving_video import (
    LatentEditInput,
    OmniOpenAIServingVideo,
    ReferenceAudio,
    ReferenceImage,
    ReferenceVideo,
    TimelineGuideInput,
    _stage_diffusion_model_class_name,
)
from vllm_omni.entrypoints.openai.storage import STORAGE_MANAGER
from vllm_omni.entrypoints.openai.stores import VIDEO_STORE
from vllm_omni.entrypoints.openai.utils import get_stage_type, resolve_diffusion_od_config
from vllm_omni.entrypoints.openai.video.paths import lidar_storage_key
from vllm_omni.entrypoints.openai.video_api_utils import (
    VideoFrames,
    _decode_image_bytes,
    _validate_image_pixel_limit,
    decode_audio_url,
    decode_input_reference,
    validate_control_media_file,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.continuation_request import (
    LATENT_SOURCE_DONE,
    LATENT_SOURCE_PENDING,
    persisted_clip_path,
)
from vllm_omni.model_extras import get_proxy_stream_spec_resolver
from vllm_omni.model_extras.cosmos3 import admit_multiview_uploads, has_multiview_upload_indexes

logger = init_logger(__name__)

_T = TypeVar("_T")
_LATENT_FILES = ThreadPoolExecutor(max_workers=1, thread_name_prefix="latent_files")
_LATENT_TEMP_FILE = re.compile(r"\.(.+\.pt)\.\d+\.tmp")
_LIVE_JOB_STATUSES = (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS)


def _new_latent_files_after_fork() -> None:
    global _LATENT_FILES
    _LATENT_FILES = ThreadPoolExecutor(max_workers=1, thread_name_prefix="latent_files")


os.register_at_fork(after_in_child=_new_latent_files_after_fork)


# These are model-specific upload limits and intentionally do not follow the
# process-wide vLLM remote-media configuration.
MINIMAX_H3_MAX_REFERENCE_IMAGE_BYTES = 30 * 1024 * 1024

MINIMAX_H3_MAX_REFERENCE_VIDEO_BYTES = 50 * 1024 * 1024

MINIMAX_H3_MAX_REFERENCE_AUDIO_BYTES = 15 * 1024 * 1024

MINIMAX_H3_MAX_REFERENCE_COUNT = 12

MINIMAX_H3_REFERENCE_IMAGE_FORMATS = frozenset({"jpeg", "png", "webp"})

MINIMAX_H3_REFERENCE_VIDEO_SUFFIXES = frozenset({".mp4", ".mov"})

MINIMAX_H3_REFERENCE_AUDIO_SUFFIXES = frozenset({".wav", ".mp3"})

CONTROL_REFERENCE_IMAGE_SUFFIXES = frozenset({".bmp", ".gif", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"})
CONTROL_REFERENCE_VIDEO_SUFFIXES = frozenset({".mkv", ".mov", ".mp4", ".webm"})
CONTROL_REFERENCE_MAX_BYTES = 512 * 1024 * 1024

TIMELINE_GUIDE_MAX_ENTRIES = 8
TIMELINE_GUIDE_MAX_FILES = 16
TIMELINE_GUIDE_AUDIO_SUFFIXES = frozenset({".wav", ".mp3", ".flac"})
_TIMELINE_GUIDES_ADAPTER: TypeAdapter[list[TimelineGuide]] = TypeAdapter(list[TimelineGuide])

LATENT_EDIT_SOURCE_MAX_BYTES = 512 * 1024 * 1024
LATENT_EDIT_MASK_FILE_MAX_BYTES = 8 * 1024 * 1024

VIDEO_SYNC_TIMEOUT_S = float(os.environ.get("VLLM_OMNI_VIDEO_SYNC_TIMEOUT", 600.0))
# Scheduling slack on top of the engine abort budget when DELETE waits for a cancelled job.
VIDEO_DELETE_TIMEOUT_S = 2.0


def _resolve_video_runtime_context(raw_request: Request) -> tuple[str | None, list[Any] | None]:
    app_model_name = None
    serving_models = getattr(raw_request.app.state, "openai_serving_models", None)
    if serving_models and getattr(serving_models, "base_model_paths", None):
        base_paths = serving_models.base_model_paths
        if base_paths:
            app_model_name = base_paths[0].name

    app_stage_configs = getattr(raw_request.app.state, "stage_configs", None)
    return app_model_name, app_stage_configs


def _parse_form_json(value: str | None, expected_type: type | None = None) -> Any:
    if value is None or value == "":
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Invalid JSON in form field.",
        ) from exc
    if expected_type is not None and not isinstance(parsed, expected_type):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Invalid JSON in form field: expected {expected_type.__name__}, got {type(parsed).__name__}.",
        )
    return parsed


def _parse_latent_edit_mask_json(
    value: str,
    *,
    field_name: str,
) -> Any:
    """Decode one request mask; Stage 0 owns its semantic validation."""
    try:
        parsed = _parse_form_json(value)
        # Bound container nesting at the parsing boundary without duplicating
        # Stage 0's numeric, range, or shape validation.
        pending = [(parsed, 0)]
        while pending:
            item, depth = pending.pop()
            if not isinstance(item, (list, dict)):
                continue
            if depth >= 64:
                raise ValueError("JSON nesting exceeds 64 levels")
            children = item.values() if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)
        return parsed
    except (RecursionError, ValueError) as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"{field_name} contains invalid JSON or is nested too deeply.",
        ) from exc


async def _read_latent_edit_mask_json(
    value: UploadFile | None,
    *,
    field_name: str,
) -> Any | None:
    """Read a mask from a bounded UTF-8 JSON file part."""
    if value is None:
        return None

    try:
        declared_size = value.size
        if isinstance(declared_size, Integral) and int(declared_size) > LATENT_EDIT_MASK_FILE_MAX_BYTES:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"{field_name} JSON exceeds the {LATENT_EDIT_MASK_FILE_MAX_BYTES // (1024 * 1024)} MiB limit.",
            )

        payload = await value.read(LATENT_EDIT_MASK_FILE_MAX_BYTES + 1)
        if len(payload) > LATENT_EDIT_MASK_FILE_MAX_BYTES:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"{field_name} JSON exceeds the {LATENT_EDIT_MASK_FILE_MAX_BYTES // (1024 * 1024)} MiB limit.",
            )
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"{field_name} JSON file must be UTF-8 encoded.",
            ) from exc
        if not text:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"{field_name} JSON file must not be empty.",
            )
        parsed = _parse_latent_edit_mask_json(text, field_name=field_name)
        if parsed is None:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"{field_name} JSON file must contain a mask value.",
            )
        return parsed
    finally:
        await value.close()


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        try:
            return config.get(key, default)
        except Exception:
            pass
    return getattr(config, key, default)


def _diffusion_model_classes(stage_configs: list[Any] | None) -> list[type]:
    if not stage_configs:
        return []

    from vllm_omni.diffusion.registry import DiffusionModelRegistry

    model_classes: list[type] = []
    for stage_cfg in stage_configs:
        if get_stage_type(stage_cfg) != "diffusion":
            continue
        model_class_name = _stage_diffusion_model_class_name(stage_cfg)
        if not model_class_name:
            continue
        model_cls = DiffusionModelRegistry._try_load_model_cls(model_class_name)
        if model_cls is not None:
            model_classes.append(model_cls)
    return model_classes


def _normalize_reference_video_decode_spec(spec: ReferenceVideoDecodeSpec) -> ReferenceVideoDecodeSpec:
    max_frames = spec.max_frames
    if max_frames is not None:
        try:
            max_frames = int(max_frames)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail="Invalid reference video decode spec: max_frames must be an integer.",
            ) from exc
        if max_frames <= 0:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail="Invalid reference video decode spec: max_frames must be positive.",
            )

    keep = str(spec.keep or "first").strip().lower()
    if keep not in {"first", "last"}:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Invalid reference video decode spec: keep must be either 'first' or 'last'.",
        )
    return ReferenceVideoDecodeSpec(max_frames=max_frames, keep=cast(Literal["first", "last"], keep))


def _reference_video_decode_spec(
    req: VideoGenerationRequest,
    stage_configs: list[Any] | None,
) -> ReferenceVideoDecodeSpec:
    video_params = req.resolve_video_params()
    extra_params = req.extra_params if isinstance(req.extra_params, dict) else {}
    for model_cls in _diffusion_model_classes(stage_configs):
        resolver = getattr(model_cls, "reference_video_decode_spec", None)
        if resolver is None:
            continue
        try:
            spec = resolver(num_frames=video_params.num_frames, extra_args=extra_params)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
        if spec is not None:
            return _normalize_reference_video_decode_spec(spec)
    return ReferenceVideoDecodeSpec(max_frames=video_params.num_frames, keep="first")


def video_response_from_request(
    model_name: str, req: VideoGenerationRequest, video_params: VideoParams
) -> VideoResponse:
    duration_s = None
    if req.seconds is not None:
        duration_s = float(req.seconds)
    elif video_params.num_frames is not None and video_params.fps is not None:
        duration_s = video_params.num_frames / video_params.fps

    resp = VideoResponse(
        model=model_name,
        status=VideoGenerationStatus.QUEUED,
        size=req.output_size or req.size,
        prompt=req.prompt,
        quality=req.quality or "default",
        fps=video_params.fps,
        num_frames=video_params.num_frames,
        duration_s=duration_s,
    )
    resp.seconds = str(req.seconds or resp.seconds)
    return resp


def _status_code_for_video_failure(error: VideoError | None) -> int:
    if error is None:
        return HTTPStatus.INTERNAL_SERVER_ERROR.value

    if isinstance(error.code, int):
        if 400 <= error.code < 600:
            return error.code
        return HTTPStatus.INTERNAL_SERVER_ERROR.value

    if error.code == "HTTPException":
        status_text, _, _ = error.message.partition(":")
        try:
            status_code = int(status_text)
        except ValueError:
            return HTTPStatus.INTERNAL_SERVER_ERROR.value
        if 400 <= status_code < 600:
            return status_code
        return HTTPStatus.INTERNAL_SERVER_ERROR.value

    if error.code == "EngineDeadError":
        return HTTPStatus.INTERNAL_SERVER_ERROR.value
    if error.code == "EngineGenerateError":
        return HTTPStatus.INTERNAL_SERVER_ERROR.value

    return HTTPStatus.INTERNAL_SERVER_ERROR.value


def _video_error_from_exception(exc: Exception) -> VideoError:
    if isinstance(exc, HTTPException):
        message = str(exc.detail) if exc.detail else str(exc)
        return VideoError(code=exc.status_code, message=message)

    if isinstance(exc, OmniClientError):
        return VideoError(code=exc.status_code, message=exc.message)

    if isinstance(exc, (EngineGenerateError, EngineDeadError)):
        err = create_error_response(exc)
        return VideoError(code=err.error.code, message=err.error.message)

    return VideoError(
        code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
        message=str(exc),
    )


def _lidar_storage_key(video_id: str) -> str:
    return lidar_storage_key(video_id)


async def _cleanup_video(video_id: str):
    """Remove generated payloads but keep the job record intact.

    The caller decides the terminal job state (failed/cancelled/pop) after the
    artifacts are gone; deleting the record here used to make the subsequent
    FAILED update impossible.
    """
    for key in (video_id, _lidar_storage_key(video_id)):
        try:
            await STORAGE_MANAGER.delete_artifact(key)
        except Exception:
            logger.warning("Failed to cleanup partial video artifact '%s'", key)


async def _release_job_ownership(video_id: str) -> None:
    """Release the owner control so the maintenance leader can recover a job."""
    try:
        release_owner = getattr(VIDEO_STORE, "release_job_owner", None)
        if release_owner is not None:
            await release_owner(video_id)
        else:
            await VIDEO_STORE.clear_job_controls(video_id)
    except Exception:
        logger.warning("Failed to release ownership for video job %s", video_id, exc_info=True)


async def _persist_terminal_record(
    video_id: str,
    fields: dict[str, Any],
    *,
    attempts: int = 3,
) -> tuple[VideoResponse | None, bool]:
    """Persist a terminal job record, releasing ownership if storage stays down."""
    for attempt in range(attempts):
        try:
            return await VIDEO_STORE.update_fields(video_id, fields, durable=True), True
        except Exception as exc:
            if attempt + 1 >= attempts:
                logger.warning("Failed to persist terminal record for video job %s", video_id, exc_info=exc)
                break
            await asyncio.sleep(0.1 * (attempt + 1))
    await _release_job_ownership(video_id)
    return None, False


async def watch_remote_cancel(
    video_id: str,
    task: asyncio.Task[None],
    handler: "OmniOpenAIServingVideo",
    *,
    interval: float = 0.5,
    abort_timeout: float = 10.0,
) -> None:
    """Cancel a local generation task when another API worker requests it.

    In multi-API-worker mode the job may be deleted through a different worker
    than the one running the generation task. That worker writes a cancel
    control record; the owning worker polls it here and cancels the local
    task so its normal cleanup path runs.
    """
    while not task.done():
        requested = await VIDEO_STORE.is_cancel_requested(video_id)
        if requested:
            logger.info("Remote cancellation requested for video job %s", video_id)
            with suppress(Exception):
                await asyncio.wait_for(handler.abort_request(video_id), timeout=abort_timeout)
            task.cancel()
            return
        await asyncio.sleep(interval)


@dataclasses.dataclass
class VideoRequestResources:
    """Temporary files owned by one request, never caller-supplied paths from extra_params.

    Every persisted upload or downloaded reference is registered here as soon
    as it exists, so one ``cleanup()`` covers every failure and completion path:
    form parsing errors, the sync route, the async job, and a task cancelled
    before its first step.
    """

    paths: list[str] = dataclasses.field(default_factory=list)

    def add(self, *paths: str) -> None:
        self.paths.extend(paths)

    def cleanup(self) -> None:
        for path in self.paths:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Failed to remove request file %s", path, exc_info=True)


async def _run_video_generation_job(
    handler: OmniOpenAIServingVideo,
    request: VideoGenerationRequest,
    video_id: str,
    reference_image: ReferenceImage | None = None,
    reference_video: ReferenceVideo | None = None,
    reference_audio: ReferenceAudio | None = None,
    *,
    resources: VideoRequestResources,
    app_state: Any | None = None,
    latent_edit_input: LatentEditInput | None = None,
) -> None:
    job = await VIDEO_STORE.get(video_id)
    if job is None:
        logger.warning("Video job %s missing before generation task started; skipping", video_id)
        resources.cleanup()
        return

    started_at = time.perf_counter()
    try:

        async def _mark_started() -> None:
            await VIDEO_STORE.update_fields(video_id, {"status": VideoGenerationStatus.IN_PROGRESS})

        await _on_latent_files(_reserve_latent_source, handler, video_id)
        result = await handler.generate_video_bytes(
            request,
            video_id,
            reference_image=reference_image,
            reference_video=reference_video,
            reference_audio=reference_audio,
            on_started=_mark_started,
            latent_edit_input=latent_edit_input,
        )
        lidar = None
        if result.lidar_bytes is not None:
            lidar = VideoLidarArtifact(
                url=f"/v1/videos/{video_id}/content?variant=lidar",
                file_name=_lidar_storage_key(video_id),
                **result.lidar_metadata,
            )
            # Persist the sidecar descriptor before saving so a crash before the
            # completion record still lets reconcile promote the job with it.
            try:
                await VIDEO_STORE.update_fields(video_id, {"lidar": lidar}, durable=True)
            except Exception:
                logger.warning("Failed to pre-save LiDAR metadata for %s", video_id, exc_info=True)

        file_name = f"{video_id}.{job.file_extension}"
        save_context = await STORAGE_MANAGER.save(
            video_id,
            result.video_bytes,
            content_type=job.media_type,
            content_disposition=f'attachment; filename="{file_name}"',
        )
        if result.lidar_bytes is not None:
            assert lidar is not None
            lidar_key = _lidar_storage_key(video_id)
            await STORAGE_MANAGER.save(
                lidar_key,
                result.lidar_bytes,
                content_type=lidar.media_type,
                content_disposition=f'attachment; filename="{lidar_key}"',
            )
        logger.info("Video request %s persisted %s output file.", video_id, save_context.key)

        updated_fields = {
            "status": VideoGenerationStatus.COMPLETED,
            "progress": 100,
            "file_name": file_name,
            "completed_at": save_context.created_at,
            "inference_time_s": time.perf_counter() - started_at,
            "stage_durations": result.stage_durations,
            "peak_memory_mb": result.peak_memory_mb,
            "action": result.action,
            "lidar": lidar,
        }
        updated_fields.update({key: value for key, value in result.video_metadata.items() if value is not None})
        if save_context.expires_at is not None:
            updated_fields["expires_at"] = save_context.expires_at

        # Published only after the record is durable: a client that is told the
        # job completed must still find it (and its artifact) after a restart.
        # A failure to persist the terminal record must NOT delete the already
        # saved artifacts; release ownership so reconcile can promote/retry it.
        # Mark the latent clip done before persisting the terminal record: if the
        # record write keeps failing, reconciliation can promote the saved MP4
        # and continue_from still finds the completed latent clip.
        await _on_latent_files(_mark_latent_source, handler, video_id)
        updated, committed = await _persist_terminal_record(video_id, updated_fields)
        if not committed:
            return
        if updated is None:
            # The job record disappeared (e.g. cancelled/deleted by another worker).
            await _cleanup_video(video_id)
            await _on_latent_files(_discard_latent_source, handler, video_id)
            return
    except (EngineGenerateError, EngineDeadError) as exc:
        logger.exception("Video generation failed (engine error) for id=%s", video_id)

        await _cleanup_video(video_id)
        await _on_latent_files(_discard_latent_source, handler, video_id)
        await _persist_terminal_record(
            video_id,
            {
                "status": VideoGenerationStatus.FAILED,
                "completed_at": int(time.time()),
                "error": _video_error_from_exception(exc),
                "inference_time_s": time.perf_counter() - started_at,
            },
        )
        # Background tasks can't propagate exceptions to FastAPI handlers.
        # Actively signal shutdown when the engine is dead.
        if app_state is not None and isinstance(exc, EngineDeadError):
            terminate_if_errored(
                server=app_state.server,
                engine=app_state.engine_client,
            )
    except Exception as exc:
        logger.exception("Video generation failed for id=%s", video_id)

        await _cleanup_video(video_id)
        await _on_latent_files(_discard_latent_source, handler, video_id)
        await _persist_terminal_record(
            video_id,
            {
                "status": VideoGenerationStatus.FAILED,
                "completed_at": int(time.time()),
                "error": _video_error_from_exception(exc),
                "inference_time_s": time.perf_counter() - started_at,
            },
        )
    except asyncio.CancelledError:
        try:
            await _cleanup_video(video_id)
            if await _on_latent_files(_discard_latent_source, handler, video_id):
                await VIDEO_STORE.pop(video_id)
        except Exception:
            logger.warning("Failed to clean up cancelled video job %s", video_id, exc_info=True)
        raise
    finally:
        resources.cleanup()


async def _persist_uploaded_video_references(uploads: list[UploadFile], resources: VideoRequestResources) -> list[str]:
    paths: list[str] = []
    for upload in uploads:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in {".mkv", ".mov", ".mp4", ".webm"}:
            suffix = ".mp4"
        fd, path = tempfile.mkstemp(prefix="vllm_omni_video_reference_", suffix=suffix)
        resources.add(path)
        paths.append(path)
        with os.fdopen(fd, "wb") as output:
            while chunk := await upload.read(1024 * 1024):
                output.write(chunk)
    return paths


async def _persist_uploaded_reference(
    upload: UploadFile,
    *,
    field_name: str,
    suffix: str,
    max_bytes: int,
) -> str:
    """Stream one bounded upload to request-scoped local storage."""
    declared_size = upload.size
    if isinstance(declared_size, Integral) and int(declared_size) > max_bytes:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"{field_name} exceeds the {max_bytes // (1024 * 1024)} MiB size limit.",
        )

    fd, path = tempfile.mkstemp(prefix=f"vllm_omni_{field_name}_", suffix=suffix)
    size = 0
    persisted = False
    try:
        with os.fdopen(fd, "wb") as output:
            while chunk := await upload.read(min(1024 * 1024, max_bytes - size + 1)):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=HTTPStatus.BAD_REQUEST.value,
                        detail=f"{field_name} exceeds the {max_bytes // (1024 * 1024)} MiB size limit.",
                    )
                output.write(chunk)
        if size == 0:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"{field_name} must not be empty.",
            )
        persisted = True
        return path
    finally:
        if not persisted:
            with suppress(OSError):
                os.unlink(path)


async def _persist_uploaded_control_reference(
    upload: UploadFile,
    *,
    max_bytes: int = CONTROL_REFERENCE_MAX_BYTES,
    numeric_lidar: bool = False,
    field_name: str = "control_reference",
) -> str:
    """Stream one model control upload to request-scoped local storage."""
    suffix = _control_upload_suffix(upload, numeric_lidar=numeric_lidar, field_name=field_name)
    return await _persist_uploaded_reference(
        upload,
        field_name=field_name,
        suffix=suffix,
        max_bytes=max_bytes,
    )


async def _persist_latent_edit_source(
    upload: UploadFile,
    *,
    field_name: Literal["source_video", "source_audio"],
    max_bytes: int = LATENT_EDIT_SOURCE_MAX_BYTES,
) -> str:
    """Stream one latent-edit source upload to request-scoped storage."""
    suffix = Path(upload.filename or "").suffix.lower()
    if field_name == "source_video":
        allowed_suffixes = MINIMAX_H3_REFERENCE_VIDEO_SUFFIXES
        expected = "an MP4 or MOV file"
    else:
        allowed_suffixes = MINIMAX_H3_REFERENCE_AUDIO_SUFFIXES
        expected = "a WAV or MP3 file"
    if suffix not in allowed_suffixes:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"{field_name} must be {expected}.",
        )

    return await _persist_uploaded_reference(
        upload,
        field_name=field_name,
        suffix=suffix,
        max_bytes=max_bytes,
    )


async def validate_latent_continuation_source(
    handler: OmniOpenAIServingVideo,
    request: VideoGenerationRequest,
) -> str | None:
    """Return ``extra_params["continue_from"]`` once it names a completed job of this server."""
    source = (request.extra_params or {}).get("continue_from")
    if source is None:
        return None
    if not handler.supports_latent_continuation:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="continue_from is not supported by this model.",
        )
    if not isinstance(source, str) or not source:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="continue_from must be a video id returned by POST /v1/videos.",
        )
    if not await _latent_source_completed(handler, source):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"continue_from video {source!r} is unknown, expired or has not completed.",
        )
    return source


async def _latent_source_completed(handler: OmniOpenAIServingVideo, source: str) -> bool:
    job = await VIDEO_STORE.get(source)
    if job is not None and job.status != VideoGenerationStatus.COMPLETED:
        return False
    if handler.latent_cache_dir is None:
        return job is not None
    return await _on_latent_files(_renew_latent_source, handler, source)


def _renew_latent_source(handler: OmniOpenAIServingVideo, source: str) -> bool:
    directory, ttl = handler.latent_cache_dir, handler.latent_cache_retention.ttl
    clip, done = (persisted_clip_path(directory, source, suffix) for suffix in (".pt", LATENT_SOURCE_DONE))
    if clip is None or done is None or not clip.is_file() or not done.is_file():
        return False
    if ttl is None:
        return True
    try:
        if done.stat().st_mtime + ttl <= time.time():
            return False
        os.utime(done)
    except FileNotFoundError:
        return False
    return True


def _on_latent_files(function: Callable[..., _T], *args: Any, **kwargs: Any) -> asyncio.Future[_T]:
    return asyncio.get_running_loop().run_in_executor(_LATENT_FILES, functools.partial(function, *args, **kwargs))


def _latent_directory(handler: OmniOpenAIServingVideo | None) -> Path | None:
    if handler is None or not getattr(handler, "supports_latent_continuation", False):
        return None
    return handler.latent_cache_dir


def _reserve_latent_source(handler: OmniOpenAIServingVideo, video_id: str) -> None:
    try:
        path = persisted_clip_path(_latent_directory(handler), video_id, LATENT_SOURCE_PENDING)
        if path is not None:
            path.touch()
    except (OSError, ValueError) as exc:
        logger.warning("Could not reserve the persisted latents of video %s: %s", video_id, exc)


def _mark_latent_source(handler: OmniOpenAIServingVideo, video_id: str) -> None:
    try:
        directory = _latent_directory(handler)
        path = persisted_clip_path(directory, video_id, LATENT_SOURCE_DONE)
        if path is not None:
            path.touch()
            pending = persisted_clip_path(directory, video_id, LATENT_SOURCE_PENDING)
            if pending is not None:
                pending.unlink(missing_ok=True)
    except (OSError, ValueError) as exc:
        logger.warning("Could not mark video %s as a continue_from source: %s", video_id, exc)


def _forget_latent_source(handler: OmniOpenAIServingVideo | None, video_id: str, *, marked_only: bool = False) -> bool:
    directory = _latent_directory(handler)
    pending, clip, done = (
        persisted_clip_path(directory, video_id, suffix)
        for suffix in (LATENT_SOURCE_PENDING, ".pt", LATENT_SOURCE_DONE)
    )
    if marked_only and (done is None or not done.is_file()):
        return False
    for path in (pending, clip, done):
        if path is not None:
            path.unlink(missing_ok=True)
    return True


def _discard_latent_source(handler: OmniOpenAIServingVideo | None, video_id: str) -> bool:
    try:
        _forget_latent_source(handler, video_id)
    except (OSError, ValueError) as exc:
        logger.warning("Could not remove the persisted latents of video %s: %s", video_id, exc)
        with suppress(OSError, ValueError):
            done = persisted_clip_path(_latent_directory(handler), video_id, LATENT_SOURCE_DONE)
            if done is not None:
                done.unlink(missing_ok=True)
        return False
    return True


async def _delete_latent_source(
    handler: OmniOpenAIServingVideo | None, video_id: str, *, marked_only: bool = False
) -> bool:
    try:
        return await _on_latent_files(_forget_latent_source, handler, video_id, marked_only=marked_only)
    except OSError as exc:
        logger.warning("Could not remove the persisted latents of video %s: %s", video_id, exc)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
            detail="Could not remove the persisted latents of this video. Please try again.",
        ) from exc


def _latent_file_key(directory: Path, name: str) -> str | None:
    temp = _LATENT_TEMP_FILE.fullmatch(name)
    stem = temp[1] if temp else name
    for suffix in (LATENT_SOURCE_PENDING, ".pt", LATENT_SOURCE_DONE):
        key = stem.removesuffix(suffix)
        if key != stem and persisted_clip_path(directory, key, suffix) is not None:
            return key
    return None


def _sweep_latent_files(handler: OmniOpenAIServingVideo, live: set[str]) -> None:
    directory = _latent_directory(handler)
    if directory is None:
        return
    root, retention, now = Path(os.path.realpath(directory)), handler.latent_cache_retention, time.time()
    found: dict[str, dict[Path, float]] = {}
    with os.scandir(root) as entries:
        for entry in entries:
            key = _latent_file_key(root, entry.name)
            if key is None or key in live:
                continue
            with suppress(FileNotFoundError):
                if entry.is_file(follow_symlinks=False):
                    found.setdefault(key, {})[root / entry.name] = entry.stat(follow_symlinks=False).st_mtime
    for key, files in found.items():
        clip, done = root / f"{key}.pt", root / f"{key}{LATENT_SOURCE_DONE}"
        completed = clip in files and done in files
        try:
            if completed and retention.ttl is not None and now - files[done] >= retention.ttl:
                _forget_latent_source(handler, key)
                continue
            for path, mtime in files.items():
                if not (completed and path in (clip, done)) and now - mtime >= retention.orphan_age:
                    path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not remove the persisted latents of video %s: %s", key, exc)


async def _sweep_latent_sources(handler: OmniOpenAIServingVideo) -> None:
    jobs = await VIDEO_STORE.list_values()
    live = {job.id for job in jobs if job.status in _LIVE_JOB_STATUSES}
    live |= {job.remixed_from_video_id for job in jobs if job.id in live and job.remixed_from_video_id}
    await _on_latent_files(_sweep_latent_files, handler, live)


async def _sweep_latent_sources_every(handler: OmniOpenAIServingVideo, interval: float) -> None:
    while True:
        try:
            await _sweep_latent_sources(handler)
        except Exception:
            logger.exception("Could not sweep the persisted latents of finished videos")
        await asyncio.sleep(interval)


@asynccontextmanager
async def _latent_source_sweep(handler: OmniOpenAIServingVideo | None) -> AsyncIterator[None]:
    if handler is None or _latent_directory(handler) is None:
        yield
        return
    sweep = asyncio.create_task(_sweep_latent_sources_every(handler, handler.latent_cache_retention.sweep_interval))
    try:
        yield
    finally:
        sweep.cancel()
        with suppress(asyncio.CancelledError):
            await sweep


def _video_expiry(handler: OmniOpenAIServingVideo | None) -> Callable[[list[str]], Awaitable[set[str] | None]]:
    if not getattr(handler, "supports_latent_continuation", False) or not getattr(handler, "latent_cache_dir", None):
        return VIDEO_STORE.remove_many

    async def expire(video_ids: list[str]) -> set[str]:
        expired = []
        kept: set[str] = set()
        for video_id in video_ids:
            if await _on_latent_files(_discard_latent_source, handler, video_id):
                expired.append(video_id)
                continue
            kept.add(video_id)
            error = VideoError(
                code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                message="This video expired, but its persisted latents could not be removed. Delete it to retry.",
            )
            await VIDEO_STORE.update_fields(video_id, {"status": VideoGenerationStatus.FAILED, "error": error})
        await VIDEO_STORE.remove_many(expired)
        return kept

    return expire


def _validate_latent_edit_inputs(
    handler: OmniOpenAIServingVideo,
    *,
    source_video: UploadFile | None,
    source_audio: UploadFile | None,
    video_noise_mask: Any | None,
    audio_noise_mask: Any | None,
    regenerate: bool = False,
    refinement: bool = False,
) -> bool:
    """Validate cross-field latent-edit requirements before persisting files.

    A MiniMax H3 ``regenerate`` request carries its draft as ``source_video``
    without masks; the encoder supplies the all-keep mask itself.
    """
    if refinement:
        if source_video is None or any(
            value is not None for value in (source_audio, video_noise_mask, audio_noise_mask)
        ):
            raise HTTPException(
                400, detail="Video refinement requires source_video without source_audio or noise masks."
            )
        return True
    has_any_input = any(value is not None for value in (source_video, source_audio, video_noise_mask, audio_noise_mask))
    if not has_any_input:
        return False
    if not handler.supports_latent_mask_editing:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Latent-mask editing is not supported by this model.",
        )
    if video_noise_mask is None and audio_noise_mask is None and not (regenerate and source_video is not None):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Latent-mask editing requires at least one of video_noise_mask or audio_noise_mask.",
        )
    if source_audio is not None and audio_noise_mask is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="source_audio requires an audio_noise_mask upload.",
        )
    return True


def _control_upload_suffix(
    upload: UploadFile, *, numeric_lidar: bool = False, field_name: str = "control_reference"
) -> str:
    """Use the same media classification before and during persistence."""
    suffix = Path(upload.filename or "").suffix.lower()
    if numeric_lidar:
        if suffix != ".safetensors":
            raise HTTPException(
                400,
                detail="lidar.control_reference_index and lidar.condition_reference_index must reference "
                ".safetensors files.",
            )
        return suffix
    kind = _uploaded_media_kind(upload)
    supported_suffixes = CONTROL_REFERENCE_IMAGE_SUFFIXES | CONTROL_REFERENCE_VIDEO_SUFFIXES
    if kind == "audio" or (suffix and suffix not in supported_suffixes):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"{field_name} must be an image or video file.",
        )
    if not suffix:
        suffix = ".png" if kind == "image" else ".mp4"
    return suffix


async def _admit_multiview_uploads(
    handler: OmniOpenAIServingVideo,
    request: VideoGenerationRequest,
    input_references: list[UploadFile],
    resources: VideoRequestResources,
) -> None:
    """Admit a multiview request: persist ``input_references`` and rewrite manifest indexes to their paths.

    Runs for every multiview request, with or without uploads, so manifest errors
    fail here instead of in the asynchronous job. The model-specific rules live in
    ``admit_multiview_uploads``; this wrapper supplies upload persistence, the
    request-level frame rate, the server's local-media allowlist and error mapping.
    """

    async def persist(index: int, numeric_lidar: bool) -> str:
        try:
            path = await _persist_uploaded_control_reference(
                input_references[index], max_bytes=CONTROL_REFERENCE_MAX_BYTES, numeric_lidar=numeric_lidar
            )
        except HTTPException as exc:
            raise HTTPException(exc.status_code, detail=f"input_references[{index}]: {exc.detail}") from exc
        resources.add(path)
        return path

    try:
        request.extra_params = await admit_multiview_uploads(
            request.extra_params,
            negative_prompt=request.negative_prompt,
            sampling_frame_rates={"fps": request.fps},
            num_uploads=len(input_references),
            persist=persist,
            allowed_local_media_path=handler.allowed_local_media_path,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, detail=str(exc)) from exc


def _validate_control_upload(
    handler: OmniOpenAIServingVideo,
    request: VideoGenerationRequest,
    control_reference: UploadFile | None,
    control_type: str | None,
) -> str | None:
    """Validate a generic uploaded control against model capabilities."""
    if control_reference is None:
        if control_type is not None:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail="control_type requires a control_reference upload.",
            )
        return None
    if control_type is None or not control_type.strip():
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="control_reference requires control_type.",
        )

    normalized_type = control_type.strip().lower()
    supported_types = handler.supported_control_upload_types
    if normalized_type not in supported_types:
        supported = ", ".join(sorted(supported_types)) or "none"
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=(
                f"Control upload type '{normalized_type}' is not supported by this model. "
                f"Supported control upload types: {supported}."
            ),
        )

    existing = (request.extra_params or {}).get(normalized_type)
    if existing is not None:
        if not isinstance(existing, Mapping) and existing is not True:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"extra_params.{normalized_type} must be an object when control_reference is uploaded.",
            )
        if isinstance(existing, Mapping) and any(existing.get(key) is not None for key in ("control", "control_path")):
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=(
                    "Provide either control_reference or "
                    f"extra_params.{normalized_type}.control/control_path, not both."
                ),
            )
    return normalized_type


def _validate_h3_control_uploads(
    handler: OmniOpenAIServingVideo,
    request: VideoGenerationRequest,
    control_reference: UploadFile | None,
    control_type: str | None,
    source_reference: UploadFile | None,
    mask_reference: UploadFile | None,
    *,
    has_references: bool,
) -> str | None:
    """Validate H3's uploaded conditioning without opening server-local paths."""
    modes = {"canny", "depth", "hed", "mlsd", "pose", "inpaint"}
    extras = request.extra_params or {}
    active = {mode for mode in modes if mode in extras}
    supplied = any(item is not None for item in (control_reference, source_reference, mask_reference, control_type))
    if not supplied and not active:
        return None

    def reject(message: str) -> NoReturn:
        raise HTTPException(HTTPStatus.BAD_REQUEST.value, detail=message)

    if not handler.controlnet_configured:
        reject("MiniMax H3 control requires starting the server with --controlnet-model-path.")
    selected = control_type.strip().lower() if control_type else None
    if selected is None or selected not in modes:
        reject("MiniMax H3 conditioning requires control_type: canny, depth, hed, mlsd, pose, or inpaint.")
    if active - {selected}:
        reject("Provide parameters for only the selected control_type.")
    if source_reference is not None and mask_reference is None:
        reject("source_reference requires mask_reference.")
    if selected != "inpaint" and control_reference is None:
        reject("control_type requires a control_reference upload.")
    if selected == "inpaint" and mask_reference is None:
        reject("control_type=inpaint requires mask_reference.")
    if has_references:
        reject(
            "MiniMax H3 control cannot be combined with keyframes or latent-mask editing, "
            "or with input/image/video/audio references outside task=ref2va."
        )
    config = extras.get(selected, {})
    if not isinstance(config, Mapping):
        reject(f"extra_params.{selected} must be an object.")
    if any(key in config for key in ("control", "control_path", "source", "source_path", "mask", "mask_path")):
        reject("Use control_reference/source_reference/mask_reference uploads, not server-local paths or tensors.")
    unknown = set(config) - {"control_context_scale"}
    if unknown:
        reject(f"Unknown extra_params.{selected} fields: {', '.join(sorted(unknown))}.")
    strength = config.get("control_context_scale", 1.0)
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        reject("control_context_scale must be a finite, non-negative number.")
    try:
        strength = float(strength)
    except OverflowError:
        reject("control_context_scale must be a finite, non-negative number.")
    if not math.isfinite(strength) or strength < 0:
        reject("control_context_scale must be a finite, non-negative number.")
    for role, upload in (("control_reference", control_reference), ("source_reference", source_reference)):
        if upload is not None and _uploaded_media_kind(upload) != "video":
            reject(f"{role} must be a video file.")
    return selected


def _attach_control_upload(
    request: VideoGenerationRequest,
    control_type: str,
) -> None:
    """Declare the uploaded control type before selecting the reference decode policy."""
    extra_params = dict(request.extra_params or {})
    existing = extra_params.get(control_type)
    control_params = dict(existing) if isinstance(existing, Mapping) else {}
    extra_params[control_type] = control_params
    request.extra_params = extra_params


def _reference_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _uploaded_media_kind(upload: UploadFile) -> str:
    content_type = (upload.content_type or "").lower()
    if content_type.startswith("image/"):
        return "image"
    if content_type.startswith("audio/"):
        return "audio"
    suffix = Path(upload.filename or "").suffix.lower()
    # HEIC/HEIF are classified as images so they take the image validation path;
    # the decoder allowlist below does not accept those formats.
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"}:
        return "image"
    if suffix in {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}:
        return "audio"
    return "video"


def _minimax_h3_upload_limit(upload: UploadFile) -> int:
    kind = _uploaded_media_kind(upload)
    if kind == "image":
        return MINIMAX_H3_MAX_REFERENCE_IMAGE_BYTES
    if kind == "audio":
        return MINIMAX_H3_MAX_REFERENCE_AUDIO_BYTES
    return MINIMAX_H3_MAX_REFERENCE_VIDEO_BYTES


async def _read_upload_limited(upload: UploadFile, *, max_bytes: int | None = None) -> bytes:
    """Read an upload with an optional hard byte limit."""
    if max_bytes is None:
        return await upload.read()

    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, Integral) and int(declared_size) > max_bytes:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Uploaded reference exceeds the {max_bytes // (1024 * 1024)} MiB size limit.",
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(min(1024 * 1024, max_bytes - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"Uploaded reference exceeds the {max_bytes // (1024 * 1024)} MiB size limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_minimax_h3_image_payload(
    payload: bytes,
    *,
    filename: str | None,
    allow_non_image: bool = False,
) -> None:
    """Validate a H3 image before converting it to a format-less PIL image."""
    try:
        with open_image(io.BytesIO(payload)) as image:
            image_format = str(image.format or "").lower()
            if image_format in MINIMAX_H3_REFERENCE_IMAGE_FORMATS:
                _validate_image_pixel_limit(image)
    except InvalidInputReferenceError as exc:
        raise HTTPException(HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            HTTPStatus.BAD_REQUEST.value,
            detail=f"Invalid uploaded image reference: {filename}; image exceeds the decoder pixel limit.",
        ) from exc
    except (OSError, ValueError) as exc:
        if allow_non_image:
            return
        raise HTTPException(
            HTTPStatus.BAD_REQUEST.value,
            detail=(f"Invalid uploaded image reference: {filename}. Expected a JPG, JPEG, PNG, or WEBP image."),
        ) from exc

    if image_format not in MINIMAX_H3_REFERENCE_IMAGE_FORMATS:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=(f"MiniMax H3 reference images must use JPG, JPEG, PNG, or WEBP; got {image_format or 'unknown'}."),
        )


async def _persist_uploaded_media_references(
    uploads: list[UploadFile],
    resources: VideoRequestResources,
    *,
    proxy_video: bool = False,
) -> tuple[list[Image.Image], list[str], list[str]]:
    """Persist a mixed MiniMax H3 multipart reference list.

    Images are decoded in memory; videos and audio remain files because H3's
    reference encoders need the original container streams (including video
    soundtracks).
    """
    images: list[Image.Image] = []
    videos: list[str] = []
    audios: list[str] = []
    if proxy_video and sorted(_uploaded_media_kind(upload) for upload in uploads) != ["image", "video"]:
        raise HTTPException(400, detail="Proxy video rendering requires one reference image and one proxy video.")
    video_suffixes = MINIMAX_H3_REFERENCE_VIDEO_SUFFIXES | ({".mkv"} if proxy_video else set())
    if len(uploads) > MINIMAX_H3_MAX_REFERENCE_COUNT:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"MiniMax H3 accepts at most {MINIMAX_H3_MAX_REFERENCE_COUNT} total references.",
        )
    for upload in uploads:
        kind = _uploaded_media_kind(upload)
        payload = await _read_upload_limited(upload, max_bytes=_minimax_h3_upload_limit(upload))
        if kind == "image":
            try:
                _validate_minimax_h3_image_payload(payload, filename=upload.filename)
                images.append(
                    _decode_image_bytes(
                        payload,
                        source=f"uploaded image reference: {upload.filename}",
                    )
                )
            except InvalidInputReferenceError as exc:
                raise HTTPException(HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
            continue
        suffix = Path(upload.filename or "").suffix.lower()
        if kind == "video" and suffix and suffix not in video_suffixes:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=(
                    "Proxy videos must use an MKV, MP4 or MOV file."
                    if proxy_video
                    else "MiniMax H3 reference videos must use an MP4 or MOV file."
                ),
            )
        if kind == "audio" and suffix and suffix not in MINIMAX_H3_REFERENCE_AUDIO_SUFFIXES:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail="MiniMax H3 reference audio must use a WAV or MP3 file.",
            )
        if not suffix or len(suffix) > 8:
            suffix = ".mp3" if kind == "audio" else ".mp4"
        fd, path = tempfile.mkstemp(prefix="vllm_omni_reference_", suffix=suffix)
        resources.add(path)
        with os.fdopen(fd, "wb") as output:
            output.write(payload)
        if kind == "audio":
            audios.append(path)
        else:
            videos.append(path)
    return images, videos, audios


def _parse_timeline_guides(
    handler: OmniOpenAIServingVideo,
    timeline_guides: str | None,
    guide_files: list[UploadFile],
) -> tuple[list[TimelineGuide], dict[int, str]] | None:
    """Validate the guide manifest and map each upload index to one modality."""
    if not timeline_guides and not guide_files:
        return None
    if not handler.supports_timeline_guides:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Timeline guides are not supported by this model.",
        )
    if not timeline_guides:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="guide_files requires a timeline_guides manifest.",
        )
    try:
        guides = _TIMELINE_GUIDES_ADAPTER.validate_json(timeline_guides)
    except ValidationError as exc:
        error = exc.errors()[0]
        location = ".".join(str(item) for item in error["loc"])
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Invalid timeline_guides{f' at {location}' if location else ''}: {error['msg']}",
        ) from exc
    if not guides:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="timeline_guides must not be empty.")
    if len(guides) > TIMELINE_GUIDE_MAX_ENTRIES:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"timeline_guides accepts at most {TIMELINE_GUIDE_MAX_ENTRIES} entries.",
        )
    if len(guide_files) > TIMELINE_GUIDE_MAX_FILES:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"guide_files accepts at most {TIMELINE_GUIDE_MAX_FILES} uploads.",
        )
    kinds: dict[int, str] = {}
    for guide in guides:
        for kind in ("image", "video", "audio"):
            source = getattr(guide, kind)
            if source is None:
                continue
            index = source.upload_index
            if index >= len(guide_files):
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST.value,
                    detail=(
                        f"timeline_guides references guide_files[{index}], but only {len(guide_files)} were uploaded."
                    ),
                )
            if kinds.setdefault(index, kind) != kind:
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST.value,
                    detail=f"guide_files[{index}] cannot be used as both {kinds[index]} and {kind}.",
                )
    if len(kinds) != len(guide_files):
        unused = sorted(set(range(len(guide_files))) - set(kinds))
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"guide_files{unused} are not referenced by timeline_guides.",
        )
    return guides, kinds


async def _persist_timeline_guides(
    guides: list[TimelineGuide],
    kinds: dict[int, str],
    guide_files: list[UploadFile],
    resources: VideoRequestResources,
) -> TimelineGuideInput:
    """Decode guide images in memory and persist clips and audio as files."""
    sources: dict[int, Any] = {}
    for index, kind in sorted(kinds.items()):
        upload = guide_files[index]
        field_name = f"guide_files[{index}]"
        suffix = Path(upload.filename or "").suffix.lower()
        if kind == "image":
            payload = await _read_upload_limited(upload, max_bytes=MINIMAX_H3_MAX_REFERENCE_IMAGE_BYTES)
            _validate_minimax_h3_image_payload(payload, filename=upload.filename)
            try:
                sources[index] = _decode_image_bytes(payload, source=f"uploaded {field_name}")
            except InvalidInputReferenceError as exc:
                raise HTTPException(HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
            continue
        if kind == "video":
            allowed, max_bytes, expected = (
                MINIMAX_H3_REFERENCE_VIDEO_SUFFIXES,
                MINIMAX_H3_MAX_REFERENCE_VIDEO_BYTES,
                "an MP4 or MOV file",
            )
        else:
            allowed, max_bytes, expected = (
                TIMELINE_GUIDE_AUDIO_SUFFIXES,
                MINIMAX_H3_MAX_REFERENCE_AUDIO_BYTES,
                "a WAV, MP3, or FLAC file",
            )
        if suffix not in allowed:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"{field_name} used as a {kind} guide must be {expected}.",
            )
        path = await _persist_uploaded_reference(upload, field_name="guide_file", suffix=suffix, max_bytes=max_bytes)
        resources.add(path)
        sources[index] = path
    resolved = []
    for guide in guides:
        entry: dict[str, Any] = {"frame_index": guide.frame_index}
        for kind in ("image", "video", "audio"):
            source = getattr(guide, kind)
            if source is not None:
                entry[kind] = sources[source.upload_index]
        resolved.append(entry)
    return TimelineGuideInput(guides=resolved)


async def _parse_video_form(
    raw_request: Request,
    prompt: str = Form(...),
    input_reference: UploadFile | None = File(default=None),
    input_references: list[UploadFile] | None = File(default=None),
    control_reference: UploadFile | None = File(default=None),
    source_reference: UploadFile | None = File(default=None),
    mask_reference: UploadFile | None = File(default=None),
    control_type: str | None = Form(default=None),
    image_reference: str | None = Form(default=None),
    video_reference: str | None = Form(default=None),
    audio_reference: str | None = Form(default=None),
    model: str | None = Form(default=None),
    seconds: SecondStr | None = Form(default=None),
    size: SizeStr | None = Form(default=None),
    output_size: SizeStr | None = Form(default=None),
    user: str | None = Form(default=None),
    width: int | None = Form(default=None),
    height: int | None = Form(default=None),
    num_frames: int | None = Form(default=None),
    fps: float | None = Form(default=None, ge=1, allow_inf_nan=False),
    aspect_ratio: str | None = Form(default=None),
    short_edge: int | None = Form(default=None, ge=1),
    num_outputs_per_prompt: int = Form(default=1, ge=1, le=10),
    start_time_seconds: float | None = Form(default=None, ge=0.0),
    quality: str | None = Form(default=None),
    num_inference_steps: int | None = Form(default=None),
    guidance_scale: float | None = Form(default=None),
    guidance_scale_2: float | None = Form(default=None),
    boundary_ratio: float | None = Form(default=None),
    flow_shift: float | None = Form(default=None, gt=0, allow_inf_nan=False),
    true_cfg_scale: float | None = Form(default=None),
    seed: int | None = Form(default=None),
    generate_sound: bool | None = Form(default=None),
    sound_duration: float | None = Form(default=None, gt=0.0),
    negative_prompt: str | None = Form(default=None),
    enable_frame_interpolation: bool | None = Form(default=None),
    frame_interpolation_exp: int | None = Form(default=None, ge=1),
    frame_interpolation_scale: float | None = Form(default=None, gt=0.0),
    frame_interpolation_model_path: str | None = Form(default=None),
    lora: str | None = Form(default=None),
    extra_params: str | None = Form(default=None),
    return_stage_metrics: bool | None = Form(default=None),
    source_video: UploadFile | None = File(default=None),
    source_audio: UploadFile | None = File(default=None),
    video_noise_mask: UploadFile | None = File(default=None),
    audio_noise_mask: UploadFile | None = File(default=None),
    timeline_guides: str | None = Form(default=None),
    guide_files: list[UploadFile] | None = File(default=None),
) -> tuple[
    VideoGenerationRequest,
    "OmniOpenAIServingVideo",
    str,
    ReferenceImage | None,
    ReferenceVideo | None,
    ReferenceAudio | None,
    VideoRequestResources,
    LatentEditInput | None,
]:
    """FastAPI dependency that parses video form data, validates inputs,
    resolves the handler, and decodes any reference image.

    Used by both ``POST /v1/videos`` (async) and ``POST /v1/videos/sync``.
    """
    input_references = input_references or []
    input_reference_bytes: bytes | None = None
    parsed_image_reference = _parse_form_json(image_reference)
    parsed_video_reference = _parse_form_json(video_reference)
    parsed_audio_reference = _parse_form_json(audio_reference)
    parsed_video_noise_mask = await _read_latent_edit_mask_json(
        video_noise_mask,
        field_name="video_noise_mask",
    )
    parsed_audio_noise_mask = await _read_latent_edit_mask_json(
        audio_noise_mask,
        field_name="audio_noise_mask",
    )

    if input_references and any(
        item is not None for item in (parsed_image_reference, parsed_video_reference, input_reference)
    ):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Provide input_references alone, without input_reference, image_reference, or video_reference.",
        )
    if input_reference is not None and (parsed_image_reference is not None or parsed_video_reference is not None):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=(
                "Provide only one of input_reference, image_reference, or video_reference when using "
                "input_reference; image_reference and video_reference may be combined."
            ),
        )

    parsed_lora = _parse_form_json(lora)
    if parsed_lora is not None and not (
        isinstance(parsed_lora, dict)
        or (isinstance(parsed_lora, list) and all(isinstance(item, dict) for item in parsed_lora))
    ):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Invalid JSON in form field: expected dict or list of dict, got {type(parsed_lora).__name__}.",
        )

    if model == "auto":
        model = None
    request_data: dict[str, Any] = {
        "prompt": prompt,
        "model": model,
        "seconds": seconds,
        "size": size,
        "output_size": output_size,
        "image_reference": parsed_image_reference,
        "video_reference": parsed_video_reference,
        "audio_reference": parsed_audio_reference,
        "user": user,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "fps": fps,
        "aspect_ratio": aspect_ratio,
        "short_edge": short_edge,
        "num_outputs_per_prompt": num_outputs_per_prompt,
        "start_time_seconds": start_time_seconds,
        "quality": quality,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "guidance_scale_2": guidance_scale_2,
        "boundary_ratio": boundary_ratio,
        "flow_shift": flow_shift,
        "true_cfg_scale": true_cfg_scale,
        "seed": seed,
        "generate_sound": generate_sound,
        "sound_duration": sound_duration,
        "negative_prompt": negative_prompt,
        "enable_frame_interpolation": enable_frame_interpolation,
        "frame_interpolation_exp": frame_interpolation_exp,
        "frame_interpolation_scale": frame_interpolation_scale,
        "frame_interpolation_model_path": frame_interpolation_model_path,
        "lora": parsed_lora,
        "extra_params": _parse_form_json(extra_params, expected_type=dict),
        "return_stage_metrics": return_stage_metrics,
    }
    request_data = {k: v for k, v in request_data.items() if v is not None}
    request = VideoGenerationRequest(**request_data)

    handler = Omnivideo(raw_request)
    if handler is None:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
            detail="Video generation handler not initialized.",
        )
    logger.info("Video generation handler: %s", type(handler).__name__)
    try:
        app_model_name, app_stage_configs = _resolve_video_runtime_context(raw_request)
        effective_model_name = handler.model_name or app_model_name or request.model or "unknown"
        if request.model is not None and effective_model_name is not None and request.model != effective_model_name:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=(
                    f"Model mismatch: request specifies '{request.model}' but server is running "
                    f"'{effective_model_name}'."
                ),
            )
        handler.set_stage_configs_if_missing(app_stage_configs)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Video generation setup failed: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
            detail=f"Video generation setup failed: {str(e)}",
        )

    stage_configs = (
        handler.stage_configs
        or app_stage_configs
        or getattr(getattr(handler, "_engine_client", None), "stage_configs", None)
    )
    for stage in stage_configs or ():
        if _stage_diffusion_model_class_name(stage) == "ViduS3Pipeline":
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail="Vidu S3 does not support HTTP /v1/videos; use /v1/realtime/video or offline Omni.",
            )

    metadata = handler._resolve_diffusion_metadata()[1] if isinstance(handler, OmniOpenAIServingVideo) else ()
    image_only = next((m for m in metadata if m.image_only_references), None)
    if image_only is not None:
        if request.video_reference is not None or request.audio_reference is not None or input_references:
            raise HTTPException(400, detail="This model supports only image references.")
        count = len(_reference_list(request.image_reference)) + int(input_reference is not None)
        limit = image_only.max_multimodal_image_inputs or 1
        if not 1 <= count <= limit:
            raise HTTPException(400, detail=f"This model requires between 1 and {limit} image references.")
    sizes = next((m.refinement_output_sizes for m in metadata if m.refinement_output_sizes), ())
    if sizes:
        extra = request.extra_params or {}
        if "output_size" in extra or "latent_upscale" in extra or (output_size and output_size not in sizes):
            raise HTTPException(400, detail=f"Use the output_size form field with one of {', '.join(sizes)}.")
        request.output_size = output_size or sizes[0]
        request.extra_params = {**extra, "output_size": request.output_size}
    elif output_size is not None:
        raise HTTPException(400, detail="output_size requires a source-video refinement model.")

    resources = VideoRequestResources()
    parsed_timeline_guides = _parse_timeline_guides(handler, timeline_guides, guide_files or [])

    has_latent_edit = _validate_latent_edit_inputs(
        handler,
        source_video=source_video,
        source_audio=source_audio,
        video_noise_mask=parsed_video_noise_mask,
        audio_noise_mask=parsed_audio_noise_mask,
        regenerate=(request.extra_params or {}).get("regenerate") is True,
        refinement=bool(sizes),
    )

    try:
        supports_multiview = handler.supports_multiview_reference_inputs
        extra = request.extra_params or {}
        has_indexes = has_multiview_upload_indexes(extra)
        if has_indexes and not supports_multiview:
            raise HTTPException(400, detail="This model does not support multiview uploaded references.")
        if supports_multiview and (input_references or has_indexes or extra.get("multiview") is not None):
            if has_latent_edit or any(
                value is not None
                for value in (
                    input_reference,
                    parsed_image_reference,
                    parsed_video_reference,
                    parsed_audio_reference,
                    control_reference,
                    control_type,
                    source_reference,
                    mask_reference,
                )
            ):
                raise HTTPException(400, detail="Multiview requests cannot be combined with generic reference fields.")
            await _admit_multiview_uploads(handler, request, input_references, resources)
            return request, handler, effective_model_name, None, None, None, resources, None

        h3_control = handler.is_minimax_h3
        if h3_control:
            normalized_control_type = _validate_h3_control_uploads(
                handler,
                request,
                control_reference,
                control_type,
                source_reference,
                mask_reference,
                # Ref2VA references may accompany control; the pipeline checks the task its
                # checkpoint takes control with (Ref2VA only on FastH3 Omni, T2VA otherwise).
                has_references=(
                    str((request.extra_params or {}).get("task", "")).lower() != "ref2va"
                    and (
                        bool(input_references)
                        or any(
                            item is not None
                            for item in (
                                input_reference,
                                parsed_image_reference,
                                parsed_video_reference,
                                parsed_audio_reference,
                            )
                        )
                    )
                )
                or has_latent_edit,
            )
        else:
            if source_reference is not None or mask_reference is not None:
                raise HTTPException(400, detail="source_reference/mask_reference are not supported by this model.")
            normalized_control_type = _validate_control_upload(handler, request, control_reference, control_type)
        if normalized_control_type is not None:
            # Make the selected transfer mode visible while choosing the model's
            # reference-video decode policy. The upload itself stays unpersisted
            # until reference parsing succeeds, preserving failure cleanup.
            _attach_control_upload(request, normalized_control_type)

        proxy_video = False
        if input_references or num_frames == 1:
            config = resolve_diffusion_od_config(None, getattr(handler, "_engine_client", None))
            architecture = _config_get(config, "model_class_name")
            if architecture is None:
                stage = next((s for s in stage_configs or () if get_stage_type(s) == "diffusion"), None)
                architecture = _stage_diffusion_model_class_name(stage)
            proxy_video = get_proxy_stream_spec_resolver(architecture) is not None
            if proxy_video:
                if num_frames == 1:
                    raise HTTPException(400, detail="Omit num_frames or match the proxy video frame count.")
                handler.set_stage_configs_if_missing(stage_configs)
        supports_mixed_reference_inputs = handler.supports_mixed_reference_inputs
        if input_reference is not None:
            input_reference_bytes = await _read_upload_limited(
                input_reference,
                max_bytes=_minimax_h3_upload_limit(input_reference) if supports_mixed_reference_inputs else None,
            )
            if supports_mixed_reference_inputs:
                input_reference_kind = _uploaded_media_kind(input_reference)
                _validate_minimax_h3_image_payload(
                    input_reference_bytes,
                    filename=input_reference.filename,
                    allow_non_image=input_reference_kind != "image",
                )

        decode_spec = ReferenceVideoDecodeSpec()
        if not input_references and (parsed_video_reference is not None or input_reference_bytes is not None):
            decode_spec = _reference_video_decode_spec(request, stage_configs)
        reference_image = None
        reference_video = None
        reference_audio: ReferenceAudio | None = None
        if input_references:
            if not supports_mixed_reference_inputs:
                video_paths = await _persist_uploaded_video_references(input_references, resources)
                images: list[Image.Image] = []
                audio_paths: list[str] = []
            else:
                images, video_paths, audio_paths = await _persist_uploaded_media_references(
                    input_references,
                    resources,
                    proxy_video=proxy_video,
                )
                if h3_control:
                    request._minimax_h3_reference_order = [_uploaded_media_kind(upload) for upload in input_references]
            if images:
                reference_image = ReferenceImage(data=images if len(images) > 1 else images[0])
            if video_paths:
                reference_video = ReferenceVideo(data=video_paths)
            if audio_paths:
                reference_audio = ReferenceAudio(path=audio_paths)
        else:
            video_paths = []
            try:
                image_items = _reference_list(request.image_reference)
                video_items = _reference_list(request.video_reference)
                image_data = []
                for item in image_items:
                    media_data = await decode_input_reference(item, None, None)
                    if not isinstance(media_data, Image.Image):
                        raise InvalidInputReferenceError("image_reference did not decode to an image")
                    image_data.append(media_data)

                video_frames: list[Image.Image] | None = None
                for item in video_items:
                    media_data = await decode_input_reference(
                        None,
                        item,
                        None,
                        max_video_frames=decode_spec.max_frames,
                        video_keep=decode_spec.keep,
                    )
                    if not isinstance(media_data, VideoFrames):
                        raise InvalidInputReferenceError("video_reference did not decode to a video")
                    if media_data.source_path is not None:
                        resources.add(media_data.source_path)
                        video_paths.append(media_data.source_path)
                    else:
                        if len(video_items) != 1:
                            raise InvalidInputReferenceError(
                                "multiple video URL references must be downloadable source videos"
                            )
                        video_frames = list(media_data)

                if input_reference_bytes is not None and image_only is not None:
                    image_data.append(_decode_image_bytes(input_reference_bytes, source="input_reference"))
                elif input_reference_bytes is not None:
                    media_data = await decode_input_reference(
                        None,
                        None,
                        input_reference_bytes,
                        max_video_frames=decode_spec.max_frames,
                        video_keep=decode_spec.keep,
                    )
                    if isinstance(media_data, Image.Image):
                        image_data.append(media_data)
                    elif isinstance(media_data, VideoFrames):
                        if media_data.source_path is not None:
                            resources.add(media_data.source_path)
                            video_paths.append(media_data.source_path)
                        else:
                            video_frames = list(media_data)

                if image_data:
                    reference_image = ReferenceImage(data=image_data if len(image_data) > 1 else image_data[0])
                if video_paths:
                    reference_video = ReferenceVideo(data=video_paths)
                elif video_frames is not None:
                    reference_video = ReferenceVideo(data=video_frames)
            except InvalidInputReferenceError as exc:
                raise HTTPException(400, detail=str(exc) or "Invalid input reference.") from exc

        audio_paths = [] if reference_audio is None else list(_reference_list(reference_audio.path))
        if request.audio_reference is not None:
            try:
                for audio_item in _reference_list(request.audio_reference):
                    audio_path = await decode_audio_url(audio_item.audio_url)
                    resources.add(audio_path)
                    audio_paths.append(audio_path)
                    if request._minimax_h3_reference_order:
                        request._minimax_h3_reference_order.append("audio")
            except InvalidInputReferenceError as exc:
                raise HTTPException(400, detail=str(exc)) from exc
        if audio_paths:
            reference_audio = ReferenceAudio(path=audio_paths if len(audio_paths) > 1 else audio_paths[0])

        if normalized_control_type is not None:
            try:
                for role, upload in (
                    ("control", control_reference),
                    ("source", source_reference),
                    ("mask", mask_reference),
                ):
                    if upload is None:
                        continue
                    path = await _persist_uploaded_control_reference(
                        upload,
                        max_bytes=CONTROL_REFERENCE_MAX_BYTES,
                        field_name=f"{role}_reference",
                    )
                    resources.add(path)
                    if h3_control:
                        await asyncio.to_thread(validate_control_media_file, path, allow_image=role == "mask")
                        request._minimax_h3_control_media[f"{role}_path"] = path
                    else:
                        assert request.extra_params is not None
                        request.extra_params[normalized_control_type][f"{role}_path"] = path
            except InvalidInputReferenceError as exc:
                raise HTTPException(400, detail=str(exc)) from exc

        latent_edit_input: LatentEditInput | None = None
        if has_latent_edit:
            source_video_path = None
            source_audio_path = None
            if source_video is not None:
                source_video_path = await _persist_latent_edit_source(source_video, field_name="source_video")
                resources.add(source_video_path)
            if source_audio is not None:
                source_audio_path = await _persist_latent_edit_source(source_audio, field_name="source_audio")
                resources.add(source_audio_path)
            latent_edit_input = LatentEditInput(
                source_video=source_video_path,
                source_audio=source_audio_path,
                video_noise_mask=parsed_video_noise_mask,
                audio_noise_mask=parsed_audio_noise_mask,
            )

        if parsed_timeline_guides is not None:
            guides, kinds = parsed_timeline_guides
            request._timeline_guide_input = await _persist_timeline_guides(guides, kinds, guide_files or [], resources)
    except BaseException:
        # Any failure after the first file is written must release every file.
        resources.cleanup()
        raise

    return (
        request,
        handler,
        effective_model_name,
        reference_image,
        reference_video,
        reference_audio,
        resources,
        latent_edit_input,
    )
