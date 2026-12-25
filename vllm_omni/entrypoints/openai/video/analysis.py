# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from http import HTTPStatus

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import with_cancellation
from vllm.utils import random_uuid

from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai.app_state import _get_engine_and_model
from vllm_omni.entrypoints.openai.diffusion import _generate_with_async_omni
from vllm_omni.entrypoints.openai.errors import _media_analysis_error
from vllm_omni.entrypoints.openai.images.helpers import _parse_json_list_form
from vllm_omni.entrypoints.openai.protocol.videos import (
    VideoBodiesResponse,
    VideoDepthResponse,
    VideoSegmentationResponse,
)
from vllm_omni.entrypoints.openai.video.bodies.helpers import (
    VIDEO_BODIES_MAX_BYTES,
    extract_video_bodies,
    parse_video_bodies_prompts,
    read_json_form_field,
    render_video_bodies_response,
    supports_video_bodies,
)
from vllm_omni.entrypoints.openai.video.depth.helpers import (
    VIDEO_DEPTH_COLORMAPS,
    VIDEO_DEPTH_MAX_BYTES,
    extract_video_depth,
    render_video_depth_response,
    supports_video_depth,
)
from vllm_omni.entrypoints.openai.video.generation.helpers import _persist_uploaded_reference
from vllm_omni.entrypoints.openai.video.segmentation.helpers import (
    VIDEO_SEGMENTATION_MAX_BYTES,
    extract_video_segmentation,
    render_video_segmentation_response,
    supports_video_segmentation,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt

router = APIRouter()


@asynccontextmanager
async def _video_analysis_result(
    engine_client: EngineClient | AsyncOmni,
    stage_configs: list[object],
    request_id: str,
    video: UploadFile,
    *,
    max_bytes: int,
    extra_args: dict[str, object],
    prompt: str = "",
) -> AsyncIterator[object]:
    """Keep the uploaded file available through generation and response encoding."""
    suffix = os.path.splitext(video.filename or "")[1].lower() or ".mp4"
    path = await _persist_uploaded_reference(video, field_name="video", suffix=suffix, max_bytes=max_bytes)
    try:
        yield await _generate_with_async_omni(
            engine_client=engine_client,
            gen_params=OmniDiffusionSamplingParams(extra_args=extra_args),
            stage_configs=stage_configs,
            prompt=OmniTextPrompt(prompt=prompt, multi_modal_data={"video": path}),
            request_id=request_id,
        )
    finally:
        with suppress(FileNotFoundError):
            os.unlink(path)


@router.post(
    "/v1/videos/segmentations",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": VideoSegmentationResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def segment_video(
    raw_request: Request,
    video: UploadFile | None = File(None),
    prompt: str = Form(""),
    prompts: str | None = Form(None),  # JSON ["other concept", ...], tracked alongside ``prompt``
    mask_video: bool = Form(False),
    model: str | None = Form(None),
) -> Response:
    """Track every instance of one or more text concepts through a video."""
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request, model)
    if not supports_video_segmentation(raw_request, engine_client):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model '{model_name}' does not support video segmentation.",
        )
    if video is None:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Upload the input 'video'.")
    extra_prompts = _parse_json_list_form(prompts, "prompts")
    if not prompt.strip() and not extra_prompts:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Provide a text 'prompt'.")
    try:
        request_id = f"vid_seg-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        extra_args: dict[str, object] = {"prompts": extra_prompts} if extra_prompts else {}
        async with _video_analysis_result(
            engine_client,
            stage_configs,
            request_id,
            video,
            max_bytes=VIDEO_SEGMENTATION_MAX_BYTES,
            extra_args=extra_args,
            prompt=prompt.strip(),
        ) as result:
            payload = extract_video_segmentation(result)
            body = await asyncio.to_thread(render_video_segmentation_response, payload, model_name, mask_video)
            return Response(content=body, media_type="application/json")
    except Exception as exc:
        return _media_analysis_error(raw_request, exc, "Video segmentation")


@router.post(
    "/v1/videos/depth",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": VideoDepthResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def estimate_video_depth(
    raw_request: Request,
    video: UploadFile | None = File(None),
    input_size: int | None = Form(None),
    max_res: int | None = Form(None),
    frame_stride: int | None = Form(None),
    colormap: str = Form("grayscale"),
    return_depth: bool = Form(False),
    model: str | None = Form(None),
) -> Response:
    """Estimate depth and, with multi-view models, cameras for the frames of a video.

    The served pipeline validates ``input_size``, ``max_res`` and
    ``frame_stride``, including whether it takes a frame stride at all, and is
    told through ``return_confidence`` whether raw maps were requested.

    Args:
        raw_request: The HTTP request.
        video: The uploaded video.
        input_size: Network input size; the model's default when omitted.
        max_res: Bound on the longer side of the returned maps.
        frame_stride: Estimate every ``frame_stride``-th frame, for models
            that sample frames.
        colormap: Rendering of the depth video.
        return_depth: Also return the raw maps as a base64 NPZ archive.
        model: Must match the served model when given.

    Returns:
        A JSON ``VideoDepthResponse``, or an error response of the engine.

    Raises:
        HTTPException: 400 for a model mismatch, a model without video depth
            support, a missing upload, an unknown colormap or a request the
            pipeline rejects; 500 for other failures.
    """
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request, model)
    if not supports_video_depth(raw_request, engine_client):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model '{model_name}' does not support video depth estimation.",
        )
    if video is None:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Upload the input 'video'.")
    if colormap not in VIDEO_DEPTH_COLORMAPS:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"colormap must be one of {', '.join(VIDEO_DEPTH_COLORMAPS)}, got {colormap!r}.",
        )
    try:
        request_id = f"vid_depth-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        options = (("input_size", input_size), ("max_res", max_res), ("frame_stride", frame_stride))
        extra_args: dict[str, object] = {key: value for key, value in options if value is not None}
        extra_args["return_confidence"] = return_depth
        async with _video_analysis_result(
            engine_client, stage_configs, request_id, video, max_bytes=VIDEO_DEPTH_MAX_BYTES, extra_args=extra_args
        ) as result:
            payload = extract_video_depth(result)
            body = await asyncio.to_thread(render_video_depth_response, payload, model_name, colormap, return_depth)
            return Response(content=body, media_type="application/json")
    except Exception as exc:
        return _media_analysis_error(raw_request, exc, "Video depth estimation")


@router.post(
    "/v1/videos/bodies",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": VideoBodiesResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def estimate_video_bodies(
    raw_request: Request,
    video: UploadFile | None = File(None),
    frames: UploadFile | str | None = File(None),
    intrinsics: UploadFile | str | None = File(None),
    use_masks: bool = Form(True),
    return_vertices: bool = Form(False),
    model: str | None = Form(None),
) -> Response:
    """Reconstruct a 3D human body for every person box of a video.

    Args:
        raw_request: The incoming request.
        video: The uploaded video or still image.
        frames: JSON, inline or as a file part: the people to reconstruct as
            ``[{"frame_index": i, "instances": [{"id": .., "box": [..], "mask": ..}]}]``,
            the ``frames`` of a ``/v1/videos/segmentations`` response.
        intrinsics: JSON, inline or as a file part: one 3x3 camera matrix, one
            per video frame, or an object keyed by frame index.
        use_masks: Whether to give the instances' masks to the network.
        return_vertices: Whether to return the meshes as a base64 NPZ.
        model: Served model name; must match when given.

    Returns:
        A JSON ``VideoBodiesResponse``, or the engine's error response.

    Raises:
        HTTPException: 400 for a model mismatch, a model without support, a
            missing video, or invalid ``frames`` or ``intrinsics``; 500 when
            estimation fails.
    """
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request, model)
    if not supports_video_bodies(raw_request, engine_client):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model '{model_name}' does not support 3D body estimation.",
        )
    if video is None:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Upload the input 'video'.")
    try:
        request_id = f"vid_bodies-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        extra_args = await asyncio.to_thread(
            parse_video_bodies_prompts,
            await read_json_form_field(frames, "frames"),
            await read_json_form_field(intrinsics, "intrinsics"),
            return_vertices,
        )
        extra_args.update(use_masks=use_masks, return_vertices=return_vertices)
        async with _video_analysis_result(
            engine_client, stage_configs, request_id, video, max_bytes=VIDEO_BODIES_MAX_BYTES, extra_args=extra_args
        ) as result:
            payload = extract_video_bodies(result)
            body = await asyncio.to_thread(render_video_bodies_response, payload, model_name)
            return Response(content=body, media_type="application/json")
    except Exception as exc:
        return _media_analysis_error(raw_request, exc, "3D body estimation")
