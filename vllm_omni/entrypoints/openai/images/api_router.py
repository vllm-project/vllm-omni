# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import random
import time
import uuid
from http import HTTPStatus
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from PIL import Image
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import validate_json_request, with_cancellation
from vllm.logger import init_logger
from vllm.utils import random_uuid
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

from vllm_omni.entrypoints.async_omni import ABORT_TIMEOUT_S
from vllm_omni.entrypoints.openai.app_state import _get_engine_and_model
from vllm_omni.entrypoints.openai.diffusion import MAX_UINT32_SEED, _generate_with_async_omni
from vllm_omni.entrypoints.openai.errors import _media_analysis_error
from vllm_omni.entrypoints.openai.generation_jobs import (
    delete_media_job,
    download_media_job,
    list_media_jobs,
    retrieve_media_job,
)
from vllm_omni.entrypoints.openai.image_api_utils import (
    SUPPORTED_LAYERED_RESOLUTIONS,
    encode_image_base64_with_compression,
    encode_image_with_compression,
    parse_size,
    validate_layered_layers,
)
from vllm_omni.entrypoints.openai.images.helpers import (
    _build_hunyuan_edit_extra_args,
    _check_max_generated_image_size,
    _choose_output_format,
    _extract_images_from_result,
    _extract_segmentation_instances,
    _generated_size_str,
    _get_max_edit_input_images,
    _load_input_images,
    _load_uploaded_image,
    _parse_json_list_form,
    _supports_segmentation,
    _update_if_not_none,
)
from vllm_omni.entrypoints.openai.images.jobs import ImageJobContext, submit_image_job
from vllm_omni.entrypoints.openai.lora import _get_lora_from_json_str, _parse_lora_requests, apply_lora
from vllm_omni.entrypoints.openai.protocol.images import (
    _INT64_MAX,
    _INT64_MIN,
    ImageData,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageSegmentationResponse,
    ResponseFormat,
    SegmentationMaskFormat,
    stream_image_file_response,
)
from vllm_omni.entrypoints.openai.protocol.jobs import (
    ImageJobDeleteResponse,
    ImageJobListResponse,
    ImageJobRequest,
    ImageJobResponse,
)
from vllm_omni.entrypoints.openai.stage_params import (
    get_default_sampling_params_list,
    resolve_diffusion_sampling_params,
)
from vllm_omni.entrypoints.openai.utils import get_stage_type
from vllm_omni.entrypoints.serve.utils.errors import _create_engine_error_json_response
from vllm_omni.entrypoints.serve.utils.guards import reject_process_local_state_with_multiple_api_workers
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt, absorb_attention_schedule_extra_args

logger = init_logger(__name__)
router = APIRouter()


async def _require_single_api_image_store(raw_request: Request) -> None:
    reject_process_local_state_with_multiple_api_workers(raw_request, "Asynchronous image jobs")


def _build_image_response_metrics(
    *,
    response_metrics: Any,
    stage_durations: Any,
    peak_memory_mb: Any,
) -> dict[str, Any]:
    """Merge detailed stage metrics with the legacy image timing fields."""
    metrics = dict(response_metrics) if isinstance(response_metrics, dict) else {}
    metrics["stage_durations"] = stage_durations or None
    metrics["peak_memory_mb"] = float(peak_memory_mb) if peak_memory_mb else None
    return metrics


def _image_json_response(response: Any) -> Any:
    """Serialize an image response with orjson.

    Image responses carry multi-megabyte base64 strings, which the default
    FastAPI JSON path (``json.dumps``) serializes several times slower. The
    JSON document is the same; streaming responses pass through unchanged.
    """
    if not isinstance(response, ImageGenerationResponse):
        return response
    try:
        import orjson
    except ImportError:
        return response
    return Response(content=orjson.dumps(response.model_dump(mode="json")), media_type="application/json")


def _build_image_generation_response(
    *,
    images: list[Image.Image],
    request: ImageGenerationRequest,
    stage_durations: Any,
    peak_memory_mb: Any,
    response_metrics: Any = None,
) -> ImageGenerationResponse | StreamingResponse:
    """Encode generated images and apply the requested response format."""
    if isinstance(request, ImageJobRequest) and not images:
        raise HTTPException(500, "Image generation produced no images.")
    output_format = _choose_output_format(request.output_format or "png", None)
    if request.response_format == ResponseFormat.FILE:
        return stream_image_file_response(
            [
                encode_image_with_compression(
                    image, format=output_format, output_compression=request.output_compression
                )
                for image in images
            ],
            output_format,
        )

    image_data = [
        ImageData(
            b64_json=encode_image_base64_with_compression(
                image, format=output_format, output_compression=request.output_compression
            ),
            revised_prompt=None,
        )
        for image in images
    ]
    response_kwargs: dict[str, Any] = {
        "created": int(time.time()),
        "data": image_data,
        "output_format": output_format,
        "metrics": _build_image_response_metrics(
            response_metrics=response_metrics,
            stage_durations=stage_durations,
            peak_memory_mb=peak_memory_mb,
        ),
    }
    size = _generated_size_str(images, request.size)
    if size is not None:
        response_kwargs["size"] = size
    return ImageGenerationResponse(**response_kwargs)


@router.post(
    "/v1/images/generations",
    dependencies=[Depends(validate_json_request)],
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": ImageGenerationResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def generate_images(
    request: ImageGenerationRequest, raw_request: Request
) -> ImageGenerationResponse | StreamingResponse:
    """Generate images synchronously using the shared generation path."""
    return await _generate_images(request, raw_request)


def _validate_image_generation_request(request: ImageGenerationRequest, raw_request: Request):
    if "x2i" not in raw_request.app.state.supported_tasks:
        raise HTTPException(503, "The model does not support image generation")
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request, request.model)
    if request.model == "auto":
        request.model = None
    return engine_client, model_name, stage_configs


async def _generate_images(
    request: ImageGenerationRequest, raw_request: Request, job_context: ImageJobContext | None = None
) -> ImageGenerationResponse | StreamingResponse:
    """Generate images from text prompts using diffusion models.

    OpenAI DALL-E compatible endpoint for text-to-image generation.
    Only supports multi-stage omni mode with diffusion stages.

    Args:
        request: Image generation request with prompt and parameters
        raw_request: Raw FastAPI request for accessing app state

    Returns:
        ImageGenerationResponse with generated images as base64 PNG

    Raises:
        HTTPException: For validation errors, missing engine, or generation failures
    """
    engine_client, model_name, stage_configs = _validate_image_generation_request(request, raw_request)
    request_timestamp = float(getattr(raw_request.state, "request_timestamp", time.time()))

    try:
        width: int | None = None
        height: int | None = None
        # Unify request construction for any multi-stage pipeline to avoid
        # divergence between /v1/images and /v1/chat/completions.
        if len(stage_configs) > 1:
            chat_handler = getattr(raw_request.app.state, "openai_serving_chat", None)
            if chat_handler is None:
                logger.warning("openai_serving_chat is not initialized for multi-stage /v1/images/generations")
                raise HTTPException(
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                    detail="openai_serving_chat is not initialized for multi-stage image generation.",
                )

            extra_body: dict[str, Any] = {
                **({"seed": request.seed} if request.seed is not None else {}),
                **({"num_outputs_per_prompt": request.n} if "n" in request.model_fields_set else {}),
            }
            if request.size is not None:
                width, height = parse_size(request.size)
                app_state_args = getattr(raw_request.app.state, "args", None)
                _check_max_generated_image_size(app_state_args, width, height)
                extra_body["size"] = request.size
            if request.negative_prompt is not None:
                extra_body["negative_prompt"] = request.negative_prompt
            if request.num_inference_steps is not None:
                extra_body["num_inference_steps"] = request.num_inference_steps
            if request.guidance_scale is not None:
                extra_body["guidance_scale"] = request.guidance_scale
            if request.true_cfg_scale is not None:
                extra_body["true_cfg_scale"] = request.true_cfg_scale
            if request.flow_shift is not None:
                extra_body["flow_shift"] = request.flow_shift
            if request.layers is not None:
                # Layered models (e.g. Qwen-Image-Layered) read the requested
                # layer count from ``extra_body``; the single-stage and
                # multi-stage edit paths already forward it here.
                extra_body["layers"] = request.layers
            if request.extra_params is not None:
                extra_body["extra_params"] = request.extra_params
            if request.generator_device is not None:
                extra_body["generator_device"] = request.generator_device
            if request.lora is not None:
                extra_body["lora"] = request.lora
            if request.bot_task is not None:
                extra_body["bot_task"] = request.bot_task
            if request.use_system_prompt is not None:
                extra_body["use_system_prompt"] = request.use_system_prompt
            if request.system_prompt is not None:
                extra_body["system_prompt"] = request.system_prompt
            if request.return_stage_metrics is not None:
                extra_body["return_stage_metrics"] = request.return_stage_metrics
            for extra_key, extra_value in (request.model_extra or {}).items():
                extra_body.setdefault(extra_key, extra_value)

            generation_result = await chat_handler.generate_diffusion_images(
                prompt=request.prompt,
                extra_body=extra_body,
                request_id=job_context.job_id if job_context is not None else f"img_gen-{random_uuid()}",
                raw_request=raw_request,
                arrival_time=request_timestamp,
                **({"job_context": job_context} if job_context is not None else {}),
            )
            if isinstance(generation_result, ErrorResponse):
                return JSONResponse(
                    status_code=generation_result.error.code if generation_result.error else 400,
                    content=generation_result.model_dump(),
                )
            flat_images, stage_durations, peak_memory_mb, _, response_metrics = generation_result
            return _build_image_generation_response(
                images=flat_images,
                request=request,
                stage_durations=stage_durations,
                peak_memory_mb=peak_memory_mb,
                response_metrics=response_metrics,
            )

        # Build params - pass through user values directly
        prompt = OmniTextPrompt(prompt=request.prompt, modalities=["image"])
        if request.negative_prompt is not None:
            prompt["negative_prompt"] = request.negative_prompt
        gen_params = resolve_diffusion_sampling_params(get_default_sampling_params_list(engine_client))
        if "n" in request.model_fields_set:
            gen_params.num_outputs_per_prompt = request.n
        extra_args = {**gen_params.extra_args, **(request.extra_params or {})}
        if request.use_system_prompt is not None:
            extra_args["use_system_prompt"] = request.use_system_prompt
        if request.system_prompt is not None:
            extra_args["system_prompt"] = request.system_prompt
        if request.bot_task is not None:
            extra_args["bot_task"] = request.bot_task
        if request.flow_shift is not None:
            extra_args["flow_shift"] = request.flow_shift
        if extra_args:
            gen_params.extra_args = extra_args
        try:
            # The params were built before extra_args was set, and the inline stage client's clone()
            # does not re-run __post_init__, so move the schedule onto the typed field here.
            absorb_attention_schedule_extra_args(gen_params, override=True)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
        apply_lora(request.lora, gen_params)

        # Parse and add size if provided
        if request.size:
            width, height = parse_size(request.size)
            size_str = f"{width}x{height}"
        else:
            size_str = "model default"

        # Keep AR stage target grid in sync with requested output size.
        # GLM-Image consumes target_h/target_w via mm_processor_kwargs.
        if width is not None and height is not None:
            prompt["mm_processor_kwargs"] = {
                "target_h": height,
                "target_w": width,
            }
            # Backward-compatible fallback for processors reading top-level fields.
            prompt["height"] = height
            prompt["width"] = width
        app_state_args = getattr(raw_request.app.state, "args", None)
        _check_max_generated_image_size(app_state_args, width, height)

        _update_if_not_none(gen_params, "width", width)
        _update_if_not_none(gen_params, "height", height)

        # 3.3 Add optional parameters ONLY if provided
        _update_if_not_none(gen_params, "num_inference_steps", request.num_inference_steps)
        _update_if_not_none(gen_params, "guidance_scale", request.guidance_scale)
        _update_if_not_none(gen_params, "true_cfg_scale", request.true_cfg_scale)
        # Whitelisted per-request sampling grid (e.g. QwenImage21Pipeline's sigmas).
        _update_if_not_none(gen_params, "sigmas", (request.model_extra or {}).get("sigmas"))
        # Image modality on video pipelines (e.g. LingBot T2I) may need num_frames=1.
        _update_if_not_none(gen_params, "num_frames", (request.model_extra or {}).get("num_frames"))
        if request.seed is not None:
            gen_params.seed = request.seed
        elif gen_params.seed is None:
            gen_params.seed = random.randint(0, MAX_UINT32_SEED)
        _update_if_not_none(gen_params, "generator_device", request.generator_device)
        _update_if_not_none(gen_params, "layers", request.layers)

        request_id = job_context.job_id if job_context is not None else f"img_gen-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)

        logger.debug(f"Generating {request.n} image(s) {size_str}")

        # Generate images using AsyncOmni.
        result = await _generate_with_async_omni(
            engine_client=engine_client,
            gen_params=gen_params,
            stage_configs=stage_configs,
            prompt=prompt,
            request_id=request_id,
            arrival_time=request_timestamp,
            **({"job_context": job_context} if job_context is not None else {}),
        )

        if result is None:
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                detail="No output generated from multi-stage pipeline.",
            )

        # Extract images from result
        images = _extract_images_from_result(result)

        logger.debug(f"Successfully generated {len(images)} image(s)")

        stage_durations = getattr(result, "stage_durations", None)
        peak_memory_mb = getattr(result, "peak_memory_mb", None)
        response_metrics = getattr(result, "metrics", None) if request.return_stage_metrics else None
        return _image_json_response(
            _build_image_generation_response(
                images=images,
                request=request,
                stage_durations=stage_durations,
                peak_memory_mb=peak_memory_mb,
                response_metrics=response_metrics,
            )
        )

    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as e:
        logger.info("Client error during image generation: %s", e)
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e))
    except Exception as e:
        logger.exception(f"Image generation failed: {e}")
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Image generation failed: {str(e)}"
        )


@router.post(
    "/v1/images",
    response_model=None,
    responses={HTTPStatus.OK.value: {"model": ImageJobResponse}},
    dependencies=[Depends(validate_json_request), Depends(_require_single_api_image_store)],
)
async def create_image_job(request: ImageJobRequest, raw_request: Request):
    _, model_name, stage_configs = _validate_image_generation_request(request, raw_request)
    try:
        if request.size is not None:
            width, height = parse_size(request.size)
            _check_max_generated_image_size(getattr(raw_request.app.state, "args", None), width, height)
        _parse_lora_requests(request.lora)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if len(stage_configs) > 1 and getattr(raw_request.app.state, "openai_serving_chat", None) is None:
        raise HTTPException(503, "openai_serving_chat is not initialized for multi-stage image generation.")
    request = request.model_copy(deep=True)
    job = ImageJobResponse(id=f"image-{uuid.uuid4().hex}", model=model_name)
    context = ImageJobContext(job.id)
    detached_request = _media_job_request(raw_request)

    return await submit_image_job(
        job, lambda: _generate_images(request, detached_request, context), raw_request.app.state
    )


def _media_job_request(raw_request: Request) -> Request:
    # Keep app context and arrival time, independently of the submitting connection.
    scope = {**raw_request.scope, "state": dict(raw_request.scope.get("state", {}))}
    return Request(scope)


@router.get("/v1/images", dependencies=[Depends(_require_single_api_image_store)])
async def list_image_jobs(
    after: str | None = None,
    limit: int | None = Query(None, ge=0, le=100),
    order: Literal["asc", "desc"] = "desc",
) -> ImageJobListResponse:
    result = await list_media_jobs("image", after, limit, order)
    return cast(ImageJobListResponse, result)


@router.get("/v1/images/{job_id}", response_model=None, dependencies=[Depends(_require_single_api_image_store)])
async def retrieve_image_job(job_id: str):
    return await retrieve_media_job(job_id, "image")


@router.get("/v1/images/{job_id}/content", dependencies=[Depends(_require_single_api_image_store)])
async def download_image_job(job_id: str) -> Response:
    return await download_media_job(job_id, "image")


@router.delete("/v1/images/{job_id}", dependencies=[Depends(_require_single_api_image_store)])
async def delete_image_job(job_id: str, raw_request: Request) -> ImageJobDeleteResponse:
    engine = raw_request.app.state.engine_client
    result = await delete_media_job(job_id, "image", engine, abort_timeout=ABORT_TIMEOUT_S)
    return cast(ImageJobDeleteResponse, result)


@router.post(
    "/v1/images/edits",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": ImageGenerationResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def edit_images(
    raw_request: Request,
    image: list[UploadFile] | None = File(None),
    image_array: list[UploadFile] | None = File(None, alias="image[]"),
    url: list[str] | None = Form(None),
    url_array: list[str] | None = Form(None, alias="url[]"),
    prompt: str = Form(...),
    model: str | None = Form(None),
    n: int | None = Form(None, ge=1, le=10),
    size: str = Form("auto"),
    response_format: str = Form("b64_json"),
    output_format: str | None = Form("png"),
    background: str | None = Form("auto"),
    output_compression: Annotated[int, Form(ge=0, le=100)] = 100,
    stream: bool = Form(False),
    user: str | None = Form(None),  # unused now
    # vllm-omni extensions for image editing
    mask_image: str | UploadFile | None = None,
    reference_image: str | UploadFile | None = None,
    # vllm-omni extensions for diffusion control
    negative_prompt: str | None = Form(None),
    num_inference_steps: int | None = Form(None, ge=1, le=200),
    guidance_scale: float | None = Form(None, ge=0.0, le=20.0),
    guidance_scale_2: float | None = Form(None, ge=0.0, le=20.0),
    strength: float | None = Form(None),
    true_cfg_scale: float | None = Form(None, ge=0.0, le=20.0),
    seed: int | None = Form(None, ge=_INT64_MIN, le=_INT64_MAX),
    generator_device: str | None = Form(None),
    # vllm-omni extension for per-request LoRA.
    lora: str | None = Form(None),  # Json string
    # vllm-omni extension for layered models (e.g., Qwen-Image-Layered)
    layers: int | None = Form(None),
    resolution: int | None = Form(None),  # See SUPPORTED_LAYERED_RESOLUTIONS
    # /v1/images/edits is always IT2I; only the prompting knobs are exposed.
    bot_task: str | None = Form(None),
    sys_type: str | None = Form(None),
    system_prompt: str | None = Form(None),
    return_stage_metrics: bool | None = Form(None),
) -> ImageGenerationResponse:
    """
    OpenAI-compatible image edit endpoint.
    """

    if "x2i" not in raw_request.app.state.supported_tasks:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value, detail="The model does not support image generation"
        )

    # 1. get engine and model
    request_timestamp = float(getattr(raw_request.state, "request_timestamp", time.time()))
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request, model)
    # 2. get output format & compression
    output_format = _choose_output_format(output_format, background)
    if response_format != "b64_json":
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Only response_format 'b64_json' is supported now.",
        )
    if stream and len(stage_configs) <= 1:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="stream=true is only supported for multi-stage image editing pipelines.",
        )
    try:
        # 2. Build prompt & images params
        cot_output = None
        omni_prompt = OmniTextPrompt(prompt=prompt, modalities=["image"])
        if negative_prompt is not None:
            omni_prompt["negative_prompt"] = negative_prompt
        input_images_list = []
        images = image or image_array
        urls = url or url_array
        if images:
            input_images_list.extend(images)
        if urls:
            input_images_list.extend(urls)
        if not input_images_list:
            raise HTTPException(status_code=422, detail="Field 'image' or 'url' is required")
        # Reject oversized multi-image edit requests before fetching or decoding
        # any inputs. This keeps over-limit URL requests from burning network,
        # CPU, and memory on work that will be rejected anyway.
        max_input_images = _get_max_edit_input_images(raw_request, engine_client)
        if max_input_images is not None and len(input_images_list) > max_input_images:
            detail = (
                "Received multiple input images. Only a single image is supported by this model."
                if max_input_images == 1
                else (
                    f"Received {len(input_images_list)} input images. "
                    f"At most {max_input_images} images are supported by this model."
                )
            )
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=detail,
            )
        # Match the offline path: RGB normalize when the caller opts into
        # Hunyuan-aware behavior. RGBA/P uploads otherwise diverge from offline.
        normalize_edit_images_rgb = bot_task is not None or sys_type is not None
        pil_images = await _load_input_images(input_images_list, normalize_rgb=normalize_edit_images_rgb)
        omni_prompt["multi_modal_data"] = {}
        omni_prompt["multi_modal_data"]["image"] = pil_images

        if mask_image is not None:
            # Mask role is different (alpha channel matters); never normalize.
            loaded = await _load_input_images([mask_image], normalize_rgb=False)
            omni_prompt["multi_modal_data"]["mask_image"] = loaded[0]

        if reference_image is not None:
            loaded = await _load_input_images([reference_image], normalize_rgb=normalize_edit_images_rgb)
            omni_prompt["multi_modal_data"]["reference_image"] = loaded[0]

        if not any(get_stage_type(cfg) == "diffusion" for cfg in stage_configs):
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                detail="No diffusion stage found in multi-stage pipeline.",
            )
        app_state_args = getattr(raw_request.app.state, "args", None)
        lora_dict = _get_lora_from_json_str(lora)
        # 3.2 Validate resolution if provided
        if resolution is not None and resolution not in SUPPORTED_LAYERED_RESOLUTIONS:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"Invalid resolution {resolution}. Supported resolutions: {SUPPORTED_LAYERED_RESOLUTIONS}.",
            )
        # 3.2.1 Validate layers if provided
        try:
            layers = validate_layered_layers(layers)
        except ValueError as e:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=str(e),
            ) from e
        # 3.2.2 Check for conflicting size and resolution parameters
        if resolution is not None and size.lower() != "auto":
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail="Cannot specify both 'resolution' and 'size'. "
                "Use 'resolution' with size='auto', or use 'size' without 'resolution'.",
            )

        # 3.3 Parse and add size if provided
        width, height = None, None
        size_was_auto = size.lower() == "auto"
        if size_was_auto:
            if resolution is None:
                # No resolution specified, use input image size
                width, height = pil_images[0].size
            # else: let pipeline calculate dimensions based on resolution
        else:
            width, height = parse_size(size)

        _check_max_generated_image_size(app_state_args, width, height, resolution)

        size_str = f"{width}x{height}" if width is not None and height is not None else "auto"

        # Keep AR stage target grid in sync with requested output size.
        # GLM-Image consumes target_h/target_w via mm_processor_kwargs.
        if width is not None and height is not None:
            omni_prompt["mm_processor_kwargs"] = {
                "target_h": height,
                "target_w": width,
            }
            # Backward-compatible fallback for processors reading top-level fields.
            omni_prompt["height"] = height
            omni_prompt["width"] = width

        # 4. Generate images
        request_id = f"img_edit-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        logger.debug(f"Generating {n} image(s) {size_str}")

        if len(stage_configs) > 1:
            # Multi-stage pipeline (e.g. GLM-Image AR+Diffusion): route through
            # the chat handler so the AR stage gets correct max_tokens and
            # target_h/w (same path as /v1/images/generations).
            chat_handler = getattr(raw_request.app.state, "openai_serving_chat", None)
            if chat_handler is None:
                raise HTTPException(
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                    detail="openai_serving_chat is not initialized for multi-stage image editing.",
                )

            extra_body: dict[str, Any] = {
                **({"seed": seed} if seed is not None else {}),
                **({"num_outputs_per_prompt": n} if n is not None else {}),
            }
            # size="auto" resolves width/height from input image; forwarding
            # those would override AR-driven `<img_ratio_*>` token selection.
            if not size_was_auto:
                if width is not None:
                    extra_body["width"] = width
                if height is not None:
                    extra_body["height"] = height
            if negative_prompt is not None:
                extra_body["negative_prompt"] = negative_prompt
            if num_inference_steps is not None:
                extra_body["num_inference_steps"] = num_inference_steps
            if guidance_scale is not None:
                extra_body["guidance_scale"] = guidance_scale
            if guidance_scale_2 is not None:
                extra_body["guidance_scale_2"] = guidance_scale_2
            if strength is not None:
                extra_body["strength"] = strength
            if true_cfg_scale is not None:
                extra_body["true_cfg_scale"] = true_cfg_scale
            if layers is not None:
                extra_body["layers"] = layers
            if resolution is not None:
                extra_body["resolution"] = resolution
            if generator_device is not None:
                extra_body["generator_device"] = generator_device
            if lora_dict is not None:
                extra_body["lora"] = lora_dict
            if bot_task is not None:
                extra_body["bot_task"] = bot_task
            if sys_type is not None:
                extra_body["sys_type"] = sys_type
            if system_prompt is not None:
                extra_body["system_prompt"] = system_prompt
            if return_stage_metrics is not None:
                extra_body["return_stage_metrics"] = return_stage_metrics

            prompt_text = omni_prompt.get("prompt", "")
            generation_result = await chat_handler.generate_diffusion_images(
                prompt=prompt_text,
                extra_body=extra_body,
                reference_images=pil_images,
                request_id=request_id,
                arrival_time=request_timestamp,
                stream=stream,
                model=model_name,
                output_format=output_format,
                output_compression=output_compression,
                size=size_str,
                raw_request=raw_request,
            )
            if stream and not isinstance(generation_result, ErrorResponse):
                return StreamingResponse(
                    content=generation_result,
                    media_type="text/event-stream",
                )
            if isinstance(generation_result, ErrorResponse):
                raise HTTPException(
                    status_code=generation_result.error.code if generation_result.error else 400,
                    detail=generation_result.message,
                )
            images, stage_durations, peak_memory_mb, cot_output, response_metrics = generation_result
        else:
            # Single-stage diffusion: use the direct path.
            gen_params = resolve_diffusion_sampling_params(get_default_sampling_params_list(engine_client))
            _update_if_not_none(gen_params, "num_outputs_per_prompt", n)
            apply_lora(lora_dict, gen_params)
            _update_if_not_none(gen_params, "width", width)
            _update_if_not_none(gen_params, "height", height)
            gen_params.width_not_provided = size_was_auto
            gen_params.height_not_provided = size_was_auto

            _update_if_not_none(gen_params, "num_inference_steps", num_inference_steps)
            _update_if_not_none(gen_params, "guidance_scale", guidance_scale)
            _update_if_not_none(gen_params, "guidance_scale_2", guidance_scale_2)
            _update_if_not_none(gen_params, "strength", strength)
            _update_if_not_none(gen_params, "true_cfg_scale", true_cfg_scale)
            if seed is not None:
                gen_params.seed = seed
            elif gen_params.seed is None:
                gen_params.seed = random.randint(0, MAX_UINT32_SEED)
            _update_if_not_none(gen_params, "generator_device", generator_device)
            _update_if_not_none(gen_params, "layers", layers)
            _update_if_not_none(gen_params, "resolution", resolution)

            extra_args = dict(getattr(gen_params, "extra_args", {}) or {})
            edit_extra_args = _build_hunyuan_edit_extra_args(
                bot_task=bot_task,
                sys_type=sys_type,
                system_prompt=system_prompt,
            )
            extra_args.update(edit_extra_args)
            if extra_args:
                gen_params.extra_args = extra_args

            result = await _generate_with_async_omni(
                engine_client=engine_client,
                gen_params=gen_params,
                stage_configs=stage_configs,
                prompt=omni_prompt,
                request_id=request_id,
            )
            images = _extract_images_from_result(result)
            stage_durations = getattr(result, "stage_durations", None)
            peak_memory_mb = getattr(result, "peak_memory_mb", None)
            response_metrics = getattr(result, "metrics", None) if return_stage_metrics else None

        if images is None:
            images = []
        logger.debug(f"Successfully generated {len(images)} image(s)")

        # Encode images to base64
        image_data = [
            ImageData(
                b64_json=encode_image_base64_with_compression(
                    img, format=output_format, output_compression=output_compression
                ),
                revised_prompt=None,
            )
            for img in images
        ]

        return _image_json_response(
            ImageGenerationResponse(
                created=int(time.time()),
                data=image_data,
                output_format=output_format,
                size=_generated_size_str(images, size_str),
                cot_output=cot_output,
                metrics=_build_image_response_metrics(
                    response_metrics=response_metrics,
                    stage_durations=stage_durations,
                    peak_memory_mb=peak_memory_mb,
                ),
            )
        )

    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as e:
        logger.info("Client error during image edit: %s", e)
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e))
    except Exception as e:
        logger.exception(f"Image edit failed: {e}")
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Image edit failed: {str(e)}")


@router.post(
    "/v1/images/segmentations",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": ImageSegmentationResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def segment_image(
    raw_request: Request,
    image: UploadFile | None = File(None),
    prompt: str = Form(""),
    boxes: str | None = Form(None),  # JSON [[x0, y0, x1, y1], ...] in pixels
    box_labels: str | None = Form(None),  # JSON [1 | 0, ...]: positive or negative exemplar
    score_threshold: Annotated[float | None, Form(ge=0, le=1)] = None,
    mask_threshold: Annotated[float | None, Form(ge=0, le=1)] = None,
    mask_format: SegmentationMaskFormat = Form(SegmentationMaskFormat.PNG),
    model: str | None = Form(None),
) -> ImageSegmentationResponse:
    """Segment every instance of a text and/or exemplar-box concept in one image."""
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request, model)
    if not _supports_segmentation(raw_request, engine_client):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model '{model_name}' does not support image segmentation.",
        )
    if image is None:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Upload the input 'image'.")
    box_list = _parse_json_list_form(boxes, "boxes")
    label_list = _parse_json_list_form(box_labels, "box_labels")
    if not prompt.strip() and not box_list:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value, detail="Provide a text 'prompt', exemplar 'boxes', or both."
        )
    try:
        request_id = f"img_seg-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        pil_image = await _load_uploaded_image(image)
        omni_prompt = OmniTextPrompt(prompt=prompt.strip(), multi_modal_data={"image": pil_image})
        extra_args: dict[str, Any] = {}
        for key, value in (
            ("boxes", box_list),
            ("box_labels", label_list),
            ("score_threshold", score_threshold),
            ("mask_threshold", mask_threshold),
        ):
            if value is not None:
                extra_args[key] = value
        result = await _generate_with_async_omni(
            engine_client=engine_client,
            gen_params=OmniDiffusionSamplingParams(extra_args=extra_args),
            stage_configs=stage_configs,
            prompt=omni_prompt,
            request_id=request_id,
        )
        width, height = pil_image.size
        return ImageSegmentationResponse(
            created=int(time.time()),
            model=model_name,
            width=width,
            height=height,
            mask_format=mask_format,
            data=_extract_segmentation_instances(result, mask_format),
        )
    except Exception as exc:
        return _media_analysis_error(raw_request, exc, "Image segmentation")
