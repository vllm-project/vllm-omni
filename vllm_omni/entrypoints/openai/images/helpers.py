# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Image endpoint helpers peeled from ``api_server.py``.

PUT HERE:
  - ``/v1/images*`` request/engine helpers: limits, input loading, edit extras,
    result extraction/normalization, and other route-adjacent logic that used
    to live in ``api_server.py``.
  - May import ``image_api_utils`` for encode/validate (helpers → utils OK).

DO NOT PUT HERE:
  - Shared encode/size/layered validation — keep those in ``image_api_utils``.

LONGEVITY:
  - This package ``helpers.py`` is the **longer home** for image endpoint
    logic through the helper (P0.2) + router (P0.3) stages.
  - The later P1.2 image modality PR (#5227) may further split this file (e.g.
    validation / editing / responses) and absorb ``image_api_utils`` into
    this package; until then keep growing here, not in root utils.

See ``images/README.md`` (utils vs helpers, no overlap).
"""

import asyncio
import io
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from http import HTTPStatus
from numbers import Integral
from typing import Any

import numpy as np
import pybase64 as base64
from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image
from vllm.logger import init_logger
from vllm.multimodal.image import open_image

from vllm_omni.diffusion.shm_ring import release_shm_ring_array
from vllm_omni.entrypoints.openai.app_state import _get_diffusion_od_config
from vllm_omni.entrypoints.openai.image_api_utils import _png_compress_level, _png_pool
from vllm_omni.entrypoints.openai.images.streaming_png import (
    as_contiguous_hwc_uint8,
    async_iter_png_b64_chunks,
    is_uncompressed_png_eligible,
    png_b64_encoded_size,
)
from vllm_omni.entrypoints.openai.media_input import (
    MAX_IMAGE_INPUT_BYTES,
    decode_base64_media,
    download_media_bytes,
)
from vllm_omni.entrypoints.openai.protocol.images import (
    ImageData,
    ImageGenerationResponse,
    ImageSegmentationInstance,
    ResponseFormat,
    SegmentationMaskFormat,
    SegmentationRLE,
)

logger = init_logger(__name__)


def _get_max_edit_input_images(raw_request: Request, engine_client: Any) -> int | None:
    od_config = _get_diffusion_od_config(raw_request, engine_client)
    if od_config is None:
        # Preserve the existing compatibility behavior when the diffusion
        # config is not exposed on the serving surface.
        return None

    supports_multimodal_inputs = getattr(od_config, "supports_multimodal_inputs", None)
    if not isinstance(supports_multimodal_inputs, bool):
        # Older serving surfaces and mocked engines may expose a placeholder
        # object instead of a real diffusion config. Treat that as "unknown"
        # so existing single-image flows keep working.
        return None

    if not supports_multimodal_inputs:
        return 1

    max_input_images = getattr(od_config, "max_multimodal_image_inputs", None)
    if max_input_images is None:
        return None
    if isinstance(max_input_images, bool) or not isinstance(max_input_images, Integral):
        return None
    if max_input_images < 1:
        return None
    return int(max_input_images)


def _check_max_generated_image_size(
    app_state_args: Any,
    width: int | None,
    height: int | None,
    resolution: int | None = None,
) -> None:
    """Raise 400 if the requested image size exceeds --max-generated-image-size."""
    max_generated_image_size = getattr(app_state_args, "max_generated_image_size", None)
    # Check max_generated_image_size
    if max_generated_image_size is None:
        return
    if width is not None and height is not None:
        if width * height > max_generated_image_size:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"Requested image size {width}x{height} exceeds the maximum allowed "
                f"size of {max_generated_image_size} pixels. You can reduce the requested size "
                f"or increase the server's --max-generated-image-size limit.",
            )
    elif resolution is not None:
        # When resolution is set, the output size is resolution * resolution
        if resolution * resolution > max_generated_image_size:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"Requested resolution {resolution} (max {resolution}x{resolution} pixels) "
                f"exceeds the maximum allowed size of {max_generated_image_size} pixels. "
                f"You can reduce the requested size or increase the server's --max-generated-image-size limit.",
            )


def _build_hunyuan_edit_extra_args(
    *,
    bot_task: str | None,
    sys_type: str | None,
    system_prompt: str | None,
) -> dict[str, Any]:
    """Map Hunyuan /v1/images/edits form fields to DiT ``extra_args``."""
    extra_args: dict[str, Any] = {}
    effective_use_system_prompt = sys_type
    if effective_use_system_prompt is None and bot_task is not None:
        from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import resolve_sys_type

        effective_use_system_prompt = resolve_sys_type(bot_task)
    if effective_use_system_prompt is not None:
        extra_args["use_system_prompt"] = effective_use_system_prompt
    if system_prompt is not None:
        extra_args["system_prompt"] = system_prompt
    if bot_task is not None:
        extra_args["bot_task"] = bot_task
    return extra_args


def _update_if_not_none(object: Any, key: str, val: Any) -> None:
    if val is not None:
        setattr(object, key, val)


def _normalize_image(image: Any, *, allow_uint8_array: bool = False) -> Any:
    """Normalize a single image output to a PIL Image (or zero-copy uint8 HWC array when opted in)."""
    if isinstance(image, Image.Image):
        return image
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Unsupported image type: {type(image)}")
    if not np.issubdtype(image.dtype, np.integer) and not np.issubdtype(image.dtype, np.floating):
        raise ValueError(f"Unsupported dtype: {image.dtype}")
    while image.ndim > 3:
        image = image[0]
    if image.dtype == np.uint8:
        if allow_uint8_array and is_uncompressed_png_eligible(image):
            return image
        src = image[:, :, 0] if image.ndim == 3 and image.shape[2] == 1 else image
        try:
            return Image.fromarray(src).copy()
        finally:
            release_shm_ring_array(image)
    if image.min() < 0:
        if image.min() < -1.01 or image.max() > 1.01:
            logger.warning(
                f"Image float range [{image.min():.2f}, {image.max():.2f}] outside expected [-1, 1]. "
                f"Clipping to [-1, 1] before normalization."
            )
        image = np.clip(image, -1.0, 1.0) * 0.5 + 0.5
    elif image.max() > 1.01:
        logger.warning(
            f"Image float range [{image.min():.2f}, {image.max():.2f}] outside expected [0, 1]. "
            f"Clipping to [0, 1] before normalization."
        )
    image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    return Image.fromarray(image)


def _ensure_pil_images(images: list[Any]) -> list[Image.Image]:
    try:
        return [_normalize_image(img) for img in images]
    except BaseException:
        for img in images:
            release_shm_ring_array(img)
        raise


def _extract_images_from_result(result: Any, *, allow_uint8_array: bool = False) -> list[Any]:
    images = []
    if hasattr(result, "images") and result.images:
        images = result.images
    # Handle when generate more than one image
    if images and isinstance(images[0], np.ndarray) and images[0].shape[0] > 1 and images[0].ndim == 5:
        # Unwrap batch: (N, T, H, W, C) -> [img1, img2, ...]
        images = list(images[0])
    # Flatten nested lists (e.g., from layered models like Qwen-Image-Layered).
    # Note: This only flattens one level deep. Deeper nesting is not supported.
    flattened = []
    for img in images:
        if isinstance(img, list):
            flattened.extend(img)
        else:
            flattened.append(img)
    try:
        return [_normalize_image(img, allow_uint8_array=allow_uint8_array) for img in flattened]
    except BaseException:
        for img in flattened:
            release_shm_ring_array(img)
        raise


def _generated_size_str(images: list[Any], fallback: str | None) -> str | None:
    """``"WxH"`` of the first generated image, or ``fallback`` when it is unknown."""
    if not images:
        return fallback
    first = images[0]
    if isinstance(first, np.ndarray) and first.ndim in (2, 3):
        return f"{int(first.shape[1])}x{int(first.shape[0])}"
    size = getattr(first, "size", None)
    if isinstance(size, tuple) and len(size) == 2 and all(isinstance(value, Integral) for value in size):
        return f"{size[0]}x{size[1]}"
    return fallback


def build_image_generation_json_parts(
    *,
    num_images: int,
    created: int,
    output_format: str | None = None,
    size: str | None = None,
    cot_output: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> list[bytes]:
    """Split ``ImageGenerationResponse`` JSON around ``b64_json`` slots."""
    token = uuid.uuid4().hex
    sentinels = [f"__VLLM_OMNI_B64_{token}_{idx}__" for idx in range(num_images)]
    response_kwargs: dict[str, Any] = {
        "created": created,
        "data": [ImageData(b64_json=sentinel, revised_prompt=None) for sentinel in sentinels],
        "output_format": output_format,
        "cot_output": cot_output,
        "metrics": metrics,
    }
    if size is not None:
        response_kwargs["size"] = size
    serialized = json.dumps(
        ImageGenerationResponse(**response_kwargs).model_dump(mode="json"),
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    parts: list[bytes] = []
    remainder = serialized
    for sentinel in sentinels:
        head, remainder = remainder.split(sentinel.encode("ascii"), 1)
        parts.append(head)
    parts.append(remainder)
    return parts


def _is_streaming_png_eligible(image: Any) -> bool:
    return not (isinstance(image, Image.Image) and image.info) and is_uncompressed_png_eligible(image)


class _RingReleasingStreamingResponse(StreamingResponse):
    def __init__(self, content: Any, orig_images: list[Any], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._orig_images = orig_images

    async def _cleanup(self) -> None:
        aclose = getattr(self.body_iterator, "aclose", None)
        try:
            if callable(aclose):
                task = asyncio.ensure_future(aclose())
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except BaseException:
                        pass
                task.result()
        finally:
            for orig in self._orig_images:
                release_shm_ring_array(orig)

    async def stream_response(self, send: Any) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self._cleanup()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._cleanup()


def try_build_streaming_png_response(
    *,
    images: list[Any],
    output_format: str,
    output_compression: int,
    response_format: ResponseFormat | str,
    created: int,
    size: str | None = None,
    cot_output: str | None = None,
    metrics: dict[str, Any] | None = None,
    use_native: bool | None = None,
) -> StreamingResponse | None:
    """Build a chunked ``StreamingResponse`` for uncompressed PNG ``b64_json``, or ``None`` if ineligible."""
    if (
        not images
        or str(getattr(response_format, "value", response_format)).lower() != ResponseFormat.B64_JSON.value
        or output_format.lower() != "png"
        or _png_compress_level(output_compression) != 0
        or not all(_is_streaming_png_eligible(img) for img in images)
    ):
        return None

    try:
        prepared = [(*as_contiguous_hwc_uint8(img), img) for img in images]
        json_parts = build_image_generation_json_parts(
            num_images=len(prepared),
            created=created,
            output_format=output_format,
            size=size,
            cot_output=cot_output,
            metrics=metrics,
        )
        total_bytes = sum(len(part) for part in json_parts) + sum(
            png_b64_encoded_size(w, h, c) for _, h, w, c, _ in prepared
        )
        pool = _png_pool()
    except BaseException:
        for img in images:
            release_shm_ring_array(img)
        raise

    async def _stream_body() -> AsyncIterator[bytes | memoryview]:
        try:
            for idx, (arr, _h, _w, _c, orig) in enumerate(prepared):
                suffix = json_parts[idx + 1] if idx == len(prepared) - 1 else b""
                try:
                    async with aclosing(
                        async_iter_png_b64_chunks(
                            arr,
                            prefix=json_parts[idx],
                            suffix=suffix,
                            use_native=use_native,
                            pool=pool,
                            copy_chunks=True,
                        )
                    ) as chunks:
                        async for chunk in chunks:
                            yield chunk
                finally:
                    release_shm_ring_array(orig)
        finally:
            for _arr, _h, _w, _c, orig in prepared:
                release_shm_ring_array(orig)

    return _RingReleasingStreamingResponse(
        _stream_body(),
        [orig for _, _, _, _, orig in prepared],
        media_type="application/json",
        headers={"Content-Length": str(total_bytes)},
    )


async def _load_input_images(
    inputs: list[str],
    *,
    normalize_rgb: bool = True,
) -> list[Image.Image]:
    """
    convert to PIL.Image.Image list
    """
    if isinstance(inputs, str):
        inputs = [inputs]

    images: list[Image.Image] = []

    for inp in inputs:
        # 1. URL + base64
        if isinstance(inp, str) and inp.startswith("data:image"):
            try:
                _, b64_data = inp.split(",", 1)
                image_bytes = decode_base64_media(
                    b64_data,
                    max_bytes=MAX_IMAGE_INPUT_BYTES,
                    source="image edit input",
                )
                img = open_image(io.BytesIO(image_bytes))
                images.append(img)
            except Exception as e:
                raise ValueError(f"Invalid base64 image: {e}")

        # 2. URL
        elif isinstance(inp, str) and inp.startswith("http"):
            try:
                image_bytes = await download_media_bytes(
                    inp,
                    max_bytes=MAX_IMAGE_INPUT_BYTES,
                    source="image edit input",
                )
                img = open_image(io.BytesIO(image_bytes))
                images.append(img)
            except Exception as e:
                raise ValueError(f"Failed to download image from URL {inp}: {e}") from e

        # 3. UploadFile
        elif hasattr(inp, "file"):
            try:
                img_data = await inp.read()
                img = open_image(io.BytesIO(img_data))
                images.append(img)
            except Exception as e:
                raise ValueError(f"Failed to open uploaded file: {e}")

        else:
            raise ValueError(f"Unsupported input: {inp}")

    if not images:
        raise ValueError("No valid input images found")

    if not normalize_rgb:
        return images

    # Match the offline HunyuanImage3 image-edit example path, which eagerly
    # normalizes input files with ``open_image(...).convert("RGB")`` before
    # they reach the AR stage. Keeping uploads as RGBA/P PIL objects makes
    # online IT2I observe a different visual input than offline (for example
    # transparent-logo uploads alpha-composited over white instead of black),
    # which is enough for HunyuanImage3 AR recaption to diverge before DiT
    # sees the request -- root cause of the "online 3 magnets vs offline 1
    # magnet" systematic semantic mismatch.
    return [img.convert("RGB") for img in images]


def _choose_output_format(output_format: str | None, background: str | None) -> str:
    # Normalize and choose extension
    fmt = (output_format or "").lower()
    if fmt in {"jpg", "png", "webp", "jpeg"}:
        return fmt
    # If transparency requested, prefer png
    if (background or "auto").lower() == "transparent":
        return "png"
    # Default
    return "jpeg"


def _supports_segmentation(raw_request: Request, engine_client: Any) -> bool:
    """Whether the served diffusion model declares ``/v1/images/segmentations`` support."""
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

    od_config = _get_diffusion_od_config(raw_request, engine_client)
    model_class_name = getattr(od_config, "model_class_name", None)
    return isinstance(model_class_name, str) and get_diffusion_model_metadata(model_class_name).supports_segmentation


def _parse_json_list_form(value: str | None, field: str) -> list[Any] | None:
    """Decode a JSON-array multipart form field, or ``None`` when absent."""
    if value is None or not value.strip():
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=f"'{field}' must be a JSON array") from exc
    if not isinstance(parsed, list):
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=f"'{field}' must be a JSON array")
    return parsed


async def _load_uploaded_image(upload: UploadFile) -> Image.Image:
    """Decode one uploaded image as RGB. Unlike ``_load_input_images`` it never fetches a URL."""
    try:
        return open_image(io.BytesIO(await upload.read())).convert("RGB")
    except Exception as e:
        raise ValueError(f"Failed to open uploaded file: {e}") from e


def _coco_rle(mask: np.ndarray) -> SegmentationRLE:
    """COCO uncompressed RLE: column-major runs, the first counting background pixels."""
    height, width = mask.shape
    flat = mask.flatten(order="F").astype(np.uint8)
    boundaries = np.concatenate([[0], np.flatnonzero(np.diff(flat)) + 1, [flat.size]])
    counts = np.diff(boundaries).tolist()
    if flat.size and flat[0]:
        counts.insert(0, 0)
    return SegmentationRLE(size=[height, width], counts=counts)


def _png_mask(mask: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _extract_segmentation_instances(
    result: Any, mask_format: SegmentationMaskFormat
) -> list[ImageSegmentationInstance]:
    """Decode the pipeline's bit-packed ``segmentation`` payload into response instances."""
    multimodal_output = getattr(result, "multimodal_output", None)
    payload = multimodal_output.get("segmentation") if isinstance(multimodal_output, dict) else None
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
            detail="The served model returned no segmentation output.",
        )
    count, height, width = (int(value) for value in np.asarray(payload["mask_shape"]).tolist())
    # An explicit row width keeps a zero-instance payload decodable; ``-1`` cannot be inferred from 0 elements.
    packed = np.asarray(payload["masks"], dtype=np.uint8).reshape(count, (height * width + 7) // 8)
    masks = np.unpackbits(packed, axis=1, count=height * width).reshape(count, height, width).astype(bool)
    boxes = np.asarray(payload["boxes"], dtype=np.float32).reshape(count, 4)
    scores = np.asarray(payload["scores"], dtype=np.float32).reshape(count)
    encode = _png_mask if mask_format == SegmentationMaskFormat.PNG else _coco_rle
    return [
        ImageSegmentationInstance(score=float(scores[index]), box=boxes[index].tolist(), mask=encode(masks[index]))
        for index in np.argsort(-scores, kind="stable")
    ]
