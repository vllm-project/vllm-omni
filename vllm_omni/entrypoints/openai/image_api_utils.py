# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Shared media utilities for OpenAI-compatible image APIs.

PUT HERE:
  - Pure media helpers with no FastAPI Request / app-state / job semantics:
    size parsing, image encode/base64, layered-layer validation.

DO NOT PUT HERE:
  - ``/v1/images*`` request/engine/job helpers — those go in ``images.helpers``.

LONGEVITY:
  - This root utils file is a **temporary shared home**.
  - TODO(#5227, P1.2): tidy up / absorb into the images family (e.g. ``images/media.py``
    or equivalent) in the P1.2 image modality PR; do not treat this file as the
    long-term owner.
  - ``images.helpers`` is the longer home for endpoint-specific logic through
    P0.2/P0.3 until P1.2 further splits it.

See ``openai/README.md`` and ``images/README.md`` (utils vs helpers, no overlap).
"""

import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import PIL.Image
import pybase64 as base64

from vllm_omni.entrypoints.openai.images.streaming_png import (
    UNCOMPRESSED_PNG_MODES as _UNCOMPRESSED_PNG_MODES,
)
from vllm_omni.entrypoints.openai.images.streaming_png import (
    encode_png_b64_fast,
    encode_png_uncompressed_fast,
)

SUPPORTED_LAYERED_RESOLUTIONS = (640, 1024)
SUPPORTED_LAYERED_LAYERS_RANGE = range(2, 11)


def parse_size(size_str: str) -> tuple[int, int]:
    """Parse size string to width and height tuple.

    Args:
        size_str: Size in format "WIDTHxHEIGHT" (e.g., "1024x1024")

    Returns:
        Tuple of (width, height)

    Raises:
        ValueError: If size format is invalid
    """
    if not size_str or not isinstance(size_str, str):
        raise ValueError(
            f"Size must be a non-empty string in format 'WIDTHxHEIGHT' (e.g., '1024x1024'), got: {size_str}"
        )

    parts = size_str.split("x")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid size format: '{size_str}'. Expected format: 'WIDTHxHEIGHT' (e.g., '1024x1024'). "
            f"Did you mean to use 'x' as separator?"
        )

    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError:
        raise ValueError(f"Invalid size format: '{size_str}'. Width and height must be integers.")

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid size: {width}x{height}. Width and height must be positive integers.")

    return width, height


def _png_compress_level(output_compression: int) -> int:
    return max(0, min(9, 9 - output_compression // 11))


def encode_image_base64(image: PIL.Image.Image, *, output_compression: int | None = None) -> str:
    """Encode a generated image as a base64 PNG for a Chat response."""
    compress_level = _png_compress_level(output_compression) if output_compression is not None else None
    if compress_level == 0 and image.mode in _UNCOMPRESSED_PNG_MODES and not image.info:
        return encode_png_b64_fast(image, pool=_png_pool())

    # Pillow handles palette images and ancillary chunks such as tRNS and iCCP.
    save_kwargs = {} if compress_level is None else {"compress_level": compress_level}
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", **save_kwargs)
        return base64.b64encode(buffer.getbuffer()).decode("utf-8")


def prepare_image_for_output_format(image: PIL.Image.Image, format: str) -> PIL.Image.Image:
    fmt = format.lower()
    if fmt not in {"jpg", "jpeg"}:
        return image

    if image.mode == "RGB":
        return image

    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        alpha_image = image.convert("RGBA")
        flattened = PIL.Image.new("RGB", alpha_image.size, (255, 255, 255))
        flattened.paste(alpha_image, mask=alpha_image.getchannel("A"))
        return flattened

    return image.convert("RGB")


def encode_image_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> bytes | memoryview:
    """Encode a PIL image in the requested format with compression from 0 to 100."""
    fmt = format.lower()
    image = prepare_image_for_output_format(image, fmt)
    pil_format = "jpeg" if fmt == "jpg" else fmt
    save_kwargs = {}
    if fmt in ("jpg", "jpeg", "webp"):
        save_kwargs["quality"] = output_compression
    elif fmt == "png":
        save_kwargs["compress_level"] = _png_compress_level(output_compression)

    if save_kwargs.get("compress_level") == 0 and image.mode in _UNCOMPRESSED_PNG_MODES and not image.info:
        return encode_png_uncompressed(image)
    with io.BytesIO() as buffer:
        image.save(buffer, format=pil_format, **save_kwargs)
        return buffer.getvalue()


def encode_image_base64_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> str:
    """Encode a PIL image as base64 with the requested format and compression."""
    fmt = format.lower()
    if (
        fmt == "png"
        and _png_compress_level(output_compression) == 0
        and image.mode in _UNCOMPRESSED_PNG_MODES
        and not image.info
    ):
        return encode_png_b64_fast(image, pool=_png_pool())
    return base64.b64encode(encode_image_with_compression(image, fmt, output_compression)).decode("utf-8")


_PNG_THREADS = 8
_PNG_POOL_LOCK = threading.Lock()
_PNG_POOL: ThreadPoolExecutor | None = None


def _png_pool() -> ThreadPoolExecutor:
    global _PNG_POOL
    if _PNG_POOL is None:
        with _PNG_POOL_LOCK:
            if _PNG_POOL is None:
                _PNG_POOL = ThreadPoolExecutor(max_workers=_PNG_THREADS, thread_name_prefix="png-encode")
    return _PNG_POOL


def _drop_png_pool_after_fork() -> None:
    global _PNG_POOL, _PNG_POOL_LOCK
    _PNG_POOL = None
    _PNG_POOL_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_png_pool_after_fork)


def encode_png_uncompressed(image: PIL.Image.Image) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image as an uncompressed (zlib level 0) PNG."""
    return encode_png_uncompressed_fast(image, pool=_png_pool())


def validate_layered_layers(layers: int | None) -> int | None:
    """Validate the Qwen-Image-Layered ``layers`` parameter."""
    if layers is None:
        return None
    if layers not in SUPPORTED_LAYERED_LAYERS_RANGE:
        raise ValueError(
            f"Invalid layers value {layers}. layers must be between "
            f"{SUPPORTED_LAYERED_LAYERS_RANGE.start} and "
            f"{SUPPORTED_LAYERED_LAYERS_RANGE.stop - 1} inclusive."
        )
    return layers
