# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Shared media utilities for OpenAI-compatible video APIs.

PUT HERE:
  - Shared media backends reused by generation and streaming serving:
    decode/encode of image/video/audio references and frames, streaming
    encoders, frame/audio coercion. No FastAPI Request / job-store orchestration.

DO NOT PUT HERE:
  - ``/v1/videos*`` multipart form parsing, upload limits, job runners,
    cleanup, or response factories — those go in ``video.generation.helpers``.

LONGEVITY:
  - This root utils file is a **temporary shared home**.
  - TODO(#5227, P1.3): tidy up / move into the video family (e.g.
    ``video/generation/media.py``) in the P1.3 video modality PR; do not treat this
    file as the long-term owner.
  - ``video.generation.helpers`` is the longer home for ``/v1/videos*``
    endpoint logic through P0.2/P0.3 until P1.3 further splits it.

See ``openai/README.md`` and ``video/README.md`` (utils vs helpers, no overlap).
"""

from __future__ import annotations

import os
import tempfile
import threading
from collections import deque
from collections.abc import Generator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

import httpx
import numpy as np
import pybase64 as base64
import torch
from PIL import Image, UnidentifiedImageError
from vllm import envs
from vllm.logger import init_logger
from vllm.multimodal.image import open_image
from vllm.multimodal.video import (
    VIDEO_LOADER_REGISTRY,
    VideoBackend,
    VideoSourceMetadata,
    VideoTargetMetadata,
)

from vllm_omni.entrypoints.openai.errors import InvalidInputReferenceError
from vllm_omni.entrypoints.openai.media_input import (
    MAX_AUDIO_INPUT_BYTES,
    MAX_IMAGE_INPUT_BYTES,
    MAX_VIDEO_INPUT_BYTES,
    decode_base64_media,
    download_media_bytes,
)
from vllm_omni.entrypoints.openai.protocol.videos import (
    FileImageReference,
    FileVideoReference,
    ImageReference,
    UrlImageReference,
    UrlVideoReference,
    VideoReference,
)

if TYPE_CHECKING:
    import av


logger = init_logger(__name__)


DEFAULT_AUDIO_SAMPLE_RATE = 24_000
VIDEO_OUTPUT_REQUEST_OVERRIDE_KEYS = frozenset({"video_codec", "video_codec_options", "output_format"})
VIDEO_OUTPUT_DEPLOYMENT_ONLY_KEYS = frozenset({"transport_mode", "shared_memory_ttl_seconds"})
VIDEO_OUTPUT_EXTRA_PARAM_KEYS = VIDEO_OUTPUT_REQUEST_OVERRIDE_KEYS | VIDEO_OUTPUT_DEPLOYMENT_ONLY_KEYS


VideoInput: TypeAlias = torch.Tensor | np.ndarray | list[torch.Tensor | np.ndarray | Image.Image]
AudioSample = int | float
AudioInput: TypeAlias = torch.Tensor | np.ndarray | list[AudioSample] | list[list[AudioSample]]


def validate_control_media_file(
    path: str,
    *,
    allow_image: bool = False,
    max_duration: float = 15.0,
    max_frames: int = 3600,
) -> None:
    """Validate uploaded conditioning media without retaining decoded frames.

    A static mask can be an image. Video inputs must contain a non-empty,
    fixed-size video stream. Audio streams are not used for conditioning.
    Inspect only the usable prefix, with a frame cap for missing/broken
    timestamps. Long clips remain valid: the model trims to output duration.
    """
    import av

    try:
        if allow_image:
            try:
                with Image.open(path) as image:
                    _validate_image_pixel_limit(image)
                    image.verify()
                return
            except UnidentifiedImageError:
                pass
        with av.open(path) as container:
            if not container.streams.video:
                raise ValueError("no video stream")
            shape = None
            first_time = None
            for index, frame in enumerate(container.decode(video=0)):
                timestamp = frame.time
                if first_time is None and timestamp is not None:
                    first_time = timestamp
                if shape is not None and (
                    index >= max_frames
                    or (timestamp is not None and first_time is not None and timestamp - first_time >= max_duration)
                ):
                    break
                current_shape = (frame.width, frame.height)
                if shape is not None and current_shape != shape:
                    raise ValueError("video frame dimensions must be consistent")
                shape = current_shape
                max_pixels = envs.VLLM_MAX_IMAGE_PIXELS
                if max_pixels > 0 and frame.width * frame.height > max_pixels:
                    raise ValueError("video frame exceeds the decoder pixel limit")
            if shape is None:
                raise ValueError("no decodable video frames")
    except (av.error.FFmpegError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidInputReferenceError(f"Invalid conditioning media: {exc}") from exc


def without_video_output_overrides(extra_params: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in extra_params.items() if key not in VIDEO_OUTPUT_EXTRA_PARAM_KEYS}


class VideoFrames(list[Image.Image]):
    """Decoded video frames plus source metadata."""

    def __init__(
        self,
        frames: list[Image.Image] | None = None,
        *,
        fps: float | None = None,
        source_path: str | None = None,
    ) -> None:
        super().__init__(frames or [])
        self.fps = fps
        self.frame_rate = fps
        self.source_path = source_path


class _ImagePixelLimitError(InvalidInputReferenceError):
    """An image exceeded a configured or decoder-enforced pixel limit."""


def _validate_image_pixel_limit(image: Image.Image) -> None:
    width, height = image.size
    max_pixels = envs.VLLM_MAX_IMAGE_PIXELS
    if max_pixels > 0 and width * height > max_pixels:
        raise _ImagePixelLimitError(
            f"Image dimensions {width}x{height} ({width * height} pixels) exceed "
            f"the maximum of {max_pixels} pixels. Set "
            f"VLLM_MAX_IMAGE_PIXELS to increase this limit."
        )


def positive_float(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "item") and not isinstance(value, (bytes, str)):
        value = value.item()
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result <= 0:
        return None
    return result


def _decode_image_bytes(image_bytes: bytes, *, source: str) -> Image.Image:
    try:
        with open_image(BytesIO(image_bytes)) as image:
            _validate_image_pixel_limit(image)
            return image.convert("RGB")
    except _ImagePixelLimitError:
        raise
    except Image.DecompressionBombError as exc:
        raise _ImagePixelLimitError(f"Invalid {source}: image exceeds the decoder pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidInputReferenceError(f"Invalid {source}: provided content is not a valid image.") from exc


@VIDEO_LOADER_REGISTRY.register("omni")
class OmniVideoBackend(VideoBackend):
    """Video backend that selects sequential first-N or last-N frames."""

    @classmethod
    def compute_frames_index_to_sample(
        cls,
        source: VideoSourceMetadata,
        target: VideoTargetMetadata,
        *,
        keep: Literal["first", "last"] = "first",
        **kwargs,
    ) -> list[int]:
        num_frames_to_sample = source.total_frames_num
        if target.num_frames > 0:
            num_frames_to_sample = min(num_frames_to_sample, target.num_frames)
        num_frames_to_sample = max(1, num_frames_to_sample)
        if num_frames_to_sample >= source.total_frames_num:
            return list(range(source.total_frames_num))
        if keep == "last":
            return list(range(source.total_frames_num - num_frames_to_sample, source.total_frames_num))
        return list(range(num_frames_to_sample))


def _decode_video_bytes(
    video_bytes: bytes,
    *,
    source: str,
    max_frames: int | None = None,
    keep: Literal["first", "last"] = "first",
    source_path: str | None = None,
) -> VideoFrames:
    if keep not in {"first", "last"}:
        raise InvalidInputReferenceError(f"Invalid {source}: video frame selection must be 'first' or 'last'.")
    if max_frames is not None and max_frames <= 0:
        raise InvalidInputReferenceError(f"Invalid {source}: max video frames must be positive.")

    loader = VIDEO_LOADER_REGISTRY.load("omni")
    num_frames = max_frames if max_frames is not None else -1
    try:
        frames_array, metadata = loader.load_bytes(
            video_bytes,
            num_frames=num_frames,
            # vLLM 0.29 removed the "pyav" decoder backend; "opencv" is
            # upstream's default and the remaining CPU-only option.
            backend="opencv",
            keep=keep,
        )
    except Exception as exc:
        raise InvalidInputReferenceError(f"Invalid {source}: provided content is not a valid video.") from exc

    fps: float | None = positive_float(metadata.get("fps"))

    frames = [Image.fromarray(f, "RGB") for f in frames_array]
    if not frames:
        raise InvalidInputReferenceError(f"Invalid {source}: provided content is not a valid video.")
    return VideoFrames(frames, fps=fps, source_path=source_path)


def _decode_media_bytes(
    media_bytes: bytes,
    *,
    source: str,
    max_video_frames: int | None = None,
    video_keep: Literal["first", "last"] = "first",
) -> Image.Image | VideoFrames:
    try:
        return _decode_image_bytes(media_bytes, source=source)
    except _ImagePixelLimitError:
        raise
    except InvalidInputReferenceError:
        try:
            return _decode_video_bytes(
                media_bytes,
                source=source,
                max_frames=max_video_frames,
                keep=video_keep,
            )
        except InvalidInputReferenceError as video_exc:
            raise InvalidInputReferenceError(
                f"Invalid {source}: provided content is not a valid image or video."
            ) from video_exc


def _decode_base64_image(input_reference: str, *, source: str) -> Image.Image:
    if input_reference:
        if input_reference.startswith("data:image"):
            _, b64_data = input_reference.split(",", 1)
        else:
            b64_data = input_reference

        image_bytes = decode_base64_media(b64_data, max_bytes=MAX_IMAGE_INPUT_BYTES, source=source)
        return _decode_image_bytes(image_bytes, source=source)
    raise InvalidInputReferenceError(f"Invalid {source}: image data is empty.")


async def decode_image_url(image_url: str) -> Image.Image:
    if image_url.startswith("data:image"):
        return _decode_base64_image(image_url, source="image_reference.image_url")

    if image_url.startswith(("http://", "https://")):
        allow_redirects = envs.VLLM_MEDIA_URL_ALLOW_REDIRECTS
        try:
            image_bytes = await download_media_bytes(
                image_url,
                max_bytes=MAX_IMAGE_INPUT_BYTES,
                source="image_reference.image_url",
                follow_redirects=allow_redirects,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.has_redirect_location and not allow_redirects:
                raise InvalidInputReferenceError(
                    "Invalid image_reference.image_url: redirect response was rejected because "
                    "VLLM_MEDIA_URL_ALLOW_REDIRECTS is disabled."
                ) from exc
            raise InvalidInputReferenceError(
                f"Invalid image_reference.image_url: server returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.RequestError as exc:
            raise InvalidInputReferenceError("Invalid image_reference.image_url: failed to download image.") from exc
        return _decode_image_bytes(image_bytes, source="image_reference.image_url")

    raise InvalidInputReferenceError("Invalid image_reference.image_url: must be an http(s) URL or data URL.")


def _decode_base64_video(
    video_reference: str,
    *,
    source: str,
    max_frames: int | None = None,
    keep: Literal["first", "last"] = "first",
    source_path: str | None = None,
) -> VideoFrames:
    if video_reference:
        if video_reference.startswith("data:video"):
            _, b64_data = video_reference.split(",", 1)
        else:
            b64_data = video_reference

        video_bytes = decode_base64_media(b64_data, max_bytes=MAX_VIDEO_INPUT_BYTES, source=source)
        if source_path is not None:
            with open(source_path, "wb") as output:
                output.write(video_bytes)
        return _decode_video_bytes(
            video_bytes,
            source=source,
            max_frames=max_frames,
            keep=keep,
            source_path=source_path,
        )
    raise InvalidInputReferenceError(f"Invalid {source}: video data is empty.")


async def decode_video_url(
    video_url: str,
    *,
    max_frames: int | None = None,
    keep: Literal["first", "last"] = "first",
) -> VideoFrames:
    if video_url.startswith("data:video"):
        path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        try:
            return _decode_base64_video(
                video_url,
                source="video_reference.video_url",
                max_frames=max_frames,
                keep=keep,
                source_path=path,
            )
        except Exception:
            if os.path.exists(path):
                os.unlink(path)
            raise

    if video_url.startswith(("http://", "https://")):
        try:
            video_bytes = await download_media_bytes(
                video_url,
                max_bytes=MAX_VIDEO_INPUT_BYTES,
                source="video_reference.video_url",
            )
        except httpx.HTTPError as exc:
            raise InvalidInputReferenceError("Invalid video_reference.video_url: failed to download video.") from exc
        path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        try:
            with open(path, "wb") as output:
                output.write(video_bytes)
        except Exception:
            if os.path.exists(path):
                os.unlink(path)
            raise
        try:
            return _decode_video_bytes(
                video_bytes,
                source="video_reference.video_url",
                max_frames=max_frames,
                keep=keep,
                source_path=path,
            )
        except Exception:
            if os.path.exists(path):
                os.unlink(path)
            raise

    raise InvalidInputReferenceError("Invalid video_reference.video_url: must be an http(s) URL or data URL.")


async def decode_audio_url(audio_url: str) -> str:
    """Decode an audio URL or data-URL to a temporary file path."""
    import tempfile

    audio_bytes: bytes | None = None

    if audio_url.startswith("data:audio"):
        _, b64_data = audio_url.split(",", 1)
        if not b64_data:
            raise InvalidInputReferenceError("Invalid audio_reference: audio data is empty.")
        audio_bytes = decode_base64_media(
            b64_data,
            max_bytes=MAX_AUDIO_INPUT_BYTES,
            source="audio_reference.audio_url",
        )
    elif audio_url.startswith(("http://", "https://")):
        try:
            audio_bytes = await download_media_bytes(
                audio_url,
                max_bytes=MAX_AUDIO_INPUT_BYTES,
                source="audio_reference.audio_url",
            )
        except httpx.HTTPError as exc:
            raise InvalidInputReferenceError("Invalid audio_reference.audio_url: failed to download audio.") from exc
    else:
        raise InvalidInputReferenceError("Invalid audio_reference.audio_url: must be an http(s) URL or data URL.")

    if not audio_bytes:
        raise InvalidInputReferenceError("Invalid audio_reference: audio data is empty.")

    suffix = ".wav"
    if audio_url.startswith("data:audio/"):
        mime = audio_url.split(";")[0].removeprefix("data:")
        ext = mime.split("/")[-1]
        if ext in ("mpeg", "mp3"):
            suffix = ".mp3"
        elif ext == "wav":
            suffix = ".wav"
        elif ext.isalnum() and len(ext) <= 8:
            suffix = f".{ext}"

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(audio_bytes)
    tmp.close()
    return tmp.name


async def decode_input_reference(
    image_reference: ImageReference | None,
    video_reference: VideoReference | None,
    input_reference_bytes: bytes | None,
    *,
    max_video_frames: int | None = None,
    video_keep: Literal["first", "last"] = "first",
) -> Image.Image | VideoFrames | None:
    """Decode media input from multipart bytes, data URLs, or typed references."""

    provided = sum(item is not None for item in (input_reference_bytes, image_reference, video_reference))
    if provided > 1:
        raise InvalidInputReferenceError("Provide only one of input_reference, image_reference, or video_reference.")

    if isinstance(input_reference_bytes, bytes):
        return _decode_media_bytes(
            input_reference_bytes,
            source="input_reference",
            max_video_frames=max_video_frames,
            video_keep=video_keep,
        )

    if isinstance(image_reference, UrlImageReference):
        return await decode_image_url(image_reference.image_url)
    elif isinstance(image_reference, FileImageReference):
        raise InvalidInputReferenceError("Invalid image_reference: file_id is not supported yet.")

    if isinstance(video_reference, UrlVideoReference):
        return await decode_video_url(
            video_reference.video_url,
            max_frames=max_video_frames,
            keep=video_keep,
        )
    elif isinstance(video_reference, FileVideoReference):
        raise InvalidInputReferenceError("Invalid video_reference: file_id is not supported yet.")

    return None


def _normalize_video_tensor(video_tensor: torch.Tensor) -> np.ndarray:
    """Normalize a torch video tensor into a numpy array of frames (F, H, W, C)."""
    video_tensor = video_tensor.detach().cpu()
    if video_tensor.dim() == 5:
        raise ValueError("Batched video tensors are not supported for single-video encoding.")

    if video_tensor.is_floating_point():
        # Cast to float32 first: bf16 (e.g. SANA-WM's refiner output) has no
        # numpy dtype, so ``.numpy()`` below raises on it.
        video_tensor = video_tensor.float().clamp(-1, 1) * 0.5 + 0.5
    elif video_tensor.dtype != torch.uint8:
        video_tensor = video_tensor.to(torch.float32) / 255.0
    video_array = video_tensor.numpy()
    return _normalize_single_video_array(video_array)


def _normalize_single_video_array(video_array: np.ndarray) -> np.ndarray:
    """Normalize a single video array into shape (F, H, W, C)."""
    if video_array.ndim == 5:
        raise ValueError("Batched video arrays are not supported for single-video encoding.")

    if video_array.ndim == 4:
        # Convert channel-first layouts to channel-last
        # Prefer an explicit channel-last dimension for ambiguous 3/4-frame
        # videos before interpreting a leading dimension as channels.
        if video_array.shape[0] in (3, 4) and video_array.shape[-1] not in (3, 4):
            video_array = np.transpose(video_array, (1, 2, 3, 0))
        elif video_array.shape[1] in (3, 4) and video_array.shape[-1] not in (3, 4):
            video_array = np.transpose(video_array, (0, 2, 3, 1))

    if np.issubdtype(video_array.dtype, np.floating):
        if video_array.size and (video_array.min() < 0.0 or video_array.max() > 1.0):
            video_array = np.clip(video_array, -1.0, 1.0) * 0.5 + 0.5
    elif video_array.dtype != np.uint8 and np.issubdtype(video_array.dtype, np.integer):
        video_array = video_array.astype(np.float32) / 255.0
    return video_array


def _normalize_video_array(video_array: np.ndarray) -> list[np.ndarray] | np.ndarray:
    """Normalize a numpy video array into shape (F, H, W, C).

    If a batch dimension is present, returns a list of per-video arrays.
    """
    if video_array.ndim == 5:
        return [_normalize_single_video_array(video_array[i]) for i in range(video_array.shape[0])]
    return _normalize_single_video_array(video_array)


def _normalize_frames(frames: list[Any]) -> list[np.ndarray]:
    """Normalize a list of frames into numpy arrays, uint8 ones unchanged."""
    normalized: list[np.ndarray] = []
    for frame in frames:
        if isinstance(frame, torch.Tensor):
            frame_array = frame.detach().cpu().numpy()
        elif isinstance(frame, Image.Image):
            frame_array = np.array(frame)
        elif isinstance(frame, np.ndarray):
            frame_array = frame
        else:
            raise ValueError(f"Unsupported frame type: {type(frame)}")

        if frame_array.ndim == 3 and frame_array.shape[0] in (3, 4) and frame_array.shape[-1] not in (3, 4):
            frame_array = np.transpose(frame_array, (1, 2, 0))

        if np.issubdtype(frame_array.dtype, np.floating):
            if frame_array.size and (frame_array.min() < 0.0 or frame_array.max() > 1.0):
                frame_array = np.clip(frame_array, -1.0, 1.0) * 0.5 + 0.5
        elif frame_array.dtype != np.uint8 and np.issubdtype(frame_array.dtype, np.integer):
            frame_array = frame_array.astype(np.float32) / 255.0

        normalized.append(frame_array)
    return normalized


def _coerce_video_to_frames(video: Any) -> list[np.ndarray]:
    """Convert a video payload into a list of normalized frames.

    Frames are float32 in [0, 1], except uint8 ones, which pass through: the
    muxer's own dtype is uint8, so normalising here would only pay for a
    full-size conversion each way. The direct planar path additionally needs
    contiguous channel planes and falls back for interleaved RGB whatever the
    dtype; the standard muxer takes the uint8 frames as they are.
    """
    if isinstance(video, torch.Tensor):
        video_array = _normalize_video_tensor(video)
        return list(video_array)
    if isinstance(video, np.ndarray):
        video_array = _normalize_video_array(video)
        if isinstance(video_array, list):
            raise ValueError("Batched video arrays must be split before encoding.")
        if video_array.ndim == 4:
            return list(video_array)
        if video_array.ndim == 3:
            return [video_array]
        raise ValueError(f"Unsupported video array shape: {video_array.shape}")
    if isinstance(video, list):
        if not video:
            return []
        # If this looks like a list of frames, normalize directly.
        if all(isinstance(item, (np.ndarray, torch.Tensor, Image.Image)) for item in video):
            # If each item is itself a video (ndim==4), handle elsewhere.
            if all(hasattr(item, "ndim") and item.ndim >= 4 for item in video):
                raise ValueError("Expected a single video, got a list of video tensors/arrays.")
            return _normalize_frames(video)
        raise ValueError("Unsupported list contents for video payload.")
    raise ValueError(f"Unsupported video payload type: {type(video)}")


def _coerce_audio_to_numpy(audio: Any) -> np.ndarray:
    """Convert an audio payload into a float32 numpy array for muxing."""
    if isinstance(audio, torch.Tensor):
        arr = audio.detach().cpu().float().numpy()
    elif isinstance(audio, np.ndarray):
        arr = audio
    elif isinstance(audio, list):
        arr = np.array(audio)
    else:
        raise ValueError(f"Unsupported audio payload type: {type(audio)}")

    arr = np.squeeze(arr)
    if arr.ndim == 0:
        raise ValueError("Audio payload must contain at least one sample.")

    return arr.astype(np.float32)


def _prepare_video_frames(video: Any) -> tuple[list[np.ndarray], tuple[int, ...], np.dtype]:
    """Normalize and validate frames for the common video encoding dispatcher."""
    frames = _coerce_video_to_frames(video)
    if not frames:
        raise ValueError("No frames found to encode.")

    frame_shape = frames[0].shape
    if any(frame.shape != frame_shape for frame in frames[1:]):
        raise ValueError("All video frames must have the same shape.")

    common_dtype = np.result_type(*(frame.dtype for frame in frames))
    return frames, frame_shape, common_dtype


def _coerce_prepared_video_to_uint8_frames(
    frames: list[np.ndarray],
    frame_shape: tuple[int, ...],
    common_dtype: np.dtype,
) -> np.ndarray:
    """Convert prepared frames into contiguous uint8 frames for the legacy muxer."""
    has_alpha = len(frame_shape) == 3 and frame_shape[-1] == 4
    output_shape = (*frame_shape[:-1], 3) if has_alpha else frame_shape
    frames_u8 = np.empty((len(frames), *output_shape), dtype=np.uint8)

    # Convert one frame at a time instead of stacking the normalized float
    # payload first. Long videos can otherwise require another full-size
    # float array plus conversion temporaries before encoding.
    for index, frame in enumerate(frames):
        if frame.shape != frame_shape:
            raise ValueError("All video frames must have the same shape.")
        frame = frame[..., :3] if has_alpha else frame
        if frame.dtype == np.uint8:
            frames_u8[index] = frame
            continue

        # np.stack(), used by the previous implementation, promoted mixed
        # frame dtypes before scaling. Preserve those rounding semantics
        # without allocating a full-video float buffer.
        scaled = np.clip(frame.astype(common_dtype, copy=False), 0.0, 1.0)
        scaled *= 255.0
        np.rint(scaled, out=scaled)
        frames_u8[index] = scaled

    return frames_u8


def _already_uint8_frames(video: object) -> bool:
    return isinstance(video, np.ndarray) and video.dtype == np.uint8 and video.ndim == 4 and video.shape[-1] in (3, 4)


def _coerce_video_to_uint8_frames(video: Any) -> np.ndarray:
    """Convert a video payload into contiguous uint8 frames shaped (F, H, W, 3)."""
    if _already_uint8_frames(video):
        frames_u8 = video[..., :3] if video.shape[-1] == 4 else video
        return np.ascontiguousarray(frames_u8)
    frames, frame_shape, common_dtype = _prepare_video_frames(video)
    return _coerce_prepared_video_to_uint8_frames(frames, frame_shape, common_dtype)


def _direct_planar_fallback_reason(
    frames: list[np.ndarray],
    frame_shape: tuple[int, ...],
    common_dtype: np.dtype,
    *,
    allow_strided_rgb_planes: bool = False,
) -> str | None:
    """Return a stable reason when direct planar muxing cannot consume frames."""
    if len(frame_shape) != 3 or frame_shape[0] <= 0 or frame_shape[1] <= 0 or frame_shape[2] not in (3, 4):
        return "unsupported_shape"

    if not (
        common_dtype == np.dtype(np.uint8)
        or np.issubdtype(common_dtype, np.bool_)
        or np.issubdtype(common_dtype, np.floating)
    ):
        return "unsupported_dtype"

    if not allow_strided_rgb_planes and not all(
        frame[..., channel].flags.c_contiguous for frame in frames for channel in range(3)
    ):
        return "non_contiguous_rgb_planes"

    return None


class _PlanarFrameConverter:
    """Convert response frames with one reusable, bounded executor."""

    def __init__(self, max_workers: int) -> None:
        self._max_workers = max_workers
        if self._max_workers < 1:
            raise ValueError("max_workers must be positive")
        self._executor = (
            ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="video-planar")
            if self._max_workers > 1
            else None
        )
        self._scratch_local = threading.local()
        self._shutdown = False

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def _channel_scratch(self, height: int, width: int, common_dtype: np.dtype) -> np.ndarray:
        scratch_dtype = np.dtype(common_dtype)
        if not np.issubdtype(scratch_dtype, np.floating):
            scratch_dtype = np.dtype(np.float64)
        scratch = getattr(self._scratch_local, "channel", None)
        if scratch is None or scratch.shape != (height, width) or scratch.dtype != scratch_dtype:
            scratch = np.empty((height, width), dtype=scratch_dtype)
            self._scratch_local.channel = scratch
        return scratch

    def _build_frame(self, frame: np.ndarray, common_dtype: np.dtype) -> av.VideoFrame:
        """Build one quantized GBR PyAV frame."""
        import av

        height, width = frame.shape[:2]
        scratch = None if frame.dtype == np.uint8 else self._channel_scratch(height, width, common_dtype)
        av_frame = av.VideoFrame(width, height, format="gbrp")
        for plane, channel in zip(av_frame.planes, (1, 2, 0)):
            if plane.height < height or plane.line_size < width:
                raise ValueError("PyAV video plane is smaller than the requested frame dimensions.")
            plane_view = np.frombuffer(
                memoryview(plane),
                dtype=np.uint8,
                count=plane.height * plane.line_size,
            ).reshape(plane.height, plane.line_size)
            plane_view.fill(0)
            if frame.dtype == np.uint8:
                plane_view[:height, :width] = frame[..., channel]
            else:
                assert scratch is not None
                np.copyto(scratch, frame[..., channel], casting="unsafe")
                np.clip(scratch, 0.0, 1.0, out=scratch)
                scratch *= 255.0
                np.rint(scratch, out=scratch)
                plane_view[:height, :width] = scratch
        return av_frame

    def iter_frames(
        self,
        frames: list[np.ndarray],
        common_dtype: np.dtype,
    ) -> Generator[av.VideoFrame, None, None]:
        """Yield converted frames in order with at most two batches in flight."""
        effective_workers = min(len(frames), self._max_workers)
        if effective_workers <= 1:
            for frame in frames:
                yield self._build_frame(frame, common_dtype)
            return

        executor = self._executor
        assert executor is not None
        pending: deque[Future[av.VideoFrame]] = deque()
        next_index = 0
        max_pending = 2 * effective_workers
        try:
            while next_index < len(frames) and len(pending) < max_pending:
                pending.append(executor.submit(self._build_frame, frames[next_index], common_dtype))
                next_index += 1

            while pending:
                converted_frame = pending.popleft().result()
                if next_index < len(frames):
                    pending.append(executor.submit(self._build_frame, frames[next_index], common_dtype))
                    next_index += 1
                yield converted_frame
        finally:
            for future in pending:
                future.cancel()

    def shutdown(self) -> None:
        if not self._shutdown:
            self._shutdown = True
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)


def _iter_planar_video_frames(
    frames: list[np.ndarray],
    common_dtype: np.dtype,
) -> Generator[av.VideoFrame, None, None]:
    """Yield serial planar frames for direct utility callers."""
    converter = _PlanarFrameConverter(max_workers=1)
    try:
        yield from converter.iter_frames(frames, common_dtype)
    finally:
        converter.shutdown()


def _iter_borrowed_rgb_video_frames(frames: list[np.ndarray]) -> Generator[av.VideoFrame, None, None]:
    """Wrap RGB arrays in AVFrames without copying their pixel storage."""
    import av

    for frame in frames:
        yield av.VideoFrame.from_numpy_buffer(frame, format="rgb24")


def _log_video_encoding_path(
    *,
    selected_path: str,
    frames: list[np.ndarray],
    frame_shape: tuple[int, ...],
    common_dtype: np.dtype,
    fps: int | float,
    audio: AudioInput | None,
    audio_sample_rate: int | None,
    effective_frame_conversion_workers: int,
    reason: str | None = None,
) -> None:
    reason_field = "" if reason is None else f" reason={reason}"
    logger.info(
        "Video response encoding route selected: selected_path=%s%s frames=%d frame_shape=%s dtype=%s fps=%s "
        "audio_present=%s effective_audio_sample_rate=%s effective_frame_conversion_workers=%s",
        selected_path,
        reason_field,
        len(frames),
        frame_shape,
        np.dtype(common_dtype).name,
        fps,
        audio is not None,
        audio_sample_rate,
        effective_frame_conversion_workers,
    )


def _resolve_audio_sample_rate(audio: AudioInput | None, audio_sample_rate: int | None) -> int:
    if audio_sample_rate is not None:
        if isinstance(audio_sample_rate, bool) or not isinstance(audio_sample_rate, Integral) or audio_sample_rate <= 0:
            raise ValueError("audio_sample_rate must be a positive integer")
        return int(audio_sample_rate)
    if audio is not None and audio_sample_rate is None:
        logger.info_once(
            "Audio sample rate was not provided; using default sample rate of %s Hz.",
            DEFAULT_AUDIO_SAMPLE_RATE,
        )
    return DEFAULT_AUDIO_SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class ResolvedVideoOutputSettings:
    codec: str
    codec_options: dict[str, str]
    output_format: Literal["mp4", "webm"]
    media_type: Literal["video/mp4", "video/webm"]
    transport_mode: Literal["bytes", "base64", "url", "shared_memory"]
    shared_memory_ttl_seconds: int


def resolve_video_output_settings(
    engine_client: object,
    extra_params: object = None,
    *,
    low_latency: bool = False,
    force_output_format: str | None = None,
) -> ResolvedVideoOutputSettings:
    from vllm_omni.diffusion.data import VideoOutputTransportConfig
    from vllm_omni.diffusion.utils.media_utils import (
        DEFAULT_OUTPUT_FORMAT,
        media_type_for_format,
        resolve_encoder_settings,
    )
    from vllm_omni.entrypoints.openai.utils import resolve_diffusion_od_config

    try:
        od_config = resolve_diffusion_od_config(engine_client) or getattr(engine_client, "od_config", None)
    except AttributeError:
        logger.debug("The engine client does not expose a diffusion config view.", exc_info=True)
        od_config = getattr(engine_client, "od_config", None)
    configured_transport = getattr(od_config, "video_output_transport", None) if od_config is not None else None
    transport = configured_transport if isinstance(configured_transport, VideoOutputTransportConfig) else None

    codec = getattr(transport, "video_codec", None)
    configured_options = getattr(transport, "video_codec_options", None)
    codec_options = dict(configured_options) if isinstance(configured_options, dict) else None
    output_format = getattr(transport, "output_format", None) or DEFAULT_OUTPUT_FORMAT
    transport_mode = getattr(transport, "transport_mode", None) or "bytes"
    shared_memory_ttl_seconds = getattr(transport, "shared_memory_ttl_seconds", 300)

    overrides = extra_params if isinstance(extra_params, dict) else {}
    deployment_overrides = VIDEO_OUTPUT_DEPLOYMENT_ONLY_KEYS.intersection(overrides)
    if deployment_overrides:
        names = ", ".join(sorted(deployment_overrides))
        raise ValueError(f"Video output setting(s) {names} may only be configured at deployment time")
    if "video_codec" in overrides:
        codec = overrides["video_codec"]
    if "video_codec_options" in overrides:
        codec_options = overrides["video_codec_options"]
    if "output_format" in overrides:
        output_format = overrides["output_format"]
        if not isinstance(output_format, str) or not output_format:
            raise TypeError("output_format must be a non-empty string")
    if force_output_format is not None:
        output_format = force_output_format

    if codec is not None and (not isinstance(codec, str) or not codec):
        raise TypeError("video_codec must be a non-empty string or None")
    if codec_options is not None and (
        not isinstance(codec_options, dict)
        or any(not isinstance(key, str) or not isinstance(value, str) for key, value in codec_options.items())
    ):
        raise TypeError("video_codec_options must be a dict[str, str]")
    if not isinstance(output_format, str) or not output_format:
        raise TypeError("output_format must be a non-empty string")

    if force_output_format is not None:
        # A forced container owns its codec policy. In particular, the
        # fragmented-MP4 WebSocket stream must not inherit WebM artifact
        # settings from deployment or the request.
        codec = None
        codec_options = None

    resolved_codec, resolved_options = resolve_encoder_settings(
        codec,
        codec_options,
        low_latency=low_latency,
        output_format=output_format,
    )
    return ResolvedVideoOutputSettings(
        codec=resolved_codec,
        codec_options=resolved_options,
        output_format=cast(Literal["mp4", "webm"], output_format),
        media_type=cast(Literal["video/mp4", "video/webm"], media_type_for_format(output_format)),
        transport_mode=cast(Literal["bytes", "base64", "url", "shared_memory"], transport_mode),
        shared_memory_ttl_seconds=shared_memory_ttl_seconds,
    )


def _encode_prepared_video_bytes_legacy(
    frames: list[np.ndarray],
    frame_shape: tuple[int, ...],
    common_dtype: np.dtype,
    fps: int | float,
    audio: Any | None = None,
    audio_sample_rate: int | None = None,
    video_codec_options: dict[str, str] | None = None,
    video_codec: str | None = None,
    output_format: str | None = None,
    backend: str = "pyav",
) -> bytes:
    """Encode validated frames through the compatibility path used before planar encoding."""
    from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes

    audio_np = _coerce_audio_to_numpy(audio) if audio is not None else None
    return mux_video_audio_bytes(
        _coerce_prepared_video_to_uint8_frames(frames, frame_shape, common_dtype),
        audio_np,
        fps=float(fps),
        audio_sample_rate=audio_sample_rate or DEFAULT_AUDIO_SAMPLE_RATE,
        video_codec_options=video_codec_options,
        video_codec=video_codec,
        output_format=output_format,
        backend=backend,
    )


def _encode_video_bytes_legacy(
    video: Any,
    fps: int,
    audio: Any | None = None,
    audio_sample_rate: int | None = None,
    video_codec_options: dict[str, str] | None = None,
    video_codec: str | None = None,
    output_format: str | None = None,
    backend: str = "pyav",
) -> bytes:
    """Encode through the compatibility path used before planar encoding."""
    frames, frame_shape, common_dtype = _prepare_video_frames(video)
    return _encode_prepared_video_bytes_legacy(
        frames,
        frame_shape,
        common_dtype,
        fps,
        audio=audio,
        audio_sample_rate=_resolve_audio_sample_rate(audio, audio_sample_rate),
        video_codec_options=video_codec_options,
        video_codec=video_codec,
        output_format=output_format,
        backend=backend,
    )


def _encode_video_bytes(
    video: Any,
    fps: int | float,
    audio: Any | None = None,
    audio_sample_rate: int | None = None,
    video_codec_options: dict[str, str] | None = None,
    video_codec: str | None = None,
    output_format: str | None = None,
    frame_converter: _PlanarFrameConverter | None = None,
    enable_borrowed_frames: bool = False,
    backend: str = "pyav",
) -> bytes:
    """Encode through the opt-in borrowed RGB, direct planar or legacy path."""
    from vllm_omni.diffusion.utils.media_utils import mux_av_video_audio_bytes

    frames, frame_shape, common_dtype = _prepare_video_frames(video)
    effective_audio_sample_rate = _resolve_audio_sample_rate(audio, audio_sample_rate) if audio is not None else None
    if backend == "ffmpeg":
        _log_video_encoding_path(
            selected_path="ffmpeg",
            frames=frames,
            frame_shape=frame_shape,
            common_dtype=common_dtype,
            fps=fps,
            audio=audio,
            audio_sample_rate=effective_audio_sample_rate,
            effective_frame_conversion_workers=0,
        )
        return _encode_prepared_video_bytes_legacy(
            frames,
            frame_shape,
            common_dtype,
            fps,
            audio=audio,
            audio_sample_rate=effective_audio_sample_rate,
            video_codec_options=video_codec_options,
            video_codec=video_codec,
            output_format=output_format,
            backend=backend,
        )
    if backend != "pyav":
        raise ValueError(f"Unsupported video encoder backend: {backend}")
    if (
        enable_borrowed_frames
        and common_dtype == np.dtype(np.uint8)
        and len(frame_shape) == 3
        and frame_shape[-1] == 3
        and all(frame.dtype == np.uint8 and frame.strides[1:] == (3, 1) for frame in frames)
    ):
        _log_video_encoding_path(
            selected_path="borrowed_rgb",
            frames=frames,
            frame_shape=frame_shape,
            common_dtype=common_dtype,
            fps=fps,
            audio=audio,
            audio_sample_rate=effective_audio_sample_rate,
            effective_frame_conversion_workers=0,
        )
        audio_np = _coerce_audio_to_numpy(audio) if audio is not None else None
        return mux_av_video_audio_bytes(
            _iter_borrowed_rgb_video_frames(frames),
            width=frame_shape[1],
            height=frame_shape[0],
            audio_waveform=audio_np,
            fps=float(fps),
            audio_sample_rate=effective_audio_sample_rate,
            video_codec_options=video_codec_options,
            video_codec=video_codec,
            output_format=output_format,
        )
    fallback_reason = _direct_planar_fallback_reason(
        frames,
        frame_shape,
        common_dtype,
        allow_strided_rgb_planes=frame_converter is not None and frame_converter.max_workers > 1,
    )
    if fallback_reason is not None:
        _log_video_encoding_path(
            selected_path="legacy_fallback",
            reason=fallback_reason,
            frames=frames,
            frame_shape=frame_shape,
            common_dtype=common_dtype,
            fps=fps,
            audio=audio,
            audio_sample_rate=effective_audio_sample_rate,
            effective_frame_conversion_workers=0,
        )
        return _encode_prepared_video_bytes_legacy(
            frames,
            frame_shape,
            common_dtype,
            fps,
            audio=audio,
            audio_sample_rate=effective_audio_sample_rate,
            video_codec_options=video_codec_options,
            video_codec=video_codec,
            output_format=output_format,
        )

    owns_frame_converter = frame_converter is None
    converter = frame_converter or _PlanarFrameConverter(max_workers=1)
    _log_video_encoding_path(
        selected_path="direct_planar",
        frames=frames,
        frame_shape=frame_shape,
        common_dtype=common_dtype,
        fps=fps,
        audio=audio,
        audio_sample_rate=effective_audio_sample_rate,
        effective_frame_conversion_workers=min(len(frames), converter.max_workers),
    )
    audio_np = _coerce_audio_to_numpy(audio) if audio is not None else None
    video_frames = converter.iter_frames(frames, common_dtype)
    try:
        return mux_av_video_audio_bytes(
            video_frames,
            width=frame_shape[1],
            height=frame_shape[0],
            audio_waveform=audio_np,
            fps=float(fps),
            audio_sample_rate=effective_audio_sample_rate,
            video_codec_options=video_codec_options,
            video_codec=video_codec,
            output_format=output_format,
        )
    finally:
        video_frames.close()
        if owns_frame_converter:
            converter.shutdown()


class FragmentedMP4VideoEncoder:
    """Normalize video chunks and append them to one fragmented MP4 stream."""

    def __init__(
        self,
        *,
        fps: int | float,
        video_codec_options: dict[str, str] | None = None,
        video_codec: str | None = None,
    ) -> None:
        self._fps = float(fps)
        self._video_codec_options = video_codec_options
        self._video_codec = video_codec
        self._muxer: Any | None = None

    def encode(
        self,
        video: Any,
        audio: Any | None = None,
        *,
        audio_sample_rate: int | None = None,
    ) -> bytes:
        """Encode one generated video chunk (plus its audio, if any) and return newly emitted fMP4 bytes.

        The audio track is created with the first chunk that carries audio and
        must then be present on every later chunk; the chunk's samples are
        appended after its frames so both timelines advance together.
        Returned bytes may include buffered packets from an earlier call and
        omit the current tail until a later call or close().
        """
        from vllm_omni.diffusion.utils.media_utils import DEFAULT_VIDEO_CODEC, FragmentedMP4Muxer

        frames_u8 = _coerce_video_to_uint8_frames(video) if _has_frames(video) else None
        audio_np = _coerce_audio_to_numpy(audio) if audio is not None and _has_samples(audio) else None
        if audio_sample_rate is not None:
            audio_sample_rate = _resolve_audio_sample_rate(audio, audio_sample_rate)
        if self._muxer is not None:
            if self._muxer.has_audio:
                if frames_u8 is not None and audio_np is None:
                    raise ValueError("Every video chunk must include audio after the audio track is created.")
                if audio_sample_rate is not None and audio_sample_rate != self._muxer.audio_sample_rate:
                    raise ValueError("audio_sample_rate must match the existing audio track")
            elif audio_np is not None:
                raise ValueError("Audio arrived after the fMP4 header was written without an audio track.")
        if self._muxer is None:
            if frames_u8 is None:
                return b""
            muxer_kwargs: dict[str, Any] = {}
            if audio_np is not None:
                audio_channels = int(min(audio_np.shape)) if audio_np.ndim == 2 else 1
                muxer_kwargs = {
                    "audio_sample_rate": _resolve_audio_sample_rate(audio_np, audio_sample_rate),
                    "audio_channels": 1 if audio_channels == 1 else 2,
                }
            self._muxer = FragmentedMP4Muxer(
                width=frames_u8.shape[2],
                height=frames_u8.shape[1],
                fps=self._fps,
                video_codec=self._video_codec or DEFAULT_VIDEO_CODEC,
                video_codec_options=self._video_codec_options,
                **muxer_kwargs,
            )
        chunk = b""
        if frames_u8 is not None:
            chunk += self._muxer.mux_video_frames(frames_u8)
        if audio_np is not None:
            chunk += self._muxer.mux_audio_samples(audio_np)
        return chunk

    @property
    def audio_sample_rate(self) -> int | None:
        return self._muxer.audio_sample_rate if self._muxer is not None else None

    def close(self) -> bytes:
        """Close the underlying fMP4 muxer and return trailing bytes, if any."""
        if self._muxer is None:
            return b""
        return self._muxer.close()


StreamingVideoFormat = Literal["m4s"]


def _has_frames(video: Any) -> bool:
    if isinstance(video, (np.ndarray, torch.Tensor)):
        return video.ndim >= 1 and int(video.shape[0]) > 0
    if isinstance(video, list):
        return len(video) > 0
    return video is not None


def _has_samples(audio: Any) -> bool:
    if isinstance(audio, (np.ndarray, torch.Tensor)):
        return audio.ndim >= 1 and int(np.prod(audio.shape)) > 0
    if isinstance(audio, list):
        return len(audio) > 0
    return audio is not None


def create_streaming_video_encoder(
    *,
    output_format: StreamingVideoFormat,
    fps: int | float,
    video_codec_options: dict[str, str] | None = None,
    video_codec: str | None = None,
) -> FragmentedMP4VideoEncoder:
    """Create an incremental encoder for the requested WebSocket video format."""
    if output_format == "m4s":
        return FragmentedMP4VideoEncoder(
            fps=fps,
            video_codec_options=video_codec_options,
            video_codec=video_codec,
        )
    raise ValueError(f"Unsupported streaming video format: {output_format}")


def encode_video_base64(
    video: Any,
    fps: int | float,
    audio: Any | None = None,
    audio_sample_rate: int | None = None,
    video_codec_options: dict[str, str] | None = None,
    video_codec: str | None = None,
    output_format: str | None = None,
    frame_converter: _PlanarFrameConverter | None = None,
    enable_borrowed_frames: bool = False,
    backend: str = "pyav",
) -> str:
    """Encode a video payload and return its base64 representation."""
    video_bytes = _encode_video_bytes(
        video,
        fps=fps,
        audio=audio,
        audio_sample_rate=audio_sample_rate,
        video_codec_options=video_codec_options,
        video_codec=video_codec,
        output_format=output_format,
        frame_converter=frame_converter,
        backend=backend,
        **({"enable_borrowed_frames": True} if enable_borrowed_frames else {}),
    )
    return base64.b64encode(video_bytes).decode("utf-8")
