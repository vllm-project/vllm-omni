# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Depth Anything 3: depth and camera parameters for the frames of a video, from one joint forward.

A request carries a video in ``multi_modal_data["video"]`` (a file path, a
``[T, H, W, 3]`` uint8 array or PIL frames) and optionally ``input_size``,
``max_res``, ``frame_stride`` and ``return_confidence`` in ``extra_args``. The
pipeline, ``DepthAnything3Pipeline``, returns
``DiffusionOutput(output={"video_depth": ...})`` with, for every ``frame_stride``-th
frame, an FP16 depth map (and, unless switched off, a confidence map) at the
(``max_res``-bounded) video resolution and the camera intrinsics and
world-to-camera extrinsics.

Depth Anything 3 is a multi-view model: all sampled frames attend to each
other in one forward, so depth and camera translations share one arbitrary
scale and the poses one coordinate system. The network places the world at a
reference view it picks itself; the returned extrinsics are re-anchored to the
first returned frame (``anchor_to_first_view``).

Key functions: ``parse_options`` (request validation), ``select_stride``
(frame sampling), ``network_sizes`` and ``preprocess`` (the reference
``upper_bound_resize`` preprocessing) and ``anchor_to_first_view``.

Limits:
    DEFAULT_INPUT_SIZE: The reference ``process_res``.
    MAX_INPUT_SIZE: 73 patches; larger sizes leave the trained
        position-embedding range far behind.
    MAX_VIEWS: Views per request. All views share one forward whose memory
        grows linearly and time quadratically with views x patches. At the
        default ``input_size``, 128 views peak at 15 GiB allocated for the
        Large model and 24 GiB for Giant in the worst case of square frames (9
        and 15 GiB for 16:9). Larger input sizes lower the cap in proportion
        to their patch count (``max_views``).
    MAX_OUTPUT_PIXELS: Bounds each FP16 output volume (2 bytes per pixel); any
        clip up to 4K fits.
    DEPTH_DTYPE: Depth and confidence cross the worker boundary in FP16: half
        the bytes, about three significant digits.

Weights:
    SKIPPED_WEIGHT_PREFIXES names the checkpoint tensors of parts this
    pipeline does not run: the camera encoder for pose-conditioned input
    (``cam_enc``), the auxiliary ray branch of the DPT head (``*_aux``, used by
    the reference's ``use_ray_pose``) and the Gaussian-splat head of the giant
    model (``gs_head``). Every other tensor must load.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import ClassVar

import av
import cv2
import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.depth_anything_3.checkpoints import CHECKPOINT_FILE, resolve_variant
from vllm_omni.diffusion.models.depth_anything_3.da3_model import (
    PATCH_SIZE,
    DepthAnything3Config,
    DepthAnything3Net,
)
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

DEFAULT_INPUT_SIZE = 504
DEFAULT_MAX_RES = 1280
MAX_INPUT_SIZE = 1022
MAX_VIDEO_FRAMES = 2048
MAX_VIEWS = 128
MAX_OUTPUT_PIXELS = MAX_VIEWS * 3840 * 2160
DEPTH_DTYPE = np.float16
CAMERA_CONVENTION = "opencv_world_to_camera"

SKIPPED_WEIGHT_PREFIXES = (
    "model.cam_enc.",
    "model.head.scratch.refinenet1_aux.",
    "model.head.scratch.refinenet2_aux.",
    "model.head.scratch.refinenet3_aux.",
    "model.head.scratch.refinenet4_aux.",
    "model.head.scratch.output_conv1_aux.",
    "model.head.scratch.output_conv2_aux.",
    "model.gs_head.",
)

_UPSAMPLE_CHUNK = 16

Frame = av.VideoFrame | PIL.Image.Image | np.ndarray


@dataclass(frozen=True)
class DepthOptions:
    """The validated options of one request.

    Attributes:
        input_size: Long edge of the network input, a multiple of 14.
        max_res: Bound on the long edge of the returned maps; -1 keeps the
            source size.
        frame_stride: Estimate frames ``0, s, 2s, ...``; ``None`` picks the
            smallest stride that fits the clip under the view cap.
        return_confidence: Also return the confidence maps.
    """

    input_size: int = DEFAULT_INPUT_SIZE
    max_res: int = DEFAULT_MAX_RES
    frame_stride: int | None = None
    return_confidence: bool = True


def _int_option(extra: dict[str, object], key: str, default: int | None) -> int | None:
    """Read an integer option.

    Args:
        extra: The request's ``extra_args``.
        key: Option name.
        default: Value when the option is absent or ``None``.

    Returns:
        The option, or ``default``.

    Raises:
        ValueError: The value is not an integer (booleans are rejected).
    """
    value = extra.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Depth Anything 3 {key} must be an integer, got {value!r}")
    return value


def parse_options(extra: dict[str, object]) -> DepthOptions:
    """Validate the options of a request.

    Args:
        extra: The request's ``extra_args``. The keys ``input_size``,
            ``max_res``, ``frame_stride`` and ``return_confidence`` are read;
            other keys belong to the serving stack and are ignored.

    Returns:
        The options, with defaults for absent keys.

    Raises:
        ValueError: ``input_size`` is not a multiple of 14 in [14, 1022],
            ``max_res`` is neither -1 nor at least 2, ``frame_stride`` is below
            1, an integer option is not an integer, or ``return_confidence``
            is not a boolean.
    """
    input_size = _int_option(extra, "input_size", DEFAULT_INPUT_SIZE)
    if input_size is None or input_size % PATCH_SIZE or not PATCH_SIZE <= input_size <= MAX_INPUT_SIZE:
        raise ValueError(
            f"Depth Anything 3 input_size must be a multiple of {PATCH_SIZE} in "
            f"[{PATCH_SIZE}, {MAX_INPUT_SIZE}], got {input_size}"
        )
    max_res = _int_option(extra, "max_res", DEFAULT_MAX_RES)
    if max_res is None or (max_res != -1 and max_res < 2):
        raise ValueError(f"Depth Anything 3 max_res must be -1 or at least 2, got {max_res}")
    frame_stride = _int_option(extra, "frame_stride", None)
    if frame_stride is not None and frame_stride < 1:
        raise ValueError(f"Depth Anything 3 frame_stride must be at least 1, got {frame_stride}")
    return_confidence = extra.get("return_confidence", True)
    if not isinstance(return_confidence, bool):
        raise ValueError(f"Depth Anything 3 return_confidence must be a boolean, got {return_confidence!r}")
    return DepthOptions(input_size, max_res, frame_stride, return_confidence)


def max_views(input_size: int) -> int:
    """The view cap for ``input_size``: ``MAX_VIEWS`` up to the default size, fewer as the patch count grows."""
    return min(MAX_VIEWS, MAX_VIEWS * DEFAULT_INPUT_SIZE**2 // input_size**2)


def select_stride(num_frames: int, frame_stride: int | None, limit: int) -> int:
    """Choose the frame stride.

    Args:
        num_frames: Frames in the clip.
        frame_stride: The requested stride, or ``None``.
        limit: The view cap.

    Returns:
        The requested stride, or the smallest one whose views (frames
        ``0, s, 2s, ...``) fit under ``limit``.

    Raises:
        ValueError: The requested stride leaves more than ``limit`` views.
    """
    if frame_stride is None:
        return max(1, -(-num_frames // limit))
    if -(-num_frames // frame_stride) > limit:
        raise _too_many_views(limit, f"{num_frames} frames at frame_stride {frame_stride}")
    return frame_stride


def _too_many_views(limit: int, what: str) -> ValueError:
    """The error for a request of ``what`` that exceeds the cap of ``limit`` views."""
    return ValueError(
        f"Depth Anything 3 processes at most {limit} views in one request at this input_size; "
        f"{what} exceed it. Raise frame_stride or split the video."
    )


def _too_many_frames() -> ValueError:
    """The error for a clip longer than ``MAX_VIDEO_FRAMES``."""
    return ValueError(f"Depth Anything 3 accepts at most {MAX_VIDEO_FRAMES} frames")


def _count_frames(path: str) -> int:
    """Count the frames of a container that does not report them (Matroska, WebM) from its packets."""
    with av.open(path) as container:
        return sum(1 for packet in container.demux(container.streams.video[0]) if packet.size)


def _decode(path: str) -> Iterator[av.VideoFrame]:
    """Yield the frames of the first video stream of ``path``.

    The file is opened when iteration starts and closed when the iterator is
    exhausted or discarded, so an iterator that is never started holds no
    file.

    Raises:
        ValueError: The stream holds more than ``MAX_VIDEO_FRAMES`` frames.
    """
    with av.open(path) as container:
        for index, frame in enumerate(container.decode(container.streams.video[0])):
            if index >= MAX_VIDEO_FRAMES:
                raise _too_many_frames()
            yield frame


def _video_frames(video: object) -> tuple[Iterator[Frame], float | None, int]:
    """Read a video's frame count and rate and return an iterator over its frames.

    MP4 reports its frame count; Matroska and WebM report 0 and are counted
    from their packets. A file is closed again before this returns; the
    returned iterator reopens it when decoding starts (see ``_decode``).

    Args:
        video: A file path, a ``[T, H, W, 3]`` array, or a list or tuple of
            arrays or PIL images.

    Returns:
        ``(frames, fps, num_frames)``: the frames still to convert (see
        ``_rgb``), the frame rate if the container reports one, and the frame
        count.

    Raises:
        ValueError: The type is not supported, the file has no video stream, or
            the clip has more than ``MAX_VIDEO_FRAMES`` frames.
        av.error.FFmpegError: The file cannot be opened or demuxed.
    """
    if isinstance(video, np.ndarray) and video.ndim == 4 or isinstance(video, (list, tuple)):
        if len(video) > MAX_VIDEO_FRAMES:
            raise _too_many_frames()
        return iter(video), None, len(video)
    if not isinstance(video, str):
        raise ValueError(f"Depth Anything 3 cannot read a video of type {type(video).__name__}")
    with av.open(video) as container:
        if not container.streams.video:
            raise ValueError("Depth Anything 3 input has no video stream")
        stream = container.streams.video[0]
        num_frames = stream.frames or _count_frames(video)
        fps = float(stream.average_rate) if stream.average_rate else None
    if num_frames > MAX_VIDEO_FRAMES:
        raise _too_many_frames()
    return _decode(video), fps, num_frames


def _rgb(frame: Frame) -> np.ndarray:
    """Convert one sampled frame to RGB uint8 [H, W, 3].

    Raises:
        ValueError: An array frame is not uint8 [H, W, 3].
    """
    if isinstance(frame, av.VideoFrame):
        return frame.to_ndarray(format="rgb24")
    if isinstance(frame, PIL.Image.Image):
        return np.asarray(frame.convert("RGB"))
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        described = f"{frame.dtype} {list(frame.shape)}" if isinstance(frame, np.ndarray) else type(frame).__name__
        raise ValueError(f"Depth Anything 3 frames must be uint8 RGB arrays [H, W, 3] or PIL images, got {described}")
    return np.ascontiguousarray(frame)


def output_size(height: int, width: int, max_res: int) -> tuple[int, int]:
    """The ``(height, width)`` of the returned maps.

    The source size, scaled down when its long edge exceeds ``max_res``; no
    edge falls below one pixel. ``max_res`` -1 keeps the source size.
    """
    if max_res > 0 and max(height, width) > max_res:
        scale = max_res / max(height, width)
        return max(1, round(height * scale)), max(1, round(width * scale))
    return height, width


def _nearest_patch_multiple(value: int) -> int:
    """``value`` rounded to the nearest multiple of 14, ties upward, as the reference rounds."""
    down = value // PATCH_SIZE * PATCH_SIZE
    return down + PATCH_SIZE if down + PATCH_SIZE - value <= value - down else down


def network_sizes(height: int, width: int, input_size: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """The two sizes of the reference ``upper_bound_resize``.

    The long edge goes to ``input_size`` with the aspect ratio kept, then each
    edge on its own to the nearest multiple of 14. The reference resizes twice,
    so both ``(height, width)`` steps are returned.

    Raises:
        ValueError: The short edge would fall below one 14-pixel patch.
    """
    scale = input_size / float(max(height, width))
    first = (max(1, int(round(height * scale))), max(1, int(round(width * scale))))
    second = (_nearest_patch_multiple(first[0]), _nearest_patch_multiple(first[1]))
    if min(second) < PATCH_SIZE:
        raise ValueError(
            f"Depth Anything 3 cannot process {width}x{height} frames at input_size {input_size}: "
            f"the short edge falls below one {PATCH_SIZE}-pixel patch"
        )
    return first, second


def _resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a uint8 image to ``(height, width)`` with the reference's filter: bicubic to enlarge, area otherwise."""
    if image.shape[:2] == size:
        return image
    enlarge = size[0] > image.shape[0] or size[1] > image.shape[1]
    return cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_CUBIC if enlarge else cv2.INTER_AREA)


def preprocess(frame: np.ndarray, sizes: tuple[tuple[int, int], tuple[int, int]]) -> torch.Tensor:
    """Resize and normalize one frame, bit-identical to the reference ``InputProcessor``.

    Args:
        frame: RGB uint8 [H, W, 3].
        sizes: The two resize steps from ``network_sizes``.

    Returns:
        ImageNet-normalized float32 [3, h, w].
    """
    image = torch.from_numpy(_resize(_resize(frame, sizes[0]), sizes[1])).permute(2, 0, 1).contiguous()
    image = image.to(torch.float32).div(255)
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)
    return image.sub_(mean).div_(std)


def anchor_to_first_view(extrinsics: np.ndarray) -> np.ndarray:
    """Move the world frame to the first view's camera.

    A rigid change of the world frame, ``E_i @ inverse(E_0)``; scale is
    untouched. View 0 is set to exactly ``[I | 0]``, which the product equals
    up to rounding.

    Args:
        extrinsics: World-to-camera [N, 3, 4] in any world frame.

    Returns:
        Float64 world-to-camera [N, 3, 4] with view 0's camera as the world.
    """
    extrinsics = extrinsics.astype(np.float64)
    rotation = extrinsics[:, :, :3] @ extrinsics[0, :, :3].T
    translation = extrinsics[:, :, 3] - rotation @ extrinsics[0, :, 3]
    anchored = np.concatenate([rotation, translation[:, :, None]], axis=2)
    anchored[0] = np.eye(3, 4)
    return anchored


class DepthAnything3Pipeline(nn.Module):
    """Serves one released any-view checkpoint.

    The model size comes from the checkpoint's ``config.json``. The weights
    stay FP32, as in the reference; ``_autocast_dtype`` gives the compute
    precision.

    Attributes:
        dummy_run_num_frames: 0, because the startup warmup sends a text
            prompt and this pipeline only accepts videos.

    Args:
        od_config: The serving configuration; ``model`` names a Hub
            repository or a local directory.

    Raises:
        ValueError: ``od_config.model`` is not an any-view checkpoint.
    """

    dummy_run_num_frames: ClassVar[int] = 0

    def __init__(self, *, od_config: OmniDiffusionConfig):
        """Build the network and name the checkpoint file to load."""
        super().__init__()
        self.od_config = od_config
        variant = resolve_variant(od_config.model)
        if variant is None:
            raise ValueError(f"{od_config.model!r} is not a Depth Anything 3 any-view checkpoint")
        self.config = DepthAnything3Config(variant)
        self.model = DepthAnything3Net(self.config).float()
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=od_config.model,
                subfolder=None,
                revision=od_config.revision,
                prefix="",
                allow_patterns_overrides=[CHECKPOINT_FILE],
            )
        ]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load a checkpoint strictly.

        The checkpoint names its tensors ``model.*`` already, so no prefix is
        added.

        Args:
            weights: ``(name, tensor)`` pairs of the checkpoint.

        Returns:
            The names that were loaded.

        Raises:
            ValueError: A tensor outside ``SKIPPED_WEIGHT_PREFIXES`` has no
                parameter, or a parameter has no tensor.
            AssertionError: A tensor's shape does not match its parameter.
        """
        targets = dict(self.named_parameters()) | dict(self.named_buffers())
        loaded = set()
        for name, tensor in weights:
            if name.startswith(SKIPPED_WEIGHT_PREFIXES):
                continue
            if name not in targets:
                raise ValueError(f"Unexpected Depth Anything 3 weight {name!r}")
            default_weight_loader(targets[name], tensor)
            loaded.add(name)
        missing = targets.keys() - loaded
        if missing:
            raise ValueError(f"Depth Anything 3 checkpoint lacks {len(missing)} weights, e.g. {sorted(missing)[:3]}")
        return loaded

    @property
    def _device(self) -> torch.device:
        """The device the network is on."""
        return self.model.cam_dec.fc_t.weight.device

    @property
    def _autocast_dtype(self) -> torch.dtype | None:
        """FP16 autocast for the encoder unless the server runs FP32; both heads always run in FP32.

        The reference autocasts to BF16 where the GPU supports it and to FP16
        elsewhere. This port is bit-identical to it in FP32, BF16 and FP16, so
        the choice is about distance from the FP32 output: with the reference
        view held fixed, FP16 depth is several times closer to FP32 than BF16,
        and rounding changes less often which reference view the encoder
        picks. The recipe holds the measurements. So any reduced precision
        runs as FP16.
        """
        return None if getattr(self.od_config, "dtype", torch.float32) == torch.float32 else torch.float16

    def _infer(self, views: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the network on [S, 3, h, w] preprocessed views; FP32 outputs without the batch dimension."""
        dtype = self._autocast_dtype
        with torch.autocast(device_type=self._device.type, dtype=dtype or torch.float16, enabled=dtype is not None):
            outputs = self.model(views.to(self._device).unsqueeze(0))
        return {name: tensor[0].float() for name, tensor in outputs.items()}

    @staticmethod
    def _upsampled(maps: torch.Tensor, height: int, width: int) -> np.ndarray:
        """Resize [S, h, w] maps to FP16 [S, height, width].

        Bilinear with half-pixel centers, so the maps stay consistent with
        intrinsics scaled to the returned resolution. Values are clamped to
        the FP16 range.
        """
        result = np.empty((len(maps), height, width), DEPTH_DTYPE)
        limit = float(np.finfo(DEPTH_DTYPE).max)
        for start in range(0, len(maps), _UPSAMPLE_CHUNK):
            chunk = F.interpolate(
                maps[start : start + _UPSAMPLE_CHUNK, None], size=(height, width), mode="bilinear", align_corners=False
            )
            result[start : start + _UPSAMPLE_CHUNK] = chunk[:, 0].clamp_(max=limit).cpu().numpy()
        return result

    @torch.inference_mode()
    def estimate(
        self,
        video: object,
        input_size: int = DEFAULT_INPUT_SIZE,
        max_res: int = DEFAULT_MAX_RES,
        frame_stride: int | None = None,
        return_confidence: bool = True,
    ) -> dict[str, object]:
        """Estimate depth and cameras for the sampled frames of a video.

        Every sampled frame is preprocessed from the original frame, whatever
        ``max_res`` is, and all of them go through one forward.

        Args:
            video: A file path, a ``[T, H, W, 3]`` uint8 array, or a list of
                uint8 arrays or PIL images.
            input_size: Long edge of the network input.
            max_res: Bound on the long edge of the returned maps; -1 keeps the
                source size.
            frame_stride: Estimate frames ``0, s, 2s, ...``; ``None`` picks the
                smallest stride that fits the clip under the view cap.
            return_confidence: Also return the confidence maps.

        Returns:
            The ``video_depth`` payload: ``depth`` (FP16 [N, H, W], growing
            with distance, in an arbitrary scale shared by the clip and the
            camera translations), ``conf`` (the same shape, only with
            ``return_confidence``), ``fps`` (the source rate over the stride,
            or ``None``), ``width``, ``height``, ``num_frames``,
            ``frame_indices``, ``metric`` and ``inverse`` (both ``False``) and
            ``cameras`` with ``convention``, ``intrinsics`` (float64
            [N, 3, 3], in pixels of the returned maps) and ``extrinsics``
            (float64 [N, 3, 4], world-to-camera, anchored to the first
            returned frame).

        Raises:
            ValueError: The video cannot be read as described in
                ``_video_frames`` and ``_rgb``, has no frames, has frames of
                different sizes or too elongated for one patch, or exceeds
                the view cap or ``MAX_OUTPUT_PIXELS``.
            av.error.FFmpegError: The file cannot be decoded.
        """
        frames, fps, expected_frames = _video_frames(video)
        limit = max_views(input_size)
        stride = select_stride(expected_frames, frame_stride, limit)
        views: list[torch.Tensor] = []
        indices: list[int] = []
        source = out = sizes = None
        for index, frame in enumerate(frames):
            if index % stride:
                continue
            if len(views) == limit:
                raise _too_many_views(limit, f"the video's frames at frame_stride {stride}")
            image = _rgb(frame)
            if source is None:
                source = image.shape[:2]
                out = output_size(*source, max_res)
                sizes = network_sizes(*source, input_size)
            elif image.shape[:2] != source:
                raise ValueError("Depth Anything 3 requires all frames of a video to have the same size")
            views.append(preprocess(image, sizes))
            indices.append(index)
        if not views:
            raise ValueError("Depth Anything 3 input has no frames")
        height, width = out
        if len(views) * height * width > MAX_OUTPUT_PIXELS:
            raise ValueError(
                f"Depth Anything 3 output is limited to {MAX_OUTPUT_PIXELS} depth pixels "
                f"(views x height x width); {len(views)} views at {width}x{height} exceed it. "
                "Lower max_res or raise frame_stride."
            )
        outputs = self._infer(torch.stack(views))
        intrinsics = outputs["intrinsics"].double().cpu().numpy()
        intrinsics[:, 0] *= width / sizes[1][1]
        intrinsics[:, 1] *= height / sizes[1][0]
        result: dict[str, object] = {"depth": self._upsampled(outputs["depth"], height, width)}
        if return_confidence:
            result["conf"] = self._upsampled(outputs["conf"], height, width)
        return result | {
            "fps": fps / stride if fps else None,
            "width": width,
            "height": height,
            "num_frames": len(indices),
            "frame_indices": indices,
            "metric": False,
            "inverse": False,
            "cameras": {
                "convention": CAMERA_CONVENTION,
                "intrinsics": intrinsics,
                "extrinsics": anchor_to_first_view(outputs["extrinsics"].cpu().numpy()),
            },
        }

    @torch.inference_mode()
    def forward(self, req: DiffusionRequestBatch) -> DiffusionOutput:
        """Serve one request.

        Args:
            req: A batch of exactly one request whose prompt carries the video
                in ``multi_modal_data["video"]`` and whose sampling parameters
                carry the options in ``extra_args`` (see ``parse_options``).

        Returns:
            ``DiffusionOutput(output={"video_depth": ...})`` with the payload
            of ``estimate``, or an output with ``error`` and status 400 for a
            request this pipeline cannot serve. Invalid requests do not raise.
        """
        if len(req.prompts) != 1:
            return DiffusionOutput(error="Depth Anything 3 takes exactly one video per request.", error_status_code=400)
        prompt = req.prompts[0]
        data = {} if isinstance(prompt, str) else (prompt.get("multi_modal_data") or {})
        if data.get("video") is None:
            return DiffusionOutput(error="Depth Anything 3 requires an input video.", error_status_code=400)
        try:
            options = parse_options(dict(getattr(req.sampling_params, "extra_args", None) or {}))
            result = self.estimate(
                data["video"], options.input_size, options.max_res, options.frame_stride, options.return_confidence
            )
        except (TypeError, ValueError, av.error.FFmpegError) as error:
            return DiffusionOutput(error=str(error), error_status_code=400)
        return DiffusionOutput(output={"video_depth": result})
