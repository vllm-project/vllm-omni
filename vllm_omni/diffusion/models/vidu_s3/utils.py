# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small, dependency-free utilities for the Vidu S3 pipeline.

Contents
--------
* **Collectives** — sequence/head all-gather and all-to-all helpers used by the
  Mini (token-parallel) and Pro (head-parallel) denoisers.  All take an
  explicit ``ProcessGroup`` so the model never needs to know which vLLM-Omni
  parallel group it was bound to.
* **Requests** — dataclasses passed from the pipeline into the backbone and
  refiner ``infer()`` methods.
* **Timeline** — prompt-timeline JSON parsing (``[{"start", "end", "prompt"}]``
  or a plain string).
* **Watermark** — the mandatory "AI-generated" stamp applied to output frames.
"""

from __future__ import annotations

import functools
import gc
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from vllm_omni.platforms import current_omni_platform

_GPU_DEVICE_TYPES = frozenset({"cuda", "musa"})


def resolve_gpu_device(
    device: str | int | torch.device | None = None,
    *,
    default: str | None = None,
) -> torch.device:
    """Resolve *device* to a ``torch.device``, honoring the active Omni platform."""
    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        if current_omni_platform is not None:
            return current_omni_platform.get_torch_device(device)
        return torch.device("cuda", device)
    if device is None:
        if default is not None:
            return torch.device(default)
        if current_omni_platform is not None:
            return current_omni_platform.get_torch_device()
        return torch.device("cuda")
    return torch.device(device)


def out_of_memory(error: BaseException) -> bool:
    """Whether *error* reports an exhausted device, as its own type or in a backend's message."""
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


def empty_device_cache(device: torch.device) -> None:
    """Release cached allocator memory on *device* when it matches the active accelerator."""
    gc.collect()
    if not (torch.accelerator.is_available() and isinstance(device, torch.device)):
        return
    accel = torch.accelerator.current_accelerator()
    if accel is None or accel.type != device.type:
        return
    if current_omni_platform is not None:
        with current_omni_platform.device(device):
            torch.accelerator.empty_cache()
    else:
        torch.accelerator.empty_cache()


def is_gpu_device(device: torch.device) -> bool:
    """Return True for supported Triton GPU accelerator devices (CUDA/ROCm and MUSA)."""
    return device.type in _GPU_DEVICE_TYPES


def is_accelerator_device(device: torch.device) -> bool:
    """Return True for supported accelerator devices (CUDA/ROCm, MUSA, and Ascend NPU)."""
    return device.type == "npu" or is_gpu_device(device)


def is_nvidia_cuda_device(device: torch.device) -> bool:
    """Return True when *device* is an NVIDIA CUDA GPU (excluding ROCm)."""
    return device.type == "cuda" and current_omni_platform is not None and current_omni_platform.is_cuda()


def cuda_capability(device: torch.device) -> tuple[int, int] | None:
    """Return the NVIDIA CUDA ``(major, minor)`` capability, or ``None`` on other devices."""
    if not is_nvidia_cuda_device(device):
        return None
    capability = current_omni_platform.get_device_capability(device.index or 0)
    return (capability[0], capability[1]) if capability is not None else None


def same_device(left: torch.device, right: torch.device) -> bool:
    """Return True when *left* and *right* refer to the same runtime device."""
    if left.type != right.type:
        return False
    if left.index == right.index or left.type == "cpu":
        return True
    current_index = 0
    if torch.accelerator.is_available():
        accel = torch.accelerator.current_accelerator()
        if accel is not None and accel.type == left.type:
            current_index = torch.accelerator.current_device_index()
    left_index = current_index if left.index is None else left.index
    right_index = current_index if right.index is None else right.index
    return left_index == right_index


def is_gpu_tensor(tensor: Tensor) -> bool:
    """Return True when *tensor* resides on a supported Triton GPU accelerator."""
    return tensor.is_cuda or is_gpu_device(tensor.device)


def is_gpu_collective_backend(backend: str) -> bool:
    """Return True for supported GPU distributed collective backends (NCCL/RCCL and MCCL)."""
    allowed = {str(dist.Backend.NCCL)}
    mccl = getattr(dist.Backend, "MCCL", None)
    if mccl is not None:
        allowed.add(str(mccl))
    else:
        allowed.add("mccl")
    return str(backend).lower() in {b.lower() for b in allowed}


def is_compatible_collective_backend(backend: str, device: torch.device) -> bool:
    """Return True when *backend* is a supported collective backend for *device*."""
    return str(backend).lower() == "hccl" if device.type == "npu" else is_gpu_collective_backend(backend)


# ===========================================================================
# Collectives
# ===========================================================================


def sequence_counts(total: int, group: dist.ProcessGroup | None) -> tuple[int, ...]:
    """Per-rank token counts, distributing the remainder to the leading ranks."""
    size = dist.get_world_size(group) if group is not None else 1
    return tuple((total + size - 1 - rank) // size for rank in range(size))


def split_sequence(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    if group is None:
        return value
    counts = sequence_counts(value.shape[0], group)
    rank = dist.get_rank(group)
    return value.narrow(0, sum(counts[:rank]), counts[rank]).contiguous()


def gather_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
        dist.all_gather_into_tensor(gathered, value.contiguous(), group=group)
        return gathered
    padded = value.new_zeros((width, *value.shape[1:]))
    padded[: value.shape[0]] = value
    gathered = value.new_empty((len(counts) * width, *value.shape[1:]))
    dist.all_gather_into_tensor(gathered, padded, group=group)
    return torch.cat([gathered[rank * width : rank * width + count] for rank, count in enumerate(counts)])


def reduce_scatter_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    if group is None or sum(counts) == 0:
        return value
    width = max(counts)
    if min(counts) == width:
        output = value.new_empty((width, *value.shape[1:]))
        dist.reduce_scatter_tensor(output, value.contiguous(), group=group)
        return output
    padded = value.new_zeros((len(counts), width, *value.shape[1:]))
    start = 0
    for rank, count in enumerate(counts):
        padded[rank, :count] = value[start : start + count]
        start += count
    output = value.new_empty((width, *value.shape[1:]))
    dist.reduce_scatter_tensor(output, padded.flatten(0, 1).contiguous(), group=group)
    return output[: counts[dist.get_rank(group)]]


def sequence_to_heads(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    """[local tokens, all heads, ...] -> [all tokens, local heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    local = counts[dist.get_rank(group)]
    heads = value.shape[1] // size
    tail = value.shape[2:]
    if sum(counts) == 0:
        return value.new_empty((0, heads, *tail))
    send = value.reshape(local, size, heads, *tail).movedim(1, 0).contiguous()
    send = send.reshape(size * local, heads, *tail)
    output = value.new_empty((sum(counts), heads, *tail))
    dist.all_to_all_single(
        output,
        send,
        output_split_sizes=list(counts),
        input_split_sizes=[local] * size,
        group=group,
    )
    return output


def heads_to_sequence(value: Tensor, counts: Sequence[int], group: dist.ProcessGroup | None) -> Tensor:
    """[all tokens, local heads, ...] -> [local tokens, all heads, ...]."""
    if group is None:
        return value
    size = len(counts)
    if sum(counts) == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    local = counts[dist.get_rank(group)]
    output = value.new_empty((size * local, *value.shape[1:]))
    dist.all_to_all_single(
        output,
        value.contiguous(),
        output_split_sizes=[local] * size,
        input_split_sizes=list(counts),
        group=group,
    )
    output = output.reshape(size, local, *value.shape[1:]).movedim(0, 1)
    return output.flatten(1, 2).contiguous()


def gather_heads(value: Tensor, group: dist.ProcessGroup | None) -> Tensor:
    """Gather head bands while retaining a replicated full token sequence."""
    if group is None:
        return value
    size = dist.get_world_size(group)
    if value.shape[0] == 0:
        return value.new_empty((0, size * value.shape[1], *value.shape[2:]))
    output = value.new_empty((size * value.shape[0], *value.shape[1:]))
    dist.all_gather_into_tensor(output, value.contiguous(), group=group)
    output = output.reshape(size, *value.shape).movedim(0, 1)
    return output.flatten(1, 2).contiguous()


# ===========================================================================
# Requests
# ===========================================================================

Mode = Literal["prefill", "decode"]


@dataclass
class ViduS3AvatarBackboneRequest:
    prompt: Tensor | None = None
    prompt_mask: Tensor | None = None
    audio_ref: Tensor | None = None
    speech_cond: Tensor | None = None
    resolution: tuple[int, int] = (720, 1280)
    duration: float = 0.0
    seed: int = 0
    cond_video_latent: Tensor | None = None
    references: tuple[Tensor, ...] = ()
    mode: Mode = "decode"
    cache_references: bool = False


@dataclass
class ViduS3EditingBackboneRequest:
    source_latent: Tensor
    prompt: Tensor | None = None
    prompt_mask: Tensor | None = None
    reference_latents: tuple[Tensor, ...] = ()
    seed: int = 0
    mode: Mode = "decode"


@dataclass
class ViduS3AvatarRefinerRequest:
    video_latent: Tensor
    audio_ref: Tensor | None = None
    reference_latent: Tensor | None = None
    latent_start: int = 0
    seed: int = 0


@dataclass
class ViduS3EditingRefinerRequest:
    video_latent: Tensor
    reference_latent: Tensor | None = None
    latent_start: int = 0
    seed: int = 0


# ===========================================================================
# Timeline
# ===========================================================================


MAX_AVATAR_REFERENCES = 3


@dataclass(frozen=True)
class PromptSegment:
    start: float
    end: float
    prompt: str


@dataclass(frozen=True)
class AvatarReferenceChange:
    start: float
    images: tuple[str, ...]


def parse_avatar_reference_timeline(
    timeline: str | Path | Sequence[object],
    *,
    duration: float | None = None,
    resolve_path: Callable[[object], str] | None = None,
    max_file_bytes: int | None = None,
    max_references: int | None = MAX_AVATAR_REFERENCES,
) -> list[AvatarReferenceChange]:
    base_dir: Path | None = None
    file_path: Path | None = None
    if isinstance(timeline, Path):
        file_path = Path(resolve_path(str(timeline))) if resolve_path is not None else timeline.resolve()
    elif isinstance(timeline, str):
        text = timeline.strip()
        if not text:
            raise ValueError("reference_timeline must be a JSON list or path to a JSON file")
        if text.startswith("["):
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError("reference_timeline is not valid timeline JSON") from exc
        else:
            file_path = Path(resolve_path(text)) if resolve_path is not None else Path(text).resolve()
    elif isinstance(timeline, (list, tuple)):
        raw = timeline
    else:
        raise ValueError("reference_timeline must be a JSON list or path to a JSON file")

    if file_path is not None:
        if not file_path.is_file():
            raise ValueError(f"reference_timeline file does not exist: {file_path}")
        try:
            if max_file_bytes is not None and file_path.stat().st_size > max_file_bytes:
                raise ValueError(f"reference_timeline file exceeds {max_file_bytes} bytes.")
        except OSError as exc:
            raise ValueError(f"reference_timeline is not valid JSON: {file_path}") from exc
        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"reference_timeline is not valid JSON: {file_path}") from exc
        base_dir = file_path.parent

    if not isinstance(raw, (list, tuple)):
        raise ValueError("reference_timeline must be a JSON list")

    changes: list[AvatarReferenceChange] = []
    previous_start: float | None = None
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or set(item.keys()) != {"start", "images"}:
            raise ValueError(f"reference_timeline item {index} must be an object with exact keys 'start' and 'images'")
        raw_start = item["start"]
        if isinstance(raw_start, bool) or not isinstance(raw_start, (int, float)):
            raise ValueError(f"reference_timeline item {index} start must be a number")
        start = float(raw_start)
        if not math.isfinite(start) or start < 0.0:
            raise ValueError(f"reference_timeline item {index} start must be finite and non-negative")
        if previous_start is not None and start <= previous_start:
            raise ValueError(f"reference_timeline item {index} start must be strictly increasing")
        previous_start = start

        raw_images = item["images"]
        if not isinstance(raw_images, (list, tuple)):
            raise ValueError(f"reference_timeline item {index} images must be a list of image paths")
        if max_references is not None and len(raw_images) > max_references:
            raise ValueError(f"reference_timeline item {index} accepts at most {max_references} reference images")
        resolved_images: list[str] = []
        for image_index, image_path in enumerate(raw_images):
            if resolve_path is not None:
                if not isinstance(image_path, str) or not image_path.strip():
                    raise ValueError(
                        f"reference_timeline item {index} image {image_index} must be a non-empty path string"
                    )
                candidate_str = (
                    str(base_dir / image_path)
                    if base_dir is not None and not Path(image_path).is_absolute()
                    else image_path
                )
                resolved_images.append(resolve_path(candidate_str))
            else:
                if not isinstance(image_path, (str, Path)) or not str(image_path).strip():
                    raise ValueError(
                        f"reference_timeline item {index} image {image_index} must be a non-empty path string"
                    )
                candidate = Path(image_path)
                if base_dir is not None and not candidate.is_absolute():
                    candidate = base_dir / candidate
                resolved_images.append(str(candidate.resolve()))
        changes.append(AvatarReferenceChange(start=start, images=tuple(resolved_images)))

    if duration is not None:
        duration = float(duration)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("duration must be positive")
        changes = [change for change in changes if change.start < duration]
    return changes


def parse_prompt_timeline(
    prompt: str | list | dict,
    duration: float | None = None,
) -> list[PromptSegment]:
    """Parse a prompt timeline into chronological segments.

    Accepted shapes::

        [{"time_range": [0, 5], "Style": "...", ...}, ...]
        [{"start": 0, "end": 5, "prompt": "..."}, ...]
        [[0, 5, "..."], ...]
        {"start": 0, "end": 5, "prompt": "..."}
        "plain prompt"  ->  one segment covering ``duration``
    """
    data = load_prompt_data(prompt)
    return validate_prompt_segments(parse_prompt_data(data, duration), duration)


def load_prompt_data(prompt: str | list | dict):
    if not isinstance(prompt, str):
        return prompt
    text = prompt.strip()
    if not text.startswith(("[", "{")):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("prompt is not valid timeline JSON") from exc


def parse_prompt_data(data, duration: float | None) -> list[PromptSegment]:
    if isinstance(data, str):
        return [PromptSegment(0.0, duration or 1.0, data)]
    if isinstance(data, dict):
        if "time_range" not in data and not {"start", "end", "prompt"} <= data.keys():
            return [PromptSegment(0.0, duration or 1.0, json.dumps(data, ensure_ascii=False))]
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("prompt timeline must be a non-empty JSON list")

    segments = []
    for index, item in enumerate(data):
        if isinstance(item, dict):
            item = dict(item)
            if {"start", "end", "prompt"} <= item.keys():
                start, end, text = item["start"], item["end"], item["prompt"]
            elif "time_range" in item:
                start, end = item.pop("time_range")
                text = item["prompt"] if set(item) == {"prompt"} else json.dumps(item, ensure_ascii=False)
            else:
                raise ValueError(f"prompt timeline item {index} needs start/end/prompt or time_range")
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            start, end, text = item
        else:
            raise ValueError(f"prompt timeline item {index} has unsupported shape")
        segments.append(PromptSegment(float(start), float(end), str(text)))
    return segments


def validate_prompt_segments(segments: list[PromptSegment], duration: float | None) -> list[PromptSegment]:
    previous_end = 0.0
    for index, segment in enumerate(segments):
        if not math.isfinite(segment.start) or not math.isfinite(segment.end):
            raise ValueError(f"prompt timeline item {index} has non-finite times")
        if segment.start < 0 or segment.end <= segment.start:
            raise ValueError(f"prompt timeline item {index} has invalid range [{segment.start}, {segment.end}]")
        if segment.start < previous_end - 1e-6:
            raise ValueError(f"prompt timeline item {index} overlaps the previous segment")
        if segment.start > previous_end + 1e-6:
            if duration is None or previous_end < duration:
                raise ValueError("Vidu S3 prompt timeline must cover the clip without gaps")
        elif segment.start != previous_end:
            if segment.end <= previous_end:
                raise ValueError(f"prompt timeline item {index} ends within the previous segment")
            segments[index] = PromptSegment(previous_end, segment.end, segment.prompt)
        previous_end = segment.end

    if duration is not None:
        duration = float(duration)
        if duration <= 0:
            raise ValueError("duration must be positive")
        if segments[-1].end < duration:
            tail = segments[-1]
            segments[-1] = PromptSegment(tail.start, duration, tail.prompt)
        segments = [PromptSegment(s.start, min(s.end, duration), s.prompt) for s in segments if s.start < duration]
        if not segments:
            raise ValueError(f"prompt timeline has no segment within {duration}s")
    return segments


# ===========================================================================
# Watermark
# ===========================================================================

_WATERMARK_TEXT = "AI-generated"


@functools.lru_cache(maxsize=16)
def _watermark_alpha_cpu(size: int) -> torch.Tensor:
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        font = ImageFont.load_default(size=size)
    left, top, right, bottom = font.getbbox(_WATERMARK_TEXT)
    mask = Image.new("L", (right - left + 1, bottom - top + 1))
    draw = ImageDraw.Draw(mask)
    draw.text((-left, -top), _WATERMARK_TEXT, font=font, fill=255)
    return torch.from_numpy(np.array(mask)).to(dtype=torch.float32).div_(255)


@functools.lru_cache(maxsize=32)
def _watermark_alpha(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return _watermark_alpha_cpu(size).to(device=device, dtype=dtype)


def watermark_frames(frames: torch.Tensor) -> torch.Tensor:
    """Stamp the mandatory "AI-generated" watermark on every frame.

    Called after VAE decode and before MP4 encoding.  The last decoded frame
    has already been consumed as refiner feedback, so stamping here does not
    affect generation quality.

    Args:
        frames: ``[1, 3, T, H, W]`` or ``[3, T, H, W]`` float32 in ``[-1, 1]``.

    Returns:
        Same shape in ``[-1, 1]`` with the watermark applied.
    """
    if frames.ndim == 4:
        frames = frames.unsqueeze(0)
    width, height = frames.size(-1), frames.size(-2)
    alpha = _watermark_alpha(max(18, width // 32), frames.device, frames.dtype)
    # Blend in [0, 1] space, then return to [-1, 1].  The first step is
    # out-of-place: ``frames`` is an inference tensor from the decoder, and
    # in-place updates on those are forbidden outside inference mode.
    out = frames.clamp(-1.0, 1.0)
    h, w = min(alpha.shape[0], height - 1), min(alpha.shape[1], width - 1)
    y, x = max(0, height - h - 10), max(0, width - w - 10)
    patch = out[..., y : y + h + 1, x : x + w + 1].mul(0.5).add_(0.5)
    blend = alpha[:h, :w]
    patch[..., 1 : h + 1, 1 : w + 1].mul_(1 - blend * 0.10)
    patch[..., :h, :w].add_((1 - patch[..., :h, :w]) * (blend * 0.15))
    out[..., y : y + h + 1, x : x + w + 1] = patch.mul_(2.0).sub_(1.0)
    return out
