# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Ported verbatim from OpenSenseNova/SenseNova-Realita (Apache-2.0) at a1441c2c15a4f2fae312bacb2f58ed23d1605ebc:
# the segment schedule and audio reader of sensenova_realita/data.py, and sensenova_realita/models/reference_image.py.
from __future__ import annotations

import math
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageOps
from torchaudio.functional import resample

from vllm_omni.diffusion.models.sensenova_realita.packing import FPS, FRAMES_PER_CHUNK

TAIL_FRAMES = 5
CANVAS_MULTIPLE = 32
MAX_ASPECT_RATIO = 4.0
PAD_COLOR = (0, 0, 0)


def build_segment_schedule(
    segment_ends: list[int], source_fps: float
) -> tuple[list[int], list[int], int]:
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("source fps must be finite and positive")
    if not segment_ends:
        raise ValueError("segments must not be empty")
    segment_frames: list[int] = []
    segment_starts: list[int] = []
    chunk_count = 0
    previous_end = -1
    for index, end in enumerate(segment_ends):
        if type(end) is not int or end <= previous_end:
            raise ValueError(
                f"segment {index} end_frame must be an integer greater than "
                f"{previous_end}"
            )
        start = previous_end + 1
        available = math.floor((end - start + 1) * FPS / source_fps)
        tail = TAIL_FRAMES if index == len(segment_ends) - 1 else 0
        chunks = (available - tail) // FRAMES_PER_CHUNK
        if chunks < 1:
            raise ValueError(
                f"segment {index} provides {available} frames at {FPS} fps; "
                f"at least {FRAMES_PER_CHUNK + tail} are required"
            )
        segment_starts.append(chunk_count)
        chunk_count += chunks
        segment_frames.append(chunks * FRAMES_PER_CHUNK + tail)
        previous_end = end
    return (
        segment_frames,
        segment_starts,
        chunk_count * FRAMES_PER_CHUNK + TAIL_FRAMES,
    )


def load_audio(path: Path, sample_rate: int) -> torch.Tensor:
    converter = av.AudioResampler(format="fltp")
    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"no audio stream: {path}")
        for frame in container.decode(audio=0):
            chunks.extend(output.to_ndarray() for output in converter.resample(frame))
        chunks.extend(output.to_ndarray() for output in converter.resample(None))
    if not chunks:
        raise ValueError(f"no audio samples: {path}")

    audio = torch.from_numpy(np.concatenate(chunks, axis=1))
    if audio.numel() == 0 or not torch.isfinite(audio).all():
        raise ValueError(f"invalid audio: {path}")
    if converter.rate != sample_rate:
        audio = resample(audio, converter.rate, sample_rate)
    return audio


def audio_target_frames(num_samples: int, sample_rate: int) -> int:
    audio_frames = (num_samples * FPS + sample_rate - 1) // sample_rate
    chunks = max(
        1,
        (audio_frames - TAIL_FRAMES + FRAMES_PER_CHUNK - 1) // FRAMES_PER_CHUNK,
    )
    return chunks * FRAMES_PER_CHUNK + TAIL_FRAMES


def _positive(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")


def _pad_extreme_aspect(image: Image.Image) -> Image.Image:
    _positive(image.width, image.height)
    width, height = image.size
    if width > MAX_ASPECT_RATIO * height:
        height = math.ceil(width / MAX_ASPECT_RATIO)
    elif height > MAX_ASPECT_RATIO * width:
        width = math.ceil(height / MAX_ASPECT_RATIO)
    if image.size == (width, height):
        return image
    delta_width = width - image.width
    delta_height = height - image.height
    left = delta_width // 2
    top = delta_height // 2
    return ImageOps.expand(
        image,
        border=(left, top, delta_width - left, delta_height - top),
        fill=PAD_COLOR,
    )


def _match_canvas(
    width: int, height: int, target_width: int, target_height: int
) -> tuple[int, int]:
    _positive(width, height)
    _positive(target_width, target_height)
    scale = min(1.0, math.sqrt((target_width * target_height) / (width * height)))
    resized_height = max(
        CANVAS_MULTIPLE, round(height * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE
    )
    resized_width = max(
        CANVAS_MULTIPLE, round(width * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE
    )
    if resized_width > MAX_ASPECT_RATIO * resized_height:
        resized_height = (
            math.ceil(resized_width / MAX_ASPECT_RATIO / CANVAS_MULTIPLE)
            * CANVAS_MULTIPLE
        )
    elif resized_height > MAX_ASPECT_RATIO * resized_width:
        resized_width = (
            math.ceil(resized_height / MAX_ASPECT_RATIO / CANVAS_MULTIPLE)
            * CANVAS_MULTIPLE
        )
    return resized_width, resized_height


def prepare_reference_image(
    image: Image.Image, target_width: int, target_height: int
) -> Image.Image:
    """Apply the sole public resize policy: aspect-safe ``match``."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = _pad_extreme_aspect(image)
    width, height = _match_canvas(
        image.width, image.height, target_width, target_height
    )
    if image.size == (width, height):
        return image
    scale = min(width / image.width, height / image.height)
    resized_width = min(width, max(1, round(image.width * scale)))
    resized_height = min(height, max(1, round(image.height * scale)))
    resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), PAD_COLOR)
    canvas.paste(
        resized, ((width - resized_width) // 2, (height - resized_height) // 2)
    )
    return canvas
