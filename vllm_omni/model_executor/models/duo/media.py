# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Synchronized Duo 17-frame / 32 kHz stereo AV packing and camera frame decoding."""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import Any

import numpy as np
import pybase64
from PIL import Image

FRAMES_PER_BLOCK, FPS, SAMPLE_RATE, _MAX_CAMERA_PIXELS = 17, 24, 32000, 4096 * 4096


def sample_boundary(block_index: int) -> int:
    if type(block_index) is not int or block_index < 0:
        raise ValueError("Duo block_index must be a nonnegative integer")
    return (block_index * FRAMES_PER_BLOCK * SAMPLE_RATE + FPS - 1) // FPS


def av_chunk_timing(block_index: int) -> dict[str, Any]:
    start_sample, stop_sample = sample_boundary(block_index), sample_boundary(block_index + 1)
    frame_start = block_index * FRAMES_PER_BLOCK
    frame_stop = frame_start + FRAMES_PER_BLOCK
    return {
        "chunk_index": block_index,
        "frame_start": frame_start,
        "frame_stop": frame_stop,
        "frame_pts": list(range(frame_start, frame_stop)),
        "audio_start_sample": start_sample,
        "audio_stop_sample": stop_sample,
        "video_time_base": [1, FPS],
        "audio_time_base": [1, SAMPLE_RATE],
    }


def encode_av_chunk(rgb: object, wave: object, block_index: int, *, max_bytes: int = 8 * 1024 * 1024) -> dict:
    rgb_arr, wave_arr = np.asarray(rgb), np.asarray(wave)
    timing = av_chunk_timing(block_index)
    samples = timing["audio_stop_sample"] - timing["audio_start_sample"]
    if rgb_arr.dtype != np.uint8 or rgb_arr.ndim != 4 or rgb_arr.shape[0] != FRAMES_PER_BLOCK or rgb_arr.shape[-1] != 3:
        raise ValueError("Expected one RGB video block")
    if wave_arr.shape != (2, samples) or not np.isfinite(wave_arr).all():
        raise ValueError("PCM sample count does not match the video block")
    frames = []
    for frame in rgb_arr:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=85)
        frames.append(pybase64.b64encode(buf.getvalue()).decode("ascii"))
    audio = pybase64.b64encode((np.clip(wave_arr.T, -1, 1) * 32767).round().astype("<i2").tobytes()).decode("ascii")
    if len(audio) + sum(map(len, frames)) > max_bytes:
        raise ValueError("Encoded Duo block exceeds the output budget")
    return {
        "audio_data": audio,
        "audio_format": "pcm16",
        "sample_rate_hz": SAMPLE_RATE,
        "channels": 2,
        "video": {**timing, "codec": "jpeg", "frames": frames},
        "audio_text_mark": False,
        "text_requires_complete_audio": True,
    }


def prepare_camera_frames(
    frames: Sequence[str], last_frames: np.ndarray | None, target_size: tuple[int, int] | None = None
) -> np.ndarray:
    decoded, size = [], tuple(target_size) if target_size is not None else None
    for enc in frames[-FRAMES_PER_BLOCK:]:
        with Image.open(
            io.BytesIO(pybase64.b64decode(enc.split(",", 1)[1] if enc.startswith("data:") else enc, validate=True))
        ) as img:
            if img.width <= 0 or img.height <= 0 or img.width * img.height > _MAX_CAMERA_PIXELS:
                raise ValueError("Camera frame exceeds maximum decoded pixel limit")
            rgb = img.convert("RGB")
            size = size or rgb.size
            decoded.append(np.asarray(rgb if rgb.size == size else rgb.resize(size)).copy())
    if decoded:
        return np.stack([decoded[0]] * (FRAMES_PER_BLOCK - len(decoded)) + decoded)
    if last_frames is not None:
        return last_frames.copy()
    raise ValueError("The first Realization observation requires camera frames")
