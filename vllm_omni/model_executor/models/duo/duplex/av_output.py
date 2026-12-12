# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pack one ordered Duo video block with its corresponding stereo PCM."""

import io

import numpy as np
import pybase64
from PIL import Image

FRAMES_PER_BLOCK = 17
FPS = 24
SAMPLE_RATE = 32000


def sample_boundary(block_index: int) -> int:
    return (block_index * FRAMES_PER_BLOCK * SAMPLE_RATE + FPS - 1) // FPS


def encode_av_chunk(rgb, wave, block_index: int, *, max_bytes: int = 8 * 1024 * 1024):
    rgb, wave = np.asarray(rgb), np.asarray(wave)
    samples = sample_boundary(block_index + 1) - sample_boundary(block_index)
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[0] != FRAMES_PER_BLOCK or rgb.shape[-1] != 3:
        raise ValueError("Expected one RGB video block")
    if wave.shape != (2, samples) or not np.isfinite(wave).all():
        raise ValueError("PCM sample count does not match the video block")
    frames = []
    for frame in rgb:
        with io.BytesIO() as output:
            Image.fromarray(frame).save(output, format="JPEG", quality=85)
            frames.append(pybase64.b64encode(output.getvalue()).decode("ascii"))
    pcm = (np.clip(wave.T, -1, 1) * 32767).round().astype("<i2").tobytes()
    audio = pybase64.b64encode(pcm).decode("ascii")
    if len(audio) + sum(map(len, frames)) > max_bytes:
        raise ValueError("Encoded Duo block exceeds the output budget")
    return {
        "audio_data": audio,
        "audio_format": "pcm16",
        "sample_rate_hz": SAMPLE_RATE,
        "channels": 2,
        "video": {"chunk_index": block_index, "codec": "jpeg", "frames": frames},
        "audio_text_mark": False,
        "text_requires_complete_audio": True,
    }
