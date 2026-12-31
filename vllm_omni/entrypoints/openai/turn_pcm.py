# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded decoding of mono PCM16 reference clips for Turn requests."""

import binascii
import struct

import numpy as np
import pybase64
from vllm import envs
from vllm.multimodal.media.audio import AudioMediaIO
from vllm.multimodal.media.connector import MediaConnector

_PREFIX = "data:audio/wav;base64,"
_HEADER = struct.Struct("<4sI8sIHHIIHH4sI")


def decode_pcm_reference(connector: MediaConnector, uri: str) -> tuple[np.ndarray, int] | None:
    """Fall back to the media connector for custom decoders, budgets and noncanonical WAVs."""
    if (
        len(uri) > 512 * 1024
        or not uri.startswith(_PREFIX)
        or connector.media_io_kwargs
        or connector.decoded_budget is not None
    ):
        return None
    encoded = uri[len(_PREFIX) :]
    limit = AudioMediaIO().get_max_bytes()
    if limit is not None and len(encoded) > 4 * ((limit + 2) // 3):
        return None
    try:
        data = pybase64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None
    if limit is not None and len(data) > limit:
        return None
    if len(data) < _HEADER.size:
        return None
    rate = int.from_bytes(data[24:28], "little")
    size = int.from_bytes(data[40:44], "little")
    if rate not in (16000, 22050, 24000, 44100, 48000) or not size or size % 2:
        return None
    expected = _HEADER.pack(b"RIFF", len(data) - 8, b"WAVEfmt ", 16, 1, 1, rate, rate * 2, 2, 16, b"data", size)
    if not data.startswith(expected) or len(data) < _HEADER.size + size:
        return None
    tail = memoryview(data)[_HEADER.size + size :]
    if tail and (
        len(tail) < 8 or tail[:4] != b"_PMX" or len(tail) != 8 + ((int.from_bytes(tail[4:8], "little") + 1) & ~1)
    ):
        return None
    if envs.VLLM_MAX_AUDIO_DECODE_DURATION_S and size / 2 > rate * envs.VLLM_MAX_AUDIO_DECODE_DURATION_S:
        return None
    if envs.VLLM_MAX_AUDIO_DECODE_BYTES and size * 2 > envs.VLLM_MAX_AUDIO_DECODE_BYTES:
        return None
    samples = np.frombuffer(data, dtype="<i2", offset=_HEADER.size, count=size // 2)
    return np.multiply(samples, 1 / 32768, dtype=np.float32), rate
