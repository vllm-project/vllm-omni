# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""24 kHz mono PCM16 shared by turn-based Realtime and Ming3."""

import binascii
import io
import wave

import numpy as np
import pybase64 as base64

from vllm_omni.protocol.realtime.formats import realtime_audio_format_object

SAMPLE_RATE_HZ = 24000
BYTES_PER_SAMPLE_PCM16 = 2
MAX_AUDIO_APPEND_BYTES = 15 * 1024 * 1024
MAX_INPUT_AUDIO_BUFFER_BYTES = 64 * 1024 * 1024


def pcm_format() -> dict[str, object]:
    return realtime_audio_format_object("pcm16", sample_rate_hz=SAMPLE_RATE_HZ)


def default_audio_config() -> dict[str, object]:
    return {"input": {"format": pcm_format(), "turn_detection": None}, "output": {"format": pcm_format()}}


def decode_pcm16(audio: str, max_bytes: int = MAX_AUDIO_APPEND_BYTES) -> bytes:
    if len(audio) > 4 * ((max_bytes + 2) // 3):
        raise ValueError("Audio payload is too large")
    try:
        decoded = base64.b64decode(audio, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid base64 audio data") from exc
    if len(decoded) > max_bytes:
        raise ValueError("Audio payload is too large")
    if len(decoded) % BYTES_PER_SAMPLE_PCM16:
        raise ValueError("PCM audio data must contain complete 16-bit samples")
    return decoded


def pcm16_wav(audio: bytes | bytearray) -> bytes:
    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(BYTES_PER_SAMPLE_PCM16)
            wav.setframerate(SAMPLE_RATE_HZ)
            wav.writeframes(audio)
        return buffer.getvalue()


def encode_pcm16(samples: np.ndarray) -> str:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")
