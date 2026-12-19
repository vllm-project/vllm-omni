# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared lightweight audio container helpers for serving benchmarks."""

from __future__ import annotations

import io
import wave

__all__ = ["assemble_wav_bytes_from_pcm"]


def assemble_wav_bytes_from_pcm(
    pcm_bytes: bytes,
    *,
    channels: int,
    sample_width: int,
    frame_rate: int,
) -> bytes:
    """Wrap raw PCM frames streamed by ``openai-chat-omni`` into a valid RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(sample_width)
        writer.setframerate(frame_rate)
        writer.writeframes(pcm_bytes)
    return buf.getvalue()
