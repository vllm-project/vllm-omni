# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Canonical mono PCM16 RIFF/WAVE headers for native-rate audio streams."""

from struct import Struct

_HEADER = Struct("<4sI8sIHHIIHH4sI")


def mono_pcm16_header(sample_rate: int, data_bytes: int) -> bytes:
    return _HEADER.pack(
        b"RIFF", data_bytes + 36, b"WAVEfmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16, b"data", data_bytes
    )
