# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PCM RIFF/WAVE headers and streaming file output."""

from collections.abc import Iterator
from contextlib import contextmanager
from struct import Struct
from typing import BinaryIO

_HEADER = Struct("<4sI8sIHHIIHH4sI")
_UNKNOWN_SIZE = 0xFFFFFFFF


def mono_pcm16_header(sample_rate: int, data_bytes: int) -> bytes:
    return _HEADER.pack(
        b"RIFF", data_bytes + 36, b"WAVEfmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16, b"data", data_bytes
    )


def _finalize_streaming_wav(output: BinaryIO) -> None:
    size = output.tell()
    if size < _HEADER.size or size - 8 > _UNKNOWN_SIZE:
        return

    output.seek(0)
    riff, riff_size, fmt, fmt_size, *params, data, data_size = _HEADER.unpack(output.read(_HEADER.size))
    if (riff, fmt, fmt_size, data) != (b"RIFF", b"WAVEfmt ", 16, b"data"):
        return
    if riff_size != _UNKNOWN_SIZE or data_size != _UNKNOWN_SIZE:
        return

    output.seek(0)
    output.write(_HEADER.pack(riff, size - 8, fmt, fmt_size, *params, data, size - _HEADER.size))


@contextmanager
def open_streaming_wav(path: str) -> Iterator[BinaryIO]:
    """Write chunks in order and fill in the streaming WAV sizes on close."""
    with open(path, "w+b") as output:
        try:
            yield output
        finally:
            _finalize_streaming_wav(output)
