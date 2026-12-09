# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compact binary media frame codec for high-throughput full-duplex audio/video streams.

Frame layout (16-byte big-endian header + variable payload):

    +----------+------------+-------+----------+------------+-------------+
    | magic(2) | track (1B) | flags | seq (4B) | pts_ms(8B) | payload(NB) |
    +----------+------------+-------+----------+------------+-------------+
    bytes 0..1   byte 2      byte 3  bytes 4..7 bytes 8..15  bytes 16..

Using a dedicated binary WebSocket lane avoids base64's 33% size overhead and
JSON parse pressure for 24 fps camera feeds, 48 kHz PCM audio, and fMP4 output.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum, IntFlag

BINARY_MEDIA_MAGIC = b"V1"
BINARY_MEDIA_HEADER = struct.Struct(">2sBBIQ")
BINARY_MEDIA_HEADER_SIZE = BINARY_MEDIA_HEADER.size  # 16 bytes


class BinaryMediaTrack(IntEnum):
    """Logical media stream multiplexed over the duplex binary lane."""

    AUDIO_PCM = 0x01
    VIDEO_FRAME = 0x02
    OUTPUT_M4S = 0x03
    REFERENCE_IMAGE = 0x04


class BinaryMediaFlags(IntFlag):
    """Bitflags carried in byte 3 of a binary media frame."""

    NONE = 0x00
    KEYFRAME = 0x01
    EOS = 0x02
    SILENCE = 0x04


@dataclass(frozen=True, slots=True)
class BinaryMediaFrame:
    """One binary media packet on the full-duplex WebSocket data plane."""

    track: BinaryMediaTrack
    seq: int
    pts_ms: int
    payload: bytes
    flags: BinaryMediaFlags = BinaryMediaFlags.NONE

    def __post_init__(self) -> None:
        if not 0 <= self.seq <= 0xFFFFFFFF:
            raise ValueError(f"seq must fit in uint32, got {self.seq}")
        if not 0 <= self.pts_ms <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError(f"pts_ms must fit in uint64, got {self.pts_ms}")
        if not isinstance(self.payload, (bytes, bytearray, memoryview)):
            raise TypeError(f"payload must be bytes-like, got {type(self.payload).__name__}")

    def encode(self) -> bytes:
        header = BINARY_MEDIA_HEADER.pack(
            BINARY_MEDIA_MAGIC,
            int(self.track),
            int(self.flags),
            self.seq,
            self.pts_ms,
        )
        return header + bytes(self.payload)

    @classmethod
    def decode(cls, data: bytes | bytearray | memoryview) -> BinaryMediaFrame:
        view = memoryview(data)
        if len(view) < BINARY_MEDIA_HEADER_SIZE:
            raise ValueError(f"Binary media frame too short: {len(view)} bytes (minimum {BINARY_MEDIA_HEADER_SIZE})")
        magic, raw_track, raw_flags, seq, pts_ms = BINARY_MEDIA_HEADER.unpack_from(view, 0)
        if magic != BINARY_MEDIA_MAGIC:
            raise ValueError(f"Invalid binary media magic: {magic!r}")
        try:
            track = BinaryMediaTrack(raw_track)
        except ValueError as exc:
            raise ValueError(f"Unknown binary media track: {raw_track:#x}") from exc
        flags = BinaryMediaFlags(raw_flags)
        return cls(
            track=track,
            flags=flags,
            seq=seq,
            pts_ms=pts_ms,
            payload=bytes(view[BINARY_MEDIA_HEADER_SIZE:]),
        )


__all__ = [
    "BINARY_MEDIA_HEADER_SIZE",
    "BINARY_MEDIA_MAGIC",
    "BinaryMediaFlags",
    "BinaryMediaFrame",
    "BinaryMediaTrack",
]
