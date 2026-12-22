# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PCM16 packet contract shared with the Mac and the gateway's prefix scheduler."""

from array import array

SAMPLE_RATE = 16000
PACKET_MS = 20
UNIT_MS = 400
SAMPLES = SAMPLE_RATE * PACKET_MS // 1000
PACKET_BYTES = SAMPLES * 2
BYTES_PER_SECOND = SAMPLE_RATE * 2
MIN_VOICE = 5
END_QUIET = 16


def level(chunk: bytes) -> float:
    """Display meter only. No client turn decisions depend on amplitude."""
    if len(chunk) != PACKET_BYTES:
        raise ValueError("expected one PCM packet")
    energy = sum(n * n for n in array("h", chunk))
    return (energy / SAMPLES) ** 0.5


def signal(chunk: bytes) -> tuple[float, bool]:
    """Legacy gateway energy mode."""
    rms = level(chunk)
    return rms, rms > 240
