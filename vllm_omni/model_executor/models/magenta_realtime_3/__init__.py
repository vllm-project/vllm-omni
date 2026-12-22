# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native CUDA integration for Google Magenta RealTime 3."""

from .constants import (
    AUDIO_CHANNELS,
    CODEBOOK_SIZE,
    FRAME_RATE,
    INPUT_CODEBOOKS,
    OUTPUT_CODEBOOKS,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
)

__all__ = [
    "AUDIO_CHANNELS",
    "CODEBOOK_SIZE",
    "FRAME_RATE",
    "INPUT_CODEBOOKS",
    "OUTPUT_CODEBOOKS",
    "SAMPLE_RATE",
    "SAMPLES_PER_FRAME",
]
