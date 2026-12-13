# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRT3's fixed audio and token contract."""

SAMPLE_RATE = 48_000
FRAME_RATE = 25
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE
AUDIO_CHANNELS = 2
CODEBOOK_SIZE = 1_024
INPUT_CODEBOOKS = 8
OUTPUT_CODEBOOKS = 12
ATTENTION_WINDOW = 50
STYLE_CHANNELS = 12

ROLE_NAMES = (
    "bass",
    "drums",
    "other",
    "bass+drums",
    "bass+other",
    "drums+other",
    "bass+drums+other",
)

DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_K = 30
DEFAULT_STYLE_GUIDANCE = 1.4
DEFAULT_AUDIO_GUIDANCE = 0.6
DEFAULT_ROLE_GUIDANCE = 3.6
