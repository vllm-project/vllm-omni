# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Constants of the Vidu S3 full-duplex integration.

Vidu S3 renders 24 FPS video in fixed chunks. Avatar is driven by 0.5 s of
48 kHz speech per chunk (13 frames for the first chunk, 12 after); Editing
restyles a client camera stream, one source frame for the first chunk and four
for each later one. The values are fixed by the checkpoint.
"""

from __future__ import annotations

#: Client audio (Avatar input) and model audio (output) sample rate.
SAMPLE_RATE = 48_000
VIDEO_FPS = 24
SAMPLES_PER_FRAME = SAMPLE_RATE // VIDEO_FPS  # 2000

#: Avatar: one unit is 0.5 s of mono ``pcm_f32le``.
AVATAR_CHUNK_SAMPLES = SAMPLE_RATE // 2  # 24000
AVATAR_CHUNK_PERIOD_MS = 500

#: Editing: source frames per unit (the causal VAE takes one head frame, then groups of four).
EDITING_FIRST_UNIT_FRAMES = 1
EDITING_UNIT_FRAMES = 4
EDITING_CHUNK_PERIOD_MS = round(1000 * EDITING_UNIT_FRAMES / VIDEO_FPS)  # 167

#: Editing references a conversation image item may carry.
EDITING_MAX_REFERENCE_IMAGES = 2

TASKS = ("avatar", "editing")

#: JPEG quality of the frames sent on ``response.output_audio.delta.video``.
OUTPUT_JPEG_QUALITY = 90

__all__ = [
    "AVATAR_CHUNK_PERIOD_MS",
    "AVATAR_CHUNK_SAMPLES",
    "EDITING_CHUNK_PERIOD_MS",
    "EDITING_FIRST_UNIT_FRAMES",
    "EDITING_MAX_REFERENCE_IMAGES",
    "EDITING_UNIT_FRAMES",
    "OUTPUT_JPEG_QUALITY",
    "SAMPLES_PER_FRAME",
    "SAMPLE_RATE",
    "TASKS",
    "VIDEO_FPS",
]
