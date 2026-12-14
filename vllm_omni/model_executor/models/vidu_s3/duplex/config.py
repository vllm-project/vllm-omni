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

#: Images (and their encoded bytes) one session may keep in its history. Every
#: reference swap adds an item, so the framework default of 8 images / 4 MiB
#: would end swapping after a few; a client deletes old items past this limit.
IMAGE_HISTORY_MAX_ITEMS = 64
IMAGE_HISTORY_MAX_BYTES = 64 * 1024 * 1024

#: ``multi_modal_data`` key (and interaction modality) of one unit, and the keys
#: inside it. The plugin writes them, the pipeline reads them.
UNIT_KEY = "vidu_s3_unit"
UNIT_AUDIO_KEY = "audio"  # float32 samples at SAMPLE_RATE
UNIT_VIDEO_FRAMES_KEY = "video_frames"  # encoded JPEG/PNG bytes
UNIT_REFERENCES_KEY = "reference_images"  # encoded JPEG/PNG bytes

#: JPEG quality of the frames sent on ``response.output_audio.delta.video``.
OUTPUT_JPEG_QUALITY = 90

__all__ = [
    "AVATAR_CHUNK_PERIOD_MS",
    "AVATAR_CHUNK_SAMPLES",
    "EDITING_CHUNK_PERIOD_MS",
    "EDITING_FIRST_UNIT_FRAMES",
    "EDITING_MAX_REFERENCE_IMAGES",
    "EDITING_UNIT_FRAMES",
    "IMAGE_HISTORY_MAX_BYTES",
    "IMAGE_HISTORY_MAX_ITEMS",
    "OUTPUT_JPEG_QUALITY",
    "SAMPLES_PER_FRAME",
    "SAMPLE_RATE",
    "UNIT_AUDIO_KEY",
    "UNIT_KEY",
    "UNIT_REFERENCES_KEY",
    "UNIT_VIDEO_FRAMES_KEY",
    "VIDEO_FPS",
]
