# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-side constants of the Vidu S3 full-duplex integration.

The unit layout belongs to the model (:mod:`vllm_omni.diffusion.models.vidu_s3.rollout`);
this module adds what only a duplex session needs.
"""

from __future__ import annotations

from vllm_omni.diffusion.models.vidu_s3.rollout import EDITING_UNIT_FRAMES, VIDEO_FPS

AVATAR_CHUNK_PERIOD_MS = 500
EDITING_CHUNK_PERIOD_MS = round(1000 * EDITING_UNIT_FRAMES / VIDEO_FPS)

IMAGE_HISTORY_MAX_ITEMS = 64
IMAGE_HISTORY_MAX_BYTES = 64 * 1024 * 1024

OUTPUT_JPEG_QUALITY = 90

__all__ = [
    "AVATAR_CHUNK_PERIOD_MS",
    "EDITING_CHUNK_PERIOD_MS",
    "IMAGE_HISTORY_MAX_BYTES",
    "IMAGE_HISTORY_MAX_ITEMS",
    "OUTPUT_JPEG_QUALITY",
]
