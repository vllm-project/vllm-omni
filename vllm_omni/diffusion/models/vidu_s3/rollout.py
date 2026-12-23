# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""State of one Vidu S3 rollout, shared by the offline, stepwise and unit-streamed paths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from vllm_omni.errors import OmniClientError

VIDEO_FPS = 24
AUDIO_SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = AUDIO_SAMPLE_RATE // VIDEO_FPS

#: Speech of one Avatar unit.
AVATAR_CHUNK_SAMPLES = AUDIO_SAMPLE_RATE // 2
#: Camera frames of one Editing unit: the causal VAE takes one head frame, then groups of four.
EDITING_FIRST_UNIT_FRAMES = 1
EDITING_UNIT_FRAMES = 4
EDITING_MAX_REFERENCE_IMAGES = 2

#: ``multi_modal_data`` key (and interaction modality) of one input unit, and the keys
#: inside it. The caller that streams units writes them, the pipeline reads them.
UNIT_KEY = "vidu_s3_unit"
UNIT_AUDIO_KEY = "audio"  # float32 samples at AUDIO_SAMPLE_RATE
UNIT_VIDEO_FRAMES_KEY = "video_frames"  # encoded JPEG/PNG bytes
UNIT_REFERENCES_KEY = "reference_images"  # encoded JPEG/PNG bytes

#: ``reason`` of a condition update that failed on its reference images, not on its prompt.
REFERENCE_ENCODING_FAILED = "reference_encoding_failed"

RESOLUTION_PRESETS: dict[str, int] = {
    "384": 384,
    "512": 512,
    "768": 768,
    "360p": 480,
    "480p": 640,
    "540p": 720,
    "720p": 960,
    "1080p": 1440,
}


def resolution_key(extra: Mapping[str, object] | None) -> str:
    resolution = str((extra or {}).get("backbone_resolution", "512"))
    if resolution not in RESOLUTION_PRESETS:
        raise OmniClientError(
            f"Unknown backbone_resolution {resolution!r}; expected one of {', '.join(RESOLUTION_PRESETS)}"
        )
    return resolution


@dataclass
class ViduS3Rollout:
    seed: int
    num_frames: int
    duration: float
    cond: torch.Tensor
    prompt_embeds: list[torch.Tensor]
    prompt_masks: list[torch.Tensor]
    prompt_starts: list[float]
    output_rank: bool
    reference: torch.Tensor | None = None
    ref_latents: tuple[torch.Tensor, ...] = ()
    audio_ref: torch.Tensor | None = None
    speech_cond: torch.Tensor | None = None
    soundtrack: torch.Tensor | None = None
    latent_start: int = 0
    emitted_frames: int = 0
    timeline_index: int = 0
    prompt_version: int = 0
    pending_window: torch.Tensor | None = None
