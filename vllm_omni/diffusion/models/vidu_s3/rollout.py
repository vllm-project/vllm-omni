# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""State of one Vidu S3 rollout, shared by the offline, stepwise and duplex paths."""

from __future__ import annotations

from dataclasses import dataclass

import torch

VIDEO_FPS = 24
AUDIO_SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = AUDIO_SAMPLE_RATE // VIDEO_FPS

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
