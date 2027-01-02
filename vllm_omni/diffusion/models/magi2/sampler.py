# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Clip geometry, noise and the Euler sampler of the released MAGI-2 model.

The model is distilled: sixteen Euler steps on shifted schedules, without
classifier-free guidance. The video and the audio share the step count but not
the shift, and an image-to-video first frame is held clean at time zero.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch

from vllm_omni.diffusion.cancellation import check_request_cancellation

from .configuration import MAGI2_GENERATION_CONFIG, Magi2GenerationConfig
from .editing import LatentEdit


class _Velocity(Protocol):
    def __call__(
        self,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor,
        audio_t: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def latent_lengths(
    seconds: float,
    cfg: Magi2GenerationConfig = MAGI2_GENERATION_CONFIG,
) -> tuple[int, int]:
    """(video, audio) latent frames of a ``seconds`` request."""

    return cfg.latent_lengths(seconds)


def output_frames(video_latents: int, cfg: Magi2GenerationConfig = MAGI2_GENERATION_CONFIG) -> int:
    """Frames returned for ``video_latents`` latent frames, including the optional repeated last frame."""

    return cfg.output_frames(video_latents)


def sample_noise(shape: tuple[int, ...], *, seed: int, stream: str) -> torch.Tensor:
    """fp32 standard normal noise of one stream (``"base_video"``, ``"base_audio"``) of a request seed.

    Drawn on the host from the stream's own generator, so it is the same on
    every rank and on every accelerator.
    """

    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator)


def shifted_schedule(steps: int, shift: float) -> torch.Tensor:
    """``steps + 1`` times from 1 to 0, shifted towards 1."""

    if steps <= 0:
        raise ValueError("MAGI-2 needs at least one denoising step")
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    return shift * schedule / (1 + (shift - 1) * schedule)


@dataclass(frozen=True)
class Magi2EulerSchedule:
    """Request-local video and audio clocks, shared by both execution modes."""

    video_ts: torch.Tensor
    audio_ts: torch.Tensor
    video_delta: torch.Tensor
    audio_delta: torch.Tensor

    @classmethod
    def create(cls, steps: int, video_shift: float, audio_shift: float, device: torch.device) -> Magi2EulerSchedule:
        video = shifted_schedule(steps, video_shift)
        audio = shifted_schedule(steps, audio_shift)
        return cls(video, audio, (video[:-1] - video[1:]).to(device), (audio[:-1] - audio[1:]).to(device))

    def advance(
        self,
        velocity: _Velocity,
        index: int,
        video: torch.Tensor,
        audio: torch.Tensor,
        first_frame: torch.Tensor | None,
        edit: LatentEdit | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def hold(x: torch.Tensor) -> torch.Tensor:
            return x if first_frame is None else torch.cat([first_frame.to(x), x[:, 1:]], dim=1)

        video = hold(video)
        video_t = self.video_ts[index].repeat(video.shape[1])
        if first_frame is not None:
            video_t[0] = 0
        if edit is not None:
            video, audio = edit.advance(
                velocity,
                video,
                video_t,
                audio,
                float(self.audio_ts[index]),
                self.video_delta[index],
                self.audio_delta[index],
            )
            return hold(video), audio
        v_video, v_audio = velocity(video, video_t, audio, float(self.audio_ts[index]))
        check_request_cancellation(synchronize=True)
        return hold(video - v_video * self.video_delta[index]), audio - v_audio * self.audio_delta[index]


@torch.no_grad()
def denoise(
    velocity: _Velocity,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: torch.Tensor | None,
    steps: int,
    video_shift: float,
    audio_shift: float,
    on_step: Callable[[int], None] | None = None,
    on_step_start: Callable[[int], None] | None = None,
    edit: LatentEdit | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler from noise ``video`` ``[C, T, H, W]`` / ``audio`` ``[A, 64]``.

    Every step is ``x <- x - v(x, t) (t - t_next)``. ``first_frame``
    ``[C, 1, H, W]`` (image-to-video) is held clean at time 0.
    """

    schedule = Magi2EulerSchedule.create(steps, video_shift, audio_shift, video.device)
    check_request_cancellation()
    for index in range(steps):
        if on_step_start is not None:
            on_step_start(index)
        video, audio = schedule.advance(velocity, index, video, audio, first_frame, edit)
        if on_step is not None:
            on_step(index)
    return video, audio


__all__ = ["Magi2EulerSchedule", "denoise", "latent_lengths", "output_frames", "sample_noise", "shifted_schedule"]
