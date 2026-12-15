# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Ported verbatim from OpenSenseNova/SenseNova-Realita (Apache-2.0) at a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
# sensenova_realita/scheduler.py.
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class H3State:
    video: torch.Tensor
    audio: torch.Tensor

    @property
    def batch_size(self) -> int:
        if self.video.shape[0] != self.audio.shape[0]:
            raise ValueError("video and audio batch sizes differ")
        return self.video.shape[0]


@dataclass(frozen=True)
class H3Sigma:
    video: torch.Tensor
    audio: torch.Tensor

    def zeros_like(self) -> "H3Sigma":
        return H3Sigma(torch.zeros_like(self.video), torch.zeros_like(self.audio))


def shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    if shift <= 0:
        raise ValueError("shift must be positive")
    return shift * sigma / (1 + (shift - 1) * sigma)


def _expand(value: torch.Tensor, batch_size: int) -> torch.Tensor:
    return value.reshape(1).expand(batch_size)


@dataclass
class RenoiseScheduler:
    video_shift: float = 5.0
    audio_shift: float = 3.0

    def set_timesteps(
        self, num_model_evals: int, device: torch.device | str | int
    ) -> "RenoiseScheduler":
        if num_model_evals < 1:
            raise ValueError("num_model_evals must be positive")
        base = torch.linspace(1.0, 0.0, num_model_evals + 1, device=device)
        self.video_sigmas = shift_sigma(base, self.video_shift)
        self.audio_sigmas = shift_sigma(base, self.audio_shift)
        return self

    def sigma_at(self, index: int, batch_size: int) -> H3Sigma:
        return H3Sigma(
            video=_expand(self.video_sigmas[index], batch_size),
            audio=_expand(self.audio_sigmas[index], batch_size),
        )

    @staticmethod
    def _step_to(
        state: H3State,
        velocity: H3State,
        sigma: H3Sigma,
        target: H3Sigma,
    ) -> H3State:
        def step(x: torch.Tensor, v: torch.Tensor, start, end) -> torch.Tensor:
            delta = (end - start).reshape((-1,) + (1,) * (x.ndim - 1))
            return x + delta * v

        return H3State(
            video=step(state.video, velocity.video, sigma.video, target.video),
            audio=step(state.audio, velocity.audio, sigma.audio, target.audio),
        )

    @staticmethod
    def _renoise(clean: H3State, noise: H3State, target: H3Sigma) -> H3State:
        def mix(x: torch.Tensor, n: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            dtype = torch.promote_types(x.dtype, torch.float32)
            scale = s.to(x.device, dtype).reshape((-1,) + (1,) * (x.ndim - 1))
            return ((1 - scale) * x.to(dtype) + scale * n.to(x.device, dtype)).to(
                x.dtype
            )

        return H3State(
            video=mix(clean.video, noise.video, target.video),
            audio=mix(clean.audio, noise.audio, target.audio),
        )

    def step(
        self,
        state: H3State,
        velocity: H3State,
        sigma: H3Sigma,
        target_sigma: H3Sigma,
        noise: H3State,
    ) -> H3State:
        clean = self._step_to(state, velocity, sigma, sigma.zeros_like())
        return self._renoise(clean, noise, target_sigma)
