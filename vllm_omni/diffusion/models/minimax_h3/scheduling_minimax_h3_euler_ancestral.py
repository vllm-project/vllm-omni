# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import math
from typing import Any

import torch

from vllm_omni.diffusion.sampler import euler_eta0_step, require_finite_tensor

minimax_h3_euler_eta0_step = euler_eta0_step


def _validate_unit_timestep(timestep: torch.Tensor, name: str) -> None:
    if not isinstance(timestep, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if not torch.is_floating_point(timestep):
        raise ValueError(f"{name} must be a floating point tensor")
    require_finite_tensor(timestep, name)
    out_of_range = (timestep < 0) | (timestep > 1)
    if bool(out_of_range.any().item()):
        raise ValueError(f"{name} must be in [0, 1]")


def _validate_sigma(value: float, name: str) -> float:
    sigma = float(value)
    if not math.isfinite(sigma):
        raise ValueError(f"{name} must be finite")
    if sigma < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return sigma


def _validate_timestep_sigma_pair(
    timestep: torch.Tensor,
    sigma_curr: float,
    name: str,
) -> float:
    _validate_unit_timestep(timestep, f"{name}_timestep")
    sigma = _validate_sigma(sigma_curr, f"{name}_sigma_curr")
    expected = 1.0 - timestep.detach().to(dtype=torch.float32)
    actual = torch.full_like(expected, sigma)
    if not torch.allclose(actual, expected, rtol=1e-5, atol=1e-5):
        raise ValueError(f"{name}_sigma_curr must equal 1 - {name}_timestep")
    return sigma


def minimax_h3_rf_v_to_x0(
    xt: torch.Tensor,
    v: torch.Tensor,
    timestep: torch.Tensor,
) -> torch.Tensor:
    """Convert the flow-matching velocity to x0.

    Inputs are validated here, but the result is not: the sampler's evaluation
    step checks the model prediction that carries it. Direct callers must
    validate the returned tensor themselves.
    """
    if xt.shape != v.shape:
        raise ValueError(f"xt and v shapes must match, got {xt.shape} vs {v.shape}")
    if not torch.is_floating_point(xt):
        raise ValueError("xt must be a floating point tensor")
    if not torch.is_floating_point(v):
        raise ValueError("v must be a floating point tensor")
    if not bool((torch.isfinite(xt) & torch.isfinite(v)).all().item()):
        raise ValueError("xt and v must be finite")
    _validate_unit_timestep(timestep, "timestep")
    cond_t = timestep.to(device=xt.device, dtype=xt.dtype)
    while cond_t.ndim < xt.ndim:
        cond_t = cond_t.unsqueeze(-1)
    sigma_t = 1 - cond_t
    x0 = xt + sigma_t * v
    return x0


class MiniMaxH3EulerAncestralEta0SchedulerAdapter:
    def __init__(self, **config: Any) -> None:
        if config:
            raise ValueError(f"{type(self).__name__} does not accept config fields: {sorted(config)}")

    def set_shift(self, _flow_shift: float) -> None:
        """Ignore flow shift, matching the previous loader-specific path."""

    def step_denoising(
        self,
        *,
        input_visual_latent: torch.Tensor,
        input_audio_latent: torch.Tensor,
        timestep: torch.Tensor,
        noise_pred_visual: torch.Tensor,
        noise_pred_audio: torch.Tensor,
        sigma_curr: float,
        sigma_next: float,
        video_timestep: torch.Tensor | None = None,
        audio_timestep: torch.Tensor | None = None,
        video_sigma_curr: float | None = None,
        video_sigma_next: float | None = None,
        audio_sigma_curr: float | None = None,
        audio_sigma_next: float | None = None,
    ) -> dict[str, torch.Tensor]:
        visual_timestep = timestep if video_timestep is None else video_timestep
        audio_timestep = timestep if audio_timestep is None else audio_timestep
        visual_sigma_curr = sigma_curr if video_sigma_curr is None else video_sigma_curr
        visual_sigma_next = sigma_next if video_sigma_next is None else video_sigma_next
        audio_sigma_curr = sigma_curr if audio_sigma_curr is None else audio_sigma_curr
        audio_sigma_next = sigma_next if audio_sigma_next is None else audio_sigma_next
        visual_sigma_curr = _validate_timestep_sigma_pair(
            visual_timestep,
            visual_sigma_curr,
            "video",
        )
        audio_sigma_curr = _validate_timestep_sigma_pair(
            audio_timestep,
            audio_sigma_curr,
            "audio",
        )

        denoised_visual = minimax_h3_rf_v_to_x0(
            input_visual_latent,
            noise_pred_visual,
            visual_timestep,
        )
        denoised_audio = minimax_h3_rf_v_to_x0(
            input_audio_latent,
            noise_pred_audio,
            audio_timestep,
        )
        return {
            "output_visual_latent": minimax_h3_euler_eta0_step(
                input_visual_latent,
                denoised_visual,
                sigma_curr=visual_sigma_curr,
                sigma_next=visual_sigma_next,
            ),
            "output_audio_latent": minimax_h3_euler_eta0_step(
                input_audio_latent,
                denoised_audio,
                sigma_curr=audio_sigma_curr,
                sigma_next=audio_sigma_next,
            ),
        }


EntryClass = MiniMaxH3EulerAncestralEta0SchedulerAdapter

__all__ = [
    "MiniMaxH3EulerAncestralEta0SchedulerAdapter",
    "minimax_h3_euler_eta0_step",
    "minimax_h3_rf_v_to_x0",
]
