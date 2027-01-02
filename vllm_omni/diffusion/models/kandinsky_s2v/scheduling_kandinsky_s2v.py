# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from huggingface/diffusers@9904951e (schedulers/scheduling_piflow.py).
"""PiFlow scheduler of the distilled Kandinsky S2V checkpoints."""

from __future__ import annotations

import torch

from vllm_omni.diffusion.models.kandinsky6_sr.scheduling_piflow import (
    DXPolicy,
    PiflowScheduler,
    policy_rollout_fm,
    shift_timesteps,
)


class KandinskyS2VPiflowScheduler(PiflowScheduler):
    """``PiflowScheduler`` with the schedule the S2V checkpoints were distilled with.

    It differs from the base class in two places, as Diffusers' current
    ``PiflowScheduler`` and the native Kandinsky samplers do: the raw timesteps
    are walked one segment at a time (``1 - i * segment`` differs in the last
    bits), and the policy of every step sees the nominal segment, so the final
    one ends at 0 and only the rollout stops at ``eps``.
    """

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        sigmas: list[float] | None = None,
        mu: float | None = None,
        timesteps: list[float] | None = None,
    ) -> None:
        """Sets the distilled schedule for ``num_inference_steps``.

        Raises:
            ValueError: if custom ``sigmas``, ``mu`` or ``timesteps`` are given, or the step count is not positive.
        """
        if sigmas is not None or mu is not None or timesteps is not None:
            raise ValueError("PiflowScheduler only supports its configured distilled timestep schedule")
        if num_inference_steps is None or num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}")
        segment = 1.0 / (num_inference_steps - (1.0 - self.final_step_size_scale))
        segments = [segment] * (num_inference_steps - 1) + [segment * self.final_step_size_scale]
        raw_t = torch.ones((), dtype=torch.float32, device=device)
        raws = []
        for step_segment in segments:
            raws.append(raw_t)
            raw_t = (raw_t - step_segment).clamp(min=self.eps)
        raw = torch.stack(raws)
        sigmas = shift_timesteps(raw, float(self.config.shift))
        self.num_inference_steps = int(num_inference_steps)
        self._piflow_raw_timesteps = raw
        self._piflow_segments = segments
        self.timesteps = sigmas * self.config.num_train_timesteps
        self.sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])
        self._step_index = None
        self._begin_index = None

    def _policy_step(self, model_output: torch.Tensor, sample: torch.Tensor, step_index: int) -> torch.Tensor:
        """One PiFlow step: build the policy from ``model_output`` at this step and roll it over the nominal
        segment, stopping the rollout at ``eps``."""
        model_output = self._to_grid(model_output, sample)
        raw_src = self._piflow_raw_timesteps[step_index].to(device=sample.device)
        segment = self._piflow_segments[step_index]
        raw_dst = (raw_src - segment).clamp(min=self.eps)
        sigma_src = self.sigmas[step_index].to(device=sample.device)
        token_shape = (sample.shape[0], *((sample.ndim - 1) * [1]))
        sigma = sigma_src.expand(sample.shape[0]).reshape(token_shape)
        policy = DXPolicy(
            model_output,
            sample,
            sigma,
            raw_src.new_full((sample.shape[0],), segment),
            shift=float(self.config.shift),
            mode="grid",
            eps=self.eps,
        )
        updated, _, _ = policy_rollout_fm(
            sample,
            sigma,
            raw_src.expand(sample.shape[0]),
            raw_dst.expand(sample.shape[0]),
            self.num_policy_substeps,
            policy,
        )
        return updated


__all__ = ["KandinskyS2VPiflowScheduler"]
