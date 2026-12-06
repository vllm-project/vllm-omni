# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FLUX x0 model adapters for sampler-owned Flow Matching integration.

Shared by FLUX.2 Klein and FLUX.3. Their transformers predict the flow velocity
``v = noise - x0`` for ``x = (1 - sigma) * x0 + sigma * noise``, so
``x0 = x - sigma * v``. Each model's denoise branch maps latents and sigma to
its transformer keyword arguments, including its sigma-to-timestep mapping.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import torch

from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.sampler import ModelEvaluation, SamplingState


class FluxDenoiseBranch(Protocol):
    """One CFG branch's fixed conditioning in a model's transformer layout."""

    def forward_kwargs(self, latents: torch.Tensor, sigma: float) -> dict[str, Any]: ...


def flux_flow_velocity_to_x0(latents: torch.Tensor, velocity: torch.Tensor, sigma: float) -> torch.Tensor:
    """Convert a flow-velocity prediction at ``sigma`` to an fp32 x0 prediction."""
    return latents.float() - sigma * velocity.float()


class FluxModel:
    """Translate one request's sampler evaluations into FLUX inputs and velocity into x0.

    ``pipeline`` supplies ``predict_noise_maybe_with_cfg``, so true CFG, CFG
    batching and CFG-parallel ranks behave as in the pipeline; every CFG rank
    receives the combined velocity and computes the same update. A ``negative``
    branch enables CFG. Each evaluation supplies only latents and sigma, so the
    provisional states of multi-evaluation algorithms receive the same
    conditioning and guidance as step-aligned ones.
    """

    def __init__(
        self,
        pipeline: Any,
        positive: FluxDenoiseBranch,
        negative: FluxDenoiseBranch | None = None,
        *,
        true_cfg_scale: float = 1.0,
        cfg_kwargs: dict[str, Any] | None = None,
    ):
        self.pipeline, self.positive, self.negative = pipeline, positive, negative
        self.true_cfg_scale = true_cfg_scale
        self.cfg_kwargs = cfg_kwargs or {}

    def prepare(self, evaluation: ModelEvaluation) -> tuple[torch.Tensor, float]:
        if len(evaluation.latents) != 1:
            raise ValueError("FLUX sampling states carry exactly one latent stream")
        return evaluation.latents[0], evaluation.sigmas[0]

    def predict(self, latents: torch.Tensor, sigma: float) -> torch.Tensor:
        """Guided flow velocity at ``sigma``."""
        return self.pipeline.predict_noise_maybe_with_cfg(
            do_true_cfg=self.negative is not None,
            true_cfg_scale=self.true_cfg_scale,
            positive_kwargs=self.positive.forward_kwargs(latents, sigma),
            negative_kwargs=None if self.negative is None else self.negative.forward_kwargs(latents, sigma),
            **self.cfg_kwargs,
        )

    def to_denoised(self, prepared: tuple[torch.Tensor, float], velocity: torch.Tensor) -> tuple[torch.Tensor]:
        latents, sigma = prepared
        if velocity.shape != latents.shape:
            raise ValueError(f"FLUX velocity shape {tuple(velocity.shape)} != latents shape {tuple(latents.shape)}")
        return (flux_flow_velocity_to_x0(latents, velocity, sigma),)


class FluxModelBatch:
    """Callable x0 model; evaluates each request without advancing samplers.

    FLUX.2 Klein and FLUX.3 run one prompt per forward, so each evaluation is
    one guided transformer call.
    """

    def __init__(self, models: dict[SamplingState, FluxModel]):
        self.models = models

    def __call__(self, evaluations: Sequence[ModelEvaluation]) -> list[tuple[torch.Tensor]]:
        if not evaluations:
            return []
        check_request_cancellation()
        outputs = []
        for evaluation in evaluations:
            model = self.models[evaluation.state]
            prepared = model.prepare(evaluation)
            outputs.append(model.to_denoised(prepared, model.predict(*prepared)))
        check_request_cancellation()
        return outputs


__all__ = ["FluxDenoiseBranch", "FluxModel", "FluxModelBatch", "flux_flow_velocity_to_x0"]
