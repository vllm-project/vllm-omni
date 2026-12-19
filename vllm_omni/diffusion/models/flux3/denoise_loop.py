# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FLUX.3 denoise loop.

The sampler owns model evaluations and numerical integration over the
rectified-flow times, which the transformer also takes as per-token timesteps.
The flow-map (sd) variant predicts the jump to the next timestep rather than a
velocity, so it keeps its own Euler loop in the pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni.diffusion.models.flux_common.sampling import FluxModel, FluxModelBatch
from vllm_omni.diffusion.sampler import SampleCallback, SamplingState, sampler_object


@dataclass(frozen=True, eq=False)
class Flux3DenoiseBranch:
    """One CFG branch's fixed conditioning in the Flux3 transformer's keyword layout.

    ``static_kwargs`` holds the text context, precomputed static conditioning
    and image-condition streams; each forward adds the generated image stream.
    """

    latent_ids: torch.Tensor
    compute_dtype: torch.dtype
    static_kwargs: dict[str, Any]

    def forward_kwargs(self, latents: torch.Tensor, sigma: float) -> dict[str, Any]:
        x_in = latents.to(self.compute_dtype)
        return {
            "x_image": x_in,
            "x_image_ids": self.latent_ids,
            "x_image_timesteps": sigma * torch.ones(x_in.shape[:2], device=x_in.device, dtype=x_in.dtype),
            **self.static_kwargs,
        }


def flux3_denoise_loop(
    pipeline: Any,
    *,
    sampler: str,
    latents: torch.Tensor,
    timesteps: Sequence[float],
    positive: Flux3DenoiseBranch,
    negative: Flux3DenoiseBranch | None,
    guidance_scale: float,
    batch_cfg: bool,
    callback: SampleCallback | None = None,
) -> torch.Tensor:
    """Run one request's flow times (ending at zero) with ``sampler``; return its latents.

    A ``negative`` branch enables CFG, fused into one forward when ``batch_cfg``.
    """
    model = FluxModel(pipeline, positive, negative, true_cfg_scale=guidance_scale, cfg_kwargs={"batch_cfg": batch_cfg})
    state = SamplingState((latents,), (tuple(timesteps),))
    sampler_object(sampler).sample(FluxModelBatch({state: model}), [state], callback=callback)
    return state.latents[0]


__all__ = ["Flux3DenoiseBranch", "flux3_denoise_loop"]
