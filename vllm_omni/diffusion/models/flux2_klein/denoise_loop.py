# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FLUX.2 Klein denoise loop.

The sampler owns model evaluations and numerical integration. The FlowMatch
Euler scheduler only supplies the sigma schedule, including resolution shift
and the terminal zero; each branch maps sigma to the transformer timestep the
scheduler loop used, ``fp32(sigma * num_train_timesteps)`` cast to the latents
dtype and divided by 1000.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni.diffusion.models.flux_common.sampling import FluxModel, FluxModelBatch
from vllm_omni.diffusion.sampler import SampleCallback, SamplingState, sampler_object


@dataclass(frozen=True, eq=False)
class Flux2KleinDenoiseBranch:
    """One CFG branch's fixed conditioning in the Flux2 transformer's keyword layout.

    Reference or edit-image latents are appended to the target tokens of every
    forward; the pipeline's ``output_slice`` removes them from the prediction.
    """

    encoder_hidden_states: torch.Tensor
    txt_ids: torch.Tensor
    img_ids: torch.Tensor
    transformer_dtype: torch.dtype
    reference_latents: torch.Tensor | None = None
    image_latents: torch.Tensor | None = None
    joint_attention_kwargs: dict[str, Any] | None = None
    num_train_timesteps: int = 1000

    def forward_kwargs(self, latents: torch.Tensor, sigma: float) -> dict[str, Any]:
        t = torch.tensor(sigma, dtype=torch.float32, device=latents.device) * self.num_train_timesteps
        timestep = t.expand(latents.shape[0]).to(latents.dtype)
        hidden_states = latents.to(self.transformer_dtype)
        if self.reference_latents is not None:
            hidden_states = torch.cat([latents, self.reference_latents], dim=1)
        elif self.image_latents is not None:
            hidden_states = torch.cat([latents, self.image_latents], dim=1).to(self.transformer_dtype)
        return {
            "hidden_states": hidden_states,
            "timestep": timestep / 1000,
            "guidance": None,
            "encoder_hidden_states": self.encoder_hidden_states,
            "txt_ids": self.txt_ids,
            "img_ids": self.img_ids,
            "joint_attention_kwargs": self.joint_attention_kwargs,
            "return_dict": False,
        }


def flux2_klein_sampler_sigmas(scheduler: Any, timesteps: torch.Tensor) -> tuple[float, ...]:
    """The scheduler's sigmas from the first of ``timesteps`` through the terminal zero.

    An edit with strength < 1 keeps the tail of the schedule, so it starts at
    the sigma matching its first retained timestep and still ends at zero.
    """
    if scheduler.config.get("stochastic_sampling", False):
        raise ValueError("Flux2Klein samplers do not support stochastic_sampling schedulers")
    start = len(scheduler.timesteps) - len(timesteps)
    return tuple(scheduler.sigmas[start:].tolist())


def flux2_klein_inpaint_callback(mask: torch.Tensor, image_latents: torch.Tensor) -> SampleCallback:
    """Reapply the inpainting mask after each committed step.

    The known region is ``FlowMatchEulerDiscreteScheduler.scale_noise`` of the
    image latents at the next sigma, in their dtype, and the image latents
    themselves after the final step.
    """

    def reapply_mask(state: SamplingState) -> None:
        x = state.latents[0]
        proper = image_latents
        if not state.finished:
            sigma = torch.tensor([state.sigmas[0][state.step_index]], dtype=torch.float32, device=x.device)
            sigma = sigma.to(image_latents.dtype).view(-1, *([1] * (x.ndim - 1)))
            proper = sigma * x + (1.0 - sigma) * image_latents
        state.latents = ((1 - mask) * proper + mask * x,)

    return reapply_mask


def flux2_klein_denoise_loop(
    pipeline: Any,
    *,
    sampler: str,
    latents: torch.Tensor,
    sigmas: tuple[float, ...],
    positive: Flux2KleinDenoiseBranch,
    negative: Flux2KleinDenoiseBranch | None,
    guidance_scale: float,
    output_slice: int | None = None,
    mask: torch.Tensor | None = None,
    image_latents: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one request's schedule with ``sampler`` and return its denoised latents.

    A ``negative`` branch enables true CFG; ``mask`` with ``image_latents``
    enables inpainting.
    """
    model = FluxModel(
        pipeline,
        positive,
        negative,
        true_cfg_scale=guidance_scale,
        cfg_kwargs={"cfg_normalize": False, "output_slice": output_slice},
    )
    state = SamplingState((latents,), (sigmas,))
    inpaint = mask is not None and image_latents is not None
    sampler_object(sampler).sample(
        FluxModelBatch({state: model}),
        [state],
        callback=flux2_klein_inpaint_callback(mask, image_latents) if inpaint else None,
    )
    return state.latents[0]


__all__ = [
    "Flux2KleinDenoiseBranch",
    "flux2_klein_denoise_loop",
    "flux2_klein_inpaint_callback",
    "flux2_klein_sampler_sigmas",
]
