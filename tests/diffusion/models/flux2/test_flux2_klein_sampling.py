# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Flux2Klein sampler-owned denoising through ``flux2_klein_denoise_loop``.

The velocity model is a deterministic stand-in for the transformer; the
pipeline runs without weights.
"""

from types import SimpleNamespace

import pytest
import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler

from vllm_omni.diffusion.models.flux2_klein.denoise_loop import (
    Flux2KleinDenoiseBranch,
    flux2_klein_denoise_loop,
    flux2_klein_sampler_sigmas,
)
from vllm_omni.diffusion.models.flux2_klein.pipeline_flux2_klein import Flux2KleinPipeline
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_SCHEDULER = dict(
    base_image_seq_len=256,
    base_shift=0.5,
    max_image_seq_len=4096,
    max_shift=1.15,
    num_train_timesteps=1000,
    shift=3.0,
    use_dynamic_shifting=True,
)
_SEQ, _CHANNELS = 16, 8


def _velocity(hidden_states: torch.Tensor, timestep: torch.Tensor, offset: float) -> torch.Tensor:
    """Smooth, flow-like velocity (Lipschitz < 1) returned in the model dtype."""
    x = hidden_states.float()
    t = timestep.float().view(-1, 1, 1)
    return (0.8 * x + 0.2 * torch.sin(x + offset) - 0.3 * t).to(hidden_states.dtype)


def _guided_velocity(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs) -> torch.Tensor:
    pos = _velocity(positive_kwargs["hidden_states"], positive_kwargs["timestep"], 0.0)
    if not do_true_cfg:
        return pos
    neg = _velocity(negative_kwargs["hidden_states"], negative_kwargs["timestep"], 1.0)
    return neg + true_cfg_scale * (pos - neg)


def _pipeline(*, cfg: bool = False, cache_backend=None, dtype: torch.dtype = torch.bfloat16):
    pipe = object.__new__(Flux2KleinPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.od_config = SimpleNamespace(cache_backend=cache_backend)
    pipe._execution_device = torch.device("cpu")
    pipe.vae_scale_factor = 8
    pipe.is_distilled = not cfg
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**_SCHEDULER)
    pipe.transformer = SimpleNamespace(dtype=dtype, config=SimpleNamespace(in_channels=4 * _CHANNELS))
    pipe.vae = SimpleNamespace(
        bn=SimpleNamespace(running_mean=torch.zeros(_CHANNELS), running_var=torch.ones(_CHANNELS)),
        config=SimpleNamespace(batch_norm_eps=0.0),
        dtype=dtype,
    )
    embeds = torch.zeros(1, 4, 8, dtype=dtype)
    pipe.encode_prompt = lambda **_: (embeds, torch.zeros(1, 4, 4))
    noise = torch.randn(1, _SEQ, _CHANNELS, generator=torch.Generator().manual_seed(0)).to(dtype)
    pipe.prepare_latents = lambda **_: (noise.clone(), torch.zeros(1, _SEQ, 4))
    pipe._unpack_latents_with_ids = lambda x, _ids: x.transpose(1, 2).unsqueeze(-1)
    pipe._unpatchify_latents = lambda x: x
    pipe.calls = []

    def predict_noise_maybe_with_cfg(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs, **_):
        pipe.calls.append(float(positive_kwargs["timestep"][0]))
        return _guided_velocity(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs)

    pipe.predict_noise_maybe_with_cfg = predict_noise_maybe_with_cfg
    return pipe


def _run(pipe, *, steps: int = 8, guidance_scale: float = 1.0, **extra_args) -> torch.Tensor:
    params = OmniDiffusionSamplingParams(
        height=64,
        width=64,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        output_type="latent",
        extra_args=extra_args,
    )
    return pipe.forward(SimpleNamespace(prompts=["a cat"], sampling_params=params)).output


def test_default_sampler_is_euler():
    assert torch.equal(_run(_pipeline()), _run(_pipeline(), sampler="euler"))


def test_inpainting_restores_known_region_after_final_step():
    """Outside the mask, the final latents are exactly the source image latents."""
    pipe = _pipeline()
    sched = FlowMatchEulerDiscreteScheduler(**_SCHEDULER)
    sched.set_timesteps(5, mu=1.0)
    gen = torch.Generator().manual_seed(1)
    latents = torch.randn(1, _SEQ, _CHANNELS, generator=gen).to(torch.bfloat16)
    image_latents = torch.randn(1, _SEQ, _CHANNELS, generator=gen).to(torch.bfloat16)
    mask = (torch.rand(1, _SEQ, 1, generator=gen) > 0.5).to(torch.bfloat16)
    ids = torch.zeros(1, _SEQ, 4)

    out = flux2_klein_denoise_loop(
        pipe,
        sampler="euler",
        latents=latents,
        sigmas=flux2_klein_sampler_sigmas(sched, sched.timesteps),
        positive=Flux2KleinDenoiseBranch(torch.zeros(1, 4, 8, dtype=torch.bfloat16), ids, ids, torch.bfloat16),
        negative=None,
        guidance_scale=1.0,
        mask=mask,
        image_latents=image_latents,
    )

    known = (mask == 0).expand_as(out)
    assert known.any() and (~known).any()
    torch.testing.assert_close(out[known], image_latents[known], atol=0, rtol=0)


def test_partial_strength_edit_skips_early_sigmas():
    """An edit with strength < 1 skips the noisiest part of the schedule.

    With 6 steps and strength 0.5, Klein's ``get_timesteps`` keeps the last 3
    timesteps. The sampler must start at the sigma of the first kept timestep
    (timestep = sigma * 1000) and still finish at sigma 0.
    """
    pipe = _pipeline()
    pipe.scheduler.set_timesteps(6, mu=1.0)
    kept_timesteps, num_steps = pipe.get_timesteps(6, 0.5, "cpu")
    assert num_steps == 3

    sigmas = flux2_klein_sampler_sigmas(pipe.scheduler, kept_timesteps)

    assert len(sigmas) == 4 and sigmas[-1] == 0.0
    torch.testing.assert_close(torch.tensor(sigmas[:-1]) * 1000, kept_timesteps, atol=0, rtol=0)


def test_rejects_stochastic_scheduler():
    sched = FlowMatchEulerDiscreteScheduler(**_SCHEDULER, stochastic_sampling=True)
    sched.set_timesteps(6, mu=1.0)
    with pytest.raises(ValueError, match="stochastic_sampling"):
        flux2_klein_sampler_sigmas(sched, sched.timesteps)


def test_rejects_unknown_sampler_and_cached_heun():
    with pytest.raises(ValueError, match="Unsupported sampler"):
        _run(_pipeline(), sampler="lms")
    with pytest.raises(ValueError, match="uncached"):
        _run(_pipeline(cache_backend="cache_dit"), sampler="heun")
