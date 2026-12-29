# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Flux3 sampler-owned denoising through ``flux3_denoise_loop``.

The transformer is a deterministic stand-in; the pipeline runs without weights.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

from vllm_omni.diffusion.models.flux3.denoise_loop import Flux3DenoiseBranch
from vllm_omni.diffusion.models.flux3.pipeline_flux3 import Flux3Pipeline, _flow_match_timesteps
from vllm_omni.diffusion.models.flux_common.sampling import FluxModel, FluxModelBatch
from vllm_omni.diffusion.sampler import ModelEvaluation, SamplingState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _FakeTransformer(nn.Module):
    """Smooth flow-like velocity; the negative branch sees an offset."""

    def __init__(self):
        super().__init__()
        self.timesteps = []
        self.calls = 0

    def precompute_static_conditioning(self, ctx, *_args, **_kwargs):
        return {}

    def forward(self, **kwargs):
        x, ts = kwargs["x_image"], kwargs["x_image_timesteps"]
        self.calls += 1
        self.timesteps.extend(float(t) for t in ts[:, 0])
        offset = kwargs["ctx"][:, :1, :1].float()
        v = 0.8 * x.float() + 0.2 * torch.sin(x.float() + offset) - 0.3 * ts.float()[..., None]
        return {"x_image": v.to(x.dtype)}


def _pipeline(dtype: torch.dtype = torch.bfloat16, cache_backend=None):
    @contextmanager
    def progress_bar(*, total):
        pipe.progress_updates = 0

        def update():
            pipe.progress_updates += 1

        yield SimpleNamespace(update=update)

    pipe = object.__new__(Flux3Pipeline)
    nn.Module.__init__(pipe)
    pipe.od_config = SimpleNamespace(dtype=dtype, cache_backend=cache_backend, flow_shift=None)
    pipe.batch_cfg = True
    pipe.transformer = _FakeTransformer()
    pipe.progress_bar = progress_bar
    return pipe


def _branch(value: float, dtype: torch.dtype):
    ctx = torch.full((1, 4, 8), value, dtype=dtype)
    return ctx, torch.zeros(1, 4, 4), torch.zeros(1, 8, dtype=dtype), torch.zeros(1, 4, dtype=dtype)


def _noise(dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    return torch.randn(1, 16, 128, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _timesteps(steps: int) -> torch.Tensor:
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=steps, shift=6.93)
    return _flow_match_timesteps(scheduler, torch.device("cpu"))


def _diffuse(pipe, *, steps=8, guidance_scale=1.0, dtype=torch.bfloat16, seed=0, **kwargs):
    return pipe.diffuse(
        _noise(dtype, seed),
        torch.zeros(1, 16, 4),
        timesteps=_timesteps(steps),
        text_conditioning=(_branch(1.0, dtype), _branch(0.0, dtype)),
        guidance_scale=guidance_scale,
        **kwargs,
    )


def test_default_sampler_is_euler():
    assert torch.equal(_diffuse(_pipeline()), _diffuse(_pipeline(), sampler="euler"))


def test_model_batch_rejects_mismatched_velocity():
    state = SamplingState((torch.zeros(1, 2, 4),), ((1.0, 0.0),))
    pipeline = SimpleNamespace(
        predict_noise_maybe_with_cfg=lambda **kwargs: kwargs["positive_kwargs"]["x_image"][:, :1]
    )
    branch = Flux3DenoiseBranch(torch.zeros(1, 2, 4), torch.float32, {})
    batch = FluxModelBatch({state: FluxModel(pipeline, branch)})
    with pytest.raises(ValueError, match="velocity shape"):
        batch([ModelEvaluation(state, state.latents, (1.0,))])


class TestForwardSampler:
    @staticmethod
    def _pipe(*, flow_map=False, cache_backend=None):
        pipe = _pipeline(cache_backend=cache_backend)
        pipe._flow_map = flow_map
        pipe._execution_device = torch.device("cpu")
        pipe._default_num_inference_steps = 4
        pipe._default_guidance_scale = None if flow_map else 3.5
        pipe._default_flow_shift = 6.93
        pipe._default_size = (64, 64)
        pipe.image_vae_scale_factor = 8
        pipe.captured = {}
        pipe.generate = lambda **kwargs: pipe.captured.update(kwargs) or {}
        return pipe

    @staticmethod
    def _request(**extra_args):
        sp = SimpleNamespace(
            extra_args=extra_args,
            height=None,
            width=None,
            num_outputs_per_prompt=1,
            num_inference_steps=None,
            guidance_scale_provided=False,
            guidance_scale=None,
            seed=0,
            generator=None,
        )
        return SimpleNamespace(prompts=[{"prompt": "x"}], sampling_params=sp, is_dummy_run=lambda: False)

    def test_routes_resolved_sampler(self):
        pipe = self._pipe()
        pipe.forward(self._request(sampler="dpmpp_2m"))
        assert pipe.captured["sampler"] == "dpmpp_2m"
        pipe.forward(self._request())
        assert pipe.captured["sampler"] == "euler"

    def test_rejects_unknown_sampler(self):
        with pytest.raises(ValueError, match="Unsupported sampler"):
            self._pipe().forward(self._request(sampler="lms"))

    def test_flow_map_variant_requires_euler(self):
        pipe = self._pipe(flow_map=True)
        pipe.forward(self._request(sampler="euler"))
        assert pipe.captured["sampler"] == "euler"
        with pytest.raises(ValueError, match="sd variant requires sampler='euler'"):
            pipe.forward(self._request(sampler="heun"))

    def test_rejects_cached_heun(self):
        with pytest.raises(ValueError, match="uncached"):
            self._pipe(cache_backend="cache_dit").forward(self._request(sampler="heun"))
