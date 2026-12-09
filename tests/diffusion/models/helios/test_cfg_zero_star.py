# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.helios.pipeline_helios import HeliosPipeline, combine_cfg_zero_star, optimized_scale

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _reference_combine(positive: torch.Tensor, negative: torch.Tensor, scale: float, zero_init: bool) -> torch.Tensor:
    """Pre-fix inline math from _denoise_stage1_step / _denoise_stage2_step."""
    batch_size = positive.shape[0]
    positive_flat = positive.view(batch_size, -1)
    negative_flat = negative.view(batch_size, -1)
    alpha_cfg = optimized_scale(positive_flat, negative_flat)
    alpha_cfg = alpha_cfg.view(batch_size, *([1] * (positive.ndim - 1))).to(positive.dtype)
    if zero_init:
        return positive * 0.0
    return negative * alpha_cfg + scale * (positive - negative * alpha_cfg)


@pytest.mark.parametrize("scale", [1.0, 5.0])
def test_combine_matches_reference_math(scale):
    torch.manual_seed(0)
    positive = torch.randn(1, 4, 12, 8, 16)
    negative = torch.randn(1, 4, 12, 8, 16)
    combined = combine_cfg_zero_star(positive, negative, scale, zero_init=False)
    assert torch.allclose(combined, _reference_combine(positive, negative, scale, zero_init=False))


def test_zero_init_returns_zeroed_positive():
    torch.manual_seed(0)
    positive = torch.randn(1, 4, 12, 8, 16)
    negative = torch.randn(1, 4, 12, 8, 16)
    combined = combine_cfg_zero_star(positive, negative, 5.0, zero_init=True)
    assert torch.all(combined == 0)
    assert combined.shape == positive.shape


def test_combine_cfg_noise_unwraps_dispatcher_tuple():
    """The cfg-parallel all-gather hands combine_cfg_noise single-element tuples; they must unwrap."""
    torch.manual_seed(0)
    positive = torch.randn(1, 4, 2, 4, 8)
    negative = torch.randn(1, 4, 2, 4, 8)
    fake_self = SimpleNamespace()  # the zero-star branch is self-free

    combined = HeliosPipeline.combine_cfg_noise(
        fake_self,
        (positive,),
        (negative,),
        5.0,
        False,
        {"helios_cfg_zero_star": {"zero_init": False}},
    )
    assert isinstance(combined, torch.Tensor)
    assert torch.allclose(combined, combine_cfg_zero_star(positive, negative, 5.0, zero_init=False))

    zeroed = HeliosPipeline.combine_cfg_noise(
        fake_self,
        (positive,),
        (negative,),
        5.0,
        False,
        {"helios_cfg_zero_star": {"zero_init": True}},
    )
    assert torch.all(zeroed == 0)

    # Plain tensor inputs keep working (sequential CFG path).
    plain = HeliosPipeline.combine_cfg_noise(
        fake_self, positive, negative, 5.0, False, {"helios_cfg_zero_star": {"zero_init": False}}
    )
    assert torch.allclose(plain, combined)


class _DispatcherSpy:
    """Capture predict_noise_maybe_with_cfg calls without running a real model."""

    def __init__(self, noise: torch.Tensor):
        self.noise = noise
        self.calls: list[dict] = []

    def __call__(
        self,
        do_true_cfg: bool,
        true_cfg_scale: float,
        positive_kwargs: dict,
        negative_kwargs: dict | None,
        cfg_normalize: bool = True,
        output_slice: int | None = None,
        kwargs: dict | None = None,
    ):
        self.calls.append(
            {
                "do_true_cfg": do_true_cfg,
                "true_cfg_scale": true_cfg_scale,
                "positive_kwargs": positive_kwargs,
                "negative_kwargs": negative_kwargs,
                "cfg_normalize": cfg_normalize,
                "kwargs": kwargs,
            }
        )
        return self.noise


class _NeverCalledTransformer:
    """Sentinel that fails the test if the pipeline bypasses the CFG dispatcher."""

    def __init__(self):
        self.config = SimpleNamespace(patch_size=(1, 2, 2))

    def __call__(self, *args, **kwargs):
        raise AssertionError("transformer must not be called directly; CFG must go through the dispatcher")


class _FakeScheduler:
    config = SimpleNamespace(gamma=1.0 / 3.0)
    ori_start_sigmas = [0.0, 0.5]
    timesteps = torch.tensor([1.0])
    sigmas = torch.tensor([0.0, 1.0])

    def set_timesteps(self, num_inference_steps, stage_index=0, device=None, mu=0.0, is_amplify_first_chunk=False):
        self.timesteps = torch.tensor([1.0])

    def step(self, noise_pred, t, latents, return_dict=False, **kwargs):
        return (latents,)


class _FakePBar:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self):
        pass


def _make_pipeline_skeleton(spy: _DispatcherSpy) -> HeliosPipeline:
    """Build a HeliosPipeline without __init__: only the members the denoise loops touch.

    The spy is bound as ``predict_noise_maybe_with_cfg`` (instance attribute
    shadows the mixin method, plain functions are not self-bound) and the
    transformer sentinel raises if the loops bypass the dispatcher.
    """

    def dispatch(
        do_true_cfg: bool,
        true_cfg_scale: float,
        positive_kwargs: dict,
        negative_kwargs: dict | None,
        cfg_normalize: bool = True,
        output_slice: int | None = None,
        kwargs: dict | None = None,
    ):
        return spy(
            do_true_cfg=do_true_cfg,
            true_cfg_scale=true_cfg_scale,
            positive_kwargs=positive_kwargs,
            negative_kwargs=negative_kwargs,
            cfg_normalize=cfg_normalize,
            output_slice=output_slice,
            kwargs=kwargs,
        )

    pipeline = object.__new__(HeliosPipeline)
    pipeline.device = torch.device("cpu")
    pipeline.is_distilled = False
    pipeline.scheduler = _FakeScheduler()
    pipeline.transformer = _NeverCalledTransformer()
    pipeline.predict_noise_maybe_with_cfg = dispatch
    pipeline.progress_bar = lambda total: _FakePBar()
    return pipeline


def test_stage1_sample_routes_zero_star_through_dispatcher():
    """Request-mode _stage1_sample must dispatch zero-star CFG instead of calling the transformer twice."""
    torch.manual_seed(0)
    spy = _DispatcherSpy(torch.randn(1, 4, 2, 4, 8))
    pipeline = _make_pipeline_skeleton(spy)
    latents = torch.randn(1, 4, 2, 4, 8)
    prompt_embeds = torch.randn(1, 8, 16)
    negative_prompt_embeds = torch.randn(1, 8, 16)
    histories = torch.randn(1, 4, 1, 4, 8)

    pipeline._stage1_sample(
        latents=latents,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        timesteps=torch.tensor([800.0, 600.0]),
        guidance_scale=5.0,
        indices_hidden_states=None,
        indices_latents_history_short=None,
        indices_latents_history_mid=None,
        indices_latents_history_long=None,
        latents_history_short=histories,
        latents_history_mid=histories,
        latents_history_long=histories,
        attention_kwargs={},
        transformer_dtype=torch.float32,
        use_cfg_zero_star=True,
        use_zero_init=True,
        zero_steps=1,
    )

    assert len(spy.calls) == 2
    for i, call in enumerate(spy.calls):
        assert call["do_true_cfg"] is True
        assert call["true_cfg_scale"] == 5.0
        assert call["cfg_normalize"] is False
        assert call["negative_kwargs"] is not None
        assert call["negative_kwargs"]["conditioning_branch"] == "negative"
        ctx = call["kwargs"]["helios_cfg_zero_star"]
        # Zero-init boundary: only the first zero_steps steps are zeroed.
        assert ctx["zero_init"] == (i <= 1)

    # Positive branch never carries the negative marker.
    assert all("conditioning_branch" not in c["positive_kwargs"] for c in spy.calls)


def test_stage1_sample_without_zero_star_passes_no_ctx():
    torch.manual_seed(0)
    spy = _DispatcherSpy(torch.randn(1, 4, 2, 4, 8))
    pipeline = _make_pipeline_skeleton(spy)
    histories = torch.randn(1, 4, 1, 4, 8)

    pipeline._stage1_sample(
        latents=torch.randn(1, 4, 2, 4, 8),
        prompt_embeds=torch.randn(1, 8, 16),
        negative_prompt_embeds=torch.randn(1, 8, 16),
        timesteps=torch.tensor([800.0]),
        guidance_scale=5.0,
        indices_hidden_states=None,
        indices_latents_history_short=None,
        indices_latents_history_mid=None,
        indices_latents_history_long=None,
        latents_history_short=histories,
        latents_history_mid=histories,
        latents_history_long=histories,
        attention_kwargs={},
        transformer_dtype=torch.float32,
        use_cfg_zero_star=False,
    )

    assert len(spy.calls) == 1
    assert spy.calls[0]["kwargs"] is None


def _stub_block_noise(batch_size, channel, num_frames, height, width, patch_size=(1, 2, 2), generator=None):
    """Deterministic zero noise of the expected shape."""
    return torch.zeros(batch_size, channel, num_frames, height, width)


def test_stage2_sample_routes_zero_star_through_dispatcher():
    """Pyramid _stage2_sample must dispatch CFG (zero-star or not) instead of dual transformer calls."""
    torch.manual_seed(0)
    spy = _DispatcherSpy(torch.randn(1, 4, 2, 4, 8))
    pipeline = _make_pipeline_skeleton(spy)
    # The stage-2 pyramid transition samples correlated block noise through an
    # FP32 Cholesky factorization that is not guaranteed positive-definite for
    # these tiny inputs; the routing under test starts after that step. Stub
    # it with deterministic noise of the expected shape so the test exercises
    # only the dispatch path.
    pipeline.sample_block_noise = _stub_block_noise

    pipeline._stage2_sample(
        latents=torch.randn(1, 4, 2, 8, 8),
        pyramid_num_stages=2,
        pyramid_num_inference_steps_list=[1, 1],
        prompt_embeds=torch.randn(1, 8, 16),
        negative_prompt_embeds=torch.randn(1, 8, 16),
        guidance_scale=5.0,
        indices_hidden_states=None,
        indices_latents_history_short=None,
        indices_latents_history_mid=None,
        indices_latents_history_long=None,
        latents_history_short=torch.randn(1, 4, 1, 4, 8),
        latents_history_mid=torch.randn(1, 4, 1, 4, 8),
        latents_history_long=torch.randn(1, 4, 1, 4, 8),
        attention_kwargs={},
        transformer_dtype=torch.float32,
        use_cfg_zero_star=True,
        use_zero_init=True,
        zero_steps=1,
        device=torch.device("cpu"),
        generator=torch.Generator(),
    )

    assert len(spy.calls) == 2  # one step per pyramid stage
    for i_s, call in enumerate(spy.calls):
        assert call["do_true_cfg"] is True
        ctx = call["kwargs"]["helios_cfg_zero_star"]
        # Zero-init boundary: pyramid stage 0 only.
        assert ctx["zero_init"] == (i_s == 0)


def test_stage2_sample_without_zero_star_still_dispatches():
    torch.manual_seed(0)
    spy = _DispatcherSpy(torch.randn(1, 4, 2, 4, 8))
    pipeline = _make_pipeline_skeleton(spy)

    pipeline._stage2_sample(
        latents=torch.randn(1, 4, 2, 8, 8),
        pyramid_num_stages=1,
        pyramid_num_inference_steps_list=[1],
        prompt_embeds=torch.randn(1, 8, 16),
        negative_prompt_embeds=torch.randn(1, 8, 16),
        guidance_scale=5.0,
        indices_hidden_states=None,
        indices_latents_history_short=None,
        indices_latents_history_mid=None,
        indices_latents_history_long=None,
        latents_history_short=torch.randn(1, 4, 1, 4, 8),
        latents_history_mid=torch.randn(1, 4, 1, 4, 8),
        latents_history_long=torch.randn(1, 4, 1, 4, 8),
        attention_kwargs={},
        transformer_dtype=torch.float32,
        use_cfg_zero_star=False,
        device=torch.device("cpu"),
        generator=torch.Generator(),
    )

    assert len(spy.calls) == 1
    assert spy.calls[0]["kwargs"] is None
