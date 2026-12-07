# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU tests for SparkStreamer-H3 stage resolution and Euler/SGF sampling."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.sparkstreamer_h3 import pipeline as stage_spec
from vllm_omni.diffusion.models.sparkstreamer_h3.config import SparkStreamerConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Adapter:
    def __init__(self, kind: str, *, rola: bool = False, sgf_plus: bool = False):
        self.kind = kind
        self.rola_contract = {"version": "h3-rola.v2", "config": {}} if rola else None
        self.sgf_plus = {"version": "h3-sgf-plus.v1", "config": {}} if sgf_plus else None


SGF = _Adapter("stage2")
SGF_PLUS = _Adapter("stage2", rola=True, sgf_plus=True)
DENSE_STAGE2 = _Adapter("stage1r")
ROLA_STAGE3 = _Adapter("stage1r", rola=True)
STAGE4 = _Adapter("stage4", rola=True)


def test_auto_follows_the_manifest():
    assert stage_spec.resolve(adapter=SGF).stage == "5"
    assert stage_spec.resolve(adapter=SGF_PLUS).stage == "6"
    assert stage_spec.resolve(adapter=DENSE_STAGE2).stage == "1r"
    assert stage_spec.resolve(adapter=STAGE4).stage == "4"
    assert stage_spec.resolve(adapter=None).stage == "5"
    assert stage_spec.resolve("5", adapter=None).stage == "5"


def test_course_stages_sample_the_way_they_were_trained():
    two = stage_spec.resolve("2", adapter=DENSE_STAGE2)
    three = stage_spec.resolve("3", adapter=ROLA_STAGE3)
    assert (two.sampler, two.steps, two.final) == ("euler", 29, False)
    assert (three.sampler, three.steps, three.final) == ("euler", 29, False)
    four = stage_spec.resolve("4", adapter=STAGE4)
    assert (four.sampler, four.steps, four.final) == ("sgf", 4, False)
    for stage, adapter in (("5", SGF), ("6", SGF_PLUS)):
        spec = stage_spec.resolve(stage, adapter=adapter)
        assert (spec.sampler, spec.steps, spec.final) == ("sgf", 4, True)


def test_stage_and_steps_come_from_model_config():
    cfg = SparkStreamerConfig.from_model_config(
        {
            "sparkstreamer_stage": "3",
            "sparkstreamer_stage_steps": 8,
        }
    )
    spec = stage_spec.resolve(stage=cfg.stage, steps=cfg.stage_steps, adapter=ROLA_STAGE3)
    assert (spec.stage, spec.steps) == ("3", 8)


@pytest.mark.parametrize(
    ("stage", "adapter"),
    [
        ("2", ROLA_STAGE3),
        ("3", DENSE_STAGE2),
        ("3", SGF),
        ("4", ROLA_STAGE3),
        ("5", SGF_PLUS),
        ("6", SGF),
        ("2", None),
    ],
)
def test_refuses_a_stage_the_checkpoint_was_not_trained_as(stage, adapter):
    with pytest.raises(ValueError):
        stage_spec.resolve(stage, adapter=adapter)


@pytest.mark.parametrize(
    ("stage", "adapter", "steps"),
    [
        ("2", DENSE_STAGE2, 1),
        ("2", DENSE_STAGE2, 65),
        ("2", DENSE_STAGE2, True),
        ("4", STAGE4, 8),
        ("5", SGF, 8),
    ],
)
def test_refuses_an_impossible_step_count(stage, adapter, steps):
    with pytest.raises(ValueError):
        stage_spec.resolve(stage, steps=steps, adapter=adapter)


def test_euler_grid_is_native_h3s_grid():
    video, audio = stage_spec.euler_grid(4)
    assert torch.allclose(video, torch.tensor([1.0, 0.97297299, 0.92307693, 0.8, 0.0]), atol=1e-7)
    assert torch.allclose(audio, torch.tensor([1.0, 0.9, 0.75, 0.5, 0.0]), atol=1e-7)
    for steps in (2, 29, 64):
        video, audio = stage_spec.euler_grid(steps)
        assert video.numel() == steps + 1
        assert audio.numel() == steps + 1
        assert float(video[0]) == 1.0
        assert float(video[-1]) == 0.0
        assert float(audio[0]) == 1.0
        assert float(audio[-1]) == 0.0
        assert bool((video[1:] < video[:-1]).all())
        assert bool((audio[1:] < audio[:-1]).all())


def test_four_step_euler_grid_is_the_sgf_schedule():
    video, audio = stage_spec.euler_grid(4)
    assert torch.equal(video[:-1], 1.0 - stage_spec.stage2_timesteps())
    assert torch.equal(audio[:-1], 1.0 - stage_spec.stage2_audio_timesteps())


def test_euler_step_matches_the_native_ratio_form():
    generator = torch.Generator().manual_seed(3)
    sample = torch.randn(2, 3, 5, 4, 4, generator=generator)
    velocity = torch.randn(2, 3, 5, 4, 4, generator=generator)
    time, sigma, sigma_next = 0.75, 0.25, 0.125
    moved, denoised = stage_spec.euler_step(sample, velocity, time, torch.tensor(sigma), torch.tensor(sigma_next))
    x0 = sample + (1.0 - time) * velocity
    ratio = sigma_next / sigma
    assert torch.equal(denoised, x0)
    assert torch.equal(moved, ratio * sample + (1.0 - ratio) * x0)
    assert not torch.equal(moved, sample + (sigma_next - sigma) * velocity)


def test_sample_chunk_euler_lands_on_x0_and_commits_it():
    steps = 29
    target = torch.randn(1, 24, 5, 2, 2, generator=torch.Generator().manual_seed(5))
    noise = torch.randn(1, 24, 5, 2, 2, generator=torch.Generator().manual_seed(7))
    seen: list[float] = []

    def forward(current, time):
        seen.append(float(time))
        return (target - current) / (1.0 - time)

    committed: dict[str, object] = {}

    def commit(clean, time):
        committed["latent"] = clean
        committed["time"] = float(time)

    out = stage_spec.sample_chunk_euler(forward, noise, steps=steps, commit=commit, chunk_index=3)
    assert len(seen) == steps
    assert torch.allclose(out, target, atol=1e-5)
    assert torch.allclose(committed["latent"], target, atol=1e-5)
    assert committed["time"] == 1.0


def test_sample_chunk_euler_av_walks_both_modalities_and_commits():
    steps = 6
    video_target = torch.randn(1, 24, 5, 2, 2, generator=torch.Generator().manual_seed(11))
    audio_target = torch.randn(1, 2, 32, 7, generator=torch.Generator().manual_seed(13))
    video_noise = torch.randn(1, 24, 5, 2, 2, generator=torch.Generator().manual_seed(17))
    audio_noise = torch.randn(1, 2, 32, 7, generator=torch.Generator().manual_seed(19))
    video_sigmas, audio_sigmas = stage_spec.euler_grid(steps)
    times: list[tuple[float, float]] = []

    def forward(video, audio, video_t, audio_t):
        times.append((float(video_t), float(audio_t)))
        return (video_target - video) / (1.0 - video_t), (audio_target - audio) / (1.0 - audio_t)

    committed: dict[str, object] = {}

    def commit(video, audio, time):
        committed.update(video=video, audio=audio, time=float(time))

    video_out, audio_out = stage_spec.sample_chunk_euler_av(
        forward, video_noise, audio_noise, steps=steps, commit=commit
    )
    assert len(times) == steps
    assert torch.allclose(video_out, video_target, atol=1e-5)
    assert torch.allclose(audio_out, audio_target, atol=1e-5)
    assert torch.allclose(committed["video"], video_target, atol=1e-5)
    assert torch.allclose(committed["audio"], audio_target, atol=1e-5)
    assert committed["time"] == 1.0
    for step, (video_t, audio_t) in enumerate(times):
        assert video_t == float(1.0 - video_sigmas[step])
        assert audio_t == float(1.0 - audio_sigmas[step])
