# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise the production denoising loop with deterministic velocity fields."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
    Cosmos3OmniDiffusersPipeline,
    get_cosmos3_post_process_func,
)


class Harness:
    _begin_cache_evaluation = Cosmos3OmniDiffusersPipeline._begin_cache_evaluation
    _set_generation_tokens = Cosmos3OmniDiffusersPipeline._set_generation_tokens

    def __init__(self):
        self.scheduler = object()
        self.calls = []
        self.reset_count = 0
        self.transformer = SimpleNamespace(
            reset_cache=lambda: None,
            reset_pp_step=lambda: None,
        )

    def _scheduler_step_via_pp_driver(self, noise_pred, timestep, latents, *, step_scheduler, generator):
        return step_scheduler.step(noise_pred, timestep, latents, generator=generator, return_dict=False)[0]

    def _sync_pp_send(self):
        pass

    def _pp_parallel_active(self):
        return False

    def _set_denoise_step_metadata(self, *args):
        pass

    def _clear_denoise_step_metadata(self):
        pass

    def _predict_noise_via_pp_driver(self, *, shared_kwargs, **kwargs):
        kwargs.pop("_cache_context", None)
        return self.velocity(**kwargs, **shared_kwargs)

    def velocity(self, **kwargs):
        actions = kwargs["action_latents"]
        times = kwargs.get("action_timesteps", kwargs["timestep"][:, None].expand(-1, actions.shape[1]))
        self.calls.append((times.clone(), actions.clone()))
        return torch.ones_like(kwargs["hidden_states"]), actions + 1 + times[..., None] / 1000

    def _cfg_parallel_active(self):
        return False

    def _new_cosmos3_state(self, session_id):
        return None

    def _kv_reset_und(self, state):
        pass

    def _kv_load_und(self, state, *, is_negative):
        return False

    def _set_mixed_precision_step(self, index, total):
        pass

    def _reset_mixed_precision(self):
        self.reset_count += 1

    def progress_bar(self, iterable):
        return iterable


def denoise(harness, *, device="cpu", schedule="has_euler", stream=None):
    return Cosmos3OmniDiffusersPipeline.diffuse(
        harness,
        latents=torch.zeros(1, 1, 2, 1, 1, device=device),
        timesteps=torch.linspace(1000, 100, 10, device=device),
        cond_ids=torch.zeros(1, 1, dtype=torch.long, device=device),
        cond_mask=torch.ones(1, 1, device=device),
        uncond_ids=torch.zeros(1, 1, dtype=torch.long, device=device),
        uncond_mask=torch.ones(1, 1, device=device),
        guidance_scale=1,
        shared_kwargs={},
        action_schedule=schedule,
        action_stream=stream,
        action_latents=torch.zeros(1, 16, 64, device=device),
        action_velocity_mask=torch.ones(1, 16, 1, device=device),
        raw_action_dim=10,
    )


def test_paper_schedule_finalizes_first_action_in_one_step():
    harness = Harness()
    denoise(harness)
    times = torch.cat([times for times, _ in harness.calls]) / 1000
    assert torch.equal(times[0], torch.ones(16))
    assert times[1, 0] == 0 and bool((times[1, 1:] > 0).all())
    assert bool((times[1:] <= times[:-1]).all())
    assert bool((times[:, 1:] >= times[:, :-1]).all())
    torch.testing.assert_close(times[:, -1], torch.linspace(1, 0, 11)[:-1])
    duration = 0.1 + 0.9 * (8 / 15) ** 0.6
    assert times[3, 8].item() == pytest.approx(1 - 0.3 / duration)


def test_finalized_actions_are_frozen_until_the_end():
    harness = Harness()
    _, actions = denoise(harness)
    assert len(harness.calls) == 10
    for times, before in harness.calls[1:]:
        torch.testing.assert_close(before[times == 0], actions[times == 0], rtol=0, atol=0)
    assert not torch.equal(actions[:, 0], actions[:, -1])


def test_constant_baseline_shares_time_and_runs_all_steps():
    harness = Harness()
    _, actions = denoise(harness, schedule="constant_euler")
    assert len(harness.calls) == 10
    for index, (times, _) in enumerate(harness.calls):
        torch.testing.assert_close(times, torch.full((1, 16), float(1000 - index * 100)), rtol=0, atol=1e-4)
    torch.testing.assert_close(actions[:, 1:, :10], actions[:, :1, :10].expand(-1, 15, -1), rtol=0, atol=0)


def test_legacy_default_keeps_original_scheduler_path():
    harness = Harness()
    steps = []

    class Scheduler:
        def step(self, prediction, timestep, latents, **kwargs):
            steps.append(timestep.item())
            return (latents - 0.1 * prediction,)

    harness.scheduler = Scheduler()
    _, legacy = denoise(harness, schedule=None)
    _, constant = denoise(Harness(), schedule="constant_euler")
    assert len(steps) == 10 and steps == list(range(1000, 0, -100))
    torch.testing.assert_close(legacy, constant, rtol=1e-5, atol=1e-6)


def test_action_only_envelope_passes_real_postprocessor():
    action = torch.zeros(1, 16, 10)
    metadata = {"common": {"action_only_output": True}, "actions": {"raw_action_dim": 10}}
    postprocess = get_cosmos3_post_process_func(SimpleNamespace())
    result = postprocess({"payload": {"actions": action}, "metadata": metadata})
    assert result["payload"]["actions"] is action and result["payload"]["video"] == []
    assert result["metadata"] == metadata


pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
