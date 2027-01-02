# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-2 pyramid dynamic shifting must use the upsampled stage resolution."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.helios.pipeline_helios import HeliosPipeline
from vllm_omni.diffusion.models.utils import calculate_shift

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _RecordingScheduler:
    config = SimpleNamespace(gamma=1.0 / 3.0)
    ori_start_sigmas = [0.0, 0.5]

    def __init__(self):
        self.mus: list[float] = []
        self.timesteps = torch.tensor([1.0])
        self.sigmas = torch.tensor([0.0, 1.0])

    def set_timesteps(self, num_inference_steps, stage_index=0, device=None, mu=0.0, is_amplify_first_chunk=False):
        self.mus.append(mu)
        self.timesteps = torch.tensor([1.0])

    def step(self, noise_pred, t, latents, return_dict=False, **kwargs):
        return (latents,)


class _ProgressBar:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self):
        pass


def _make_pipeline() -> tuple[HeliosPipeline, _RecordingScheduler]:
    scheduler = _RecordingScheduler()
    pipeline = object.__new__(HeliosPipeline)
    pipeline.device = torch.device("cpu")
    pipeline.is_distilled = False
    pipeline.scheduler = scheduler
    pipeline.transformer = SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2)))
    pipeline.progress_bar = lambda total: _ProgressBar()

    def dispatch(
        do_true_cfg,
        true_cfg_scale,
        positive_kwargs,
        negative_kwargs,
        cfg_normalize=True,
        output_slice=None,
        kwargs=None,
    ):
        return torch.zeros_like(positive_kwargs["hidden_states"])

    def sample_block_noise(batch_size, channel, num_frames, height, width, patch_size=(1, 2, 2), generator=None):
        return torch.zeros(batch_size, channel, num_frames, height, width)

    pipeline.predict_noise_maybe_with_cfg = dispatch
    pipeline.sample_block_noise = sample_block_noise
    return pipeline, scheduler


def test_stage2_dynamic_shift_uses_current_stage_resolution():
    pipeline, scheduler = _make_pipeline()
    latents = torch.zeros(1, 4, 2, 8, 8)
    histories = torch.zeros(1, 4, 1, 4, 8)

    pipeline._stage2_sample(
        latents=latents,
        pyramid_num_stages=2,
        pyramid_num_inference_steps_list=[1, 1],
        prompt_embeds=torch.zeros(1, 8, 16),
        negative_prompt_embeds=None,
        guidance_scale=1.0,
        indices_hidden_states=None,
        indices_latents_history_short=None,
        indices_latents_history_mid=None,
        indices_latents_history_long=None,
        latents_history_short=histories,
        latents_history_mid=histories,
        latents_history_long=histories,
        attention_kwargs={},
        transformer_dtype=torch.float32,
        device=torch.device("cpu"),
        generator=torch.Generator(),
    )

    # Stage 0 runs at 4x4 latents (2 frames, patch 1x2x2 -> 8 tokens); stage 1
    # upsamples to 8x8 (32 tokens). The second mu must reflect the new shape.
    assert scheduler.mus == [calculate_shift(8), calculate_shift(32)]
