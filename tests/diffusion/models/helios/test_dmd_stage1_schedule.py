# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""DMD stage-1 schedules must keep the requested number of timesteps."""

import numpy as np
import pytest

from vllm_omni.diffusion.models.helios.pipeline_helios import HeliosPipeline
from vllm_omni.diffusion.models.helios.scheduling_helios import HeliosScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _dmd_scheduler(*, stages: int = 1, **kwargs) -> HeliosScheduler:
    stage_range = [0.0, 1.0] if stages == 1 else [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    return HeliosScheduler(scheduler_type="dmd", stages=stages, stage_range=stage_range, **kwargs)


@pytest.mark.parametrize("num_steps", [1, 2, 5])
def test_dmd_explicit_stage1_sigmas_keep_requested_timesteps(num_steps):
    pipeline = object.__new__(HeliosPipeline)
    pipeline.is_distilled = True
    sigmas = pipeline._stage1_sigmas(num_steps)

    assert len(sigmas) == num_steps
    scheduler = _dmd_scheduler()
    scheduler.set_timesteps(num_steps, sigmas=sigmas)

    assert len(scheduler.timesteps) == num_steps
    assert len(scheduler.sigmas) == num_steps + 1


def test_dmd_explicit_sigmas_keep_one_timestep_with_dynamic_shifting():
    scheduler = _dmd_scheduler(use_dynamic_shifting=True)
    scheduler.set_timesteps(1, sigmas=np.linspace(0.999, 0.0, 2)[:-1], mu=0.5)

    assert len(scheduler.timesteps) == 1


def test_dmd_generated_stage2_schedule_unchanged():
    scheduler = _dmd_scheduler(stages=3)
    scheduler.set_timesteps(2, stage_index=0)

    assert len(scheduler.timesteps) == 2
