# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the shared ``retrieve_timesteps`` helper.

The pipelines used to keep their own copies of this diffusers helper. Most
matched diffusers 0.42.1 apart from type hints. Three differed only on paths
their pipelines never reach: OmniGen2's had no ``sigmas`` branch, Anima's
filled in a ``None`` step count, and Ovis-Image's used other error text. The
shared helper must return exactly what diffusers returns: the same timesteps,
sigmas, step count and errors. If a diffusers upgrade changes this helper,
this test fails; decide then whether vLLM-Omni should follow upstream.
"""

import numpy as np
import pytest
import torch
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler,
    HeunDiscreteScheduler,
    UniPCMultistepScheduler,
)
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import (
    retrieve_timesteps as diffusers_retrieve_timesteps,
)

from vllm_omni.diffusion.models.schedulers.timesteps import retrieve_timesteps
from vllm_omni.diffusion.models.utils import calculate_shift

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

SCHEDULER_FACTORIES = {
    "flow_match_static_shift": lambda: FlowMatchEulerDiscreteScheduler(shift=3.0),
    "flow_match_dynamic_shift": lambda: FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting=True,
        base_shift=0.5,
        max_shift=1.15,
        base_image_seq_len=256,
        max_image_seq_len=4096,
    ),
    "flow_match_exponential_shift_terminal": lambda: FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting=True,
        shift_terminal=0.02,
        time_shift_type="exponential",
    ),
    "euler_discrete": lambda: EulerDiscreteScheduler(),
    "dpm_solver_multistep": lambda: DPMSolverMultistepScheduler(),
    "unipc_multistep_flow_sigmas": lambda: UniPCMultistepScheduler(
        use_flow_sigmas=True, prediction_type="flow_prediction"
    ),
    "ddim": lambda: DDIMScheduler(),
    "heun_discrete_second_order": lambda: HeunDiscreteScheduler(),
}

DYNAMIC_SHIFT_SCHEDULERS = {"flow_match_dynamic_shift", "flow_match_exponential_shift_terminal"}

SUPPORTED_MODES = {
    "flow_match_static_shift": {"steps", "sigmas", "timesteps"},
    "flow_match_dynamic_shift": {"steps", "sigmas", "timesteps"},
    "flow_match_exponential_shift_terminal": {"steps", "sigmas", "timesteps"},
    "euler_discrete": {"steps", "sigmas", "timesteps"},
    "dpm_solver_multistep": {"steps", "timesteps"},
    "unipc_multistep_flow_sigmas": {"steps", "sigmas"},
    "ddim": {"steps"},
    "heun_discrete_second_order": {"steps", "timesteps"},
}


def _call_kwargs(scheduler_name: str, mode: str, num_steps: int) -> dict:
    kwargs: dict = {}
    if mode == "steps":
        kwargs["num_inference_steps"] = num_steps
    elif mode == "sigmas":
        kwargs["sigmas"] = np.linspace(1.0, 1 / num_steps, num_steps)
    else:
        kwargs["timesteps"] = [int(t) for t in np.linspace(999, 1, num_steps)]
    if scheduler_name in DYNAMIC_SHIFT_SCHEDULERS:
        kwargs["mu"] = calculate_shift(4096)
    return kwargs


def _scheduler_state(scheduler) -> dict[str, torch.Tensor]:
    return {
        name: value.clone()
        for name, value in vars(scheduler).items()
        if isinstance(value, torch.Tensor) and name in {"timesteps", "sigmas"}
    }


@pytest.mark.parametrize("num_steps", [1, 4, 28, 50])
@pytest.mark.parametrize(
    ("scheduler_name", "mode"),
    [(name, mode) for name, modes in SUPPORTED_MODES.items() for mode in sorted(modes)],
)
def test_retrieve_timesteps_matches_diffusers(scheduler_name: str, mode: str, num_steps: int):
    kwargs = _call_kwargs(scheduler_name, mode, num_steps)
    ours_scheduler = SCHEDULER_FACTORIES[scheduler_name]()
    ref_scheduler = SCHEDULER_FACTORIES[scheduler_name]()

    ours_timesteps, ours_steps = retrieve_timesteps(ours_scheduler, device="cpu", **kwargs)
    ref_timesteps, ref_steps = diffusers_retrieve_timesteps(ref_scheduler, device="cpu", **kwargs)

    assert ours_steps == ref_steps
    assert ours_timesteps.dtype == ref_timesteps.dtype
    torch.testing.assert_close(ours_timesteps, ref_timesteps, rtol=0, atol=0, equal_nan=True)
    ours_state = _scheduler_state(ours_scheduler)
    ref_state = _scheduler_state(ref_scheduler)
    assert ours_state.keys() == ref_state.keys()
    for name in ref_state:
        torch.testing.assert_close(ours_state[name], ref_state[name], rtol=0, atol=0, equal_nan=True)


def test_retrieve_timesteps_custom_schedule_sets_step_count():
    sigmas = [1.0, 0.75, 0.5, 0.25]
    timesteps, num_steps = retrieve_timesteps(
        FlowMatchEulerDiscreteScheduler(), num_inference_steps=50, device="cpu", sigmas=sigmas
    )

    assert num_steps == len(sigmas)
    assert timesteps.shape == (len(sigmas),)


class RecordingScheduler:
    def __init__(self):
        self.calls: list[dict] = []

    def set_timesteps(self, num_inference_steps=None, device=None, timesteps=None, sigmas=None, **kwargs):
        self.calls.append(
            {"num_inference_steps": num_inference_steps, "device": device, "timesteps": timesteps, "sigmas": sigmas}
            | kwargs
        )
        schedule = timesteps if timesteps is not None else sigmas
        num_steps = num_inference_steps if schedule is None else len(schedule)
        self.timesteps = torch.arange(num_steps, 0, -1, device=device)


@pytest.mark.parametrize(
    "schedule",
    [
        pytest.param({"num_inference_steps": 3}, id="steps"),
        pytest.param({"sigmas": [1.0, 0.5, 0.25]}, id="sigmas_list"),
        pytest.param({"timesteps": [999, 500, 1]}, id="timesteps_list"),
    ],
)
def test_retrieve_timesteps_forwards_device_and_extra_kwargs(schedule: dict):
    device = torch.device("meta")
    ours, ref = RecordingScheduler(), RecordingScheduler()

    ours_timesteps, ours_steps = retrieve_timesteps(ours, device=device, num_tokens=4096, **schedule)
    ref_timesteps, ref_steps = diffusers_retrieve_timesteps(ref, device=device, num_tokens=4096, **schedule)

    assert ours.calls == ref.calls
    assert [call["device"] for call in ours.calls] == [device]
    assert [call["num_tokens"] for call in ours.calls] == [4096]
    assert ours_timesteps.device == ref_timesteps.device == device
    assert ours_timesteps.shape == ref_timesteps.shape == (3,)
    assert ours_steps == ref_steps == 3


def _error_message(fn, *args, **kwargs) -> str:
    with pytest.raises(ValueError) as exc_info:
        fn(*args, **kwargs)
    return str(exc_info.value)


def test_retrieve_timesteps_rejects_timesteps_and_sigmas_together():
    kwargs = {"device": "cpu", "timesteps": [999, 500], "sigmas": [1.0, 0.5]}
    ours = _error_message(retrieve_timesteps, FlowMatchEulerDiscreteScheduler(), **kwargs)
    ref = _error_message(diffusers_retrieve_timesteps, FlowMatchEulerDiscreteScheduler(), **kwargs)

    assert ours == ref
    assert "Only one of `timesteps` or `sigmas`" in ours


@pytest.mark.parametrize(
    ("scheduler_name", "mode"),
    [(name, mode) for name, modes in SUPPORTED_MODES.items() for mode in ("sigmas", "timesteps") if mode not in modes],
)
def test_retrieve_timesteps_rejects_unsupported_custom_schedule(scheduler_name: str, mode: str):
    kwargs = _call_kwargs(scheduler_name, mode, num_steps=4)
    ours_scheduler = SCHEDULER_FACTORIES[scheduler_name]()
    ref_scheduler = SCHEDULER_FACTORIES[scheduler_name]()
    steps_before = ours_scheduler.num_inference_steps
    state_before = _scheduler_state(ours_scheduler)

    ours = _error_message(retrieve_timesteps, ours_scheduler, device="cpu", **kwargs)
    ref = _error_message(diffusers_retrieve_timesteps, ref_scheduler, device="cpu", **kwargs)

    assert ours == ref
    assert "does not support custom" in ours
    assert ours_scheduler.num_inference_steps == steps_before
    state_after = _scheduler_state(ours_scheduler)
    assert state_after.keys() == state_before.keys()
    for name in state_before:
        torch.testing.assert_close(state_after[name], state_before[name], rtol=0, atol=0, equal_nan=True)
