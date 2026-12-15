# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.diffusion.models.cosmos3.moh_timing import MOH_TIMING_CONTRACT, model_timing_ms

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("contract", [None, "legacy_policy_wall", "moh_sample_actions_v1", "moh_sample_actions_v2", ""])
def test_sampler_timing_requires_versioned_contract(contract):
    assert model_timing_ms({"infer_ms": 7.5}, contract, "infer_ms") is None


@pytest.mark.parametrize(
    "timing",
    [
        None,
        [],
        "7.5",
        {},
        {"infer_ms": True},
        {"infer_ms": False},
        {"infer_ms": -1},
        {"infer_ms": float("nan")},
        {"infer_ms": float("inf")},
        {"infer_ms": "7.5"},
    ],
)
def test_invalid_sampler_timing_is_missing(timing):
    assert model_timing_ms(timing, MOH_TIMING_CONTRACT, "infer_ms") is None


@pytest.mark.parametrize("value", [0, 7, 7.5])
def test_sampler_timing_accepts_finite_nonnegative_numbers(value):
    assert model_timing_ms({"infer_ms": value}, MOH_TIMING_CONTRACT, "infer_ms") == float(value)


@pytest.mark.parametrize("device", ["cpu", "cuda", "npu"])
def test_sampler_timer_waits_for_device_at_both_boundaries(monkeypatch, device):
    from vllm_omni.diffusion.models.cosmos3 import moh_timing
    from vllm_omni.platforms import current_omni_platform

    events = []
    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: events.append("sync"))

    def clock():
        events.append("clock")
        return 1.0

    monkeypatch.setattr(moh_timing.time, "monotonic", clock)
    assert moh_timing.sampler_timestamp(device) == 1.0
    assert moh_timing.sampler_timestamp(device) == 1.0
    assert events == (["clock", "clock"] if device == "cpu" else ["sync", "clock", "sync", "clock"])
