# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Admission and draft guards must use the same decision for each step."""

import pytest

from tests.core.sched.test_seeded_isolation_admission import _make_scheduler, _run_schedule, _StubRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DecodeRequest(_StubRequest):
    def __init__(self, request_id: str, num_tokens: int = 101):
        super().__init__(request_id, num_computed_tokens=100)
        self.resumable = False
        self.num_in_flight_tokens = 0
        self.num_tokens = num_tokens
        self.prompt_token_ids = [0] * 50
        self.spec_token_ids = [1] * 15


def _case(waiting=1):
    incoming = [_StubRequest(f"incoming-{i}") for i in range(waiting)]
    for request in incoming:
        request.arrival_time = 10.0
    scheduler = _make_scheduler(parked=0, waiting=incoming)
    del scheduler._drop_talker_drafts_if_prefill_pending
    del scheduler._should_defer_waiting_admission
    scheduler._prefill_admission_min_batch = 4
    scheduler._prefill_admission_max_wait_s = 0.025
    scheduler._prefill_admission_min_running = 1
    scheduler.num_spec_tokens = 15
    scheduler.max_model_len = 4096
    scheduler._talker_kstep_armed = lambda: True
    active = _DecodeRequest("active")
    scheduler.running = [active]
    scheduler.requests[active.request_id] = active
    return scheduler, active, incoming


@pytest.mark.parametrize("min_running", [0, 1])
def test_deferred_prefill_keeps_uniform_kstep_drafts(monkeypatch, min_running):
    scheduler, active, incoming = _case()
    scheduler._prefill_admission_min_running = min_running
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.time", lambda: 10.010)
    seen = _run_schedule(scheduler, monkeypatch)
    assert seen["admitted"] is None
    assert list(scheduler.waiting) == incoming
    assert len(active.spec_token_ids) == 15


def test_one_admission_decision_covers_a_deadline_crossing(monkeypatch):
    scheduler, active, incoming = _case()
    decisions = iter([True, False])
    calls = []

    def gate():
        result = next(decisions)
        calls.append(result)
        return result

    scheduler._should_defer_waiting_admission = gate
    assert _run_schedule(scheduler, monkeypatch)["admitted"] is None
    assert calls == [True]
    assert len(active.spec_token_ids) == 15
    assert _run_schedule(scheduler, monkeypatch)["admitted"] == incoming[0].request_id
    assert calls == [True, False]
    assert active.spec_token_ids == []


@pytest.mark.parametrize("reason", ["partial_prefill", "uneven_decode"])
def test_deferred_waiting_does_not_hide_nonuniform_running_rows(monkeypatch, reason):
    scheduler, active, _ = _case()
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.time", lambda: 10.010)
    if reason == "partial_prefill":
        active.num_computed_tokens = 10
    else:
        scheduler.running.append(_DecodeRequest("other", num_tokens=102))
    assert _run_schedule(scheduler, monkeypatch)["admitted"] is None
    assert all(request.spec_token_ids == [] for request in scheduler.running)


@pytest.mark.parametrize("policy", ["disabled", "deadline", "target"])
def test_admitted_prefill_still_drops_mixed_step_drafts(monkeypatch, policy):
    scheduler, active, incoming = _case(waiting=4 if policy == "target" else 1)
    if policy == "disabled":
        scheduler._prefill_admission_min_batch = 0
    monkeypatch.setattr(
        "vllm_omni.core.sched.omni_ar_scheduler.time.time", lambda: 10.030 if policy == "deadline" else 10.010
    )
    assert _run_schedule(scheduler, monkeypatch)["admitted"] == incoming[0].request_id
    assert active.spec_token_ids == []
