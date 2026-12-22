# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Local generation coalescing preserves scheduler state until a batch can execute."""

from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.output import SchedulerOutput

from tests.core.sched.test_generation_scheduler_atomic_chunk import (
    _make_request,
    _make_scheduler,
    _stage_waiting_chunk,
)
from vllm_omni.core.sched.omni_generation_scheduler import VLLMScheduler
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def scheduler(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_generation_scheduler.time.monotonic", lambda: clock[0])
    s = _make_scheduler(budget=32)
    s.input_coordinator = None
    s._native_data_plane = False
    s.use_v2_model_runner = True
    s._generation_min_batch_size = 4
    s._generation_max_wait_s = 0.012
    s._generation_pending_inputs = set()
    for i in range(4):
        s.requests[str(i)] = _make_request(str(i), 8)
    s.waiting.add_request(s.requests["0"])
    return s, clock


@pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting"])
@pytest.mark.parametrize("release", ["timeout", "target"])
def test_stateless_chunk_wait_keeps_ready_input_until_release(monkeypatch, mocker, queue_name, release):
    clock = [10.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_generation_scheduler.time.monotonic", lambda: clock[0])
    s = _make_scheduler(budget=32)
    s._generation_min_batch_size = 4
    s._generation_max_wait_s = 0.012
    s._generation_pending_inputs = set()
    for i in range(4):
        s.requests[str(i)] = _make_request(str(i), 8)
    _stage_waiting_chunk(s, s.requests["0"], queue_name)
    allocate = mocker.spy(s.kv_cache_manager, "allocate_slots")
    assert not s.schedule().num_scheduled_tokens
    clock[0] += 0.006
    assert not s.schedule().num_scheduled_tokens
    assert s._generation_batch_deadline == pytest.approx(10.012)
    assert s.input_coordinator.requests_with_ready_chunks == {"0"}
    allocate.assert_not_called()
    if release == "timeout":
        clock[0] += 0.006
        expected = {"0": 8}
    else:
        for i in range(1, 4):
            _stage_waiting_chunk(s, s.requests[str(i)], queue_name)
        expected = {str(i): 8 for i in range(4)}
    assert s.schedule().num_scheduled_tokens == expected
    assert s._generation_batch_deadline is None
    assert not s.input_coordinator.requests_with_ready_chunks


def test_local_wait_uses_overridden_readiness_without_receiver(monkeypatch):
    s, clock = scheduler(monkeypatch)
    ready = {"0"}
    monkeypatch.setattr(s, "_get_coalescing_ready_request_ids", lambda: ready)
    s._coalesce_on_tick()
    assert s._generation_defer_batch
    assert s._generation_batch_deadline == pytest.approx(10.012)
    clock[0] += 0.003
    ready.update({"1", "2", "3"})
    s._coalesce_on_tick()
    assert not s._generation_defer_batch
    assert s._generation_batch_deadline is None


@pytest.mark.parametrize("release", ["timeout", "target"])
@pytest.mark.parametrize("source", ["override", "stage_zero"])
def test_input_readiness_defers_upstream_fallback_without_connector(monkeypatch, mocker, release, source):
    s, clock = scheduler(monkeypatch)
    ready = {"0"}
    if source == "override":
        monkeypatch.setattr(s, "_get_coalescing_ready_request_ids", lambda: ready.copy())
    else:
        s.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    allocate = mocker.spy(s.kv_cache_manager, "allocate_slots")
    budgets = []

    def upstream(self, throttle_prefills=False):
        budgets.append(self.max_num_scheduled_tokens)
        assert self.max_num_scheduled_tokens == 0
        output = SchedulerOutput.make_empty()
        output.finished_req_ids = {"finished"}
        return output

    monkeypatch.setattr(VLLMScheduler, "schedule", upstream)
    payload = s.requests["0"].additional_information = {"audio": [1, 2]}
    assert s.schedule().finished_req_ids == {"finished"}
    clock[0] += 0.006
    assert not s.schedule().num_scheduled_tokens
    assert budgets == [0, 0]
    allocate.assert_not_called()
    assert s.max_num_scheduled_tokens == 32
    assert s.requests["0"].additional_information is payload
    assert s.requests["0"].num_computed_tokens == s.requests["0"].num_in_flight_tokens == 0
    assert list(s.waiting) == [s.requests["0"]]
    if release == "timeout":
        clock[0] += 0.006
        expected = {"0": 8}
    else:
        for i in range(1, 4):
            s.waiting.add_request(s.requests[str(i)])
            ready.add(str(i))
        expected = {str(i): 8 for i in range(4)}
    assert s.schedule().num_scheduled_tokens == expected
    assert s._generation_batch_deadline is None
    assert s.max_num_scheduled_tokens == 32
    if source == "stage_zero":
        assert s._get_coalescing_ready_request_ids() == set()


def test_custom_readiness_fallback_restores_budget_and_queues_on_failure(monkeypatch, mocker):
    s, _ = scheduler(monkeypatch)
    monkeypatch.setattr(s, "_get_coalescing_ready_request_ids", lambda: {"0"})
    restore = mocker.spy(s, "_restore_omni_wait_queues")

    def upstream(self, throttle_prefills=False):
        assert self.max_num_scheduled_tokens == 0
        raise RuntimeError("upstream failed")

    monkeypatch.setattr(VLLMScheduler, "schedule", upstream)
    with pytest.raises(RuntimeError, match="upstream failed"):
        s.schedule()
    assert s.max_num_scheduled_tokens == 32
    restore.assert_called_once()
    assert list(s.waiting) == [s.requests["0"]]


def test_stateful_stage_zero_async_chunk_coalesces_on_tick_without_blocking_inbox(monkeypatch):
    import queue

    s, clock = scheduler(monkeypatch)
    s.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    s.input_coordinator = OmniSchedulingCoordinator(stage_id=0, async_chunk=True)
    s._retains_state_across_chunks = True

    class _ForbiddenInbox:
        def get(self, *args, **kwargs):
            raise AssertionError("stage 0 must never block on connector inbox")

        def get_nowait(self):
            raise queue.Empty

    s._omni_connector_output_inbox = _ForbiddenInbox()
    assert s._coalesces_on_tick() is True
    assert s._drain_omni_connector_outputs() == []
    s._coalesce_on_tick()
    assert s._generation_defer_batch is True
    assert s._generation_batch_deadline == pytest.approx(10.012)
    clock[0] += 0.012
    s._coalesce_on_tick()
    assert s._generation_defer_batch is False
    assert s._generation_batch_deadline is None
