# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded readiness coalescing must not allocate or consume request state."""

import queue
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.outputs import OmniConnectorOutput, SchedulingMetadataUpdate

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_idle_wait_wakes_on_input_without_extending_coalescing_deadline(monkeypatch):
    events = [notification("0"), notification("1", "2", "3")]
    s, clock = scheduler(monkeypatch, delayed=[(0.004, events[0]), (0.002, events[1])])
    s._generation_coalescing_policy = "idle_wait"
    for request in s.requests.values():
        request.status = RequestStatus.WAITING_FOR_CHUNK
    assert s._drain_omni_connector_outputs() == events
    assert clock[0] == pytest.approx(10.006)
    assert s._omni_connector_output_inbox.waits == pytest.approx([0.012, 0.012])


@pytest.mark.parametrize("pending", ["in_flight", "admission", "registration", "terminal", "empty"])
def test_idle_wait_preserves_completion_and_control_progress(monkeypatch, pending):
    s, clock = scheduler(monkeypatch)
    s._generation_coalescing_policy = "idle_wait"
    for request in s.requests.values():
        request.status = RequestStatus.WAITING_FOR_CHUNK
    if pending == "in_flight":
        s.requests["0"].num_in_flight_tokens = 1
    elif pending == "admission":
        s.requests["0"].status = RequestStatus.WAITING
    elif pending == "registration":
        s.input_coordinator.pending_chunk_registrations = [object()]
    elif pending == "terminal":
        s._pending_data_plane_terminal_req_ids = {"0"}
    else:
        s.requests.clear()
    assert s._drain_omni_connector_outputs() == []
    assert clock[0] == 10
    assert not s._omni_connector_output_inbox.waits


@pytest.mark.parametrize(
    "pending",
    [
        "finished_req_ids",
        "_pending_chunk_commits",
        "_resume_chunk_receivers",
        "_pending_request_prewarms",
        "_pending_input_timeout_outputs",
    ],
)
def test_idle_wait_does_not_delay_pending_v2_control_work(monkeypatch, pending):
    s, clock = scheduler(monkeypatch)
    s._generation_coalescing_policy = "idle_wait"
    setattr(s, pending, {"0"})
    assert s._drain_omni_connector_outputs() == []
    assert clock[0] == 10
    assert not s._omni_connector_output_inbox.waits


def test_idle_wait_without_arrivals_is_bounded(monkeypatch):
    s, clock = scheduler(monkeypatch)
    s._generation_coalescing_policy = "idle_wait"
    for request in s.requests.values():
        request.status = RequestStatus.WAITING_FOR_CHUNK
    assert s._drain_omni_connector_outputs() == []
    assert clock[0] == pytest.approx(10.012)


def notification(*ids, terminal=()):
    return OmniConnectorOutput(chunk_ready_req_ids=set(ids), chunk_finished_req_ids=set(terminal))


@pytest.mark.parametrize("live,ready,release", [(8, 3, False), (8, 4, True), (3, 1, True), (4, 1, False)])
def test_batch_release_preserves_threshold_and_low_concurrency(monkeypatch, live, ready, release):
    s, _ = scheduler(monkeypatch)
    s.requests = dict(list(s.requests.items())[:live])
    assert s._generation_batch_ready({str(i) for i in range(ready)}) is release


def test_runnable_streams_exclude_stale_finished_and_in_flight_requests(monkeypatch):
    s, _ = scheduler(monkeypatch)
    s.requests["1"].is_finished = lambda: True
    s.requests["2"].num_in_flight_tokens = 1
    assert s._generation_runnable_ids({"0", "1", "2", "gone"}) == {"0"}


class Inbox:
    def __init__(self, clock, initial=(), delayed=()):
        self.clock = clock
        self.initial = list(initial)
        self.delayed = list(delayed)
        self.waits = []

    def get_nowait(self):
        if self.initial:
            return self.initial.pop(0)
        raise queue.Empty

    def get(self, timeout):
        self.waits.append(timeout)
        if not self.delayed or self.delayed[0][0] > timeout:
            self.clock[0] += timeout
            raise queue.Empty
        delay, value = self.delayed.pop(0)
        self.clock[0] += delay
        return value


def scheduler(monkeypatch, initial=(), delayed=()):
    clock = [10.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_generation_scheduler.time.monotonic", lambda: clock[0])
    s = OmniGenerationScheduler.__new__(OmniGenerationScheduler)
    s._native_data_plane = True
    s._generation_max_wait_s = 0.012
    s._generation_min_batch_size = 4
    s._pause_state = PauseState.UNPAUSED
    s.requests = {
        str(i): SimpleNamespace(
            request_id=str(i),
            status=RequestStatus.WAITING_FOR_CHUNK,
            num_in_flight_tokens=0,
            is_finished=lambda: False,
        )
        for i in range(8)
    }
    s.running = list(s.requests.values())
    s.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
    s.chunk_transfer_adapter = None
    s._latest_omni_connector_output = None
    s._outputs_awaiting_stage_payload = {}
    monkeypatch.setattr(s, "_omni_connector_output_inbox", Inbox(clock, initial, delayed), raising=False)
    return s, clock


@pytest.mark.parametrize("terminal_metadata", [False, True])
def test_arrivals_form_target_batch_in_order(monkeypatch, terminal_metadata):
    events = [notification("0"), notification("1", "2"), notification("3")]
    if terminal_metadata:
        events[-1] = OmniConnectorOutput(request_metadata={"3": SchedulingMetadataUpdate(input_terminal=True)})
    s, clock = scheduler(monkeypatch, events[:1], [(0.002, events[1]), (0.003, events[2])])
    assert s._drain_omni_connector_outputs() == events
    assert clock[0] == pytest.approx(10.005)
    assert not s.input_coordinator.requests_with_ready_chunks
    assert all(r.num_in_flight_tokens == 0 for r in s.requests.values())


def test_duplicate_stale_and_finished_notifications_do_not_fill_batch(monkeypatch):
    events = [notification("0", "gone", "1", "2"), notification("0")]
    s, clock = scheduler(monkeypatch, events[:1], [(0.003, events[1])])
    s.requests["1"].is_finished = lambda: True
    s.requests["2"].is_finished = lambda: True
    assert s._drain_omni_connector_outputs() == events
    assert clock[0] == pytest.approx(10.012)
    assert s._omni_connector_output_inbox.waits == pytest.approx([0.012, 0.009])


@pytest.mark.parametrize("reason", ["enough", "empty", "low", "paused", "off"])
def test_immediate_dispatch(monkeypatch, reason):
    event = notification("0")
    s, clock = scheduler(monkeypatch, [event])
    if reason == "enough":
        event.chunk_ready_req_ids.update(["1", "2", "3"])
    elif reason == "empty":
        event.chunk_ready_req_ids.clear()
    elif reason == "low":
        s.requests = {"0": s.requests["0"]}
    elif reason == "paused":
        s._pause_state = PauseState.PAUSED_ALL
    elif reason == "off":
        s._generation_max_wait_s = 0
    assert s._drain_omni_connector_outputs() == [event]
    assert not s._omni_connector_output_inbox.waits
    assert clock[0] == 10


def test_terminal_arrival_keeps_original_deadline(monkeypatch):
    events = [notification("0"), notification("1", terminal=["1"])]
    s, clock = scheduler(monkeypatch, events[:1], [(0.002, events[1])])
    assert s._drain_omni_connector_outputs() == events
    assert clock[0] == pytest.approx(10.012)


def test_pending_ready_and_legacy_notification_preserved(monkeypatch):
    s, _ = scheduler(monkeypatch)
    s.input_coordinator.requests_with_ready_chunks.update(["0", "1", "2"])
    last = notification("3")
    s._latest_omni_connector_output = last
    assert s._drain_omni_connector_outputs() == [last]
    assert s._latest_omni_connector_output is None
    assert not s._omni_connector_output_inbox.waits


def test_deadline_is_new_for_each_batch_not_extended_by_arrivals(monkeypatch):
    s, clock = scheduler(monkeypatch, [notification("0")], [(0.008, notification("1")), (0.008, notification("2"))])
    assert len(s._drain_omni_connector_outputs()) == 2
    assert clock[0] == pytest.approx(10.012)
    s._omni_connector_output_inbox.initial.append(notification("3"))
    assert len(s._drain_omni_connector_outputs()) == 2
    assert clock[0] == pytest.approx(10.024)


def test_cancelled_notification_is_filtered_before_coordinator(monkeypatch, mocker):
    event = notification("0", "cancelled")
    event.request_metadata = {
        "0": SchedulingMetadataUpdate(prompt_token_ids=(7,)),
        "cancelled": SchedulingMetadataUpdate(prompt_token_ids=(9,)),
    }
    s, _ = scheduler(monkeypatch, [event])
    s._generation_max_wait_s = 0
    s.waiting = []
    s.kv_holding_waiting = []
    s.input_coordinator._async_chunk = True
    s.input_coordinator.update_request_metadata = mocker.Mock()
    s.input_coordinator.process_pending_chunks = mocker.Mock()
    s._consume_pending_connector_output("generation")
    s.input_coordinator.update_request_metadata.assert_called_once_with(
        s.requests, {"0": SchedulingMetadataUpdate(prompt_token_ids=(7,))}
    )
    s.input_coordinator.process_pending_chunks.assert_called_once()
    waiting, running, ready, finished = s.input_coordinator.process_pending_chunks.call_args.args
    assert list(waiting) == []
    assert running is s.running
    assert ready == {"0"} and finished == set()


@pytest.mark.parametrize("target,wait", [(0, 1), (257, 1), (4, -1), (4, float("nan")), (4, float("inf"))])
def test_invalid_config_rejected(monkeypatch, target, wait):
    from vllm_omni.core.sched.omni_generation_scheduler import VLLMScheduler

    def initialize(s, *args, **kwargs):
        s.max_num_running_reqs = 256
        s.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                retains_state_across_chunks=True,
                stage_connector_config={"extra": {"generation_min_batch_size": target, "generation_max_wait_ms": wait}},
            )
        )

    monkeypatch.setattr(VLLMScheduler, "__init__", initialize)
    monkeypatch.setattr(OmniGenerationScheduler, "_init_omni_io_scheduling_state", lambda s: None)
    with pytest.raises(ValueError):
        OmniGenerationScheduler()


@pytest.mark.parametrize("terminal", [False, True])
def test_first_and_terminal_chunks_have_bounded_wait(monkeypatch, terminal):
    event = notification("0", terminal=["0"] if terminal else [])
    s, clock = scheduler(monkeypatch, [event])
    s.running = s.running[1:]
    assert s._drain_omni_connector_outputs() == [event]
    assert clock[0] == pytest.approx(10.012)


def test_retire_in_flight_output_before_waiting_without_resetting_deadline(monkeypatch):
    events = [notification("0"), notification("1")]
    s, clock = scheduler(monkeypatch, events[:1])
    s.requests["7"].num_in_flight_tokens = 1
    assert s._drain_omni_connector_outputs() == events[:1]
    assert s._generation_defer_batch
    assert not s._omni_connector_output_inbox.waits
    s.input_coordinator.requests_with_ready_chunks.add("0")
    # Simulate EngineCore retiring the previous batch after five milliseconds.
    clock[0] += 0.005
    s.requests["7"].num_in_flight_tokens = 0
    s._omni_connector_output_inbox.initial.append(events[1])
    assert s._drain_omni_connector_outputs() == events[1:]
    assert not s._generation_defer_batch
    assert s._omni_connector_output_inbox.waits == pytest.approx([0.007])
    assert clock[0] == pytest.approx(10.012)
    assert s._generation_batch_deadline is None


@pytest.mark.parametrize("enabled", [False, True])
def test_native_reduced_target_waits_only_when_enabled(monkeypatch, enabled):
    s, clock = scheduler(monkeypatch, [notification("0")])
    s.requests = {key: s.requests[key] for key in ("0", "1", "2")}
    s._generation_always_wait_target_batch = enabled
    assert s._drain_omni_connector_outputs() == [notification("0")]
    assert clock[0] == pytest.approx(10.012 if enabled else 10)


def test_native_reduced_target_releases_when_all_registered_streams_arrive(monkeypatch):
    events = [notification("0"), notification("1", "2")]
    s, clock = scheduler(monkeypatch, events[:1], [(0.003, events[1])])
    s.requests = {key: s.requests[key] for key in ("0", "1", "2")}
    s._generation_always_wait_target_batch = True
    assert s._drain_omni_connector_outputs() == events
    assert clock[0] == pytest.approx(10.003)


def test_native_registered_population_keeps_non_runnable_requests_until_deadline(monkeypatch):
    s, clock = scheduler(monkeypatch, [notification("0", terminal=["1"])])
    s._generation_min_batch_size = 8
    s._generation_always_wait_target_batch = True
    s.input_coordinator.finished_requests.add("2")
    s.input_coordinator.input_terminal_req_ids.add("3")
    s.input_coordinator.pending_chunk_registrations = [OmniChunkRecvHandle(request_id="4", external_req_id="4")]
    s.requests["5"].status = RequestStatus.WAITING_FOR_INPUT
    s.requests["6"].is_finished = lambda: True
    s.requests.pop("7")
    assert s._drain_omni_connector_outputs() == [notification("0", terminal=["1"])]
    assert clock[0] == pytest.approx(10.012)


def test_ready_terminal_counts_toward_reduced_target(monkeypatch):
    event = notification("0", "1", terminal=["1"])
    s, clock = scheduler(monkeypatch, [event])
    s.requests = {key: s.requests[key] for key in ("0", "1")}
    s._generation_always_wait_target_batch = True
    assert s._drain_omni_connector_outputs() == [event]
    assert clock[0] == 10


def test_expired_deadline_dispatches_even_with_other_requests_in_flight(monkeypatch):
    s, clock = scheduler(monkeypatch, [notification("0")])
    s.requests["7"].num_in_flight_tokens = 1
    s._generation_batch_deadline = clock[0] - 0.001
    assert len(s._drain_omni_connector_outputs()) == 1
    assert not s._generation_defer_batch
    assert not s._omni_connector_output_inbox.waits


def test_deferred_schedule_keeps_pending_request_and_allocates_nothing(monkeypatch, mocker):
    from tests.core.sched.test_generation_scheduler_restore import _chunk_request, _make_generation_scheduler

    request = _chunk_request("pending")
    s = _make_generation_scheduler(request)
    s._process_pending_omni_inputs = lambda **kwargs: setattr(s, "_generation_defer_batch", True)
    allocate = mocker.spy(s.kv_cache_manager, "allocate_slots")
    output = s.schedule()
    assert output.total_num_scheduled_tokens == 0
    assert not output.num_scheduled_tokens
    allocate.assert_not_called()
    assert list(s.waiting) == [request]
    assert request.num_computed_tokens == request.num_in_flight_tokens == 0
    assert s.chunk_transfer_adapter.restore_called


def test_native_lone_registered_stream_dispatches_without_waiting(monkeypatch):
    s, clock = scheduler(monkeypatch, [notification("0")])
    s.requests = {"0": s.requests["0"]}
    s._generation_always_wait_target_batch = True
    assert s._drain_omni_connector_outputs() == [notification("0")]
    assert clock[0] == 10


def test_continuation_playback_horizon_bounds_coalescing_deadline(monkeypatch):
    events = [notification("0"), notification("1")]
    s, clock = scheduler(monkeypatch, events[:1], [(0.009, events[1])])
    s._stream_audio = {}
    # Stream "0" emits 5 ms of audio (< 12 ms max_wait), so deadline is shortened to +5 ms.
    s._record_stream_audio("0", {"model_outputs": torch.zeros(120), "sr": 24000})
    assert s._drain_omni_connector_outputs() == events[:1]
    assert clock[0] == pytest.approx(10.005)
    assert s._omni_connector_output_inbox.waits == pytest.approx([0.005])
    # Once slack is exhausted (10.005 <= now), it dispatches immediately without waiting.
    s._omni_connector_output_inbox.waits.clear()
    s._omni_connector_output_inbox.initial.append(notification("0"))
    assert len(s._drain_omni_connector_outputs()) == 1
    assert not s._omni_connector_output_inbox.waits
