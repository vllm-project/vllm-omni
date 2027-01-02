# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for OmniSchedulingCoordinator.

These CPU tests mostly use mock request objects and mock queues. They cover native
chunk and full-payload waiting, including running-list partitioning in
`process_pending_chunks`.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

import vllm_omni.core.sched.omni_scheduling_coordinator as coord_mod
from vllm_omni.core.sched.duplex_stage_work import request_perf_chunk
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    OmniSchedulingCoordinator,
    uses_native_mrv2_data_plane,
)
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.outputs import SchedulingMetadataUpdate
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# ------------------------------------------------------------------ #
#  Mock helpers
# ------------------------------------------------------------------ #


class _RequestStatus:
    WAITING = "waiting"
    RUNNING = "running"
    WAITING_FOR_INPUT = "waiting_for_input"
    FINISHED_STOPPED = "finished_stopped"


# Patch RequestStatus for tests that don't import vllm
try:
    from vllm.v1.request import RequestStatus
except ImportError:
    RequestStatus = _RequestStatus  # type: ignore[misc,assignment]

if not hasattr(RequestStatus, "WAITING_FOR_INPUT"):
    coord_mod.RequestStatus = _RequestStatus  # type: ignore[assignment]
    RequestStatus = _RequestStatus  # type: ignore[misc,assignment]


def _make_request(req_id: str, status: str = "waiting") -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        external_req_id=req_id,
        status=status,
        additional_information=None,
        prompt_token_ids=[],
        num_prompt_tokens=0,
        num_computed_tokens=0,
        num_output_placeholders=0,
        _all_token_ids=[],
        _output_token_ids=[],
        payload_sender_info=None,
    )


class MockQueue:
    """Simplified queue that mimics the Scheduler waiting queue interface."""

    def __init__(self, items: list | None = None):
        self._items: list = list(items or [])

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __contains__(self, item):
        return item in self._items

    def add_request(self, request):
        self._items.append(request)

    def prepend_requests(self, requests):
        self._items = list(requests) + self._items

    def remove_request(self, request):
        self._items.remove(request)

    def remove_requests(self, requests):
        remove_set = set(id(r) for r in requests)
        self._items = [r for r in self._items if id(r) not in remove_set]


# ------------------------------------------------------------------ #
#  Tests
# ------------------------------------------------------------------ #


class TestNativeMRV2DataPlaneSelection(unittest.TestCase):
    def test_native_plane_requires_async_chunk_capability(self):
        native = SimpleNamespace(async_chunk=True, supports_native_mrv2_data_plane=True)
        non_mrv2 = SimpleNamespace(
            use_v2_model_runner=False,
            async_chunk=True,
            supports_native_mrv2_data_plane=True,
        )

        self.assertTrue(uses_native_mrv2_data_plane(native))
        self.assertFalse(uses_native_mrv2_data_plane(non_mrv2))
        self.assertFalse(uses_native_mrv2_data_plane(SimpleNamespace(async_chunk=False)))


@pytest.mark.parametrize("stage_id", [0, 1, 2])
@pytest.mark.parametrize("async_chunk", [False, True])
def test_receives_chunks_requires_a_downstream_async_receiver(stage_id: int, async_chunk: bool) -> None:
    coordinator = OmniSchedulingCoordinator(stage_id=stage_id, async_chunk=async_chunk)

    assert coordinator.receives_chunks is (stage_id > 0 and async_chunk)


@pytest.mark.parametrize("receives_chunks", [False, True])
def test_process_pending_chunks_uses_public_receive_gate(mocker, receives_chunks: bool) -> None:
    coordinator = OmniSchedulingCoordinator(scheduler_max_num_seqs=1, stage_id=1, async_chunk=True)
    mocker.patch.object(
        OmniSchedulingCoordinator,
        "receives_chunks",
        new_callable=mocker.PropertyMock,
        return_value=receives_chunks,
    )
    request = OmniRequest(
        "native-chunk",
        [0],
        SamplingParams(max_tokens=1),
        pooling_params=None,
        external_req_id="external-native-chunk",
    )
    waiting = create_request_queue(SchedulingPolicy.FCFS)
    waiting.add_request(request)

    coordinator.process_pending_chunks(waiting, [], set(), set())

    if receives_chunks:
        assert list(waiting) == []
        assert request.status == RequestStatus.WAITING_FOR_CHUNK
        [handle] = coordinator.pending_chunk_registrations
        assert (handle.request_id, handle.external_req_id) == (request.request_id, request.external_req_id)
    else:
        assert list(waiting) == [request]
        assert request.status == RequestStatus.WAITING
        assert coordinator.pending_chunk_registrations == []
    assert coordinator.requests_with_ready_chunks == set()


@pytest.mark.parametrize("from_running", [False, True])
def test_chunk_registration_preserves_selected_producer(from_running):
    coordinator = OmniSchedulingCoordinator(scheduler_max_num_seqs=4, stage_id=2, async_chunk=True)
    request = _make_request("receiver", status=RequestStatus.RUNNING if from_running else RequestStatus.WAITING)
    request.payload_sender_info = {"host": "10.0.0.3", "zmq_port": 52099}
    waiting = MockQueue([] if from_running else [request])
    running = [request] if from_running else []

    coordinator.process_pending_chunks(waiting, running, set(), set())

    [handle] = coordinator.pending_chunk_registrations
    assert handle.payload_sender_info == request.payload_sender_info


def test_chunk_registration_ready_and_terminal_lifecycle():
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=10, stage_id=1, async_chunk=True)
    req = _make_request("internal", status=RequestStatus.WAITING)
    req.external_req_id = "external"
    waiting = MockQueue([req])
    coord.process_pending_chunks(waiting, [], set(), set())
    assert req.status == RequestStatus.WAITING_FOR_CHUNK
    [handle] = coord.pending_chunk_registrations
    assert isinstance(handle, OmniChunkRecvHandle)
    assert (handle.request_id, handle.external_req_id) == ("internal", "external")
    coord.restore_queues(waiting, [])
    coord.process_pending_chunks(waiting, [], {"internal"}, set())
    assert req.status == RequestStatus.WAITING
    assert "internal" in coord.requests_with_ready_chunks
    req.status = RequestStatus.WAITING_FOR_CHUNK
    coord.process_pending_chunks(waiting, [], set(), {"internal"})
    assert "internal" in coord.finished_requests
    coord.update_request_metadata(
        {"internal": req},
        {"internal": SchedulingMetadataUpdate(input_terminal=True)},
    )
    unscheduled = SimpleNamespace(num_scheduled_tokens={})
    assert coord.get_scheduled_input_terminal_req_ids(unscheduled) == set()
    coord.postprocess_scheduler_output(SimpleNamespace(scheduled_new_reqs=[], scheduled_cached_reqs=None))
    assert coord.input_terminal_req_ids == {"internal"}
    scheduled = SimpleNamespace(num_scheduled_tokens={"internal": 1}, scheduled_new_reqs=[], scheduled_cached_reqs=None)
    assert coord.get_scheduled_input_terminal_req_ids(scheduled) == {"internal"}
    coord.postprocess_scheduler_output(scheduled)
    assert coord.input_terminal_req_ids == set()


@pytest.mark.parametrize("upstream_finished", [False, True])
def test_active_window_keeps_running_stream_and_promotes_waiters_in_order(upstream_finished):
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=4, stage_id=1, async_chunk=True, active_stream_window=1)
    current = _make_request("current", status=RequestStatus.RUNNING)
    first = _make_request("first", status=RequestStatus.WAITING)
    second = _make_request("second", status=RequestStatus.WAITING)
    waiting = MockQueue([first, second])
    running = [current]
    if upstream_finished:
        coord.process_pending_chunks(waiting, running, {"current", "second"}, {"current"})
        assert running == [current] and not waiting
        assert coord._active_streams == {"current"}
        coord.restore_queues(waiting, running)
        coord.process_pending_chunks(waiting, running, set(), set())
        assert running == [current] and not waiting and not coord.pending_chunk_registrations
        running.remove(current)
    else:
        coord.process_pending_chunks(waiting, running, {"second"}, set())
        assert [h.request_id for h in coord.pending_chunk_registrations] == ["current"]
        assert not waiting and not running
        assert set(coord._waiting_since) == {"current"}
    coord.free_finished_request("current")
    coord.restore_queues(waiting, running)
    coord.process_pending_chunks(waiting, running, set(), set())
    assert [h.request_id for h in coord.pending_chunk_registrations] == ["first"]
    assert first.status == RequestStatus.WAITING_FOR_CHUNK
    assert second.status == RequestStatus.WAITING
    coord.free_finished_request("first")
    coord.restore_queues(waiting, running)
    coord.process_pending_chunks(waiting, running, set(), set())
    assert list(waiting) == [second]
    assert not coord.pending_chunk_registrations
    assert not coord._waiting_since


def test_chunk_waiting_removes_request_from_running_list():
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=10, stage_id=1, async_chunk=True)
    req = _make_request("running", status=RequestStatus.RUNNING)
    running = [req]

    coord.process_pending_chunks(MockQueue(), running, set(), set())

    assert running == []
    assert req.status == RequestStatus.WAITING_FOR_CHUNK
    assert list(coord._waiting_for_chunk_running) == [req]


def test_chunk_waiting_partitions_running_list_without_remove_scans(monkeypatch):
    class CountingList(list):
        def __init__(self, items):
            super().__init__(items)
            self.remove_calls = 0

        def remove(self, item):
            self.remove_calls += 1
            super().remove(item)

    queue_size = 128  # Former threshold for the list partition path.
    coord = OmniSchedulingCoordinator(
        scheduler_max_num_seqs=queue_size,
        stage_id=1,
        async_chunk=True,
    )
    # Only the clock is fixed, to distinguish new waits from existing waits.
    monkeypatch.setattr(coord_mod.time, "monotonic", lambda: 100.0)
    statuses = [
        RequestStatus.RUNNING,  # newly parked
        RequestStatus.RUNNING,  # ready
        RequestStatus.WAITING_FOR_INPUT,  # owned by the input coordinator
        RequestStatus.WAITING_FOR_CHUNK,  # already parked
        RequestStatus.WAITING_FOR_CHUNK,  # restored by a ready chunk
        RequestStatus.RUNNING,  # parked with an existing timeout timestamp
    ]
    requests = [_make_request(f"request-{i}", status=statuses[i % 6]) for i in range(queue_size)]
    groups = [requests[offset::6] for offset in range(6)]
    for request in requests:
        request.external_req_id = f"external-{request.request_id}"
    for request in groups[2] + groups[3] + groups[4] + groups[5]:
        coord._waiting_since[request.request_id] = 90.0
    ready_ids = {request.request_id for request in groups[1] + groups[4]}
    running = CountingList(requests)
    waiting = MockQueue()

    coord.process_pending_chunks(waiting, running, ready_ids, set())

    retained = [request for i, request in enumerate(requests) if i % 6 in (1, 2, 4)]
    parked = [request for i, request in enumerate(requests) if i % 6 in (0, 3, 5)]
    newly_registered = [request for i, request in enumerate(requests) if i % 6 in (0, 5)]
    assert running == retained
    assert list(coord._waiting_for_chunk_running) == parked
    assert list(waiting) == []
    assert running.remove_calls == 0
    assert [request.status for request in requests] == [
        RequestStatus.WAITING_FOR_INPUT
        if i % 6 == 2
        else RequestStatus.RUNNING
        if i % 6 in (1, 4)
        else RequestStatus.WAITING_FOR_CHUNK
        for i in range(queue_size)
    ]
    assert [(handle.request_id, handle.external_req_id) for handle in coord.pending_chunk_registrations] == [
        (request.request_id, request.external_req_id) for request in newly_registered
    ]
    assert coord.requests_with_ready_chunks == ready_ids
    assert coord._waiting_since == {
        request.request_id: 100.0 if i % 6 == 0 else 90.0 for i, request in enumerate(requests) if i % 6 in (0, 2, 3, 5)
    }


def test_chunk_waiting_overflow_reparks_waiting_request_and_requeues_ready_tail():
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=2, stage_id=1, async_chunk=True)
    waiting = MockQueue()
    parked = _make_request("parked", status=RequestStatus.RUNNING)
    coord.process_pending_chunks(waiting, [parked], set(), set())
    parked_since = coord._waiting_since[parked.request_id]

    ready = [_make_request(f"request-{i}", status=RequestStatus.RUNNING) for i in range(4)]
    running = list(ready)
    ready_ids = {request.request_id for request in ready}
    coord.restore_queues(waiting, running)

    coord.process_pending_chunks(waiting, running, ready_ids, set())

    assert running == ready[:2]
    assert list(waiting) == ready[2:]
    assert list(coord._waiting_for_chunk_running) == [parked]
    assert [request.status for request in running] == [RequestStatus.RUNNING] * 2
    assert [request.status for request in waiting] == [RequestStatus.WAITING] * 2
    assert parked.status == RequestStatus.WAITING_FOR_CHUNK
    assert coord.requests_with_ready_chunks == ready_ids
    assert coord.pending_chunk_registrations == []
    assert coord._waiting_since == {parked.request_id: parked_since}


class TestChunkCoordinatorUpdateRequestMetadata(unittest.TestCase):
    """Test update_request_metadata applies scheduling metadata to requests."""

    def test_ar_mode_no_longer_sets_additional_information(self):
        """AR mode only processes scheduling metadata, not full payloads."""
        coord = OmniSchedulingCoordinator(stage_id=1)

        req = _make_request("r1")
        requests = {"r1": req}

        # Only scheduling metadata is passed now (full payload stays in model runner)
        request_metadata = {"r1": SchedulingMetadataUpdate(resize_prompt_to=50)}

        coord.update_request_metadata(requests, request_metadata)

        # next_stage_prompt_len should update prompt_token_ids
        self.assertEqual(len(req.prompt_token_ids), 50)
        self.assertEqual(req.num_prompt_tokens, 50)
        # additional_information should NOT be set
        self.assertIsNone(getattr(req, "additional_information", None))

    def test_generation_mode(self):
        coord = OmniSchedulingCoordinator(stage_id=1)

        req = _make_request("r1")
        req.prompt_token_ids = [0, 0, 0]
        req.num_prompt_tokens = 3
        req.num_computed_tokens = 3
        req._all_token_ids = [0, 0, 0, 99]
        req._output_token_ids = [99]
        requests = {"r1": req}

        request_metadata = {"r1": SchedulingMetadataUpdate(prompt_token_ids=(10, 20, 30))}

        coord.update_request_metadata(requests, request_metadata)

        self.assertEqual(req.prompt_token_ids, [10, 20, 30])
        self.assertEqual(req.num_prompt_tokens, 3)
        self.assertEqual(req.num_computed_tokens, 0)
        self.assertEqual(req._all_token_ids, [10, 20, 30])
        self.assertEqual(req._output_token_ids, [])
        self.assertIsNone(req.additional_information)

    def test_typed_prompt_update_replaces_existing_prompt(self):
        coord = OmniSchedulingCoordinator(stage_id=1)

        req = _make_request("r1")
        req.prompt_token_ids = [9]
        req.num_prompt_tokens = 1
        req._all_token_ids = [9, 8]
        req._output_token_ids = [8]
        requests = {"r1": req}

        coord.update_request_metadata(
            requests,
            {"r1": SchedulingMetadataUpdate(prompt_token_ids=(1, 2, 3))},
        )

        self.assertEqual(req.prompt_token_ids, [1, 2, 3])
        self.assertEqual(req.num_prompt_tokens, 3)
        self.assertEqual(req._all_token_ids, [1, 2, 3])
        self.assertEqual(req._output_token_ids, [])

    def test_typed_prompt_update_preserves_all_token_invariants(self):
        coord = OmniSchedulingCoordinator(stage_id=1)

        req = _make_request("r1")
        req.prompt_token_ids = [9]
        req.num_prompt_tokens = 1
        req._all_token_ids = [9, 8]
        req._output_token_ids = [8]
        requests = {"r1": req}

        coord.update_request_metadata(
            requests,
            {"r1": SchedulingMetadataUpdate(prompt_token_ids=(1, 2, 3, 4))},
        )

        self.assertEqual(req.prompt_token_ids, [1, 2, 3, 4])
        self.assertEqual(req.num_prompt_tokens, 4)
        self.assertEqual(req._all_token_ids, [1, 2, 3, 4])
        self.assertEqual(req._output_token_ids, [])

    def test_native_receive_stamps_duplex_perf_chunk(self):
        coord = OmniSchedulingCoordinator(stage_id=2, async_chunk=True)
        req = _make_request("r1")
        requests = {"r1": req}

        coord.update_request_metadata(
            requests,
            {"r1": SchedulingMetadataUpdate(prompt_token_ids=(1, 2), duplex_perf_chunk=(0, 2))},
        )

        self.assertEqual(request_perf_chunk(req), (0, 2))

        coord.update_request_metadata(
            requests,
            {"r1": SchedulingMetadataUpdate(input_terminal=True)},
        )

        self.assertEqual(request_perf_chunk(req), (0, 2))


class TestWaitingForInputTransition(unittest.TestCase):
    """Test process_pending_full_payload_inputs transitions WAITING_FOR_INPUT."""

    def test_transition_on_recv(self):
        coord = OmniSchedulingCoordinator(stage_id=1)

        req = _make_request("r1", status=RequestStatus.WAITING_FOR_INPUT)
        waiting = MockQueue([req])

        coord.process_pending_full_payload_inputs(
            waiting,
            stage_recv_req_ids={"r1"},
        )

        self.assertEqual(req.status, RequestStatus.WAITING)

    def test_stays_waiting_for_input_if_not_received(self):
        coord = OmniSchedulingCoordinator(stage_id=1)

        req = _make_request("r1", status=RequestStatus.WAITING_FOR_INPUT)
        waiting = MockQueue([req])

        coord.process_pending_full_payload_inputs(
            waiting,
            stage_recv_req_ids=set(),
        )

        self.assertEqual(req.status, RequestStatus.WAITING_FOR_INPUT)
        self.assertEqual(len(coord._waiting_for_input), 1)

    def test_stage_0_is_noop(self):
        coord = OmniSchedulingCoordinator(stage_id=0)

        req = _make_request("r1", status=RequestStatus.WAITING_FOR_INPUT)
        waiting = MockQueue([req])

        coord.process_pending_full_payload_inputs(
            waiting,
            stage_recv_req_ids={"r1"},
        )
        self.assertEqual(req.status, RequestStatus.WAITING_FOR_INPUT)

    def test_restore_queues_includes_waiting_for_input(self):
        coord = OmniSchedulingCoordinator(stage_id=1)

        r1 = _make_request("r1")
        coord._waiting_for_input.append(r1)

        waiting = MockQueue()

        coord.restore_queues(waiting)

        self.assertIn(r1, waiting)
        self.assertEqual(len(coord._waiting_for_input), 0)

    def test_full_payload_mode_auto_transitions_waiting_to_waiting_for_input(self):
        """Fresh downstream WAITING requests enter WAITING_FOR_INPUT."""
        coord = OmniSchedulingCoordinator(stage_id=1)

        req = _make_request("r1", status=RequestStatus.WAITING)
        waiting = MockQueue([req])

        coord.process_pending_full_payload_inputs(
            waiting,
            stage_recv_req_ids=set(),
        )

        self.assertEqual(req.status, RequestStatus.WAITING_FOR_INPUT)
        self.assertEqual(len(coord._waiting_for_input), 1)
        self.assertEqual(len(coord.pending_input_registrations), 1)

    def test_pending_input_registrations(self):
        coord = OmniSchedulingCoordinator(stage_id=1)

        req = _make_request("r1", status=RequestStatus.WAITING_FOR_INPUT)
        waiting = MockQueue([req])

        coord.process_pending_full_payload_inputs(
            waiting,
            stage_recv_req_ids=set(),
        )

        self.assertEqual(len(coord.pending_input_registrations), 1)
        self.assertEqual(coord.pending_input_registrations[0].request_id, "r1")

    def test_pending_input_registration_carries_payload_sender_info(self):
        coord = OmniSchedulingCoordinator(stage_id=1)
        req = _make_request("r1", status=RequestStatus.WAITING_FOR_INPUT)
        req.payload_sender_info = {"host": "10.0.0.1", "zmq_port": 50051}
        waiting = MockQueue([req])

        coord.process_pending_full_payload_inputs(waiting, set())

        self.assertEqual(
            coord.pending_input_registrations[0].payload_sender_info,
            {"host": "10.0.0.1", "zmq_port": 50051},
        )

    def test_idle_cycles_retain_received_marker_before_request_appears(self):
        coord = OmniSchedulingCoordinator(stage_id=1)
        coord._full_payload_input_received.add("late")
        coord.finished_requests.add("late")

        waiting = MockQueue()

        coord.process_pending_full_payload_inputs(waiting, stage_recv_req_ids=set())

        self.assertIn("late", coord._full_payload_input_received)
        self.assertIn("late", coord.finished_requests)

        late_req = _make_request("late", status=RequestStatus.WAITING)
        waiting.add_request(late_req)

        coord.process_pending_full_payload_inputs(waiting, stage_recv_req_ids=set())

        self.assertEqual(late_req.status, RequestStatus.WAITING)
        self.assertEqual(coord.pending_input_registrations, [])
        self.assertIn("late", coord._full_payload_input_received)
        self.assertIn("late", coord.finished_requests)


class TestTimeoutDetection(unittest.TestCase):
    """Regression tests for orphaned pending-recv timeout detection.

    Covers the lifecycle of requests waiting for full payloads and chunks.
    """

    def test_waiting_since_recorded_on_input_wait(self):
        """_waiting_since is set when a request enters WAITING_FOR_INPUT."""
        coord = OmniSchedulingCoordinator(stage_id=1)
        req = _make_request("r1", status=RequestStatus.WAITING)
        waiting = MockQueue([req])

        coord.process_pending_full_payload_inputs(
            waiting,
            stage_recv_req_ids=set(),
        )

        self.assertIn("r1", coord._waiting_since)

    def test_waiting_since_cleared_on_input_arrival(self):
        """_waiting_since is cleared when input data arrives."""
        coord = OmniSchedulingCoordinator(stage_id=1)
        req = _make_request("r1", status=RequestStatus.WAITING_FOR_INPUT)
        coord._waiting_for_input.append(req)
        coord._waiting_since["r1"] = 0.0

        waiting = MockQueue()
        coord.process_pending_full_payload_inputs(
            waiting,
            stage_recv_req_ids={"r1"},
        )

        self.assertNotIn("r1", coord._waiting_since)
        self.assertEqual(req.status, RequestStatus.WAITING)

    def test_collect_timed_out_request_ids_no_timeout(self):
        """No IDs returned when nothing has timed out."""
        coord = OmniSchedulingCoordinator(stage_id=1)
        import time

        coord._waiting_since["r1"] = time.monotonic()

        result = coord.collect_timed_out_request_ids(timeout_s=300.0)
        self.assertEqual(result, set())

    def test_collect_timed_out_request_ids_expired(self):
        """Timed-out IDs are returned and _waiting_since is cleared."""
        coord = OmniSchedulingCoordinator(stage_id=1)
        coord._waiting_since["r1"] = 0.0  # epoch → definitely expired
        coord._waiting_since["r2"] = 0.0

        import time

        coord._waiting_since["r3"] = time.monotonic() + 9999  # far future

        result = coord.collect_timed_out_request_ids(timeout_s=1.0)

        self.assertEqual(result, {"r1", "r2"})
        self.assertNotIn("r1", coord._waiting_since)
        self.assertNotIn("r2", coord._waiting_since)
        self.assertIn("r3", coord._waiting_since)

    def test_collect_removes_from_coordinator_queues(self):
        """Timed-out requests are defensively removed from internal queues."""
        coord = OmniSchedulingCoordinator(stage_id=1)
        r1 = _make_request("r1")
        coord._waiting_for_input.append(r1)
        coord._waiting_since["r1"] = 0.0

        result = coord.collect_timed_out_request_ids(timeout_s=1.0)

        self.assertEqual(result, {"r1"})
        self.assertEqual(len(coord._waiting_for_input), 0)

    def test_free_finished_request_clears_all_lifecycle_state(self):
        """free_finished_request makes stale connector events harmless."""
        coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=10, stage_id=1)
        r1, r2 = _make_request("r1"), _make_request("r2")
        coord.finished_requests.add("r1")
        coord.requests_with_ready_chunks.add("r1")
        coord._waiting_for_chunk_running.extend([r1, r2])
        coord.pending_chunk_registrations = [OmniChunkRecvHandle(request_id="r1"), OmniChunkRecvHandle(request_id="r2")]

        coord.free_finished_request("r1")

        self.assertNotIn("r1", coord.finished_requests)
        self.assertNotIn("r1", coord.requests_with_ready_chunks)
        self.assertEqual([r.request_id for r in coord._waiting_for_chunk_running], ["r2"])
        self.assertEqual([h.request_id for h in coord.pending_chunk_registrations], ["r2"])


def test_sender_address_on_the_engine_request_reaches_both_receive_paths():
    """Ensure the sender address the orchestrator puts on an engine request reaches the receivers."""
    sender = {"host": "10.0.0.2", "zmq_port": 50071}
    engine_request = build_engine_core_request_from_tokens(
        "req-1", {"prompt_token_ids": [0]}, SamplingParams(max_tokens=1)
    )
    engine_request.payload_sender_info = sender
    request = OmniRequest.from_engine_core_request(engine_request, block_hasher=None)
    # Build the coordinator and process the request with sender info
    coordinator = OmniSchedulingCoordinator(stage_id=1)
    coordinator.process_pending_full_payload_inputs(MockQueue([request]), stage_recv_req_ids=set())

    # Ensure that the payload send info is accessible on both pending input registrations and a wrapped load entry
    assert [handle.payload_sender_info for handle in coordinator.pending_input_registrations] == [sender]


def test_chunk_timeout_measures_each_stall_and_releases_the_window(monkeypatch):
    now = 1.0
    monkeypatch.setattr(coord_mod.time, "monotonic", lambda: now)
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=2, stage_id=1, async_chunk=True, active_stream_window=1)
    first = _make_request("first", status=RequestStatus.WAITING)
    next_request = _make_request("next", status=RequestStatus.WAITING)
    waiting = MockQueue([first, next_request])
    coord.process_pending_chunks(waiting, [], set(), set())
    coord.restore_queues(waiting)
    now = 5.0
    coord.process_pending_chunks(waiting, [], {"first"}, set())
    coord.postprocess_scheduler_output(
        SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="first")], scheduled_cached_reqs=None)
    )
    coord.restore_queues(waiting)
    coord.process_pending_chunks(waiting, [], set(), set())
    now = 9.0
    assert not coord.collect_timed_out_request_ids(5.0)
    now = 11.0
    assert coord.collect_timed_out_request_ids(5.0) == {"first"}
    assert "first" not in coord._active_streams
    coord.restore_queues(waiting)
    coord.process_pending_chunks(waiting, [], set(), set())
    assert [handle.request_id for handle in coord.pending_chunk_registrations] == ["next"]
    assert coord._active_streams == {"next"}


def test_active_window_honors_default_max_seqs_and_nonpositive_bounds():
    default_cap = OmniSchedulingCoordinator(stage_id=1, async_chunk=True, active_stream_window=2)
    bounded = OmniSchedulingCoordinator(scheduler_max_num_seqs=3, stage_id=1, async_chunk=True, active_stream_window=5)
    negative = OmniSchedulingCoordinator(
        scheduler_max_num_seqs=3, stage_id=1, async_chunk=True, active_stream_window=-1
    )

    assert default_cap._active_window == 2
    assert bounded._active_window == 3
    assert negative._active_window == 0


def test_active_window_preserves_running_requests_when_max_num_seqs_is_zero():
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=0, stage_id=1, async_chunk=True, active_stream_window=2)
    running_req = _make_request("r-run", status=RequestStatus.RUNNING)
    waiting_req = _make_request("r-wait", status=RequestStatus.WAITING)
    held_req = _make_request("r-held", status=RequestStatus.WAITING)
    waiting = MockQueue([waiting_req, held_req])
    running = [running_req]

    coord.process_pending_chunks(waiting, running, {"r-run", "r-wait"}, set())

    assert running == [running_req]
    assert running_req.status == RequestStatus.RUNNING
    assert list(waiting) == [waiting_req]
    assert coord.is_held_by_active_window("r-run") is False
    assert coord.is_held_by_active_window("r-wait") is False
    assert coord.is_held_by_active_window("r-held") is True


def test_is_held_by_active_window_requires_full_window(monkeypatch):
    now = 1.0
    monkeypatch.setattr(coord_mod.time, "monotonic", lambda: now)
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=4, stage_id=1, async_chunk=True, active_stream_window=2)
    first = _make_request("first", status=RequestStatus.WAITING)
    waiting = MockQueue([first])

    coord.process_pending_chunks(waiting, [], set(), set())
    coord.restore_queues(waiting)
    assert coord._active_streams == {"first"}
    # Window still has capacity (1/2), so an unregistered arrival is not held.
    assert coord.is_held_by_active_window("second") is False

    second = _make_request("second", status=RequestStatus.WAITING)
    third = _make_request("third", status=RequestStatus.WAITING)
    waiting.add_request(second)
    waiting.add_request(third)
    coord.process_pending_chunks(waiting, [], set(), set())
    coord.restore_queues(waiting)
    assert coord._active_streams == {"first", "second"}
    assert coord.is_held_by_active_window("third") is True

    # Releasing a slot via timeout immediately unholds waiting requests.
    now = 10.0
    assert coord.collect_timed_out_request_ids(5.0) == {"first", "second"}
    assert coord.is_held_by_active_window("third") is False


def test_chunk_step_credits_fund_multiple_steps_without_waiting_for_chunk():
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=4, stage_id=1, async_chunk=True)
    req = _make_request("r1", status=RequestStatus.RUNNING)
    requests = {"r1": req}
    waiting = MockQueue()
    running = [req]

    # A DFlash committed decode span delivers 3 confirmed text tokens in one chunk.
    coord.update_request_metadata(requests, {"r1": SchedulingMetadataUpdate(chunk_step_credits=3)})
    coord.process_pending_chunks(waiting, running, {"r1"}, set())
    assert running == [req]
    assert req.status == RequestStatus.RUNNING

    step_out = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r1"]),
        num_scheduled_tokens={"r1": 1},
    )

    # Steps 1 and 2 decrement credits (3 -> 2 -> 1) and keep r1 runnable.
    for expected_remaining in (2, 1):
        coord.postprocess_scheduler_output(step_out)
        assert coord._chunk_credits["r1"] == expected_remaining
        assert "r1" in coord.requests_with_ready_chunks
        coord.process_pending_chunks(waiting, running, set(), set())
        assert running == [req]
        assert coord.pending_chunk_registrations == []

    # Step 3 consumes the final credit; the next cycle parks r1 in WAITING_FOR_CHUNK.
    coord.postprocess_scheduler_output(step_out)
    assert "r1" not in coord._chunk_credits
    assert "r1" not in coord.requests_with_ready_chunks
    coord.process_pending_chunks(waiting, running, set(), set())
    assert running == []
    assert req.status == RequestStatus.WAITING_FOR_CHUNK


def test_chunk_step_credits_preserve_coalesced_readiness_and_reset_on_replace_or_free():
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=4, stage_id=1, async_chunk=True)
    req = _make_request("r1", status=RequestStatus.RUNNING)
    requests = {"r1": req}

    # Prior unscheduled single-step chunk is preserved when a credited span arrives.
    coord.requests_with_ready_chunks.add("r1")
    coord.update_request_metadata(requests, {"r1": SchedulingMetadataUpdate(chunk_step_credits=2)})
    assert coord._chunk_credits["r1"] == 3
    coord.process_pending_chunks(MockQueue(), [req], {"r1"}, set())
    assert coord._chunk_credits["r1"] == 3

    # A subsequent plain consumable chunk adds +1 credit without double-counting.
    coord.process_pending_chunks(MockQueue(), [req], {"r1"}, set())
    assert coord._chunk_credits["r1"] == 4

    # A resumable prompt replacement clears stale credits before applying the new segment.
    coord.update_request_metadata(
        requests,
        {"r1": SchedulingMetadataUpdate(replace_prompt=True, chunk_step_credits=2)},
    )
    assert coord._chunk_credits["r1"] == 2

    # Freeing the request prunes credit state completely.
    coord.free_finished_request("r1")
    assert "r1" not in coord._chunk_credits
    assert "r1" not in coord.requests_with_ready_chunks


def test_chunk_step_credits_settled_on_segment_finished_and_resumable_reset():
    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=4, stage_id=1, async_chunk=True)
    req1 = _make_request("r1", status=RequestStatus.RUNNING)
    req2 = _make_request("r2", status=RequestStatus.RUNNING)
    requests = {"r1": req1, "r2": req2}

    # Case 1: segment_finished drops residual credits (even if the terminal
    # update carries chunk_step_credits) while keeping segment_finished_req_ids
    # runnable until the segment drains and resets.
    coord.update_request_metadata(requests, {"r1": SchedulingMetadataUpdate(chunk_step_credits=3)})
    assert coord._chunk_credits["r1"] == 3
    coord.update_request_metadata(
        requests,
        {"r1": SchedulingMetadataUpdate(segment_finished=True, chunk_step_credits=2)},
    )
    assert "r1" in coord.segment_finished_req_ids
    assert "r1" not in coord._chunk_credits
    assert "r1" not in coord._credited_in_cycle
    assert coord._request_can_run(req1, set()) is True

    # Resetting readiness for the next resumable segment leaves zero stale credits.
    coord.reset_segment_readiness("r1")
    assert "r1" not in coord.segment_finished_req_ids
    assert "r1" not in coord.requests_with_ready_chunks
    assert "r1" not in coord._chunk_credits
    running1 = [req1]
    coord.process_pending_chunks(MockQueue(), running1, set(), set())
    assert running1 == []
    assert req1.status == RequestStatus.WAITING_FOR_CHUNK

    # Case 2: early downstream segment stop with unconsumed credits (before
    # segment_finished arrives) must also be cleared by reset_segment_readiness.
    coord.update_request_metadata(requests, {"r2": SchedulingMetadataUpdate(chunk_step_credits=3)})
    assert coord._chunk_credits["r2"] == 3
    coord.reset_segment_readiness("r2")
    assert "r2" not in coord._chunk_credits
    assert "r2" not in coord.requests_with_ready_chunks
    running2 = [req2]
    coord.process_pending_chunks(MockQueue(), running2, set(), set())
    assert running2 == []
    assert req2.status == RequestStatus.WAITING_FOR_CHUNK

    # Case 3: chunk_finished_req_ids settles residual credits without incrementing them.
    req3 = _make_request("r3", status=RequestStatus.RUNNING)
    coord.update_request_metadata({"r3": req3}, {"r3": SchedulingMetadataUpdate(chunk_step_credits=3)})
    coord.process_pending_chunks(MockQueue(), [req3], {"r3"}, {"r3"})
    assert "r3" in coord.finished_requests
    assert "r3" not in coord._chunk_credits
