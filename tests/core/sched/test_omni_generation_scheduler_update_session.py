# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for generation streaming session replacement.

These tests pin the behavior of `_update_request_as_session` against
current vLLM `Request` / `StreamingUpdate` (and Omni patches). When upgrading
vLLM, failures here should highlight incompatible changes to request state or
update payloads early.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator

# Imports must run in this order: vllm_omni applies patches to vllm.v1.request before
# Request / StreamingUpdate are bound in this module. Ruff isort would reorder them.
# isort: off
import vllm_omni  # noqa: F401 - import for side effects (patch vLLM)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.engine import EngineCoreEventType, FinishReason
from vllm.v1.metrics.stats import PrefillStats
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.core.sched.omni_scheduler_mixin import OmniSchedulerMixin
from vllm_omni.outputs import OmniModelRunnerOutput

# isort: on

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _SkippedWaitingStub:
    def __contains__(self, request: Request) -> bool:
        return False


class _SchedulerStub(OmniGenerationScheduler):
    """Minimal scheduler surface required by OmniGenerationScheduler."""

    def __init__(self, *, collect_stats: bool = False) -> None:
        self.num_waiting_for_streaming_input = 0
        self.collect_stats = collect_stats
        self.kv_holding_waiting = _SkippedWaitingStub()
        self.deferred_waiting: set[Request] = set()

    def _enqueue_waiting_request(self, session: Request) -> None:
        raise AssertionError("unexpected enqueue for kv_holding_waiting miss")


class _AsyncChunkStopSchedulerStub(OmniGenerationScheduler):
    def __init__(self) -> None:
        self.num_waiting_for_streaming_input = 0
        self._native_resumable = True
        self._resume_chunk_receivers: set[str] = set()
        self.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
        self.enqueued: list[Request] = []
        self.enqueued_statuses: list[RequestStatus] = []

    def _enqueue_waiting_request(self, session: Request) -> None:
        self.enqueued.append(session)
        self.enqueued_statuses.append(session.status)


class _ActionCaptureSchedulerStub(OmniGenerationScheduler):
    """Explicit generation scheduler state for action-capture forwarding."""

    def __init__(self, session: Request) -> None:
        self.defer_block_free = False
        self.grammar_compile_error_reqs: dict[str, object] = {}
        self.encoder_cache_mismatch_reqs: set[str] = set()
        self._first_chunk_express = False
        self._express_min_slack_s = 0.0
        self._pooling_output_decoder = None
        self.requests = {session.request_id: session}
        self.perf_metrics = None
        self._supports_pending_generation = False
        self._native_data_plane = False
        self.running = [session]
        self.waiting: list[Request] = []
        self.kv_holding_waiting = _SkippedWaitingStub()
        self.deferred_waiting: set[Request] = set()
        self.structured_output_manager = SimpleNamespace(accept_tokens=lambda _request, _tokens: True)
        self._pending_finish_reqs: list[Request] = []
        self._pending_chunk_error_outputs: list[tuple[int, object]] = []
        self._outputs_awaiting_stage_payload: dict[str, tuple[int, object]] = {}
        self.recompute_kv_load_failures = False
        self.connector = None
        self.ec_connector = None
        self.kv_cache_manager = SimpleNamespace(
            take_events=lambda: None,
            estimate_cached_tokens=lambda _request: 0,
        )
        self.finished_req_ids_dict: dict[int, set[str]] = {}
        self.collect_stats = False


def _make_request(**kwargs) -> Request:
    sp = SamplingParams(max_tokens=8)
    defaults = dict(
        request_id="req-mixin-test",
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp,
        pooling_params=None,
        arrival_time=100.0,
        block_hasher=None,
    )
    defaults.update(kwargs)
    return Request(**defaults)


def _make_update(**kwargs) -> StreamingUpdate:
    sp_new = SamplingParams(max_tokens=16)
    defaults = dict(
        mm_features=None,
        prompt_token_ids=[10, 20],
        max_tokens=32,
        arrival_time=200.0,
        sampling_params=sp_new,
    )
    defaults.update(kwargs)
    return StreamingUpdate(**defaults)


def test_generation_scheduler_records_prefill_stats_for_metrics() -> None:
    request = _make_request(prompt_token_ids=[1, 2, 3, 4])
    request.prefill_stats = PrefillStats()

    OmniGenerationScheduler._record_prefill_stats(request)

    assert request.prefill_stats.num_prompt_tokens == 4
    assert request.prefill_stats.num_computed_tokens == 4
    assert request.prefill_stats.num_cached_tokens == 0


def test_resumable_generation_stop_marks_segment_boundary() -> None:
    session = _make_request(request_id="req-generation-segment")
    session.status = RequestStatus.RUNNING
    session.resumable = True
    session.num_computed_tokens = len(session.prompt_token_ids)
    # schedule() has counted this step's token as in flight; update_from_output()
    # must settle it before handling the segment boundary.
    session.num_in_flight_tokens = 1

    sched = MagicMock()
    sched.grammar_compile_error_reqs = {}
    sched._first_chunk_express = False
    sched._express_min_slack_s = 0.0
    sched.requests = {session.request_id: session}
    sched.perf_metrics = None
    sched._native_data_plane = True
    sched.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
    sched.input_coordinator.segment_finished_req_ids.add(session.request_id)

    def rearm_resumable_request(request: Request) -> bool:
        request.status = RequestStatus.WAITING
        return False

    sched._handle_stopped_request.side_effect = rearm_resumable_request
    sched.running = [session]
    sched.waiting = MagicMock()
    sched.kv_holding_waiting = MagicMock()
    sched.deferred_waiting = set()
    sched.structured_output_manager.accept_tokens.return_value = True
    # Async scheduling can observe the segment boundary in the next schedule()
    # before this model output is applied and defer the same request for finish.
    # update_from_output() must not re-arm the resumable request twice.
    sched._pending_finish_reqs = [session]
    sched.recompute_kv_load_failures = False
    sched.connector = None
    sched.kv_cache_manager.take_events.return_value = None
    sched.kv_cache_manager.estimate_cached_tokens.return_value = 0
    sched.finished_req_ids_dict = {}
    sched.make_stats.return_value = None

    scheduler_output = MagicMock(spec=SchedulerOutput)
    scheduler_output.num_scheduled_tokens = {session.request_id: 1}
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.num_invalid_spec_tokens = 0

    model_runner_output = MagicMock(spec=ModelRunnerOutput)
    model_runner_output.sampled_token_ids = [[]]
    model_runner_output.logprobs = None
    model_runner_output.prompt_logprobs_dict = {}
    # The pin added this field to ModelRunnerOutput; a spec'd mock must carry
    # the real default or .get() returns a child mock instead of None.
    model_runner_output.prompt_token_id_logprobs_dict = {}
    model_runner_output.pooler_output = None
    model_runner_output.num_nans_in_logits = None
    model_runner_output.kv_connector_output = None
    model_runner_output.cudagraph_stats = None
    # req_id_to_index was dropped upstream; the pin derives it from req_ids.
    model_runner_output.req_ids = [session.request_id]
    model_runner_output.routed_experts = None

    outputs = OmniGenerationScheduler.update_from_output(
        sched,
        scheduler_output,
        model_runner_output,
    )

    output = outputs[session.client_index].outputs[0]
    assert output.finish_reason is not None
    assert output.is_segment_finished is True
    sched._handle_stopped_request.assert_called_once_with(session)
    assert sched._pending_finish_reqs == []


@pytest.mark.parametrize("failed_load,expected_tokens", [(False, 3), (True, 2)], ids=["success", "failed-kv-load"])
def test_generation_reports_unsampled_prefill_and_excludes_failed_kv_loads(
    mocker, failed_load, expected_tokens
) -> None:
    request = _make_request(prompt_token_ids=[1, 2, 3, 4])
    request.status = RequestStatus.RUNNING
    request.model_intermediate_buffer = {"duplex": {"perf_chunk": [2, 7]}}
    sched = _ActionCaptureSchedulerStub(request)
    req_id = request.request_id

    prefill = SchedulerOutput.make_empty()
    prefill.scheduled_new_reqs.append(NewRequestData.from_request(request, ([0],), [1, 2, 3, 4]))
    prefill.num_scheduled_tokens[req_id] = prefill.total_num_scheduled_tokens = 2
    request.num_computed_tokens = request.num_in_flight_tokens = 2
    outputs = sched.update_from_output(
        sched._wrap_omni_scheduler_output(prefill),
        ModelRunnerOutput(req_ids=[req_id], sampled_token_ids=[[]]),
    )
    assert not outputs

    step = SchedulerOutput.make_empty()
    step.num_scheduled_tokens[req_id] = step.total_num_scheduled_tokens = 1
    request.num_computed_tokens += 1
    request.num_in_flight_tokens = 1
    runner_output = OmniModelRunnerOutput(req_ids=[req_id], sampled_token_ids=[[]], multimodal_outputs=[{}])
    if failed_load:
        runner_output.kv_connector_output = KVConnectorOutput(invalid_block_ids={0})
        mocker.patch.object(sched, "_handle_invalid_blocks", return_value={req_id})
        finish = mocker.patch.object(sched, "finish_requests")

    outputs = sched.update_from_output(sched._wrap_omni_scheduler_output(step), runner_output)
    if failed_load:
        finish.assert_called_once_with({req_id}, RequestStatus.FINISHED_ERROR)
    [output] = outputs[request.client_index].outputs
    assert output.request_id == req_id
    assert output.new_token_ids == []
    assert output.stage_work_tokens == (2, [(2, 7, expected_tokens)])


def test_generation_step_forwards_action_capture() -> None:
    """A sampled step on a generation stage carries its capture payload onto the output.

    Without the forwarding, a capture stage routed through this scheduler would
    reach the ledger as a payload-less unit and fail the session.
    """
    session = _make_request(request_id="req-generation-capture")
    session.status = RequestStatus.RUNNING
    # Mid-prompt: a one-shot generation request finishes once its whole prompt
    # is computed, and this test wants a running request that keeps emitting.
    session.num_computed_tokens = 1
    session.num_in_flight_tokens = 1

    sched = _ActionCaptureSchedulerStub(session)

    scheduler_output = MagicMock(spec=SchedulerOutput)
    scheduler_output.num_scheduled_tokens = {session.request_id: 1}
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.total_num_scheduled_tokens = 1

    payload = b"unit"
    model_runner_output = OmniModelRunnerOutput(
        req_ids=[session.request_id],
        sampled_token_ids=[[5]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        action_capture_payloads=[payload],
        action_capture_expected=[True],
    )

    outputs = sched.update_from_output(scheduler_output, model_runner_output)

    [output] = outputs[session.client_index].outputs
    assert output.new_token_ids == [5]
    assert output.action_capture_payload == payload
    assert output.action_capture_expected is True
    assert session.num_in_flight_tokens == 0


@pytest.mark.parametrize("prompt_complete", [False, True])
def test_rejected_grammar_finishes_and_frees_generation_request(prompt_complete: bool) -> None:
    session = _make_request(request_id="req-generation-segment")
    session.status = RequestStatus.RUNNING
    session.resumable = True
    session.num_computed_tokens = len(session.prompt_token_ids) if prompt_complete else 1
    # schedule() has counted this step's token as in flight; update_from_output()
    # must settle it before handling the segment boundary.
    session.num_in_flight_tokens = 1

    sched = MagicMock()
    sched.grammar_compile_error_reqs = {}
    sched._first_chunk_express = False
    sched._express_min_slack_s = 0.0
    sched.requests = {session.request_id: session}
    sched.perf_metrics = None
    sched._async_chunk_transport_enabled.return_value = False
    sched._native_data_plane = False
    sched._handle_stopped_request.return_value = True
    sched._free_request.return_value = (None, None)
    sched.running = [session]
    sched._remove_stopped_requests_from_queues.side_effect = lambda running, preempted: (
        OmniSchedulerMixin._remove_stopped_requests_from_queues(sched, running, preempted)
    )
    sched.waiting = MagicMock()
    sched.kv_holding_waiting = MagicMock()
    sched.deferred_waiting = set()
    sched.structured_output_manager.accept_tokens.return_value = False
    sched._pending_finish_reqs = []
    sched.recompute_kv_load_failures = False
    sched.connector = None
    sched.kv_cache_manager.take_events.return_value = None
    sched.kv_cache_manager.estimate_cached_tokens.return_value = 0
    sched.finished_req_ids_dict = {}
    sched.make_stats.return_value = None

    scheduler_output = MagicMock(spec=SchedulerOutput)
    scheduler_output.num_scheduled_tokens = {session.request_id: 1}
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.num_invalid_spec_tokens = 0

    model_runner_output = MagicMock(spec=ModelRunnerOutput)
    model_runner_output.sampled_token_ids = [[7]]
    model_runner_output.logprobs = None
    model_runner_output.prompt_logprobs_dict = {}
    # The pin added this field to ModelRunnerOutput; a spec'd mock must carry
    # the real default or .get() returns a child mock instead of None.
    model_runner_output.prompt_token_id_logprobs_dict = {}
    model_runner_output.pooler_output = None
    model_runner_output.num_nans_in_logits = None
    model_runner_output.kv_connector_output = None
    model_runner_output.cudagraph_stats = None
    # req_id_to_index was dropped upstream; the pin derives it from req_ids.
    model_runner_output.req_ids = [session.request_id]
    model_runner_output.routed_experts = None

    outputs = OmniGenerationScheduler.update_from_output(
        sched,
        scheduler_output,
        model_runner_output,
    )

    output = outputs[session.client_index].outputs[0]
    assert output.finish_reason == session.get_finished_reason() == FinishReason.ERROR
    assert not output.is_segment_finished
    assert session.status == RequestStatus.FINISHED_ERROR
    assert session.resumable is False
    sched._handle_stopped_request.assert_called_once_with(session)
    sched._free_request.assert_called_once_with(session)
    assert session not in sched.running


def test_async_chunk_resumable_stop_rearms_connector_polling() -> None:
    sched = _AsyncChunkStopSchedulerStub()
    session = _make_request(request_id="req-async-chunk-next-segment")
    session.status = RequestStatus.FINISHED_STOPPED
    session.resumable = True

    finished = sched._handle_stopped_request(session)

    assert finished is False
    assert sched.enqueued == [session]
    assert sched.enqueued_statuses == [RequestStatus.WAITING]
    assert session.status == RequestStatus.WAITING
    assert sched.num_waiting_for_streaming_input == 0
    assert sched._resume_chunk_receivers == {session.request_id}


def test_native_input_terminal_finishes_resumable_code2wav() -> None:
    """MRv2 last-chunk hang: input_terminal must request-finish, not park.

    The runner marks the final input with ``input_terminal``. Without
    dropping resumable, ``_handle_stopped_request`` parks Code2Wav as
    WAITING_FOR_STREAMING_REQ and the client times out with ``done=False``.
    """
    session = _make_request(request_id="req-native-code2wav-terminal")
    session.status = RequestStatus.RUNNING
    session.resumable = True
    session.num_computed_tokens = len(session.prompt_token_ids)
    session.num_in_flight_tokens = 1

    sched = MagicMock()
    sched.grammar_compile_error_reqs = {}
    sched._first_chunk_express = False
    sched._express_min_slack_s = 0.0
    sched.requests = {session.request_id: session}
    sched.perf_metrics = None
    sched._native_data_plane = True
    sched._async_chunk_transport_enabled.return_value = True
    sched._input_execution_is_terminal.return_value = True
    sched._pending_data_plane_terminal_req_ids = set()
    sched._pending_finish_reqs = []
    sched._pending_chunk_error_outputs = []
    sched.aux_output_connector = None
    sched.connector = None
    sched.ec_connector = None
    sched.recompute_kv_load_failures = False

    def finish_if_not_resumable(request: Request) -> bool:
        if request.resumable:
            request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            return False
        return True

    sched._handle_stopped_request.side_effect = finish_if_not_resumable
    sched._free_request.return_value = (None, None)
    sched.running = [session]
    sched._remove_stopped_requests_from_queues.side_effect = lambda running, preempted: (
        OmniSchedulerMixin._remove_stopped_requests_from_queues(sched, running, preempted)
    )
    sched.waiting = MagicMock()
    sched.kv_holding_waiting = MagicMock()
    sched.deferred_waiting = set()
    sched.structured_output_manager.accept_tokens.return_value = True
    sched._maybe_decode_pooling_output.return_value = None
    sched.kv_cache_manager.take_events.return_value = None
    sched.kv_cache_manager.estimate_cached_tokens.return_value = 0
    sched.finished_req_ids_dict = {}
    sched.make_stats.return_value = None

    scheduler_output = MagicMock(spec=SchedulerOutput)
    scheduler_output.num_scheduled_tokens = {session.request_id: 1}
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.num_invalid_spec_tokens = 0
    scheduler_output.total_num_scheduled_tokens = 1

    model_runner_output = MagicMock(spec=ModelRunnerOutput)
    model_runner_output.sampled_token_ids = [[]]
    model_runner_output.logprobs = None
    model_runner_output.prompt_logprobs_dict = {}
    # The pin added this field to ModelRunnerOutput; a spec'd mock must carry
    # the real default or .get() returns a child mock instead of None.
    model_runner_output.prompt_token_id_logprobs_dict = {}
    model_runner_output.pooler_output = None
    model_runner_output.multimodal_outputs = None
    model_runner_output.num_nans_in_logits = None
    model_runner_output.kv_connector_output = None
    model_runner_output.cudagraph_stats = None
    model_runner_output.pending_generation_req_ids = set()
    model_runner_output.req_ids = [session.request_id]
    model_runner_output.routed_experts = None

    outputs = OmniGenerationScheduler.update_from_output(
        sched,
        scheduler_output,
        model_runner_output,
    )

    output = outputs[session.client_index].outputs[0]
    assert session.resumable is False
    assert output.is_segment_finished is False
    assert output.finish_reason is not None
    sched._handle_stopped_request.assert_called_once_with(session)
    sched._free_request.assert_called_once_with(session)
    assert session.request_id in sched._pending_data_plane_terminal_req_ids
    assert session not in sched.running


class TestReplaceSessionWithStreamingUpdate:
    def test_resets_tokens_and_prompt_from_update(self) -> None:
        sched = _SchedulerStub()
        session = _make_request()
        session.append_output_token_ids([7, 8])
        session.num_computed_tokens = 99
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ

        update = _make_update(prompt_token_ids=[40, 41, 42])
        sched.num_waiting_for_streaming_input = 3
        sched._update_request_as_session(session, update)

        assert session._output_token_ids == []
        assert list(session._all_token_ids) == [40, 41, 42]
        assert session.prompt_token_ids == [40, 41, 42]
        assert session.num_computed_tokens == 0
        assert session.num_prompt_tokens == 3
        assert session.arrival_time == 200.0
        assert session.sampling_params is update.sampling_params
        assert session.status == RequestStatus.WAITING
        assert sched.num_waiting_for_streaming_input == 2

    def test_none_prompt_token_ids_becomes_empty(self) -> None:
        sched = _SchedulerStub()
        session = _make_request()
        session.status = RequestStatus.RUNNING
        update = _make_update(prompt_token_ids=None)
        sched._update_request_as_session(session, update)

        assert session.prompt_token_ids == ()
        assert list(session._all_token_ids) == []
        assert session.num_prompt_tokens == 0
        assert sched.num_waiting_for_streaming_input == 0

    def test_additional_information_cleared_when_update_omits_it(self) -> None:
        sched = _SchedulerStub()
        session = _make_request()
        if not hasattr(session, "additional_information"):
            pytest.skip("Request has no additional_information (Omni patch inactive?)")
        session.additional_information = {"keep": True}
        session.status = RequestStatus.RUNNING

        base = _make_update()
        if not hasattr(base, "additional_information"):
            pytest.skip("StreamingUpdate has no additional_information (Omni patch inactive?)")
        update = replace(base, additional_information=None)

        sched._update_request_as_session(session, update)
        assert session.additional_information is None

    def test_does_not_decrement_waiting_when_not_streaming_status(self) -> None:
        sched = _SchedulerStub()
        session = _make_request()
        session.status = RequestStatus.RUNNING
        sched.num_waiting_for_streaming_input = 5
        sched._update_request_as_session(session, _make_update())
        assert sched.num_waiting_for_streaming_input == 5

    def test_records_queued_event_when_collect_stats_enabled(self) -> None:
        sched = _SchedulerStub(collect_stats=True)
        session = _make_request()
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        sched._update_request_as_session(session, _make_update())

        assert session.events
        assert session.events[-1].type == EngineCoreEventType.QUEUED


class _RealignSchedulerStub(OmniSchedulerMixin):
    """Minimal scheduler surface for ``_realign_request_status_to_queues``.

    Pins ``self.requests`` / ``self.running`` / ``self.waiting`` to the
    same shapes the upstream ``Scheduler.finish_requests`` reads, so the
    helper sees realistic state without spinning a real scheduler.
    """

    def __init__(
        self,
        *,
        requests: dict,
        running: list,
        waiting: list,
    ) -> None:
        self.requests = requests
        self.running = running
        self.waiting = waiting
        self.kv_holding_waiting: list[Request] = []
        self.deferred_waiting: set[Request] = set()


class TestRealignRequestStatusToQueues:
    """Regression for queue/status drift on ``waiting → running`` transitions:
    an abort landing while a request in ``self.running`` still carries stale
    ``WAITING`` status must realign before ``Scheduler.finish_requests`` so
    ``input_batch`` slots are not leaked.
    """

    def test_running_with_stale_waiting_status_is_realigned_to_running(
        self,
    ) -> None:
        """The exact race the hang reproduces: a request lives in
        ``self.running`` but its ``status`` is ``WAITING``. After
        realign, status must be ``RUNNING`` so upstream
        ``Scheduler.finish_requests`` removes it from ``self.running``.
        """
        req = _make_request(request_id="req-stale")
        req.status = RequestStatus.WAITING  # stale -- actually in running

        sched = _RealignSchedulerStub(
            requests={req.request_id: req},
            running=[req],
            waiting=[],
        )
        sched._realign_request_status_to_queues([req.request_id])

        assert req.status == RequestStatus.RUNNING

    def test_waiting_with_stale_running_status_is_realigned_to_waiting(
        self,
    ) -> None:
        """Symmetric case: request lives in ``self.waiting`` but status
        is ``RUNNING``. Upstream's else branch should run, so realign to
        ``WAITING``.
        """
        req = _make_request(request_id="req-stale-2")
        req.status = RequestStatus.RUNNING  # stale -- actually in waiting

        sched = _RealignSchedulerStub(
            requests={req.request_id: req},
            running=[],
            waiting=[req],
        )
        sched._realign_request_status_to_queues([req.request_id])

        assert req.status == RequestStatus.WAITING

    def test_already_aligned_status_is_left_unchanged(self) -> None:
        """Healthy case: status matches actual queue. No status mutation
        means no spurious side effects.
        """
        req_running = _make_request(request_id="req-r")
        req_running.status = RequestStatus.RUNNING
        req_waiting = _make_request(request_id="req-w")
        req_waiting.status = RequestStatus.WAITING

        sched = _RealignSchedulerStub(
            requests={
                req_running.request_id: req_running,
                req_waiting.request_id: req_waiting,
            },
            running=[req_running],
            waiting=[req_waiting],
        )
        sched._realign_request_status_to_queues([req_running.request_id, req_waiting.request_id])

        assert req_running.status == RequestStatus.RUNNING
        assert req_waiting.status == RequestStatus.WAITING

    def test_unknown_request_id_is_skipped_silently(self) -> None:
        """Aligning ids that aren't in ``self.requests`` (already freed
        upstream, or never existed) must be a no-op.
        """
        sched = _RealignSchedulerStub(requests={}, running=[], waiting=[])
        sched._realign_request_status_to_queues(["never-existed"])  # no raise

    def test_request_in_neither_queue_is_left_unchanged(self) -> None:
        """If a tracked request is in neither queue (e.g. parked in the
        input coordinator), realign must not invent a status. Coordinator
        cleanup owns that surface; the realign helper is only for
        queue/status drift.
        """
        req = _make_request(request_id="req-parked")
        req.status = RequestStatus.WAITING_FOR_CHUNK

        sched = _RealignSchedulerStub(
            requests={req.request_id: req},
            running=[],
            waiting=[],
        )
        sched._realign_request_status_to_queues([req.request_id])

        assert req.status == RequestStatus.WAITING_FOR_CHUNK

    def test_request_ids_str_is_treated_as_single_id(self) -> None:
        """Match upstream ``Scheduler.finish_requests`` resolution: a
        bare string is treated as one id, not iterated as characters.
        """
        req = _make_request(request_id="req-s")
        req.status = RequestStatus.WAITING

        sched = _RealignSchedulerStub(
            requests={req.request_id: req},
            running=[req],
            waiting=[],
        )
        sched._realign_request_status_to_queues(req.request_id)

        assert req.status == RequestStatus.RUNNING

    def test_request_ids_none_aligns_every_known_request(self) -> None:
        """``request_ids=None`` matches upstream's "all requests" path.
        Realign must walk every entry in ``self.requests`` and fix any
        stale status it finds.
        """
        stale = _make_request(request_id="req-stale-none")
        stale.status = RequestStatus.WAITING  # but actually in running

        clean = _make_request(request_id="req-clean-none")
        clean.status = RequestStatus.RUNNING

        sched = _RealignSchedulerStub(
            requests={
                stale.request_id: stale,
                clean.request_id: clean,
            },
            running=[stale, clean],
            waiting=[],
        )
        sched._realign_request_status_to_queues(None)

        assert stale.status == RequestStatus.RUNNING
        assert clean.status == RequestStatus.RUNNING

    def test_non_resumable_finished_request_is_skipped(self) -> None:
        """Already-finished requests must not be touched -- they may
        have legitimate finished statuses (FINISHED_STOPPED etc.) that
        a status flip would corrupt.
        """
        req = _make_request(request_id="req-finished")
        req.resumable = False
        req.status = RequestStatus.FINISHED_STOPPED

        sched = _RealignSchedulerStub(
            requests={req.request_id: req},
            running=[req],  # not realistic, but we want to prove the guard fires
            waiting=[],
        )
        sched._realign_request_status_to_queues([req.request_id])

        assert req.status == RequestStatus.FINISHED_STOPPED


class TestPurgeFinishedFromRunning:
    """Regression for the residual ``self.running`` slot leak surface
    paired with ``_realign_request_status_to_queues``: even after
    realign + ``super().finish_requests`` runs, corner cases can leave
    already-finished or untracked entries in ``self.running`` -- e.g.
    a connector cleanup that pops from ``self.requests`` without
    unwinding ``self.running``, or a ``status`` mid-transition when
    finish ran. The defensive post-finish purge sweeps those residues
    so the worker's ``input_batch`` slot never pins a freed request.

    See https://github.com/vllm-project/vllm-omni/pull/3774 discussion
    and the residual-hang reproduction in that PR.
    """

    def test_finished_request_is_purged_from_running(self) -> None:
        """``is_finished()`` request lingering in ``self.running`` must
        be swept so its ``input_batch`` slot is freed."""
        finished = _make_request(request_id="req-finished")
        finished.status = RequestStatus.FINISHED_STOPPED  # is_finished() True

        sched = _RealignSchedulerStub(
            requests={finished.request_id: finished},
            running=[finished],
            waiting=[],
        )
        sched._purge_finished_from_running()

        assert sched.running == []

    def test_untracked_request_is_purged_from_running(self) -> None:
        """Request lingering in ``self.running`` but no longer present
        in ``self.requests`` (already freed by upstream / connector)
        must be swept."""
        untracked = _make_request(request_id="req-untracked")
        untracked.status = RequestStatus.RUNNING

        sched = _RealignSchedulerStub(
            requests={},  # already deleted from self.requests
            running=[untracked],
            waiting=[],
        )
        sched._purge_finished_from_running()

        assert sched.running == []

    def test_healthy_running_is_left_unchanged(self) -> None:
        """Live tracked running requests must not be touched -- the
        purge is defensive, not aggressive."""
        alive = _make_request(request_id="req-alive")
        alive.status = RequestStatus.RUNNING

        sched = _RealignSchedulerStub(
            requests={alive.request_id: alive},
            running=[alive],
            waiting=[],
        )
        sched._purge_finished_from_running()

        assert sched.running == [alive]

    def test_empty_running_is_noop(self) -> None:
        """Empty ``self.running`` must short-circuit cleanly."""
        sched = _RealignSchedulerStub(requests={}, running=[], waiting=[])
        sched._purge_finished_from_running()

        assert sched.running == []

    def test_mixed_alive_and_dead_keeps_only_alive_in_order(self) -> None:
        """Mixed ``self.running`` -- some alive, some finished, some
        untracked. Sweep keeps only the alive ones and preserves their
        relative order."""
        alive_a = _make_request(request_id="req-alive-a")
        alive_a.status = RequestStatus.RUNNING
        finished_b = _make_request(request_id="req-finished-b")
        finished_b.status = RequestStatus.FINISHED_STOPPED
        untracked_c = _make_request(request_id="req-untracked-c")
        untracked_c.status = RequestStatus.RUNNING
        alive_d = _make_request(request_id="req-alive-d")
        alive_d.status = RequestStatus.RUNNING

        sched = _RealignSchedulerStub(
            requests={
                alive_a.request_id: alive_a,
                finished_b.request_id: finished_b,  # tracked but is_finished
                # untracked_c is NOT in self.requests
                alive_d.request_id: alive_d,
            },
            running=[alive_a, finished_b, untracked_c, alive_d],
            waiting=[],
        )
        sched._purge_finished_from_running()

        assert sched.running == [alive_a, alive_d]

    def test_in_place_mutation_keeps_helper_local_list_identity(self) -> None:
        """The slice-assign form (``self.running[:] = ...``) avoids an
        extra rebind inside this helper. Note that across a full
        ``finish_requests`` call upstream ``Scheduler.finish_requests``
        already rebinds ``self.running``, so global identity is not a
        contract -- this test only pins the local helper behavior so a
        future refactor away from in-place mutation is intentional.
        """
        finished = _make_request(request_id="req-finished")
        finished.status = RequestStatus.FINISHED_STOPPED
        alive = _make_request(request_id="req-alive")
        alive.status = RequestStatus.RUNNING

        sched = _RealignSchedulerStub(
            requests={
                finished.request_id: finished,
                alive.request_id: alive,
            },
            running=[finished, alive],
            waiting=[],
        )
        held_ref = sched.running
        sched._purge_finished_from_running()

        assert held_ref is sched.running
        assert held_ref == [alive]


@pytest.mark.parametrize("prompt", [[], [1, 2, 3]])
@pytest.mark.parametrize("already_finished", [False, True])
def test_deferred_chunk_finish_releases_once(prompt, already_finished):
    session = _make_request(prompt_token_ids=prompt or [1])
    session.prompt_token_ids = prompt
    session.num_computed_tokens = len(prompt)
    session.status = RequestStatus.FINISHED_STOPPED if already_finished else RequestStatus.RUNNING
    session.resumable = True
    sched = _ActionCaptureSchedulerStub(session)
    sched._native_data_plane = True
    sched._pending_data_plane_terminal_req_ids = set()
    sched.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
    sched.input_coordinator.finished_requests.add(session.request_id)
    sched._pending_finish_reqs = [session]
    sched._handle_stopped_request = MagicMock(return_value=True)
    sched._free_request = MagicMock(return_value=({"mock": "kv_params"}, None))
    sched.make_stats = MagicMock(return_value=None)
    output = SchedulerOutput.make_empty()
    result = sched.update_from_output(
        output, OmniModelRunnerOutput(req_ids=[], sampled_token_ids=[], prompt_logprobs_dict={})
    )
    assert not sched._pending_finish_reqs
    if already_finished:
        sched._free_request.assert_not_called()
        assert sched._pending_data_plane_terminal_req_ids == set()
        assert not result
    else:
        sched._free_request.assert_called_once_with(session)
        assert sched._pending_data_plane_terminal_req_ids == {session.request_id}
        assert not session.resumable
        [item] = result[session.client_index].outputs
        assert item.finish_reason == FinishReason.STOP
        assert item.kv_transfer_params == {"mock": "kv_params"}
