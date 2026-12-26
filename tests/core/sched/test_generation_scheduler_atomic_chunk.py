# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Atomic scheduling of async chunks (generation stage).

Regression coverage for the ICL first-chunk clipping crash: the waiting fast
path scheduled ``min(required_tokens, token_budget)``, splitting a stateful
codec chunk whose metadata still describes the complete chunk. With 57 first
chunks of 1168 tokens and a 65536 token budget, the 57th chunk was clipped to
the 128 token remainder and the ValueError killed the whole stage engine.

Rules under test (see docs section 9.5 of the incident analysis):

1. the waiting and running loops defer async chunks intact when the remaining
   budget is insufficient -- never split, and never lose the ready marker;
2. ready chunks larger than the full step budget fail their request through
   the standard finish path and queue an explicit ERROR output, which a
   zero-token engine step must still emit exactly once;
3. full-payload stage inputs are also atomic because they carry one structured
   model input rather than an independently decodable token stream;
4. other non-chunk inputs (sender-only stage / plain prompts) keep their
   previous behavior on these stages.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

# Imports must run in this order: vllm_omni applies patches to vllm.v1.request
# before Request / RequestStatus are bound in this module.
# isort: off
import vllm_omni  # noqa: F401 - import for side effects (patch vLLM)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.engine import FinishReason
from vllm.v1.request import Request, RequestStatus
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
# isort: on

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

BUDGET = 65536
FIRST_CHUNK_TOKENS = (72 + 1) * 16  # 73 frames x 16 quantizers = 1168
FOLLOWUP_TOKENS = 25 * 16  # 400
OVERSIZED_TOKENS = BUDGET + 16  # 65552: can never fit a full step


class FakeBlocks:
    def get_block_ids(self, allow_none: bool = False):
        return ()


class FakeKV:
    """Stands in for kv_cache_manager; allocation never fails by default."""

    def __init__(self, fail_allocation: bool = False):
        self.fail_allocation = fail_allocation

    def new_step_starts(self):
        pass

    def allocate_slots(self, request, num_tokens, num_lookahead_tokens=0):
        return None if self.fail_allocation else FakeBlocks()

    def take_events(self):
        return []

    def take_new_block_ids(self):
        return []

    def take_boundary_state_offloads(self):
        return {}


def _make_scheduler(
    *,
    budget: int = BUDGET,
    max_num_seqs: int = 128,
    enable_chunked_prefill: bool = False,
    receives_chunks: bool = True,
    fail_allocation: bool = False,
):
    sched = OmniGenerationScheduler.__new__(OmniGenerationScheduler)
    sched.scheduler_config = SimpleNamespace(enable_chunked_prefill=enable_chunked_prefill, async_scheduling=False)
    sched.use_pp = False
    sched.max_num_scheduled_tokens = budget
    sched.max_num_running_reqs = max_num_seqs
    sched.max_num_active_reqs = max_num_seqs
    sched.kv_cache_manager = FakeKV(fail_allocation=fail_allocation)
    sched.kv_cache_config = SimpleNamespace(kv_cache_groups=[object()])
    sched.policy = SchedulingPolicy.FCFS
    sched.waiting = create_request_queue(sched.policy)
    sched.kv_holding_waiting = create_request_queue(sched.policy)
    sched.deferred_waiting = set()
    sched.skipped_waiting = create_request_queue(sched.policy)
    sched.running = []
    sched.requests = {}
    sched.finished_req_ids = set()
    sched.finished_req_ids_dict = {}
    sched.connector = None
    sched.aux_output_connector = None
    sched.ec_connector = None
    sched.encoder_cache_manager = SimpleNamespace(
        get_freed_mm_hashes=lambda: [],
        get_manager_metadata=lambda: None,
    )
    sched.needs_kv_cache_zeroing = False
    sched.collect_stats = False
    sched.perf_metrics = None
    sched.num_lookahead_tokens = 0
    # __new__ bypasses the vLLM constructor; this fixture uses no spec decode.
    sched.num_spec_tokens = 0
    sched.dynamic_sd_lookup = None
    sched.reset_preempted_req_ids = set()
    sched.num_waiting_for_streaming_input = 0
    sched._retains_state_across_chunks = False
    sched._pause_state = PauseState.UNPAUSED
    sched._pending_finish_reqs = []
    sched._pending_chunk_error_outputs = []
    sched._latest_omni_connector_output = None
    sched._outputs_awaiting_stage_payload = {}
    sched._native_data_plane = True
    sched.input_coordinator = OmniSchedulingCoordinator(
        stage_id=int(receives_chunks), scheduler_max_num_seqs=max_num_seqs, async_chunk=True
    )
    sched.use_v2_model_runner = True
    sched.async_scheduling = False
    sched._last_stats_time = time.monotonic()  # make_stats() short-circuits
    sched.finish_calls = []
    sched.finish_calls_unresolved = []

    def _finish_requests(request_ids, finished_status):
        sched.finish_calls.append((set(request_ids), finished_status))
        sched.finish_calls_unresolved = [req_id for req_id in request_ids if req_id not in sched.requests]
        finished = []
        for req_id in set(request_ids):
            request = sched.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            request.status = finished_status
            del sched.requests[req_id]
            sched.finished_req_ids.add(req_id)
            sched.finished_req_ids_dict.setdefault(request.client_index, set()).add(req_id)
            if request in sched.running:
                sched.running.remove(request)
            sched.waiting.remove_requests([request])
            sched.kv_holding_waiting.remove_requests([request])
            sched.deferred_waiting.discard(request)
            sched.input_coordinator.free_finished_request(req_id)
            finished.append(request)
        return finished

    sched.finish_requests = _finish_requests
    sched._update_after_schedule = lambda scheduler_output: None
    return sched


def _ready_chunk_ids(sched) -> set[str]:
    owner = sched.input_coordinator
    return owner.requests_with_ready_chunks


def _make_request(request_id: str, num_tokens: int) -> Request:
    request = Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=SamplingParams(max_tokens=100000),
        pooling_params=None,
        arrival_time=100.0,
        block_hasher=None,
    )
    request.status = RequestStatus.WAITING
    request.client_index = 0
    return request


def _stage_waiting_chunk(sched, request: Request, queue_name: str = "waiting") -> None:
    """Register a request whose full chunk has reached its receive path."""
    sched.requests[request.request_id] = request
    getattr(sched, queue_name).add_request(request)
    _ready_chunk_ids(sched).add(request.request_id)


def _stage_running_chunk(sched, request: Request) -> None:
    # Stateful codecs retain their running slots between native chunks. Without
    # this, native schedule() requeues the request before the running loop and
    # a purported running regression would only exercise waiting admission.
    sched._retains_state_across_chunks = True
    request.status = RequestStatus.RUNNING
    sched.requests[request.request_id] = request
    sched.running.append(request)
    _ready_chunk_ids(sched).add(request.request_id)


def test_minicpmo_code2wav_keeps_admission_until_abort():
    scheduler = _make_scheduler(max_num_seqs=2)
    stage = MINICPMO_4_5_PIPELINE.stages[2]
    scheduler._retains_state_across_chunks = stage.retains_state_across_chunks
    first, second, waiting = (_make_request(name, 8) for name in ("first", "second", "waiting"))
    for request in (first, second, waiting):
        _stage_waiting_chunk(scheduler, request)

    output = scheduler.schedule()
    assert set(output.num_scheduled_tokens) == {first.request_id, second.request_id}
    for request in (first, second):
        request.num_computed_tokens = len(request.prompt_token_ids)
        _ready_chunk_ids(scheduler).discard(request.request_id)

    assert not scheduler.schedule().num_scheduled_tokens
    scheduler.finish_requests([first.request_id], RequestStatus.FINISHED_ABORTED)
    assert scheduler.schedule().num_scheduled_tokens == {waiting.request_id: 8}


@pytest.mark.parametrize("queue_name", ["running", "waiting"])
def test_in_flight_guard_serializes_chunk_execution(queue_name):
    sched = _make_scheduler(budget=32)
    sched.async_scheduling = True
    sched.scheduler_config.async_scheduling = True
    request = _make_request("overlap", 8)
    request.num_computed_tokens = 4
    request.num_in_flight_tokens = 1
    if queue_name == "running":
        _stage_running_chunk(sched, request)
    else:
        _stage_waiting_chunk(sched, request)
    output = sched.schedule()
    assert request.request_id not in output.num_scheduled_tokens


def _make_runner_output():
    return SimpleNamespace(
        sampled_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        multimodal_outputs=None,
        num_nans_in_logits=None,
        kv_connector_output=None,
        ec_connector_output=None,
        cudagraph_stats=None,
        # req_id_to_index was dropped upstream; the pin derives it from req_ids.
        req_ids=[],
    )


class TestWaitingDefersWholeChunk:
    @pytest.mark.parametrize("enable_chunked_prefill", [False, True])
    @pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting"])
    def test_57th_first_chunk_deferred_intact(self, enable_chunked_prefill, queue_name):
        sched = _make_scheduler(enable_chunked_prefill=enable_chunked_prefill)
        requests = [_make_request(f"speech-{i}", FIRST_CHUNK_TOKENS) for i in range(57)]
        deferred = requests[-1]
        expected_codes = list(deferred.prompt_token_ids)
        expected_metadata = {"left_context_size": 72, "is_first_chunk": True}
        deferred.additional_information = dict(expected_metadata)
        for request in requests:
            _stage_waiting_chunk(sched, request, queue_name)

        output = sched.schedule()

        # 56 whole chunks are scheduled; the 57th is deferred, never sliced.
        assert len(output.num_scheduled_tokens) == 56
        assert set(output.num_scheduled_tokens.values()) == {FIRST_CHUNK_TOKENS}
        assert output.total_num_scheduled_tokens == 56 * FIRST_CHUNK_TOKENS
        assert 128 not in output.num_scheduled_tokens.values()

        assert deferred.request_id not in output.num_scheduled_tokens
        # Intact data, still queued, still ready, still tracked.
        assert deferred.prompt_token_ids == expected_codes
        assert deferred.additional_information == expected_metadata
        assert deferred.request_id in sched.requests
        assert getattr(sched, queue_name).peek_request() is deferred
        assert deferred.request_id in _ready_chunk_ids(sched)
        assert len(sched.running) == 56
        # One-shot inputs release readiness on admission; deferred input stays ready.
        assert _ready_chunk_ids(sched) == {deferred.request_id}

        # Complete the admitted chunks; the deferred chunk must remain usable
        # and be admitted whole on the next step from either waiting queue.
        for request in requests[:56]:
            request.num_computed_tokens = FIRST_CHUNK_TOKENS
            request.num_in_flight_tokens = 0
        next_output = sched.schedule()
        assert next_output.num_scheduled_tokens == {deferred.request_id: FIRST_CHUNK_TOKENS}
        assert deferred.prompt_token_ids == expected_codes
        assert deferred.additional_information == expected_metadata
        assert deferred not in getattr(sched, queue_name)
        # Native chunks whose outputs completed are requeued while awaiting
        # their next payload; they must not be accidentally executed again.
        assert all(request.num_computed_tokens == FIRST_CHUNK_TOKENS for request in getattr(sched, queue_name))
        assert not _ready_chunk_ids(sched)

    @pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting"])
    def test_exact_fit_chunk_is_scheduled_whole(self, queue_name):
        sched = _make_scheduler(budget=FIRST_CHUNK_TOKENS)
        request = _make_request("fit-1", FIRST_CHUNK_TOKENS)
        _stage_waiting_chunk(sched, request, queue_name)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {request.request_id: FIRST_CHUNK_TOKENS}

    def test_allocate_failure_defers_and_does_not_fall_back(self, mocker):
        sched = _make_scheduler(fail_allocation=True)
        base_schedule = mocker.patch(
            "vllm_omni.core.sched.omni_generation_scheduler.VLLMScheduler.schedule",
            side_effect=AssertionError("Async-chunk allocation failure must not fall back to the base scheduler"),
        )
        owner = sched.input_coordinator
        restore = mocker.spy(owner, "restore_queues")
        request = _make_request("alloc-fail", FIRST_CHUNK_TOKENS)
        _stage_waiting_chunk(sched, request)

        output = sched.schedule()

        # No fallback to the base scheduler (it does not know the chunk
        # protocol); an empty async-chunk-path output is produced instead.
        assert output.num_scheduled_tokens == {}
        base_schedule.assert_not_called()
        # Empty async-chunk steps restore here and in the final cleanup. The
        # contract is restored queues, not a fixed number of restore calls.
        restore.assert_called()
        assert request.request_id in sched.requests
        assert request in sched.waiting
        assert request.request_id in _ready_chunk_ids(sched)

    @pytest.mark.parametrize("num_tokens", [0, OVERSIZED_TOKENS])
    def test_unready_prompt_request_is_parked_not_rejected(self, num_tokens):
        # A huge stale prompt that is NOT ready must never be rejected by the
        # oversized pre-check; an empty prompt is parked awaiting its chunk.
        sched = _make_scheduler()
        stale = _make_request("unready", num_tokens)
        sched.requests[stale.request_id] = stale
        sched.waiting.add_request(stale)  # not in requests_with_ready_chunks

        output = sched.schedule()

        assert sched._pending_chunk_error_outputs == []
        assert stale.request_id in sched.requests
        assert stale.request_id not in output.num_scheduled_tokens


class TestRunningDefersWholeChunk:
    @pytest.mark.parametrize("enable_chunked_prefill", [True, False])
    def test_followup_chunk_deferred_when_budget_insufficient(self, enable_chunked_prefill):
        # Full budget 1000 fits each chunk whole, but after the filler request
        # consumes 800 only 200 remain. With chunked prefill enabled the old
        # guard would split the follow-up (min(400, 200)); the atomic rule
        # must defer it intact instead.
        sched = _make_scheduler(budget=1000, enable_chunked_prefill=enable_chunked_prefill)
        filler = _make_request("filler-1", 800)
        followup = _make_request("followup-1", FOLLOWUP_TOKENS)
        expected_codes = list(followup.prompt_token_ids)
        expected_metadata = {"left_context_size": 0, "is_first_chunk": False}
        followup.additional_information = dict(expected_metadata)
        _stage_running_chunk(sched, filler)
        _stage_running_chunk(sched, followup)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {filler.request_id: 800}
        assert 200 not in output.num_scheduled_tokens.values()
        assert followup.prompt_token_ids == expected_codes
        assert followup.additional_information == expected_metadata
        assert followup.num_computed_tokens == 0
        assert followup in sched.running
        assert followup not in sched.waiting
        assert followup.request_id in _ready_chunk_ids(sched)

        filler.num_computed_tokens = 800
        next_output = sched.schedule()
        assert next_output.num_scheduled_tokens == {followup.request_id: FOLLOWUP_TOKENS}
        assert followup.prompt_token_ids == expected_codes
        assert followup.additional_information == expected_metadata
        assert followup.request_id not in _ready_chunk_ids(sched)

    @pytest.mark.parametrize("enable_chunked_prefill", [True, False])
    def test_exact_fit_running_chunk_is_scheduled_whole(self, enable_chunked_prefill):
        sched = _make_scheduler(budget=FOLLOWUP_TOKENS, enable_chunked_prefill=enable_chunked_prefill)
        request = _make_request("running-fit", FOLLOWUP_TOKENS)
        _stage_running_chunk(sched, request)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {request.request_id: FOLLOWUP_TOKENS}
        assert request in sched.running
        assert not sched.waiting
        assert not _ready_chunk_ids(sched)

    def test_consumed_running_chunk_not_rescheduled(self):
        sched = _make_scheduler()
        request = _make_request("consumed-1", FOLLOWUP_TOKENS)
        request.num_computed_tokens = FOLLOWUP_TOKENS  # fully consumed
        _stage_running_chunk(sched, request)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {}
        assert request in sched.running  # parked waiting for its next chunk


class TestOversizedRejected:
    @pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting", "running"])
    def test_oversized_rejected_normal_request_continues(self, queue_name):
        sched = _make_scheduler()
        oversized = _make_request("oversized-1", OVERSIZED_TOKENS)
        oversized.resumable = True  # B2 must clear this on terminal failure
        normal = _make_request("normal-1", FIRST_CHUNK_TOKENS)
        if queue_name == "running":
            _stage_running_chunk(sched, oversized)
        else:
            _stage_waiting_chunk(sched, oversized, queue_name)
        _stage_waiting_chunk(sched, normal)

        output = sched.schedule()

        # The oversized chunk invoked finish_requests with an explicit ERROR
        # output queued; the normal chunk ran whole. Finish is stubbed here;
        # the real cleanup chain is covered separately.
        assert output.num_scheduled_tokens == {normal.request_id: FIRST_CHUNK_TOKENS}
        assert oversized.request_id not in sched.requests
        assert oversized.request_id in sched.finished_req_ids
        assert oversized.status == RequestStatus.FINISHED_ERROR
        assert oversized.resumable is False
        # Exactly one batched finish call targeting only the oversized id,
        # issued while the request was still registered.
        assert sched.finish_calls == [({oversized.request_id}, RequestStatus.FINISHED_ERROR)]
        assert sched.finish_calls_unresolved == []
        assert oversized not in getattr(sched, queue_name)
        assert oversized.request_id not in _ready_chunk_ids(sched)
        # The queued terminal output carries the full error contract.
        assert len(sched._pending_chunk_error_outputs) == 1
        client_index, error_output = sched._pending_chunk_error_outputs[0]
        assert client_index == 0
        assert error_output.request_id == oversized.request_id
        assert error_output.finish_reason == FinishReason.ERROR
        assert error_output.new_token_ids == []
        assert error_output.is_segment_finished is False
        assert "65552" in error_output.stop_reason

    def test_two_oversized_rejected_in_single_batched_finish_call(self):
        sched = _make_scheduler()
        oversized_a = _make_request("oversized-a", OVERSIZED_TOKENS)
        oversized_b = _make_request("oversized-b", OVERSIZED_TOKENS + 32)
        normal = _make_request("normal-1", FIRST_CHUNK_TOKENS)
        for request in (oversized_a, oversized_b, normal):
            _stage_waiting_chunk(sched, request)

        output = sched.schedule()

        # One batched finish call covering exactly the two oversized ids.
        assert output.num_scheduled_tokens == {normal.request_id: FIRST_CHUNK_TOKENS}
        assert len(sched.finish_calls) == 1
        assert sched.finish_calls[0] == (
            {oversized_a.request_id, oversized_b.request_id},
            RequestStatus.FINISHED_ERROR,
        )
        assert sched.finish_calls_unresolved == []
        assert len(sched._pending_chunk_error_outputs) == 2
        errored_ids = {error_output.request_id for _, error_output in sched._pending_chunk_error_outputs}
        assert errored_ids == {oversized_a.request_id, oversized_b.request_id}

    @pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting", "running"])
    def test_nonzero_client_index_routing(self, queue_name):
        sched = _make_scheduler()
        oversized = _make_request("client-2-oversized", OVERSIZED_TOKENS)
        oversized.client_index = 2
        if queue_name == "running":
            _stage_running_chunk(sched, oversized)
        else:
            _stage_waiting_chunk(sched, oversized, queue_name)

        output = sched.schedule()

        # Finished IDs and the queued output must follow the request's own
        # client index, not a hardcoded one.
        assert sched.finished_req_ids_dict == {2: {oversized.request_id}}
        assert oversized.request_id not in sched.requests
        assert oversized not in getattr(sched, queue_name)
        assert oversized.request_id not in _ready_chunk_ids(sched)
        client_index, error_output = sched._pending_chunk_error_outputs[0]
        assert client_index == 2
        result = sched.update_from_output(output, _make_runner_output())
        assert oversized.request_id in result[2].finished_requests
        assert len(result[2].outputs) == 1
        assert result[2].outputs[0].finish_reason == FinishReason.ERROR
        assert sched._pending_chunk_error_outputs == []
        assert 0 not in result

        # Finishing a KV holder must remove its queue entry as well, so the
        # next zero-token step neither rejects nor emits the request again.
        next_output = sched.schedule()
        assert not next_output.num_scheduled_tokens
        result_again = sched.update_from_output(next_output, _make_runner_output())
        assert not result_again.get(2) or result_again[2].outputs == []
        assert len(sched.finish_calls) == 1

    @pytest.mark.parametrize("budget,chunk_tokens", [(1152, FIRST_CHUNK_TOKENS), (1000, FIRST_CHUNK_TOKENS)])
    def test_boundary_budgets_reject_never_slice(self, budget, chunk_tokens):
        sched = _make_scheduler(budget=budget)
        request = _make_request("boundary-1", chunk_tokens)
        _stage_waiting_chunk(sched, request)

        output = sched.schedule()

        # Never sliced to the budget remainder (1152 would look like exactly
        # 72 frames; 1000 is not even frame-aligned).
        assert output.num_scheduled_tokens == {}
        assert request.request_id not in sched.requests
        assert len(sched._pending_chunk_error_outputs) == 1

    def test_zero_token_step_emits_error_output(self):
        # Scope note: update_from_output() is invoked manually here, which
        # proves the scheduler emits the queued error when the step output is
        # processed -- it does not by itself prove the engine loop always
        # reaches this call (that is exercised by engine-level e2e runs).
        sched = _make_scheduler()
        oversized = _make_request("lone-oversized", OVERSIZED_TOKENS)
        _stage_waiting_chunk(sched, oversized)

        output = sched.schedule()
        assert output.num_scheduled_tokens == {}
        assert oversized.request_id in output.finished_req_ids

        result = sched.update_from_output(output, _make_runner_output())

        engine_outputs = result[0]
        assert oversized.request_id in engine_outputs.finished_requests
        assert len(engine_outputs.outputs) == 1
        terminal = engine_outputs.outputs[0]
        assert terminal.request_id == oversized.request_id
        assert terminal.new_token_ids == []
        assert "65552" in terminal.stop_reason
        # Queued errors are drained exactly once.
        assert sched._pending_chunk_error_outputs == []

    def test_error_emitted_exactly_once_across_two_schedules(self):
        # Scope note: both steps here are zero-token; this checks the
        # error-drain discipline of the queued-output list, not real
        # in-flight batch cleanup (the real finish path is covered by
        # test_omni_scheduler_finish_requests_purge).
        sched = _make_scheduler()
        oversized = _make_request("once-1", OVERSIZED_TOKENS)
        _stage_waiting_chunk(sched, oversized)

        first = sched.schedule()
        assert len(sched._pending_chunk_error_outputs) == 1

        # A second scheduling round must not re-emit or duplicate the error.
        second = sched.schedule()
        assert len(sched._pending_chunk_error_outputs) == 1
        assert second.num_scheduled_tokens == {}

        result = sched.update_from_output(second, _make_runner_output())
        assert len(result[0].outputs) == 1
        assert sched._pending_chunk_error_outputs == []
        result_again = sched.update_from_output(first, _make_runner_output())
        # The drained error is not re-emitted; an empty result may not even
        # carry an entry for the client.
        assert not result_again.get(0) or result_again[0].outputs == []


class TestNativeInFlightFence:
    @pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting", "running"])
    def test_oversized_chunk_waits_for_in_flight_execution_without_blocking_other_stream(self, queue_name):
        sched = _make_scheduler(budget=FOLLOWUP_TOKENS, enable_chunked_prefill=True)
        oversized = _make_request("in-flight-oversized", FOLLOWUP_TOKENS + 16)
        oversized.num_in_flight_tokens = FOLLOWUP_TOKENS
        oversized.additional_information = {"is_first_chunk": False}
        expected_codes = list(oversized.prompt_token_ids)
        ready = _make_request("other-stream", FOLLOWUP_TOKENS)
        for request in (oversized, ready):
            if queue_name == "running":
                _stage_running_chunk(sched, request)
            else:
                _stage_waiting_chunk(sched, request, queue_name)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {ready.request_id: FOLLOWUP_TOKENS}
        assert sched.requests[oversized.request_id] is oversized
        assert oversized in getattr(sched, queue_name)
        assert oversized.request_id in _ready_chunk_ids(sched)
        assert oversized.prompt_token_ids == expected_codes
        assert oversized.additional_information == {"is_first_chunk": False}
        assert oversized.num_in_flight_tokens == FOLLOWUP_TOKENS
        assert oversized.stop_reason is None
        assert sched.finish_calls == []
        assert sched._pending_chunk_error_outputs == []

        # Keep deferring while the previous execution owns the request.
        ready.num_computed_tokens = FOLLOWUP_TOKENS
        assert sched.schedule().num_scheduled_tokens == {}
        assert oversized.request_id in _ready_chunk_ids(sched)
        assert sched.finish_calls == []

        # Actual output retirement is covered by the real-cleanup regression;
        # here isolate admission after the native fence has cleared.
        oversized.num_in_flight_tokens = 0
        assert sched.schedule().num_scheduled_tokens == {}
        assert oversized.request_id not in sched.requests
        assert oversized.request_id not in _ready_chunk_ids(sched)
        assert sched.finish_calls == [({oversized.request_id}, RequestStatus.FINISHED_ERROR)]
        assert len(sched._pending_chunk_error_outputs) == 1

    @pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting", "running"])
    def test_in_flight_chunk_keeps_ready_without_blocking_other_stream(self, queue_name):
        sched = _make_scheduler(budget=FOLLOWUP_TOKENS, enable_chunked_prefill=True)
        in_flight = _make_request("in-flight", FOLLOWUP_TOKENS)
        in_flight.num_in_flight_tokens = FOLLOWUP_TOKENS
        ready = _make_request("other-stream", FOLLOWUP_TOKENS)
        for request in (in_flight, ready):
            if queue_name == "running":
                _stage_running_chunk(sched, request)
            else:
                _stage_waiting_chunk(sched, request, queue_name)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {ready.request_id: FOLLOWUP_TOKENS}
        assert in_flight.request_id in _ready_chunk_ids(sched)
        assert in_flight in getattr(sched, queue_name)
        assert len(in_flight.prompt_token_ids) == FOLLOWUP_TOKENS
        assert in_flight.num_computed_tokens == 0
        assert in_flight.num_in_flight_tokens == FOLLOWUP_TOKENS
        assert sched._pending_chunk_error_outputs == []

        # Once the outstanding batch retires, the deferred payload remains
        # available and is admitted in full, not lost or submitted twice.
        in_flight.num_in_flight_tokens = 0
        ready.num_computed_tokens = FOLLOWUP_TOKENS
        next_output = sched.schedule()
        assert next_output.num_scheduled_tokens == {in_flight.request_id: FOLLOWUP_TOKENS}
        assert in_flight.request_id not in _ready_chunk_ids(sched)


class TestNonChunkBehaviorUnchanged:
    @pytest.mark.parametrize("enable_chunked_prefill", [True, False])
    def test_sender_only_stage_waiting_still_clips(self, enable_chunked_prefill):
        # Narrow-vs-wide guard: for a plain waiting input with the switch
        # DISABLED, the wide version (atomic OR not enable_chunked_prefill)
        # would defer the request; the narrow version must keep the legacy
        # clip in BOTH switch states. This case is what distinguishes the
        # two designs, so it is asserted for both.
        sched = _make_scheduler(budget=128, enable_chunked_prefill=enable_chunked_prefill, receives_chunks=False)
        request = _make_request("plain-1", 400)
        sched.requests[request.request_id] = request
        sched.waiting.add_request(request)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {request.request_id: 128}

    def test_sender_only_stage_oversized_never_rejected(self):
        sched = _make_scheduler(budget=BUDGET, enable_chunked_prefill=True, receives_chunks=False)
        request = _make_request("plain-huge", OVERSIZED_TOKENS)
        sched.requests[request.request_id] = request
        sched.waiting.add_request(request)

        output = sched.schedule()

        assert sched._pending_chunk_error_outputs == []
        assert output.num_scheduled_tokens == {request.request_id: BUDGET}

    def test_plain_running_split_kept_when_chunked_prefill_enabled(self):
        sched = _make_scheduler(budget=128, enable_chunked_prefill=True, receives_chunks=False)
        request = _make_request("plain-run-1", FOLLOWUP_TOKENS)
        sched.requests[request.request_id] = request
        sched.running.append(request)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {request.request_id: 128}

    def test_plain_running_deferred_when_chunked_prefill_disabled(self):
        sched = _make_scheduler(budget=128, enable_chunked_prefill=False, receives_chunks=False)
        request = _make_request("plain-run-2", FOLLOWUP_TOKENS)
        sched.requests[request.request_id] = request
        sched.running.append(request)

        output = sched.schedule()

        assert output.num_scheduled_tokens == {}


def test_full_payload_code2wav_prompts_are_not_split_to_fill_batch_budget():
    """A codebook-major prompt must not be reshaped from arbitrary slices."""
    budget = 65_536
    prompt_tokens = 34_144
    sched = _make_scheduler(
        budget=budget,
        enable_chunked_prefill=False,
        receives_chunks=False,
    )
    sched.input_coordinator = OmniSchedulingCoordinator(stage_id=2, async_chunk=False)

    first = _make_request("code2wav-first", prompt_tokens)
    second = _make_request("code2wav-second", prompt_tokens)
    for request in (first, second):
        sched.requests[request.request_id] = request
        sched.waiting.add_request(request)
        sched.input_coordinator._full_payload_input_received.add(request.request_id)
        sched.input_coordinator.finished_requests.add(request.request_id)

    output = sched.schedule()

    assert output.num_scheduled_tokens == {first.request_id: prompt_tokens}
    assert second in sched.waiting
    assert second.num_computed_tokens == 0

    first.num_computed_tokens = prompt_tokens
    first.num_in_flight_tokens = 0
    next_output = sched.schedule()

    assert next_output.num_scheduled_tokens == {second.request_id: prompt_tokens}


@pytest.mark.parametrize("enable_chunked_prefill", [False, True])
def test_oversized_full_payload_does_not_block_exact_fit(mocker, enable_chunked_prefill):
    from vllm_omni.outputs import OmniConnectorOutput, SchedulingMetadataUpdate

    sched = _make_scheduler(enable_chunked_prefill=enable_chunked_prefill, receives_chunks=False)
    sched.input_coordinator = OmniSchedulingCoordinator(stage_id=2, async_chunk=False)
    oversized = _make_request("oversized", 1)
    healthy = _make_request("healthy", BUDGET)
    for request in (oversized, healthy):
        sched.requests[request.request_id] = request
        sched.waiting.add_request(request)

    # The runner reports the actual payload length after the placeholder was admitted.
    sched._latest_omni_connector_output = OmniConnectorOutput(
        stage_recv_req_ids={"oversized", "healthy"},
        request_metadata={"oversized": SchedulingMetadataUpdate(prompt_token_ids=(0,) * OVERSIZED_TOKENS)},
    )
    mocker.patch(
        "vllm_omni.core.sched.omni_generation_scheduler.VLLMScheduler.schedule",
        side_effect=AssertionError("Oversized full payload reached the base scheduler"),
    )

    output = sched.schedule()

    assert output.num_scheduled_tokens == {"healthy": BUDGET}
    assert oversized.status == RequestStatus.FINISHED_ERROR
    assert "oversized" not in sched.requests
    assert "oversized" not in sched.input_coordinator.finished_requests
    [(client, error)] = sched._pending_chunk_error_outputs
    assert client == oversized.client_index
    assert error.request_id == "oversized"
    assert error.finish_reason == FinishReason.ERROR
    assert "full payload" in error.stop_reason
    assert str(OVERSIZED_TOKENS) in error.stop_reason


def test_oversized_full_payload_waits_for_receipt_then_emits_one_error(mocker):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_omni.outputs import OmniConnectorOutput

    sched = _make_scheduler(receives_chunks=False)
    sched.input_coordinator = OmniSchedulingCoordinator(stage_id=2, async_chunk=False)
    request = _make_request("pending", OVERSIZED_TOKENS)
    sched.requests[request.request_id] = request
    sched.waiting.add_request(request)
    # The non-streaming fallback still runs on empty steps.
    mocker.patch(
        "vllm_omni.core.sched.omni_generation_scheduler.VLLMScheduler.schedule",
        side_effect=lambda *_: SchedulerOutput.make_empty(),
    )
    waiting = sched.schedule()
    assert [handle.request_id for handle in waiting.pending_input_registrations] == ["pending"]
    assert not sched._pending_chunk_error_outputs

    sched._latest_omni_connector_output = OmniConnectorOutput(stage_recv_req_ids={"pending"})
    result = sched.update_from_output(sched.schedule(), _make_runner_output())
    [error] = result[0].outputs
    assert error.request_id == "pending"
    assert error.finish_reason == FinishReason.ERROR
    again = sched.update_from_output(sched.schedule(), _make_runner_output())
    assert not again.get(0) or not again[0].outputs


def test_stage_zero_bookkeeping_coordinator_does_not_make_plain_prompt_atomic():
    sched = _make_scheduler(
        budget=128,
        enable_chunked_prefill=True,
        receives_chunks=False,
    )
    sched.input_coordinator = OmniSchedulingCoordinator(stage_id=0, async_chunk=True)
    request = _make_request("stage-zero", 400)
    sched.requests[request.request_id] = request
    sched.waiting.add_request(request)

    output = sched.schedule()

    assert output.num_scheduled_tokens == {request.request_id: 128}


@pytest.mark.parametrize("marker_only", [False, True])
def test_native_segment_boundary_keeps_session_for_second_segment(marker_only):
    sched = _make_scheduler()
    sched._pooling_output_decoder = None
    sched._pending_data_plane_terminal_req_ids = set()
    sched.kv_cache_manager.estimate_cached_tokens = lambda request: 0

    def free_request(request):
        sched.requests.pop(request.request_id, None)
        return None, None

    sched._free_request = free_request
    request = _make_request("two-segments", 0 if marker_only else 2)
    request.resumable = True
    _stage_waiting_chunk(sched, request)
    sched.input_coordinator.segment_finished_req_ids.add(request.request_id)
    first = sched.schedule()
    runner_output = _make_runner_output()
    runner_output.req_ids = [request.request_id]
    runner_output.num_nans_in_logits = {}
    request.num_computed_tokens = len(request.prompt_token_ids)
    sched.update_from_output(first, runner_output)
    assert request.resumable
    assert request.request_id in sched.requests
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    # A later payload replaces the parked segment's prompt and can execute.
    request.prompt_token_ids = [7, 8]
    request.num_computed_tokens = 0
    request.status = RequestStatus.WAITING
    sched.input_coordinator.segment_finished_req_ids.discard(request.request_id)
    sched.input_coordinator.finished_requests.add(request.request_id)
    sched.input_coordinator.input_terminal_req_ids.add(request.request_id)
    sched.waiting.add_request(request)
    _ready_chunk_ids(sched).add(request.request_id)
    second = sched.schedule()
    assert second.num_scheduled_tokens == {request.request_id: 2}
    request.num_computed_tokens = len(request.prompt_token_ids)
    sched.update_from_output(second, runner_output)
    assert not request.resumable
    assert request.request_id not in sched.requests


def test_pending_generation_holds_input_until_the_last_execution():
    scheduler = _make_scheduler()
    scheduler._supports_pending_generation = True
    scheduler._generation_pending_inputs = set()
    scheduler._retains_state_across_chunks = True
    scheduler.grammar_compile_error_reqs = {}
    scheduler.recompute_kv_load_failures = False
    scheduler._first_chunk_express = False
    scheduler._pooling_output_decoder = None
    scheduler.kv_cache_manager.estimate_cached_tokens = lambda request: 0
    request = _make_request("sentence", 1)
    _stage_waiting_chunk(scheduler, request)
    for pending in (True, False):
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"sentence": 1}
        request.num_computed_tokens = request.num_in_flight_tokens = 1
        in_flight_step = scheduler.schedule()
        assert not in_flight_step.num_scheduled_tokens
        assert not in_flight_step.pending_input_registrations
        output = _make_runner_output()
        output.req_ids = ["sentence"]
        output.sampled_token_ids = [[]]
        output.pending_generation_req_ids = {"sentence"} if pending else set()
        scheduler.update_from_output(step, output)
        assert request.num_computed_tokens == (0 if pending else 1)
        assert ("sentence" in _ready_chunk_ids(scheduler)) is pending
    idle_step = scheduler.schedule()
    assert not idle_step.num_scheduled_tokens
    [handle] = idle_step.pending_input_registrations
    assert handle.request_id == "sentence"
    assert not scheduler.input_coordinator.pending_chunk_registrations


def test_pending_generation_completion_preserves_next_chunk_and_clears_stale_hold():
    import queue
    import threading

    from vllm_omni.outputs import OmniConnectorOutput

    scheduler = _make_scheduler()
    scheduler._omni_connector_inbox_lock = threading.Lock()
    scheduler._omni_connector_output_inbox = queue.Queue()
    scheduler._supports_pending_generation = True
    scheduler._generation_pending_inputs = set()
    scheduler._retains_state_across_chunks = True
    scheduler.grammar_compile_error_reqs = {}
    scheduler.recompute_kv_load_failures = False
    scheduler._first_chunk_express = False
    scheduler._pooling_output_decoder = None
    scheduler.kv_cache_manager.estimate_cached_tokens = lambda request: 0

    request = _make_request("sentence", 1)
    _stage_waiting_chunk(scheduler, request)
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"sentence": 1}
    assert scheduler.input_coordinator.in_flight_pending_generation_req_ids == {"sentence"}
    assert "sentence" not in _ready_chunk_ids(scheduler)

    # Simulate async scheduling: the next chunk arrives while step 1 is still in flight.
    request.num_computed_tokens = request.num_in_flight_tokens = 1
    scheduler.enqueue_omni_connector_output(OmniConnectorOutput(chunk_ready_req_ids={"sentence"}))
    assert not scheduler.schedule().num_scheduled_tokens
    assert "sentence" in _ready_chunk_ids(scheduler)

    # Completing step 1 without pending generation must clear the in-flight hold
    # without clobbering the newly arrived chunk's readiness.
    output = _make_runner_output()
    output.req_ids = ["sentence"]
    output.sampled_token_ids = [[]]
    output.pending_generation_req_ids = set()
    scheduler.update_from_output(step, output)
    assert "sentence" not in scheduler.input_coordinator.in_flight_pending_generation_req_ids
    assert "sentence" in _ready_chunk_ids(scheduler)

    # Stale early-continue must still release the in-flight hold so the request
    # does not stay permanently runnable without a chunk.
    stale_req = _make_request("stale", 1)
    _stage_waiting_chunk(scheduler, stale_req)
    stale_step = scheduler.schedule()
    assert stale_step.num_scheduled_tokens == {"stale": 1}
    assert "stale" in scheduler.input_coordinator.in_flight_pending_generation_req_ids
    stale_req.num_computed_tokens = stale_req.num_in_flight_tokens = 1
    stale_req.num_stale_output_tokens = 1
    stale_output = _make_runner_output()
    stale_output.req_ids = ["stale"]
    stale_output.sampled_token_ids = [[]]
    scheduler.update_from_output(stale_step, stale_output)
    assert "stale" not in scheduler.input_coordinator.in_flight_pending_generation_req_ids
    next_step = scheduler.schedule()
    assert not next_step.num_scheduled_tokens
    assert any(h.request_id == "stale" for h in next_step.pending_input_registrations)
    assert not scheduler.input_coordinator.pending_chunk_registrations


def test_pending_generation_stateless_chunks_keep_running_slot_and_do_not_oversubscribe():
    """supports_pending_generation=True with retains_state_across_chunks=False (e.g. Ming3 Talker)."""
    scheduler = _make_scheduler()
    scheduler._supports_pending_generation = True
    scheduler._generation_pending_inputs = set()
    scheduler._retains_state_across_chunks = False
    scheduler.max_num_running_reqs = 1
    scheduler.max_num_active_reqs = 1
    scheduler.grammar_compile_error_reqs = {}
    scheduler.recompute_kv_load_failures = False
    scheduler._first_chunk_express = False
    scheduler._pooling_output_decoder = None
    scheduler.kv_cache_manager.estimate_cached_tokens = lambda request: 0

    first = _make_request("r0", 1)
    second = _make_request("r1", 1)
    _stage_waiting_chunk(scheduler, first)
    _stage_waiting_chunk(scheduler, second)

    # Step 1 admits r0 into the single runner slot.
    step1 = scheduler.schedule()
    assert step1.num_scheduled_tokens == {"r0": 1}
    assert [req.req_id for req in step1.scheduled_new_reqs] == ["r0"]
    assert scheduler.running == [first]

    # While step 1 is still in flight (async scheduling), r0 may retain its slot via
    # keep=pending, so r1 must not oversubscribe the single active slot.
    first.num_computed_tokens = first.num_in_flight_tokens = 1
    assert not scheduler.schedule().num_scheduled_tokens

    # Step 1 retires with r0 still pending: r0 keeps its running slot across sub-steps
    # and runs via scheduled_cached_reqs without admitting r1 ahead of it.
    out1 = _make_runner_output()
    out1.req_ids = ["r0"]
    out1.sampled_token_ids = [[]]
    out1.pending_generation_req_ids = {"r0"}
    scheduler.update_from_output(step1, out1)
    assert "r0" in scheduler._generation_pending_inputs

    step2 = scheduler.schedule()
    assert step2.num_scheduled_tokens == {"r0": 1}
    assert step2.scheduled_new_reqs == []
    assert step2.scheduled_cached_reqs.req_ids == ["r0"]
    assert scheduler.running == [first]
    assert list(scheduler.waiting) == [second]

    # Once r0 finishes its pending chunk, its slot is released and r1 can enter.
    first.num_computed_tokens = first.num_in_flight_tokens = 1
    out2 = _make_runner_output()
    out2.req_ids = ["r0"]
    out2.sampled_token_ids = [[]]
    out2.pending_generation_req_ids = set()
    scheduler.update_from_output(step2, out2)
    assert "r0" not in scheduler._generation_pending_inputs

    step3 = scheduler.schedule()
    assert step3.num_scheduled_tokens == {"r1": 1}
    assert [req.req_id for req in step3.scheduled_new_reqs] == ["r1"]
    assert any(h.request_id == "r0" for h in step3.pending_input_registrations)
    assert not scheduler.input_coordinator.pending_chunk_registrations
