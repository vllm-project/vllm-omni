# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Capacity guard on the Talker K-step draft drop (PR #7929 review).

A busy stream keeps a request queued on most steps. Treating "something is
waiting" as "a prefill row joins this step" cleared the Talker's continuation
drafts on nearly every decode step, so a large share of steps ran the
single-frame path. vLLM only admits a waiting request while
``len(running) + num_waiting_for_streaming_input < max_num_running_reqs``
(vllm v1/core/sched/scheduler.py:864), so a full running batch admits
nothing and its uniform decode spans may keep the drafts.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TypedDict

import pytest
import torch
from vllm.config import CacheConfig, SchedulerConfig, SpeculativeConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.distributed.omni_connectors.adapter import construct_next_stage_streaming_input_prompt
from vllm_omni.request import OmniStreamingUpdate

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _req(spec_token_ids: list[int], *, num_computed_tokens: int = 100, num_tokens: int = 101) -> SimpleNamespace:
    return SimpleNamespace(
        spec_token_ids=list(spec_token_ids),
        num_computed_tokens=num_computed_tokens,
        num_tokens=num_tokens,
        prompt_token_ids=[0] * 50,
    )


def _sched(*, running: list, waiting: list, max_num_running_reqs: int | None, num_spec_tokens: int = 7):
    sched = SimpleNamespace(
        _talker_kstep_armed=lambda: True,
        num_spec_tokens=num_spec_tokens,
        max_model_len=4096,
        num_waiting_for_streaming_input=0,
        running=running,
        waiting=waiting,
    )
    if max_num_running_reqs is not None:
        sched.max_num_running_reqs = max_num_running_reqs
    sched._talker_waiting_prefill_may_run = lambda: OmniARScheduler._talker_waiting_prefill_may_run(sched)
    return sched


def test_waiting_admitted_drops_the_drafts():
    """Capacity available: the waiting prefill joins the step, spans would be
    uneven, so the K-step drafts must be dropped."""
    running = [_req([1, 2, 3, 4, 5, 6, 7]), _req([1, 2, 3, 4, 5, 6, 7])]
    sched = _sched(running=running, waiting=[object()], max_num_running_reqs=8)
    assert sched._talker_waiting_prefill_may_run() is True
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [] for req in running)


def test_full_running_batch_keeps_the_drafts():
    """Capacity full: nothing new is admitted, the step is a pure decode batch
    with uniform spans, and the K-step drafts survive."""
    running = [_req([1, 2, 3, 4, 5, 6, 7]) for _ in range(4)]
    sched = _sched(running=running, waiting=[object()], max_num_running_reqs=4)
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [1, 2, 3, 4, 5, 6, 7] for req in running)


def test_waiting_for_streaming_input_counts_towards_capacity():
    """vLLM counts the streaming-waiting requests in the same guard, so they
    can fill the batch on their own."""
    running = [_req([1, 2, 3]) for _ in range(3)]
    sched = _sched(running=running, waiting=[object()], max_num_running_reqs=4)
    sched.num_waiting_for_streaming_input = 1
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [1, 2, 3] for req in running)


def test_no_waiting_keeps_the_drafts():
    running = [_req([1, 2, 3, 4, 5, 6, 7])]
    sched = _sched(running=running, waiting=[], max_num_running_reqs=8)
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == [1, 2, 3, 4, 5, 6, 7]


def test_chunked_prefill_row_in_running_still_drops_the_drafts():
    """A running request that is still consuming its prompt (a streaming or
    chunked input) puts a foreign row width in the batch regardless of the
    waiting queue, so the drafts go."""
    running = [
        _req([1, 2, 3, 4, 5, 6, 7]),
        _req([1, 2, 3, 4, 5, 6, 7], num_computed_tokens=10, num_tokens=60),
    ]
    sched = _sched(running=running, waiting=[], max_num_running_reqs=8)
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [] for req in running)


def test_unknown_capacity_keeps_the_pre_drop_behaviour():
    """No capacity information: assume the waiting request joins, which is
    the direction that cannot feed the runner a mixed span."""
    running = [_req([1, 2, 3, 4, 5, 6, 7])]
    sched = _sched(running=running, waiting=[object()], max_num_running_reqs=None)
    assert sched._talker_waiting_prefill_may_run() is True
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == []


def _dynamic_sched(*, device="cuda", eager=True):
    sched = _sched(running=[], waiting=[], max_num_running_reqs=16)
    sched.num_spec_tokens = 7
    from vllm.config import SpeculativeConfig
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

    config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=7,
        prompt_lookup_min=1,
        prompt_lookup_max=1,
        num_speculative_tokens_per_batch_size=[[1, 1, 7], [2, 2, 3], [3, 16, 0]],
    )
    sched.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
        config.num_speculative_tokens_per_batch_size, 16, config.num_speculative_tokens
    )
    sched.vllm_config = SimpleNamespace(
        device_config=SimpleNamespace(device_type=device),
        model_config=SimpleNamespace(enforce_eager=eager),
    )
    return sched


def _booked_output(widths):
    return SimpleNamespace(
        num_scheduled_tokens={rid: n + 1 for rid, n in enumerate(widths)},
        scheduled_spec_decode_tokens={rid: list(range(n)) for rid, n in enumerate(widths)},
        total_num_scheduled_tokens=sum(n + 1 for n in widths),
        num_spec_tokens_to_schedule=7,
    )


def test_dynamic_cuda_trims_current_step_not_only_next_proposal():
    sched = _dynamic_sched()
    output = _booked_output([7, 7])
    OmniARScheduler._enforce_kstep_span_uniformity(sched, output)
    assert output.num_scheduled_tokens == {0: 4, 1: 4}
    assert output.scheduled_spec_decode_tokens == {0: [0, 1, 2], 1: [0, 1, 2]}
    assert output.total_num_scheduled_tokens == 8
    assert output.num_spec_tokens_to_schedule == 3
    # The schedule() backstop must not change the already-booked output.
    OmniARScheduler._enforce_kstep_span_uniformity(sched, output)
    assert output.total_num_scheduled_tokens == 8


def test_dynamic_cuda_can_return_to_full_k_on_next_step():
    sched = _dynamic_sched()
    short = _booked_output([7, 7])
    OmniARScheduler._enforce_kstep_span_uniformity(sched, short)
    full = _booked_output([7])
    OmniARScheduler._enforce_kstep_span_uniformity(sched, full)
    assert full.num_scheduled_tokens == {0: 8}
    assert full.num_spec_tokens_to_schedule == 7


def test_dynamic_cuda_zero_drafts_books_single_frames():
    output = _booked_output([7, 7, 7])
    OmniARScheduler._enforce_kstep_span_uniformity(_dynamic_sched(), output)
    assert output.num_scheduled_tokens == {0: 1, 1: 1, 2: 1}
    assert output.scheduled_spec_decode_tokens == {}
    assert output.total_num_scheduled_tokens == 3
    assert output.num_spec_tokens_to_schedule == 0


def test_dynamic_cuda_insufficient_budget_keeps_single_frame_fallback():
    output = _booked_output([7, 2])
    OmniARScheduler._enforce_kstep_span_uniformity(_dynamic_sched(), output)
    assert output.num_scheduled_tokens == {0: 1, 1: 1}
    assert output.scheduled_spec_decode_tokens == {}


def test_dynamic_cuda_does_not_trim_prefill_rows():
    output = _booked_output([7])
    output.num_scheduled_tokens[1] = 20
    output.total_num_scheduled_tokens += 20
    OmniARScheduler._enforce_kstep_span_uniformity(_dynamic_sched(), output)
    assert output.num_scheduled_tokens == {0: 1, 1: 20}
    assert output.total_num_scheduled_tokens == 21


def test_dynamic_lookup_does_not_enable_narrow_static_graph_or_npu():
    for device, eager in [("cuda", False), ("npu", True)]:
        output = _booked_output([7, 7])
        OmniARScheduler._enforce_kstep_span_uniformity(_dynamic_sched(device=device, eager=eager), output)
        assert output.num_scheduled_tokens == {0: 8, 1: 8}
        assert output.num_spec_tokens_to_schedule == 7


def test_dynamic_width_is_booked_by_real_upstream_accounting():
    @dataclass(eq=False)
    class RequestState:
        num_computed_tokens: int
        num_in_flight_tokens: int
        num_tokens: int
        num_output_placeholders: int
        use_structured_output: bool
        # The pinned schedule() body frees consumed encoder inputs at
        # schedule time and reads this attribute on every request; a text-only
        # Talker session carries the disabled default.
        has_encoder_inputs: bool = False

    sched = object.__new__(OmniARScheduler)
    fixture = _dynamic_sched()
    sched.vllm_config = fixture.vllm_config
    sched.dynamic_sd_lookup = fixture.dynamic_sd_lookup
    sched.num_spec_tokens = fixture.num_spec_tokens
    sched._talker_kstep_armed = lambda: True
    sched.defer_block_free = False
    sched._inflight_prefills = set()
    sched.requests = {
        rid: RequestState(
            num_computed_tokens=100,
            num_in_flight_tokens=0,
            num_tokens=101,
            num_output_placeholders=0,
            use_structured_output=False,
        )
        for rid in range(2)
    }
    output = _booked_output([7, 7])
    output.has_structured_output_requests = False
    sched._update_after_schedule(output)
    assert [r.num_computed_tokens for r in sched.requests.values()] == [104, 104]
    assert [r.num_in_flight_tokens for r in sched.requests.values()] == [4, 4]
    assert output.total_num_scheduled_tokens == 8


def test_draftless_mixed_batch_keeps_prefill_span():
    sched = _sched(running=[], waiting=[], max_num_running_reqs=4)
    output = _booked_output([7, 0])
    output.scheduled_spec_decode_tokens.clear()
    OmniARScheduler._enforce_kstep_span_uniformity(sched, output)
    assert output.num_scheduled_tokens == {0: 8, 1: 1}
    assert output.total_num_scheduled_tokens == 9


@pytest.mark.parametrize("with_decode_peer", [False, True])
def test_resumed_single_token_condition_is_not_booked_as_kstep_decode(with_decode_peer):
    """A Venus audio-bos flush has one new prompt row, not sixteen codec rows."""

    @dataclass(eq=False)
    class RequestState:
        num_computed_tokens: int
        num_in_flight_tokens: int
        num_tokens: int
        prompt_token_ids: list[int]
        num_output_placeholders: int
        use_structured_output: bool
        # Read on every scheduled request by the pinned _update_after_schedule;
        # Request derives it from mm_features, empty for these text-only rows.
        has_encoder_inputs: bool = False

    sched = object.__new__(OmniARScheduler)
    sched._talker_kstep_armed = lambda: True
    sched.num_spec_tokens = 15
    sched.defer_block_free = False
    sched._inflight_prefills = set()
    sched.requests = {
        0: RequestState(
            num_computed_tokens=146,
            num_in_flight_tokens=0,
            num_tokens=147,
            prompt_token_ids=[0] * 147,
            num_output_placeholders=0,
            use_structured_output=False,
        )
    }
    if with_decode_peer:
        sched.requests[1] = RequestState(
            num_computed_tokens=100,
            num_in_flight_tokens=0,
            num_tokens=101,
            prompt_token_ids=[0] * 50,
            num_output_placeholders=0,
            use_structured_output=False,
        )
    output = _booked_output([15] * len(sched.requests))
    output.has_structured_output_requests = False
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == dict.fromkeys(sched.requests, 1)
    assert output.scheduled_spec_decode_tokens == {}
    assert sched.requests[0].num_computed_tokens == 147
    assert all(r.num_in_flight_tokens == 1 for r in sched.requests.values())
    # The schedule() backstop sees already-advanced counts and stays idempotent.
    sched._enforce_kstep_span_uniformity(output)
    assert output.total_num_scheduled_tokens == len(sched.requests)
    # The next codec decode can still use the configured K-step width.
    for request in sched.requests.values():
        request.num_tokens = request.num_computed_tokens + 1
        request.num_in_flight_tokens = 0
    decode = _booked_output([15] * len(sched.requests))
    decode.has_structured_output_requests = False
    sched._update_after_schedule(decode)
    assert decode.num_scheduled_tokens == dict.fromkeys(sched.requests, 16)
    assert sched.requests[0].num_computed_tokens == 163


def test_generation_scheduler_folds_drafts_before_booking(monkeypatch):
    from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler, VLLMScheduler

    sched = OmniGenerationScheduler.__new__(OmniGenerationScheduler)
    sched._talker_kstep_armed = lambda: True
    sched.num_spec_tokens = 7
    output = _booked_output([7, 0])
    del output.scheduled_spec_decode_tokens[1]
    output.num_scheduled_tokens[1] = 5
    booked = []
    monkeypatch.setattr(
        VLLMScheduler, "_update_after_schedule", lambda self, step: booked.append(step.total_num_scheduled_tokens)
    )
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == {0: 1, 1: 5}
    assert output.scheduled_spec_decode_tokens == {}
    assert booked == [6]


def test_kv_holding_parked_keeps_drafts_resumed_drops_drafts():
    from vllm.v1.request import RequestStatus

    parked = SimpleNamespace(
        request_id="parked-1",
        status=RequestStatus.WAITING_FOR_STREAMING_REQ,
        num_computed_tokens=100,
        num_prompt_tokens=100,
        num_tokens=100,
    )
    resumed_extend = SimpleNamespace(
        request_id="resumed-extend",
        status=RequestStatus.WAITING,
        num_computed_tokens=100,
        num_prompt_tokens=125,
        num_tokens=125,
    )
    resumed_one_token_prompt = SimpleNamespace(
        request_id="resumed-bos",
        status=RequestStatus.WAITING,
        num_computed_tokens=100,
        num_prompt_tokens=101,
        num_tokens=101,
    )
    pure_decode_reentry = SimpleNamespace(
        request_id="decode-reentry",
        status=RequestStatus.WAITING,
        num_computed_tokens=100,
        num_prompt_tokens=50,
        num_tokens=101,
    )

    running = [_req([1, 2, 3, 4, 5, 6, 7])]
    sched = _sched(running=running, waiting=[], max_num_running_reqs=8)
    sched.kv_holding_waiting = [parked]
    sched.num_waiting_for_streaming_input = 1
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == [1, 2, 3, 4, 5, 6, 7]

    sched.kv_holding_waiting = [parked, pure_decode_reentry]
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == [1, 2, 3, 4, 5, 6, 7]

    sched.kv_holding_waiting = [parked, resumed_one_token_prompt]
    assert sched._talker_waiting_prefill_may_run() is True
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == []

    running[0].spec_token_ids = [1, 2, 3, 4, 5, 6, 7]
    sched.kv_holding_waiting = [parked, resumed_extend]
    assert sched._talker_waiting_prefill_may_run() is True
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == []


def test_blocked_kv_holders_keep_drafts_and_backstop_catches_midstep_promotion():
    from vllm.v1.request import RequestStatus

    blocked_kv = SimpleNamespace(
        request_id="remote-kv",
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
        num_computed_tokens=0,
        num_prompt_tokens=32,
        num_tokens=32,
    )
    blocked_grammar = SimpleNamespace(
        request_id="grammar",
        status=RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
        num_computed_tokens=0,
        num_prompt_tokens=32,
        num_tokens=32,
    )
    running = [_req([1, 2, 3, 4, 5, 6, 7])]
    sched = _sched(running=running, waiting=[], max_num_running_reqs=8)
    sched.kv_holding_waiting = [blocked_kv, blocked_grammar]
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == [1, 2, 3, 4, 5, 6, 7]

    sched_full = object.__new__(OmniARScheduler)
    sched_full._talker_kstep_armed = lambda: True
    sched_full.num_spec_tokens = 7
    sched_full.requests = {}
    output = _booked_output([7, 0])
    del output.scheduled_spec_decode_tokens[1]
    output.num_scheduled_tokens[1] = 32
    sched_full._enforce_kstep_span_uniformity(output)
    assert output.num_scheduled_tokens == {0: 1, 1: 32}
    assert output.scheduled_spec_decode_tokens == {}
    assert output.total_num_scheduled_tokens == 33


def test_active_req_cap_lower_than_running_cap_keeps_drafts():
    from vllm.v1.request import RequestStatus

    running = [_req([1, 2, 3, 4, 5, 6, 7]) for _ in range(7)]
    resumed = SimpleNamespace(
        request_id="resumed",
        status=RequestStatus.WAITING,
        num_computed_tokens=50,
        num_prompt_tokens=75,
        num_tokens=75,
    )
    sched = _sched(running=running, waiting=[], max_num_running_reqs=64)
    sched.max_num_active_reqs = 8
    sched.num_waiting_for_streaming_input = 1
    sched.kv_holding_waiting = [resumed]
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [1, 2, 3, 4, 5, 6, 7] for req in running)

    sched.num_waiting_for_streaming_input = 0
    assert sched._talker_waiting_prefill_may_run() is True
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [] for req in running)


@pytest.mark.parametrize("policy_name", ["FCFS", "PRIORITY"])
def test_finish_streaming_session_update_flips_kv_holder_to_runnable(policy_name):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
    from vllm.v1.request import RequestStatus

    policy = getattr(SchedulingPolicy, policy_name)
    sched = object.__new__(OmniARScheduler)
    sched._talker_kstep_armed = lambda: True
    sched.num_spec_tokens = 24
    sched.max_model_len = 4096
    sched.max_num_active_reqs = 8
    sched.max_num_running_reqs = 8
    sched.collect_stats = False
    sched.waiting = create_request_queue(policy)
    sched.kv_holding_waiting = create_request_queue(policy)
    sched.deferred_waiting = set()
    sched.num_waiting_for_streaming_input = 1
    sched._enqueue_waiting_request = lambda req: sched.kv_holding_waiting.add_request(req)

    active = _req([1] * 24)
    sched.running = [active]

    class _StreamingSession:
        def __init__(self):
            self.request_id = "session-1"
            self.status = RequestStatus.WAITING_FOR_STREAMING_REQ
            self.priority = 0
            self.arrival_time = 1.0
            self.resumable = True
            self.num_computed_tokens = 100
            self.num_prompt_tokens = 100
            self.prompt_token_ids = [0] * 100
            self.num_tokens = 100
            self.additional_information = None
            self.model_intermediate_buffer = None
            self.sampling_params = None

        def __lt__(self, other):
            return (self.priority, self.arrival_time) < (other.priority, other.arrival_time)

    session = _StreamingSession()
    sched.kv_holding_waiting.add_request(session)

    assert sched._talker_waiting_prefill_may_run() is False
    sched._drop_talker_drafts_if_prefill_pending()
    assert len(active.spec_token_ids) == 24

    session.prompt_token_ids = [0] * 120
    session.num_prompt_tokens = 120
    session.num_tokens = 120
    update = SimpleNamespace(
        additional_information={"segment": 2},
        model_intermediate_buffer=None,
        arrival_time=25.5,
        sampling_params=SimpleNamespace(seed=None),
    )
    sched._finish_streaming_session_update(session, update)
    assert session.status == RequestStatus.WAITING
    assert session.arrival_time == 25.5
    assert sched.num_waiting_for_streaming_input == 0
    assert session in sched.kv_holding_waiting

    assert sched._talker_waiting_prefill_may_run() is True
    sched._drop_talker_drafts_if_prefill_pending()
    assert active.spec_token_ids == []


def test_schedule_admits_resumed_kv_holder_and_respects_seeded_isolation(monkeypatch):
    from vllm.v1.request import RequestStatus

    import vllm_omni.core.sched.omni_ar_scheduler as ar_sched_mod
    from tests.core.sched.test_seeded_isolation_admission import _make_scheduler, _StubRequest

    class _Admission(TypedDict):
        admitted: list[str]
        limit: int | None

    def _run_accurate_schedule(scheduler) -> _Admission:
        seen: _Admission = {"admitted": [], "limit": None}

        def upstream_schedule(_self, _throttle_prefills: bool = False):
            seen["limit"] = scheduler.max_num_active_reqs
            skipped_kv = []
            while len(scheduler.running) + scheduler.num_waiting_for_streaming_input < scheduler.max_num_active_reqs:
                if scheduler.kv_holding_waiting:
                    req = scheduler.kv_holding_waiting.pop_request()
                    if req.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                        skipped_kv.append(req)
                        continue
                    scheduler.running.append(req)
                    seen["admitted"].append(req.request_id)
                elif scheduler.waiting:
                    req = scheduler.waiting.pop_request()
                    scheduler.running.append(req)
                    seen["admitted"].append(req.request_id)
                else:
                    break
            if skipped_kv:
                scheduler.kv_holding_waiting.prepend_requests(skipped_kv)
            return seen

        monkeypatch.setattr(ar_sched_mod.VLLMScheduler, "schedule", upstream_schedule)
        OmniARScheduler.schedule(scheduler)
        return seen

    parked = _StubRequest("parked", status=RequestStatus.WAITING_FOR_STREAMING_REQ, num_computed_tokens=100)
    parked.num_prompt_tokens = 100
    parked.num_tokens = 100
    resumed = _StubRequest("resumed", status=RequestStatus.WAITING, num_computed_tokens=100)
    resumed.num_prompt_tokens = 125
    resumed.num_tokens = 125
    scheduler = _make_scheduler(parked=1, waiting=[], kv_holding=[parked, resumed])
    del scheduler._drop_talker_drafts_if_prefill_pending
    scheduler.num_spec_tokens = 24
    scheduler.max_model_len = 4096
    scheduler._talker_kstep_armed = lambda: True
    active = _req([1] * 24)
    active.request_id = "active"
    active.sampling_params = SimpleNamespace(seed=None, extra_args=None)
    scheduler.running = [active]
    scheduler.requests[active.request_id] = active

    seen = _run_accurate_schedule(scheduler)
    assert seen["admitted"] == ["resumed"]
    assert active.spec_token_ids == []

    seeded_holder = _StubRequest("seeded-kv", seed=42, status=RequestStatus.WAITING, num_computed_tokens=100)
    seeded_holder.num_prompt_tokens = 125
    seeded_holder.num_tokens = 125
    scheduler2 = _make_scheduler(parked=0, waiting=[], kv_holding=[seeded_holder])
    del scheduler2._drop_talker_drafts_if_prefill_pending
    scheduler2.num_spec_tokens = 24
    scheduler2.max_model_len = 4096
    scheduler2._talker_kstep_armed = lambda: True
    active2 = _req([1] * 24)
    active2.request_id = "active-unseeded"
    active2.sampling_params = SimpleNamespace(seed=None, extra_args=None)
    scheduler2.running = [active2]
    scheduler2.requests[active2.request_id] = active2

    seen2 = _run_accurate_schedule(scheduler2)
    assert seen2["admitted"] == []
    assert len(active2.spec_token_ids) == 24

    resumed3 = _StubRequest("resumed-capped", status=RequestStatus.WAITING, num_computed_tokens=100)
    resumed3.num_prompt_tokens = 125
    resumed3.num_tokens = 125
    scheduler3 = _make_scheduler(parked=0, waiting=[], kv_holding=[resumed3], reserved_slots=7)
    del scheduler3._drop_talker_drafts_if_prefill_pending
    scheduler3.num_spec_tokens = 24
    scheduler3.max_model_len = 4096
    scheduler3._talker_kstep_armed = lambda: True
    active3 = _req([1] * 24)
    active3.request_id = "active-capped"
    active3.sampling_params = SimpleNamespace(seed=None, extra_args=None)
    scheduler3.running = [active3]
    scheduler3.requests[active3.request_id] = active3

    seen3 = _run_accurate_schedule(scheduler3)
    assert seen3["limit"] == 1
    assert seen3["admitted"] == []
    assert len(active3.spec_token_ids) == 24


@pytest.mark.parametrize("resumed_extend_len", [1, 25])
def test_k25_booking_with_resumed_kv_holder_has_uniform_spans(resumed_extend_len):
    @dataclass(eq=False)
    class RequestState:
        num_computed_tokens: int
        num_in_flight_tokens: int
        num_tokens: int
        prompt_token_ids: list[int]
        num_output_placeholders: int
        use_structured_output: bool
        has_encoder_inputs: bool = False

    sched = object.__new__(OmniARScheduler)
    sched._talker_kstep_armed = lambda: True
    sched.num_spec_tokens = 24
    sched.defer_block_free = False
    sched._inflight_prefills = set()
    sched.requests = {
        0: RequestState(
            num_computed_tokens=100,
            num_in_flight_tokens=0,
            num_tokens=100 + resumed_extend_len,
            prompt_token_ids=[0] * (100 + resumed_extend_len),
            num_output_placeholders=0,
            use_structured_output=False,
        ),
        1: RequestState(
            num_computed_tokens=100,
            num_in_flight_tokens=0,
            num_tokens=101,
            prompt_token_ids=[0] * 50,
            num_output_placeholders=0,
            use_structured_output=False,
        ),
    }
    output = SimpleNamespace(
        num_scheduled_tokens={0: resumed_extend_len, 1: 1},
        scheduled_spec_decode_tokens={},
        total_num_scheduled_tokens=resumed_extend_len + 1,
        num_spec_tokens_to_schedule=24,
        has_structured_output_requests=False,
    )
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == {0: resumed_extend_len, 1: 1}
    assert output.scheduled_spec_decode_tokens == {}
    assert output.total_num_scheduled_tokens == resumed_extend_len + 1
    assert sched.requests[0].num_computed_tokens == 100 + resumed_extend_len
    assert sched.requests[1].num_computed_tokens == 101
    assert sched.requests[0].num_in_flight_tokens == resumed_extend_len
    assert sched.requests[1].num_in_flight_tokens == 1

    for req in sched.requests.values():
        req.num_tokens = req.num_computed_tokens + 1
        req.num_in_flight_tokens = 0
    decode = _booked_output([24, 24])
    decode.num_spec_tokens_to_schedule = 24
    decode.has_structured_output_requests = False
    sched._update_after_schedule(decode)
    assert decode.num_scheduled_tokens == {0: 25, 1: 25}
    assert decode.total_num_scheduled_tokens == 50
    assert sched.requests[0].num_computed_tokens == 100 + resumed_extend_len + 25
    assert sched.requests[1].num_computed_tokens == 126


def test_near_context_limit_decode_reentry_in_kv_holding_drops_drafts():
    from vllm.v1.request import RequestStatus

    running = [_req([1] * 24)]
    sched = _sched(running=running, waiting=[], max_num_running_reqs=8, num_spec_tokens=24)
    sched.max_model_len = 4096
    near_cap_decode = SimpleNamespace(
        request_id="near-cap-decode",
        status=RequestStatus.WAITING,
        num_computed_tokens=4080,
        num_prompt_tokens=50,
        num_tokens=4081,
    )
    sched.kv_holding_waiting = [near_cap_decode]
    assert sched._talker_waiting_prefill_may_run() is True
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == []

    running[0].spec_token_ids = [1] * 24
    near_cap_decode.num_computed_tokens = 4000
    near_cap_decode.num_tokens = 4001
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert len(running[0].spec_token_ids) == 24


def test_one_token_prompt_extend_padded_by_upstream_is_folded_by_backstop():
    @dataclass(eq=False)
    class RequestState:
        num_computed_tokens: int
        num_in_flight_tokens: int
        num_tokens: int
        prompt_token_ids: list[int]
        num_output_placeholders: int
        use_structured_output: bool
        has_encoder_inputs: bool = False

    sched = object.__new__(OmniARScheduler)
    sched._talker_kstep_armed = lambda: True
    sched.num_spec_tokens = 24
    sched.defer_block_free = False
    sched._inflight_prefills = set()
    sched.requests = {
        0: RequestState(
            num_computed_tokens=100,
            num_in_flight_tokens=0,
            num_tokens=101,
            prompt_token_ids=[0] * 101,
            num_output_placeholders=0,
            use_structured_output=False,
        ),
        1: RequestState(
            num_computed_tokens=100,
            num_in_flight_tokens=0,
            num_tokens=101,
            prompt_token_ids=[0] * 50,
            num_output_placeholders=0,
            use_structured_output=False,
        ),
    }
    output = _booked_output([24, 24])
    output.num_spec_tokens_to_schedule = 24
    output.has_structured_output_requests = False
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == {0: 1, 1: 1}
    assert output.scheduled_spec_decode_tokens == {}
    assert output.total_num_scheduled_tokens == 2
    assert sched.requests[0].num_computed_tokens == 101
    assert sched.requests[1].num_computed_tokens == 101


def _real_kstep_scheduler(mocker, *, max_num_seqs: int = 4, num_spec_tokens: int = 7) -> OmniARScheduler:
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=256,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        recompute_preemption="allow",
        model_stage="tts",
        use_v2_model_runner=False,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=256,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=256,
        is_encoder_decoder=False,
        policy="fcfs",
    )
    config.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=num_spec_tokens,
        prompt_lookup_min=1,
        prompt_lookup_max=1,
    )
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = 32
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    kv_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                dict.fromkeys(["layer"], layer.spec),
                layer.manager_config,
                layer.spec.block_size,
                layer.spec.dcp_sharded,
            )
        ],
    )
    return OmniARScheduler(config, kv_config, mocker.Mock(spec=StructuredOutputManager), 16)


def _model_runner_output(req_ids: list[str], tokens_per_req: list[list[int]]) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=list(req_ids),
        sampled_token_ids=[list(toks) for toks in tokens_per_req],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_real_upstream_schedule_kv_holding_admission_prevents_nonuniform_booking(mocker):
    sched = _real_kstep_scheduler(mocker, max_num_seqs=4, num_spec_tokens=7)
    assert sched._talker_kstep_armed() is True
    assert sched.num_spec_tokens == 7

    active = Request("req-active", list(range(16)), SamplingParams(max_tokens=64), None)
    resumed = Request("req-resumed", list(range(16)), SamplingParams(max_tokens=64), None)
    sched.add_request(active)
    sched.add_request(resumed)

    prefill = sched.schedule()
    assert prefill.num_scheduled_tokens == {"req-active": 16, "req-resumed": 16}
    sched.update_from_output(prefill, _model_runner_output(["req-active", "req-resumed"], [[0], [0]]))
    assert active.status == RequestStatus.RUNNING
    assert resumed.status == RequestStatus.RUNNING

    sched.running.remove(resumed)
    resumed.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.kv_holding_waiting.add_request(resumed)
    sched.num_waiting_for_streaming_input = 1
    assert not sched.waiting

    active.spec_token_ids = [0] * 7
    parked_step = sched.schedule()
    assert parked_step.num_scheduled_tokens == {"req-active": 8}
    assert parked_step.scheduled_spec_decode_tokens == {"req-active": [0] * 7}
    assert resumed in sched.kv_holding_waiting
    sched.update_from_output(parked_step, _model_runner_output(["req-active"], [[0] * 8]))

    construct_next_stage_streaming_input_prompt({"meta": {"next_stage_prompt_len": 20}}, resumed)
    assert resumed.num_tokens - resumed.num_computed_tokens == 20
    update = OmniStreamingUpdate(
        mm_features=None,
        prompt_token_ids=[0] * 20,
        max_tokens=64,
        arrival_time=resumed.arrival_time + 1.0,
        sampling_params=resumed.sampling_params,
    )
    sched._finish_streaming_session_update(resumed, update)
    assert resumed.status == RequestStatus.WAITING
    assert resumed in sched.kv_holding_waiting
    assert not sched.waiting

    before_booking: dict[str, int] = {}
    update_after_schedule = sched._update_after_schedule

    def capture_booking(scheduler_output):
        before_booking.update(scheduler_output.num_scheduled_tokens)
        update_after_schedule(scheduler_output)

    mocker.patch.object(sched, "_update_after_schedule", side_effect=capture_booking)
    active.spec_token_ids = [0] * 7
    mixed_step = sched.schedule()
    assert before_booking == {"req-active": 1, "req-resumed": 20}
    assert mixed_step.num_scheduled_tokens == before_booking
    assert mixed_step.scheduled_spec_decode_tokens == {}
    assert resumed in sched.running


def test_real_upstream_schedule_full_active_cap_keeps_drafts(mocker):
    sched = _real_kstep_scheduler(mocker, max_num_seqs=2, num_spec_tokens=7)
    r1 = Request("req-1", list(range(16)), SamplingParams(max_tokens=64), None)
    r2 = Request("req-2", list(range(16)), SamplingParams(max_tokens=64), None)
    r3 = Request("req-3", list(range(16)), SamplingParams(max_tokens=64), None)
    sched.add_request(r1)
    sched.add_request(r2)
    step0 = sched.schedule()
    sched.update_from_output(step0, _model_runner_output(["req-1", "req-2"], [[0], [0]]))

    r3.status = RequestStatus.WAITING
    sched.requests[r3.request_id] = r3
    sched.kv_holding_waiting.add_request(r3)
    assert not sched.waiting

    r1.spec_token_ids = [0] * 7
    r2.spec_token_ids = [0] * 7
    step1 = sched.schedule()
    assert step1.num_scheduled_tokens == {"req-1": 8, "req-2": 8}
    assert step1.scheduled_spec_decode_tokens == {"req-1": [0] * 7, "req-2": [0] * 7}
    assert r3 in sched.kv_holding_waiting
