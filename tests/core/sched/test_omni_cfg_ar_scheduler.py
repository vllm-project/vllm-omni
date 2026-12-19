# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
from vllm import SamplingParams
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import Request, RequestStatus

from tests.core.sched.test_ar_generation_coalescing import prepare_schedule_boundary
from tests.core.sched.test_generation_scheduler_init import _config
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler, VLLMScheduler
from vllm_omni.core.sched.omni_cfg_ar_scheduler import OmniCFGARScheduler
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _request(name: str, prompt_length: int) -> Request:
    return Request(name, [0] * prompt_length, SamplingParams(max_tokens=100), None)


def _scheduler(monkeypatch, waiting, running=(), *, scheduler_cls=OmniCFGARScheduler):
    scheduler = object.__new__(scheduler_cls)
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.waiting = create_request_queue(scheduler.policy)
    for request in waiting:
        scheduler.waiting.add_request(request)
    scheduler.kv_holding_waiting = create_request_queue(scheduler.policy)
    scheduler.deferred_waiting = set()
    scheduler.running = list(running)
    scheduler.requests = {request.request_id: request for request in [*waiting, *running]}
    scheduler.max_model_len = 128
    scheduler.max_num_active_reqs = 2
    scheduler.max_num_running_reqs = 2
    scheduler.max_num_scheduled_tokens = 256
    scheduler.block_size = 16
    scheduler._capacity = 16
    scheduler._pairs = {"pair": {"cond": "cond", "uncond": "uncond"}}
    scheduler._request_pairs = {"cond": "pair", "uncond": "pair"}
    scheduler._prefill_min_output_tokens = 0

    def advance(self, throttle_prefills=False):
        self.running.extend(self.waiting)
        self.waiting = create_request_queue(self.policy)
        scheduled = {}
        for request in self.running:
            count = request.num_tokens - request.num_computed_tokens
            request.num_computed_tokens += count
            request.append_output_token_ids(0)
            scheduled[request.request_id] = count
        output = SchedulerOutput.make_empty()
        output.num_scheduled_tokens = scheduled
        output.total_num_scheduled_tokens = sum(scheduled.values())
        return output

    monkeypatch.setattr(OmniARScheduler, "schedule", advance)
    return scheduler


def test_unequal_prompts_keep_real_positions_and_share_context_limit(monkeypatch):
    cond, uncond = _request("cond", 80), _request("uncond", 30)
    scheduler = _scheduler(monkeypatch, [cond, uncond])
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"cond": 80, "uncond": 30}
    assert (cond.max_tokens, uncond.max_tokens) == (48, 48)
    for _ in range(4):
        assert scheduler.schedule().num_scheduled_tokens == {"cond": 1, "uncond": 1}
    assert cond.num_computed_tokens - uncond.num_computed_tokens == 50


def test_waiting_pair_cannot_be_split_or_starved_by_later_single(monkeypatch):
    cond, uncond = _request("cond", 40), _request("uncond", 20)
    running, later = _request("running", 10), _request("later", 10)
    scheduler = _scheduler(monkeypatch, [cond, uncond, later], [running])
    assert scheduler.schedule().num_scheduled_tokens == {"running": 10}
    assert list(scheduler.waiting) == [cond, uncond, later]
    scheduler.running.clear()
    del scheduler.requests["running"]
    assert scheduler.schedule().num_scheduled_tokens == {"cond": 40, "uncond": 20}
    assert list(scheduler.waiting) == [later]


def test_cancel_either_branch_finishes_both_and_releases_pair(monkeypatch):
    cond, uncond = _request("cond", 40), _request("uncond", 20)
    scheduler = _scheduler(monkeypatch, [cond, uncond])

    def finish(self, ids, status):
        assert set(ids) == {"cond", "uncond"}
        assert status == RequestStatus.FINISHED_ABORTED
        finished = [self.requests.pop(rid) for rid in ids]
        self.waiting.remove_requests(finished)
        return finished

    monkeypatch.setattr(OmniARScheduler, "finish_requests", finish)
    assert len(scheduler.finish_requests("uncond", RequestStatus.FINISHED_ABORTED)) == 2
    assert not scheduler._pairs and not scheduler._request_pairs and not scheduler.waiting


def test_new_prefill_waits_for_initial_streaming_audio(monkeypatch):
    request = _request("plain", 20)
    scheduler = _scheduler(monkeypatch, [], [request])
    scheduler._prefill_min_output_tokens = 8
    request.append_output_token_ids([0] * 7)
    assert scheduler._should_defer_waiting_admission()
    request.append_output_token_ids(0)
    assert not scheduler._should_defer_waiting_admission()


def _running_pair() -> tuple[Request, Request]:
    pair = (_request("c0", 40), _request("u0", 40))
    for request in pair:
        request.status = RequestStatus.RUNNING
        request.num_computed_tokens = 40
        request.append_output_token_ids(1)
    return pair


def _coalescing_scheduler(
    monkeypatch,
    waiting: list[Request],
    extra_pairs: dict[str, dict[str, str]],
    *,
    capacity: int = 18,
    always_wait: bool = False,
) -> tuple[OmniCFGARScheduler, tuple[Request, Request], list[int]]:
    running = _running_pair()
    pairs = {"p0": {"cond": "c0", "uncond": "u0"}, **extra_pairs}
    s = object.__new__(OmniCFGARScheduler)
    s.policy = SchedulingPolicy.FCFS
    s.waiting = create_request_queue(s.policy)
    for request in waiting:
        s.waiting.add_request(request)
    s.kv_holding_waiting = create_request_queue(s.policy)
    s.deferred_waiting = set()
    s.running = list(running)
    s.requests = {request.request_id: request for request in [*waiting, *running]}
    s.max_model_len = s.max_num_scheduled_tokens = 256
    s.max_num_active_reqs = s.max_num_running_reqs = 16
    s.block_size, s._capacity = 16, capacity
    s._pairs = pairs
    s._request_pairs = {rid: pid for pid, members in pairs.items() for rid in members.values()}
    s._cfg_deferred_waiting = None
    s._prefill_min_output_tokens = 0
    s._native_data_plane = s.use_v2_model_runner = True
    s.chunk_transfer_adapter = None
    s.input_coordinator = None
    s._pause_state = PauseState.UNPAUSED
    s._window_policy = None
    s._model_input_streams = {}
    s._dtps = None
    s.connector = None
    s.vllm_config = _config(native=True, capacity=16)
    s.vllm_config.model_config.stage_id = 0
    s.vllm_config.additional_config = {
        "generation_min_batch_size": 4,
        "generation_max_wait_ms": 6,
        "generation_always_wait_target_batch": always_wait,
    }
    extra = s._get_scheduler_extra_config()
    s._init_prefill_admission_policy(extra)
    s._init_generation_coalescing(extra)
    budgets = prepare_schedule_boundary(monkeypatch, s)

    def upstream_schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        budgets.append(self.max_num_scheduled_tokens)
        output = SchedulerOutput.make_empty()
        if not self.max_num_scheduled_tokens:
            return output
        self.running.extend(self.waiting)
        self.waiting = create_request_queue(self.policy)
        for request in self.running:
            if count := request.num_tokens - request.num_computed_tokens:
                request.num_computed_tokens += count
                output.num_scheduled_tokens[request.request_id] = count
        output.total_num_scheduled_tokens = sum(output.num_scheduled_tokens.values())
        return output

    monkeypatch.setattr(VLLMScheduler, "schedule", upstream_schedule)
    return s, running, budgets


def test_cfg_coalescing_counts_capacity_deferred_complete_pairs_without_stalling(monkeypatch):
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: 100.0)
    cond1, uncond1 = _request("c1", 40), _request("u1", 40)
    s, (cond0, uncond0), budgets = _coalescing_scheduler(
        monkeypatch, [cond1, uncond1], {"p1": {"cond": "c1", "uncond": "u1"}}
    )

    assert s.schedule().num_scheduled_tokens == {"c0": 1, "u0": 1}
    assert budgets == [256] and s._generation_batch_deadline is None and s._cfg_deferred_waiting is None
    assert list(s.waiting) == [cond1, uncond1]

    cond0.append_output_token_ids(2)
    uncond0.append_output_token_ids(2)
    assert s.schedule().num_scheduled_tokens == {"c0": 1, "u0": 1}
    assert budgets == [256, 256] and s._generation_batch_deadline is None


def test_cfg_coalescing_does_not_count_incomplete_deferred_pairs(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    s, _, budgets = _coalescing_scheduler(
        monkeypatch, [_request("c1", 40), _request("c2", 40)], {"p1": {"cond": "c1"}, "p2": {"cond": "c2"}}, capacity=64
    )

    assert s.schedule().num_scheduled_tokens == {}
    assert budgets == [0] and s._generation_batch_deadline == pytest.approx(100.006)
    assert s._cfg_deferred_waiting is None

    clock[0] += 0.006
    assert s.schedule().num_scheduled_tokens == {"c0": 1, "u0": 1}
    assert budgets == [0, 256] and s._generation_batch_deadline is None


def test_cfg_coalescing_counts_capacity_deferred_standalone_and_cleans_up_on_error(monkeypatch):
    standalone = _request("solo", 40)
    s, _, budgets = _coalescing_scheduler(monkeypatch, [standalone], {}, always_wait=True)

    assert s.schedule().num_scheduled_tokens == {"c0": 1, "u0": 1}
    assert budgets == [256] and list(s.waiting) == [standalone]

    def failing_schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        raise RuntimeError("boom")

    monkeypatch.setattr(VLLMScheduler, "schedule", failing_schedule)
    with pytest.raises(RuntimeError, match="boom"):
        s.schedule()
    assert s._cfg_deferred_waiting is None and list(s.waiting) == [standalone]


def test_cfg_coalescing_deferred_readiness_guards_chunk_receiver_and_unsupported_source(monkeypatch):
    s, _, _ = _coalescing_scheduler(
        monkeypatch, [_request("c1", 40), _request("u1", 40)], {"p1": {"cond": "c1", "uncond": "u1"}}
    )
    s.vllm_config.model_config.stage_id = 1
    s._cfg_deferred_waiting, s.waiting = s.waiting, create_request_queue(s.policy)
    assert s._get_ar_coalescing_ready_request_ids() == set()

    coordinator = s.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
    assert s._get_ar_coalescing_ready_request_ids() == {"c0", "u0"}
    coordinator.requests_with_ready_chunks.add("c1")
    assert s._get_ar_coalescing_ready_request_ids() == {"c0", "u0"}
    coordinator.requests_with_ready_chunks.add("u1")
    assert s._get_ar_coalescing_ready_request_ids() == {"c0", "u0", "c1", "u1"}
