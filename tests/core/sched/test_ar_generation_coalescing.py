# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AR execution coalescing uses a bounded gate, separate from admission."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import yaml
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar
from vllm.v1.structured_output.request import StructuredOutputRequest

from tests.core.sched.test_generation_scheduler_atomic_chunk import FakeAdapter, _make_request
from tests.core.sched.test_generation_scheduler_init import _config
from tests.core.sched.test_omni_recompute_preemption import _output, _request
from tests.core.sched.test_omni_recompute_preemption import _scheduler as _real_scheduler
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config
from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler, OmniARScheduler, VLLMScheduler
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
from vllm_omni.core.sched.output import OmniChunkCommit
from vllm_omni.core.sched.window_policy import WindowOperation
from vllm_omni.outputs import OmniConnectorOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _init_policies(s):
    extra = s._get_scheduler_extra_config()
    s._init_prefill_admission_policy(extra)
    s._init_generation_coalescing(extra)


def scheduler(*, native=False, extras=None, population=4, async_scheduling=False):
    scheduler_cls = OmniARAsyncScheduler if async_scheduling else OmniARScheduler
    s = scheduler_cls.__new__(scheduler_cls)
    s.vllm_config = _config(native=native, extras=extras)
    s.max_num_running_reqs = 128
    s._native_data_plane = native
    s.chunk_transfer_adapter = None if native else FakeAdapter()
    s.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True) if native else None
    s._pause_state = PauseState.UNPAUSED
    s.scheduler_reserve_full_isl = False
    s.num_sampled_tokens_per_step = 1
    s.prefill_capacity_bound = False
    s.requests = {str(i): _make_request(str(i), 8) for i in range(population)}
    s.running = []
    s.policy = SchedulingPolicy.FCFS
    s.waiting = create_request_queue(s.policy)
    s.kv_holding_waiting = create_request_queue(s.policy)
    s.async_kv_waiting = create_request_queue(s.policy)
    s.deferred_waiting = set()
    s.use_v2_model_runner = True
    s._window_policy = None
    s._model_input_streams = {}
    s.max_model_len = 256
    s.connector = None
    s.max_num_active_reqs = 128
    s.max_num_scheduled_tokens = 128
    _init_policies(s)
    return s


def knobs(**overrides):
    return {"generation_min_batch_size": 4, "generation_max_wait_ms": 12, **overrides}


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("policy", ["generation", "admission", "conflict"])
def test_constructor_initializes_both_policies(monkeypatch, mocker, native, policy):
    def upstream_init(self, config):
        self.vllm_config = config
        self.max_num_running_reqs = config.scheduler_config.max_num_seqs
        self.kv_cache_manager = mocker.Mock(spec=KVCacheManager)

    monkeypatch.setattr(VLLMScheduler, "__init__", upstream_init)
    mocker.patch("vllm_omni.core.sched.omni_ar_scheduler.install_decode_allocate_fast_path")
    mocker.patch("vllm_omni.core.sched.omni_scheduler_mixin.OmniChunkTransferAdapter", return_value=FakeAdapter())
    extras = knobs() if policy != "admission" else {}
    if policy != "generation":
        extras.update(ar_prefill_admission_min_batch=4, ar_prefill_admission_max_wait_ms=12)
    config = _config(native=native, extras=extras)
    if policy == "conflict":
        with pytest.raises(ValueError, match="cannot be enabled together"):
            OmniARScheduler(config)
    else:
        s = OmniARScheduler(config)
        assert s._generation_min_batch_size == (4 if policy == "generation" else 1)
        assert s._prefill_admission_min_batch == (4 if policy == "admission" else 0)


@pytest.mark.parametrize("native", [False, True])
def test_configuration_supports_both_transports_and_additional_config(native):
    s = scheduler(native=native)
    s.vllm_config.additional_config = knobs()
    _init_policies(s)
    assert s._generation_min_batch_size == 4
    assert s._generation_max_wait_s == 0.012
    assert s._generation_always_wait_target_batch is False


@pytest.mark.parametrize(
    "capacity,tp,pp,expected",
    [(1, 1, 1, 1), (2, 1, 1, 1), (3, 1, 1, 1), (4, 1, 1, 4), (8, 2, 1, 1), (8, 1, 2, 1)],
)
def test_deploy_default_respects_resolved_capacity_and_topology(capacity, tp, pp, expected):
    s = scheduler()
    s.max_num_running_reqs = capacity
    s.vllm_config.parallel_config.tensor_parallel_size = tp
    s.vllm_config.parallel_config.pipeline_parallel_size = pp
    s.vllm_config.additional_config = {"ar_default_generation_min_batch_size": 4, "generation_max_wait_ms": 8}
    _init_policies(s)
    assert s._generation_min_batch_size == expected
    assert s._should_defer_ar_generation({"0"}) is (expected == 4)

    if expected == 1:
        s.vllm_config.additional_config["generation_min_batch_size"] = 4
        with pytest.raises(ValueError, match="max_num_seqs|TP1/PP1"):
            _init_policies(s)
    else:
        s.vllm_config.additional_config["generation_min_batch_size"] = 2
        _init_policies(s)
        assert s._generation_min_batch_size == 2


@pytest.mark.parametrize(
    "policy",
    [
        {"ar_prefill_admission_min_batch": 4, "ar_prefill_admission_max_wait_ms": 12},
        {"minicpmo_talker_refill_coalesce": True},
        {"generation_coalescing_policy": "idle_wait"},
    ],
)
def test_deploy_default_yields_to_explicit_policy(policy):
    s = scheduler(extras={"ar_default_generation_min_batch_size": 4, "generation_max_wait_ms": 8, **policy})
    assert s._generation_min_batch_size == 1


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("generation_min_batch_size", 0, "max_num_seqs"),
        ("generation_min_batch_size", 129, "max_num_seqs"),
        ("generation_max_wait_ms", -1, "finite and nonnegative"),
        ("generation_max_wait_ms", float("nan"), "finite and nonnegative"),
        ("generation_max_wait_ms", float("inf"), "finite and nonnegative"),
        ("generation_always_wait_target_batch", "false", "boolean"),
        ("generation_coalescing_policy", "idle_wait", "fixed"),
    ],
)
def test_rejects_invalid_configuration(key, value, message):
    with pytest.raises(ValueError, match=message):
        scheduler(extras=knobs(**{key: value}))


@pytest.mark.parametrize("max_wait_ms", [0, 12])
def test_batch_size_upper_bound_applies_even_when_waiting_is_disabled(max_wait_ms):
    with pytest.raises(ValueError, match="max_num_seqs"):
        scheduler(extras=knobs(generation_min_batch_size=129, generation_max_wait_ms=max_wait_ms))
    s = scheduler(extras=knobs(generation_min_batch_size=128, generation_max_wait_ms=max_wait_ms))
    assert s._generation_min_batch_size == 128
    assert s._generation_batch_deadline is None


@pytest.mark.parametrize(
    "old_knobs",
    [
        {"ar_prefill_admission_min_batch": 4, "ar_prefill_admission_max_wait_ms": 12},
        {"minicpmo_talker_refill_coalesce": True},
    ],
)
def test_rejects_combining_admission_and_execution_coalescing(old_knobs):
    with pytest.raises(ValueError, match="cannot be enabled together"):
        scheduler(extras=knobs(**old_knobs))


@pytest.mark.parametrize("native", [False, True])
def test_inactive_admission_knobs_do_not_conflict(native):
    s = scheduler(
        native=native,
        extras=knobs(ar_prefill_admission_max_wait_ms=12, ar_prefill_admission_min_running=2),
    )
    assert s._generation_max_wait_s == 0.012


@pytest.mark.parametrize("target,wait_ms", [(1, 12), (4, 0)])
def test_talker_refill_is_allowed_when_execution_coalescing_is_disabled(target, wait_ms):
    s = scheduler(
        extras=knobs(
            generation_min_batch_size=target,
            generation_max_wait_ms=wait_ms,
            coalesce_kstep_refill=True,
        )
    )
    assert s._talker_refill_coalesce


@pytest.mark.parametrize(
    "extras, expected",
    [
        ({}, False),
        ({"coalesce_kstep_refill": True}, True),
        ({"minicpmo_talker_refill_coalesce": True, "coalesce_kstep_refill": False}, False),
    ],
)
def test_ascend_kstep_refill_requires_opt_in_and_defers_one_near_full_step(monkeypatch, extras, expected):
    capacity = 16
    s = scheduler(native=True, extras=extras)
    s.vllm_config.device_config = SimpleNamespace(device_type="npu")
    s.vllm_config.model_config.model_stage = "tts"
    s.vllm_config.speculative_config = SimpleNamespace(method="ngram", num_speculative_tokens=15)
    s.max_num_running_reqs = capacity
    s.num_spec_tokens = 15
    _init_policies(s)
    assert s._talker_refill_coalesce is expected

    waiting = s.requests["0"]
    waiting.arrival_time = 10.0
    s.waiting.add_request(waiting)
    s.running = [
        SimpleNamespace(
            resumable=False,
            num_in_flight_tokens=0,
            num_computed_tokens=8,
            prompt_token_ids=[1] * 8,
            spec_token_ids=[0] * 15,
        )
        for _ in range(capacity - 2)
    ]
    s.num_waiting_for_streaming_input = 0
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.time", lambda: 10.2)
    assert s._should_coalesce_talker_refill() is expected
    s._last_talker_refill_deferred = True
    assert not s._should_coalesce_talker_refill()


def test_deadline_does_not_restart_on_partial_arrivals(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    s = scheduler(extras=knobs())
    assert s._should_defer_ar_generation({"0"})
    clock[0] += 0.006
    assert s._should_defer_ar_generation({"0", "1"})
    assert s._generation_batch_deadline == pytest.approx(10.012)
    clock[0] += 0.006
    assert not s._should_defer_ar_generation({"0", "1"})
    assert s._generation_batch_deadline is None


@pytest.mark.parametrize(
    "always_wait,population,ready,wait",
    [
        (False, 4, 1, True),
        (False, 4, 4, False),
        (False, 3, 1, False),
        (True, 3, 1, True),
        (True, 3, 3, False),
        (True, 4, 0, False),
    ],
)
def test_batch_target_policy(always_wait, population, ready, wait):
    s = scheduler(extras=knobs(generation_always_wait_target_batch=always_wait), population=population)
    assert s._should_defer_ar_generation({str(i) for i in range(ready)}) is wait


@pytest.mark.parametrize("native", [False, True])
def test_candidates_combine_input_prefill_and_continuation_without_duplicates(native):
    s = scheduler(native=native, extras=knobs(), population=7)
    receiver = s.input_coordinator if native else s.chunk_transfer_adapter
    receiver.requests_with_ready_chunks.update({"0", "1", "4", "5", "gone"})
    # The same stream appears in the input set and waiting queue.
    s.waiting.add_request(s.requests["0"])
    for i in (1, 2, 3):
        request = s.requests[str(i)]
        request.status = RequestStatus.RUNNING
        request.num_computed_tokens = request.num_prompt_tokens
        s.running.append(request)
    # A normal continuation and an async continuation both have token work.
    s.requests["1"].append_output_token_ids(1)
    s.requests["2"].num_output_placeholders = 1
    s.requests["2"].num_in_flight_tokens = 1
    # Running request 3 has no work; 4 is parked; 5 is finished.
    s.requests["4"].status = RequestStatus.WAITING_FOR_CHUNK
    s.requests["5"].status = RequestStatus.FINISHED_ABORTED
    s.requests["6"].status = RequestStatus.PREEMPTED
    s.kv_holding_waiting.add_request(s.requests["6"])
    assert s._get_ar_coalescing_ready_request_ids() == {"0", "1", "2", "6"}
    assert receiver.requests_with_ready_chunks == {"0", "1", "4", "5", "gone"}


def prepare_schedule_boundary(monkeypatch, s, *, fail=False):
    """Keep the real AR gate; isolate upstream allocation and output packaging."""
    for name in (
        "_process_pending_omni_inputs",
        "_resync_streaming_input_counter",
        "_postprocess_omni_schedule_output",
    ):
        monkeypatch.setattr(s, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(s, "get_finished_requests_needing_kv_transfer", lambda: {})
    monkeypatch.setattr(s, "_wrap_omni_scheduler_output", lambda output, **kwargs: output)
    budgets = []

    def upstream_schedule(self, throttle_prefills=False):
        budgets.append(self.max_num_scheduled_tokens)
        if fail:
            raise RuntimeError("allocation failed")
        output = SchedulerOutput.make_empty()
        output.finished_req_ids = {"finished"}
        if self.max_num_scheduled_tokens:
            output.num_scheduled_tokens = {"0": 8}
            output.total_num_scheduled_tokens = 8
        return output

    monkeypatch.setattr(VLLMScheduler, "schedule", upstream_schedule)
    return budgets


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("client_seed", [False, True])
def test_only_client_seeded_isolation_bypasses_execution_wait(monkeypatch, native, client_seed):
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: 10.0)
    s = scheduler(native=native, extras=knobs())
    request = s.requests["0"]
    request.sampling_params.seed = 42
    request.sampling_params.extra_args = {"omni_user_seed": True} if client_seed else {}
    s.waiting.add_request(request)
    s._generation_batch_deadline = 10.01
    budgets = prepare_schedule_boundary(monkeypatch, s)
    s.schedule()
    assert budgets == [128 if client_seed else 0]
    assert s._generation_batch_deadline == (None if client_seed else 10.01)
    assert list(s.waiting) == [request]
    assert s.max_num_active_reqs == 128


def test_seeded_admission_drain_keeps_running_work_moving(monkeypatch):
    s = scheduler(extras=knobs())
    running = s.requests["0"]
    running.status = RequestStatus.RUNNING
    s.running.append(running)
    seeded = s.requests["1"]
    seeded.sampling_params.seed = 42
    seeded.sampling_params.extra_args = {"omni_user_seed": True}
    s.waiting.add_request(seeded)
    s._generation_batch_deadline = 123.0
    budgets = prepare_schedule_boundary(monkeypatch, s)
    s.schedule()
    assert budgets == [128]
    assert s._generation_batch_deadline is None
    assert list(s.waiting) == [seeded]


@pytest.mark.parametrize("native", [False, True])
def test_text_starved_request_does_not_fill_batch_and_is_restored(monkeypatch, native):
    s = scheduler(native=native, extras=knobs(generation_min_batch_size=2))
    s.waiting.add_request(s.requests["0"])
    blocked = s.requests["1"]
    blocked.status = RequestStatus.RUNNING
    s.running.append(blocked)
    receiver = s.input_coordinator if native else s.chunk_transfer_adapter
    receiver.requests_with_ready_chunks.add("1")
    s._model_input_streams["1"] = SimpleNamespace(is_ready=lambda request: False, wait_started_at=None)
    budgets = prepare_schedule_boundary(monkeypatch, s)
    s.schedule()
    assert budgets == [0]
    assert s.running == [blocked]
    assert s.max_num_running_reqs == s.max_num_active_reqs == 128


@pytest.mark.parametrize("native", [False, True])
def test_schedule_defers_before_allocation_and_preserves_control_output(monkeypatch, native):
    clock = [10.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    s = scheduler(native=native, extras=knobs())
    s.waiting.add_request(s.requests["0"])
    budgets = prepare_schedule_boundary(monkeypatch, s)
    assert s.schedule().finished_req_ids == {"finished"}
    assert budgets == [0]
    assert s.max_num_scheduled_tokens == 128
    assert s.requests["0"].num_computed_tokens == 0
    assert list(s.waiting) == [s.requests["0"]]
    clock[0] += 0.012
    assert s.schedule().num_scheduled_tokens == {"0": 8}
    assert budgets == [0, 128]


def test_schedule_restores_budget_on_upstream_exception(monkeypatch):
    s = scheduler(extras=knobs())
    s.waiting.add_request(s.requests["0"])
    prepare_schedule_boundary(monkeypatch, s, fail=True)
    with pytest.raises(RuntimeError, match="allocation failed"):
        s.schedule()
    assert s.max_num_scheduled_tokens == 128


@pytest.mark.parametrize("native", [False, True])
def test_deferred_step_wraps_commits_cleanup_and_window_operations(monkeypatch, native):
    s = scheduler(native=native, extras=knobs())
    s.waiting.add_request(s.requests["0"])
    wrap_output = s._wrap_omni_scheduler_output
    budgets = prepare_schedule_boundary(monkeypatch, s)
    monkeypatch.setattr(s, "_wrap_omni_scheduler_output", wrap_output)
    commit = OmniChunkCommit(request_id="finished", token_ids=[1], request_finished=True)
    s._pending_chunk_commits = [commit]
    s._resume_chunk_receivers = {"0"}
    s._discarded_req_ids = {"finished"}
    operation = WindowOperation(kind="drop", session_id="session")
    s._window_policy = SimpleNamespace(on_schedule=lambda requests, output: [operation])

    output = s.schedule()

    assert budgets == [0]
    assert output.num_scheduled_tokens == {}
    assert output.finished_req_ids == output.discarded_req_ids == {"finished"}
    assert output.chunk_commits == [commit]
    assert output.resume_chunk_receivers == {"0"}
    assert output.duplex_carry_ops == [operation]
    assert s._pending_chunk_commits == []
    assert s._resume_chunk_receivers == set()
    assert s._discarded_req_ids == set()


@pytest.mark.parametrize("tp,pp", [(2, 1), (1, 2)])
def test_rejects_unsupported_topology(tp, pp):
    s = scheduler()
    s.vllm_config.parallel_config.tensor_parallel_size = tp
    s.vllm_config.parallel_config.pipeline_parallel_size = pp
    s.vllm_config.additional_config = knobs()
    with pytest.raises(ValueError, match="TP1/PP1"):
        _init_policies(s)


@pytest.mark.parametrize("native", [False, True])
def test_unsupported_input_source_disables_waiting(native):
    s = scheduler(native=native)
    s.vllm_config.additional_config = knobs()
    s.chunk_transfer_adapter = None
    s.input_coordinator = OmniSchedulingCoordinator(stage_id=0, async_chunk=True) if native else None
    _init_policies(s)
    assert s._generation_max_wait_s == 0


@pytest.mark.parametrize("pause", [PauseState.PAUSED_ALL, PauseState.PAUSED_NEW])
def test_pause_clears_coalescing_deadline(pause):
    s = scheduler(extras=knobs())
    assert s._should_defer_ar_generation({"0"})
    s._pause_state = pause
    assert not s._should_defer_ar_generation({"0"})
    assert s._generation_batch_deadline is None


def test_empty_candidates_clear_deadline(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    s = scheduler(extras=knobs())
    assert s._should_defer_ar_generation({"0"})
    clock[0] += 0.006
    assert not s._should_defer_ar_generation(set())
    assert s._generation_batch_deadline is None
    assert s._should_defer_ar_generation({"1"})
    assert s._generation_batch_deadline == pytest.approx(10.018)


@pytest.mark.parametrize("extras", [None, knobs(generation_min_batch_size=1), knobs(generation_max_wait_ms=0)])
def test_disabled_coalescing_keeps_normal_budget(monkeypatch, extras):
    s = scheduler(extras=extras)
    s.waiting.add_request(s.requests["0"])
    budgets = prepare_schedule_boundary(monkeypatch, s)
    s.schedule()
    assert budgets == [128]


@pytest.mark.parametrize("native", [False, True])
def test_new_ready_requests_release_before_deadline(monkeypatch, native):
    clock = [10.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    s = scheduler(native=native, extras=knobs())
    s.waiting.add_request(s.requests["0"])
    budgets = prepare_schedule_boundary(monkeypatch, s)
    s.schedule()
    clock[0] += 0.003
    for i in range(1, 4):
        s.waiting.add_request(s.requests[str(i)])
    s.schedule()
    assert budgets == [0, 128]
    assert s._generation_batch_deadline is None
    assert clock[0] == 10.003


@pytest.mark.parametrize("native", [False, True])
def test_cancellation_during_wait_releases_remaining_request(monkeypatch, native):
    s = scheduler(native=native, extras=knobs())
    s.waiting.add_request(s.requests["0"])
    s.waiting.add_request(s.requests["1"])
    budgets = prepare_schedule_boundary(monkeypatch, s)
    s.schedule()
    aborted = s.requests.pop("1")
    aborted.status = RequestStatus.FINISHED_ABORTED
    s.schedule()
    assert budgets == [0, 128]
    assert aborted not in s.waiting
    assert s._generation_batch_deadline is None


def test_native_notifications_update_readiness_before_gate(monkeypatch):
    s = scheduler(native=True, extras=knobs())
    s._init_omni_connector_output_inbox()
    s._latest_omni_connector_output = None
    s._outputs_awaiting_stage_payload = {}
    for request in s.requests.values():
        s.waiting.add_request(request)
    process_inputs = s._process_pending_omni_inputs
    budgets = prepare_schedule_boundary(monkeypatch, s)
    monkeypatch.setattr(s, "_process_pending_omni_inputs", process_inputs)
    s.enqueue_omni_connector_output(OmniConnectorOutput(chunk_ready_req_ids={"0"}))
    s.schedule()
    assert budgets == [0]
    assert s.input_coordinator.requests_with_ready_chunks == {"0"}
    assert s.requests["0"].num_computed_tokens == 0
    assert s.requests["1"].status == RequestStatus.WAITING_FOR_CHUNK
    s.enqueue_omni_connector_output(OmniConnectorOutput(chunk_ready_req_ids={"1", "2"}, chunk_finished_req_ids={"3"}))
    s.schedule()
    assert budgets == [0, 128]
    assert s._generation_batch_deadline is None


@pytest.mark.parametrize("source", ["override", "stage_zero"])
def test_orchestrator_readiness_enables_ar_gate(monkeypatch, source):
    s = scheduler()
    ready: set[str] = set()
    if source == "override":
        monkeypatch.setattr(s, "_get_coalescing_ready_request_ids", lambda: ready.copy())
    else:
        s.vllm_config.model_config.stage_id = 0
    s.chunk_transfer_adapter = None
    s.vllm_config.additional_config = knobs()
    _init_policies(s)
    assert s._generation_max_wait_s == 0.012
    if source == "override":
        s.requests["0"].status = RequestStatus.RUNNING
        s.requests["0"].num_computed_tokens = s.requests["0"].num_prompt_tokens
        s.running.append(s.requests["0"])
    else:
        s.waiting.add_request(s.requests["0"])
    budgets = prepare_schedule_boundary(monkeypatch, s)
    ready.add("0")
    s.schedule()
    assert budgets == [0]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_real_upstream_empty_step_preserves_tokens_and_emits_finished_ids(
    monkeypatch, mocker, native, async_scheduling
):
    clock = [10.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    s = scheduler(native=native, extras=knobs(), async_scheduling=async_scheduling)
    s.waiting.add_request(s.requests["0"])
    # Isolate input transport and output packaging, retaining upstream schedule
    # and accounting. Cache allocations must never run on a deferred step.
    monkeypatch.setattr(s, "_process_pending_omni_inputs", lambda model_mode: None)
    monkeypatch.setattr(s, "_postprocess_omni_schedule_output", lambda *args, **kwargs: None)
    monkeypatch.setattr(s, "get_finished_requests_needing_kv_transfer", lambda: {})
    monkeypatch.setattr(s, "_wrap_omni_scheduler_output", lambda output, **kwargs: output)
    # __new__ skips Scheduler.__init__: the state below is what it leaves on a
    # TP1/PP1 stage with no KV connector, stats or profiler, as the release
    # schedule() reads it.
    s.current_step = 0
    s.vllm_config.speculative_config = None
    s.vllm_config.profiler_config = SimpleNamespace(profiler=None)
    s.scheduler_config = s.vllm_config.scheduler_config
    s.scheduler_config.max_num_batched_tokens = 128
    s.scheduler_config.long_prefill_token_threshold = 0
    s.scheduler_config.enable_chunked_prefill = True
    s.scheduler_config.max_async_kv_loads_per_step = None
    s.scheduler_config.max_num_inflight_kv_loads = None
    s.adaptive_long_prefill_threshold = False
    s.cache_aware_window = 0
    s.prefill_capacity_bound = False
    s.pp_microbatch_cap = None
    s.skip_idle_steps = False
    s.max_num_encoder_input_tokens = 0
    s.num_waiting_for_streaming_input = 0
    s.lora_config = None
    s.async_kv_waiting = create_request_queue(s.policy)
    s._kv_transfer_req_ids = set()
    s.finished_req_ids = {"finished"}
    s.reset_preempted_req_ids = set()
    s.num_spec_tokens = 0
    s.can_skip_drafts = False
    s.model_uses_mrope = False
    s._pending_encoder_input_ids = {}
    s.dynamic_sd_lookup = None
    s.collect_stats = False
    s.defer_block_free = False
    s.connector = s.aux_output_connector = s.ec_connector = None
    s.needs_kv_cache_zeroing = False
    cache = mocker.Mock(spec=KVCacheManager)
    cache.take_boundary_state_offloads.return_value = {}
    cache.take_kv_cache_block_copies.return_value = ([], [])
    cache.take_new_block_ids.return_value = []
    s.kv_cache_manager = cache
    encoder = mocker.Mock(spec=EncoderCacheManager)
    encoder.get_freed_mm_hashes.return_value = []
    s.encoder_cache_manager = encoder
    output = s.schedule()
    assert output.num_scheduled_tokens == {}
    assert output.finished_req_ids == {"finished"}
    assert s.finished_req_ids == set()
    cache.allocate_slots.assert_not_called()
    assert s.requests["0"].num_computed_tokens == s.requests["0"].num_in_flight_tokens == 0
    assert s.max_num_scheduled_tokens == 128
    # On expiry the real upstream scheduler resumes allocation/accounting.
    request = s.requests["0"]
    s.waiting.remove_requests([request])
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = request.num_prompt_tokens
    request.append_output_token_ids(1)
    s.running.append(request)
    s.max_model_len = 256
    s.num_prefill_lookahead = 1
    s.num_lookahead_tokens = 0
    s.need_mamba_block_aligned_split = False
    s.use_pp = False
    s.decode_stagger = 1
    s._inflight_prefills = set()
    cache.allocate_slots.return_value = KVCacheBlocks(blocks=())
    clock[0] += 0.012
    output = s.schedule()
    assert output.num_scheduled_tokens == {"0": 1}
    assert request.num_computed_tokens == request.num_prompt_tokens + 1
    assert request.num_in_flight_tokens == 1
    assert request.num_output_placeholders == int(async_scheduling)
    cache.allocate_slots.assert_called_once()


def test_turn_cuda_thinker_waits_only_for_registered_requests():
    path = get_deploy_config_path("minicpmo_4_5_turn.yaml")
    deploy = _apply_platform_overrides(load_deploy_config(path), "cuda")
    settings = deploy.stages[0].engine_extras["additional_config"]
    assert not scheduler(extras=settings, population=1)._should_defer_ar_generation({"0"})
    s = scheduler(extras=settings, population=2)
    assert s._generation_min_batch_size == 4
    assert s._should_defer_ar_generation({"0"})
    s.max_num_running_reqs = 2
    _init_policies(s)
    assert s._generation_min_batch_size == 1


@pytest.mark.parametrize("cuda_override", [False, True])
def test_derived_cuda_profile_preserves_explicit_thinker_scheduling(tmp_path, monkeypatch, cuda_override):
    explicit = {"generation_min_batch_size": 1, "generation_max_wait_ms": 0}
    profile: dict[str, object] = {
        "base_config": str(get_deploy_config_path("minicpmo_4_5.yaml")),
        "stages": [{"stage_id": 0, "additional_config": explicit}],
    }
    if cuda_override:
        profile["platforms"] = {
            "cuda": {"stages": [{"stage_id": 0, "additional_config": {"generation_max_wait_ms": 3}}]}
        }
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(profile))
    deploy = _apply_platform_overrides(load_deploy_config(path), "cuda")
    settings = deploy.stages[0].engine_extras["additional_config"]
    assert settings["generation_min_batch_size"] == 1
    assert settings["generation_max_wait_ms"] == (3 if cuda_override else 0)
    assert settings["generation_always_wait_target_batch"] is True
    s = scheduler(extras=settings, population=2)
    for elapsed in (0, 0.007, 0.009):
        monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: elapsed)
        assert not s._should_defer_ar_generation({"0"})


def _rotation_scheduler(enabled=True, **model_overrides):
    model = {
        "model_arch": "MiniCPMO45OmniForConditionalGeneration",
        "model_stage": "llm",
        "stage_id": 0,
        "session_mode": "duplex",
    }
    return _real_scheduler(
        mode="allow",
        num_blocks=8,
        model_overrides={**model, **model_overrides},
        additional_config={} if enabled is None else {"minicpmo_duplex_split_prefill_decode": enabled},
    )


@pytest.mark.parametrize(
    "enabled,model_overrides,expected",
    [
        pytest.param(True, {}, True, id="duplex-thinker"),
        pytest.param(None, {}, False, id="omitted"),
        pytest.param(False, {}, False, id="disabled"),
        pytest.param(True, {"session_mode": "turn"}, False, id="turn"),
        pytest.param(True, {"model_stage": "tts", "stage_id": 1}, False, id="talker"),
        pytest.param(True, {"model_arch": "OtherModel"}, False, id="other-model"),
    ],
)
def test_split_prefill_decode_additional_config(enabled, model_overrides, expected):
    assert _rotation_scheduler(enabled, **model_overrides)._split_prefill_decode is expected


def test_split_prefill_decode_rejects_non_boolean():
    with pytest.raises(ValueError, match="minicpmo_duplex_split_prefill_decode must be a boolean"):
        _rotation_scheduler("false")


@pytest.mark.parametrize(
    "native_decode,native_prompt",
    [
        pytest.param(False, False, id="chat-only"),
        pytest.param(True, False, id="waiting-chat"),
        pytest.param(False, True, id="running-chat"),
        pytest.param(True, True, id="duplex-only"),
    ],
)
def test_split_prefill_decode_keeps_chat_admission(native_decode, native_prompt):
    s = _rotation_scheduler()
    decode, prompt = _request("decode", 8, 4), _request("prompt", 8, 4)
    decode.resumable = native_decode
    prompt.resumable = native_prompt
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    s.add_request(prompt)

    step = s.schedule()
    if native_decode and native_prompt:
        assert step.num_scheduled_tokens == {"decode": 1}
        s.update_from_output(step, _output(decode))
        assert s.schedule().num_scheduled_tokens == {"prompt": 8}
    else:
        assert step.num_scheduled_tokens == {"decode": 1, "prompt": 8}
        assert s._decode_next


@pytest.mark.parametrize("split_prefill_decode", [False, True])
def test_split_prefill_decode_dispatches_one_phase_at_a_time(monkeypatch, split_prefill_decode):
    s = scheduler()
    s._split_prefill_decode = split_prefill_decode
    s.num_waiting_for_streaming_input = 0
    for request in s.requests.values():
        request.resumable = True
    decode, chunk, new, resumed = s.requests.values()
    decode.status = chunk.status = RequestStatus.RUNNING
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    chunk.num_computed_tokens = chunk.num_prompt_tokens - 1
    s.running = [chunk, decode]
    s.waiting.add_request(new)
    resumed.status = RequestStatus.PREEMPTED
    s.waiting.add_request(resumed)
    prepare_schedule_boundary(monkeypatch, s)
    s.current_step = 0
    seen = []

    def book(self, throttle_prefills=False):
        self.current_step += 1
        ids = [r.request_id for r in self.running if r.next_decode_eligible_step <= self.current_step]
        if len(self.running) < self.max_num_active_reqs:
            ids.extend(r.request_id for r in self.waiting)
        seen.append(ids)
        out = SchedulerOutput.make_empty()
        out.num_scheduled_tokens = dict.fromkeys(ids, 1)
        out.total_num_scheduled_tokens = len(ids)
        return out

    monkeypatch.setattr(VLLMScheduler, "schedule", book)
    for _ in range(2):
        s.schedule()
        assert s.running == [chunk, decode]
        assert list(s.waiting) == [new, resumed]
        assert s.max_num_active_reqs == s.max_num_running_reqs == 128
    if split_prefill_decode:
        assert seen == [[decode.request_id], [r.request_id for r in (chunk, new, resumed)]]
    else:
        assert seen == [[r.request_id for r in (chunk, decode, new, resumed)]] * 2


@pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting", "async_kv_waiting"])
def test_split_prefill_decode_separates_newly_ready_grammar_from_decode(monkeypatch, mocker, queue_name):
    s = _rotation_scheduler()
    decode, prompt = _request("decode", 8, 4), _request("prompt", 8, 4)
    decode.resumable = prompt.resumable = True
    decode.status = RequestStatus.RUNNING
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    s.running = [decode]
    grammar: Future[StructuredOutputGrammar] = Future()
    prompt.structured_output_request = StructuredOutputRequest(StructuredOutputsParams(json_object=True))
    prompt.structured_output_request.grammar = grammar
    prompt.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    queue = getattr(s, queue_name)
    queue.add_request(prompt)
    prepare_schedule_boundary(monkeypatch, s)

    def book(self, throttle_prefills=False):
        self.current_step += 1
        scheduled = [r for r in self.running if r.next_decode_eligible_step <= self.current_step]
        if len(self.running) < self.max_num_active_reqs:
            scheduled.extend(r for r in queue if self._handle_blocked_waiting_request(r))
        out = SchedulerOutput.make_empty()
        out.num_scheduled_tokens = {r.request_id: 1 for r in scheduled}
        out.total_num_scheduled_tokens = len(scheduled)
        return out

    monkeypatch.setattr(VLLMScheduler, "schedule", book)
    assert s.schedule().num_scheduled_tokens == {decode.request_id: 1}
    assert prompt.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    grammar.set_result(mocker.Mock(spec=StructuredOutputGrammar))
    assert s.schedule().num_scheduled_tokens == {prompt.request_id: 1}
    assert prompt.status == RequestStatus.WAITING
    assert s.schedule().num_scheduled_tokens == {decode.request_id: 1}


def test_split_prefill_decode_leaves_failed_grammar_to_upstream():
    s = _rotation_scheduler()
    decode, prompt = _request("decode", 8, 4), _request("prompt", 8, 4)
    decode.resumable = prompt.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    grammar: Future[StructuredOutputGrammar] = Future()
    prompt.structured_output_request = StructuredOutputRequest(StructuredOutputsParams(json_object=True))
    prompt.structured_output_request.grammar = grammar
    prompt.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    s.add_request(prompt)
    s._decode_next = False

    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    assert not s._decode_next
    s.update_from_output(step, _output(decode))

    grammar.set_exception(ValueError("invalid grammar"))
    assert s.schedule().num_scheduled_tokens == {"decode": 1}
    assert "prompt" in s.grammar_compile_error_reqs
    assert not s._decode_next


@pytest.mark.parametrize("capacity_bound", [False, True])
def test_split_prefill_decode_respects_upstream_prefill_throttle(capacity_bound):
    s = scheduler()
    s.current_step = 0
    s.num_waiting_for_streaming_input = 0
    s.prefill_capacity_bound = capacity_bound
    s._decode_next = False
    prompt, decode, *_ = s.requests.values()
    prompt.resumable = decode.resumable = True
    prompt.status = decode.status = RequestStatus.RUNNING
    prompt.num_computed_tokens = prompt.num_prompt_tokens - 1
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    s.running = [prompt, decode]

    deferred, admit_prefills = s._select_prefill_decode_phase(throttle_prefills=True)

    assert deferred == ([decode] if capacity_bound else [prompt])
    assert admit_prefills is capacity_bound


def test_split_prefill_decode_restores_eligibility_and_admission_after_failure(monkeypatch):
    s = scheduler()
    s._split_prefill_decode = True
    s._decode_next = True
    s.current_step = 0
    s.num_waiting_for_streaming_input = 0
    s.prefill_capacity_bound = False
    prompt, decode, *_ = s.requests.values()
    prompt.resumable = decode.resumable = True
    prompt.status = decode.status = RequestStatus.RUNNING
    prompt.num_computed_tokens = prompt.num_prompt_tokens - 1
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    s.running = [prompt, decode]
    initial_steps = [request.next_decode_eligible_step for request in s.running]
    prepare_schedule_boundary(monkeypatch, s, fail=True)

    with pytest.raises(RuntimeError, match="allocation failed"):
        s.schedule()

    assert [request.next_decode_eligible_step for request in s.running] == initial_steps
    assert s.running == [prompt, decode]
    assert s.max_num_active_reqs == s.max_num_running_reqs == 128
    assert s.prefill_capacity_bound is False


@pytest.mark.parametrize(
    "prompt_len,max_tokens,in_flight",
    [pytest.param(8, 2, 2, id="output-limit"), pytest.param(63, 20, 1, id="context-limit")],
)
def test_split_prefill_decode_skips_exhausted_async_decode(prompt_len, max_tokens, in_flight):
    s = _real_scheduler(mode="allow", num_blocks=8, max_model_len=64, async_scheduling=True)
    s._split_prefill_decode = True
    decode = _request("decode", prompt_len, max_tokens)
    decode.resumable = True
    s.add_request(decode)
    for _ in range(in_flight):
        assert "decode" in s.schedule().num_scheduled_tokens
    assert decode.num_output_placeholder_steps == in_flight
    s._decode_next = True
    prompt = _request("prompt", 8, 2)
    prompt.resumable = True
    s.add_request(prompt)
    assert s.schedule().num_scheduled_tokens == {"prompt": 8}


@pytest.mark.parametrize(
    "reserve_full,watermark,required",
    [
        pytest.param(True, 1, 2, id="full"),
        pytest.param(False, 0, 1, id="chunk"),
        pytest.param(False, 1, 1, id="chunk-watermark"),
    ],
)
def test_split_prefill_decode_waits_for_kv_capacity(reserve_full, watermark, required):
    s = _real_scheduler(mode="allow", num_blocks=2 + required + watermark, max_num_batched_tokens=8)
    s._split_prefill_decode = True
    s.scheduler_reserve_full_isl = reserve_full
    s.kv_cache_manager.watermark_blocks = watermark
    decode = _request("decode", 8, 4)
    decode.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    prompt = _request("prompt", 24, 2)
    prompt.resumable = True
    s.add_request(prompt)
    s._decode_next = False

    pool = s.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == required + watermark - 1
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == required + watermark
    assert s.schedule().num_scheduled_tokens == {"prompt": 8}


def test_split_prefill_decode_skips_preempted_stale_output():
    s = _real_scheduler(mode="allow", num_blocks=8, max_model_len=64, async_scheduling=True)
    s._split_prefill_decode = True
    decode = _request("decode", 8, 8)
    stale = _request("stale", 8, 8)
    decode.resumable = stale.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    stale.status = RequestStatus.PREEMPTED
    stale.drop_stale_output = False
    stale.num_stale_output_tokens = 1
    s.requests[stale.request_id] = stale
    s.waiting.add_request(stale)
    s._decode_next = False

    # Stale-output preempted request cannot resume yet; decode must run instead of an empty step.
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    # A ready waiting request behind the stale-output head still claims the prefill turn.
    ready = _request("ready", 8, 2)
    ready.resumable = True
    s.add_request(ready)
    assert s.schedule().num_scheduled_tokens == {"ready": 8}


def test_split_prefill_decode_clears_stale_prefill_capacity_bound():
    s = _rotation_scheduler()
    decode = _request("decode", 8, 4)
    decode.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    s.prefill_capacity_bound = True
    s._decode_next = True

    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    assert s.prefill_capacity_bound is False
    assert s._decode_next is False
    s.update_from_output(step, _output(decode))

    prompt = _request("prompt", 8, 2)
    prompt.resumable = True
    s.add_request(prompt)
    # With prefill_capacity_bound cleared, throttle_prefills is honored again.
    deferred, admit_prefills = s._select_prefill_decode_phase(throttle_prefills=True)
    assert deferred == []
    assert admit_prefills is False


def test_split_prefill_decode_updates_phase_after_single_phase_steps():
    s = _rotation_scheduler()
    first = _request("first", 8, 6)
    first.resumable = True
    s._decode_next = False
    s.add_request(first)
    # Prefill-only step sets _decode_next=True so decode runs next when work arrives.
    s.update_from_output(s.schedule(), _output(first))
    assert s._decode_next is True

    # Decode-only step sets _decode_next=False so a newly arriving prefill runs immediately next.
    s.update_from_output(s.schedule(), _output(first))
    assert s._decode_next is False

    second = _request("second", 8, 2)
    second.resumable = True
    s.add_request(second)
    assert s.schedule().num_scheduled_tokens == {"second": 8}


def test_split_prefill_decode_full_isl_respects_non_chunked_budget_and_lookahead():
    # Non-chunked prompt exceeding max_num_batched_tokens must not hold decode even with reserve_full_isl=True.
    s = _real_scheduler(mode="allow", num_blocks=8, max_num_batched_tokens=8)
    s._split_prefill_decode = True
    s.scheduler_reserve_full_isl = True
    s.scheduler_config.enable_chunked_prefill = False
    decode = _request("decode", 4, 4)
    decode.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    too_long = _request("too_long", 12, 2)
    too_long.resumable = True
    s.add_request(too_long)
    s._decode_next = False
    assert s.schedule().num_scheduled_tokens == {"decode": 1}

    # With reserve_full_isl=True and num_lookahead_tokens crossing a block boundary, check both bounds.
    s2 = _real_scheduler(mode="allow", num_blocks=5, max_num_batched_tokens=32)
    s2._split_prefill_decode = True
    s2.scheduler_reserve_full_isl = True
    s2.num_lookahead_tokens = 4
    s2.kv_cache_manager.watermark_blocks = 1
    d2 = _request("d2", 8, 4)
    d2.resumable = True
    s2.add_request(d2)
    s2.update_from_output(s2.schedule(), _output(d2))
    # 16-token prompt needs 1 block for full ISL, but 16 + 4 lookahead needs 2 blocks (+1 watermark = 3).
    p2 = _request("p2", 16, 2)
    p2.resumable = True
    s2.add_request(p2)
    s2._decode_next = False
    pool = s2.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == 2
    step = s2.schedule()
    assert step.num_scheduled_tokens == {"d2": 1}
    s2.update_from_output(step, _output(d2))

    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == 3
    assert s2.schedule().num_scheduled_tokens == {"p2": 16}


def test_split_prefill_decode_accounts_for_pad_spec_decode_on_one_token_resume():
    s = _real_scheduler(mode="allow", num_blocks=5, max_num_batched_tokens=32)
    s._split_prefill_decode = True
    s.num_spec_tokens = 7
    s.dynamic_sd_lookup = None
    s.kv_cache_manager.watermark_blocks = 1
    decode = _request("decode", 8, 4)
    resumed = _request("resumed", 15, 4)
    decode.resumable = resumed.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    s.add_request(resumed)
    s._decode_next = False
    s.update_from_output(s.schedule(), _output(resumed))
    # Simulate resumed sitting in waiting with 15 computed tokens and a 1-token append (total 16).
    s.running.remove(resumed)
    resumed.status = RequestStatus.WAITING
    resumed.num_computed_tokens = 15
    resumed._all_token_ids = list(resumed.prompt_token_ids) + [1]
    resumed.prompt_token_ids = list(resumed._all_token_ids)
    resumed.num_prompt_tokens = 16
    s.waiting.add_request(resumed)
    s._decode_next = False

    # Pool has 5 blocks total: 1 null, 1 decode, 1 resumed, 1 held => 1 free block (== watermark).
    # Unpadded 1-token chunk fits in block 0 (0 new blocks), but pad_spec_decode expands to 1+7=8 tokens (1 new block).
    pool = s.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == 1
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == 2
    assert s.schedule().num_scheduled_tokens == {"resumed": 8}
