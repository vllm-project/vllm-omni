# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Capacity preemption through the production scheduler and real KV allocator.

Only model configuration, runner output and connector I/O are synthetic. No
schedule, finish, allocation or terminal-output method is replaced.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched import omni_ar_scheduler
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.core.sched.preemption_reserve import PreemptionReserve
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput, SchedulingMetadataUpdate

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _scheduler(
    mode="fail",
    requires_kv_delivery=False,
    auxiliary=False,
    block_size=16,
    num_blocks=2,
    max_model_len=64,
    max_num_seqs=2,
    max_num_batched_tokens=64,
    enable_prefix_caching=False,
    sliding_window=None,
    policy="fcfs",
    async_scheduling=None,
    model_overrides=None,
    additional_config=None,
    generation=False,
):
    config = VllmConfig(additional_config=additional_config or {})
    # Avoid downloading model weights/config; all scheduler/cache objects are real.
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=max_model_len,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        recompute_preemption=mode,
        **(model_overrides or {}),
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        is_encoder_decoder=False,
        policy=policy,
        async_scheduling=async_scheduling,
    )
    config.aux_output_config.enable_return_routed_experts = auxiliary
    config.cache_config = CacheConfig(block_size=block_size, enable_prefix_caching=enable_prefix_caching)
    # By default: one null block and one usable block, enough only for prefill.
    config.cache_config.num_gpu_blocks = num_blocks
    # Upstream #61452 retired spec-registry manager selection: the group now
    # carries its manager via FullAttentionManager.layer_config, so nothing
    # needs to be pre-registered before constructing the scheduler.
    spec = AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = (
        FullAttentionManager.layer_config(spec)
        if sliding_window is None
        else SlidingWindowManager.layer_config(spec, sliding_window=sliding_window)
    )
    kv_config = KVCacheConfig(
        num_blocks=num_blocks,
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
    scheduler_cls = omni_ar_scheduler.OmniARAsyncScheduler if async_scheduling else OmniARScheduler
    if generation:
        kv_config.kv_cache_groups = []
        scheduler_cls = OmniGenerationScheduler
    scheduler = scheduler_cls(config, kv_config, Mock(spec=StructuredOutputManager), block_size)
    if requires_kv_delivery:
        connector = Mock(spec=KVConnectorBase_V1)
        connector.requires_kv_delivery = True
        connector.has_pending_block_frees.return_value = False
        connector.get_num_new_matched_tokens.return_value = (0, False)
        connector.request_finished.return_value = (False, None)
        connector.build_connector_meta.return_value = None
        connector.take_events.return_value = ()
        connector.get_kv_connector_stats.return_value = None
        scheduler.connector = connector
        scheduler.requires_kv_delivery = connector.requires_kv_delivery
    return scheduler


def _output(request=None):
    ids = [] if request is None else [request.request_id]
    return ModelRunnerOutput(
        req_ids=ids,
        # req_id_to_index was dropped upstream; the pin derives it from req_ids.
        sampled_token_ids=[] if request is None else [[1]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _chunk_receiver(**overrides):
    """Build a native receiver config with the requested model capabilities."""
    return dict(
        stage_id=2,
        async_chunk=True,
        supports_native_mrv2_data_plane=True,
        stage_connector_config={"extra": {"role": "receiver"}},
        **overrides,
    )


def _schedule_chunk(scheduler, request, size, *, terminal=False):
    """Deliver one input chunk and return the step that consumes it."""
    rid = request.request_id
    scheduler.enqueue_omni_connector_output(
        OmniConnectorOutput(
            chunk_ready_req_ids={rid},
            request_metadata={rid: SchedulingMetadataUpdate(prompt_token_ids=(1,) * size, input_terminal=terminal)},
            chunk_finished_req_ids={rid} if terminal else set(),
        )
    )
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {rid: size}
    return step


def _audio_output(marker, *, pending=False):
    """Identify the emitted chunk and signal whether the model needs another step."""
    return OmniModelRunnerOutput(
        req_ids=["speech"],
        sampled_token_ids=[[]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        multimodal_outputs=[{"audio": [marker]}],
        pending_generation_req_ids={"speech"} if pending else set(),
    )


def _park_speech_stream(*, supports_pending_generation=False):
    """Return a stateful generation scheduler and a stream parked after its first output."""
    scheduler = _scheduler(
        generation=True,
        mode="allow",
        async_scheduling=False,
        model_overrides=_chunk_receiver(
            retains_state_across_chunks=True,
            supports_pending_generation=supports_pending_generation,
        ),
    )
    request = _request("speech", 1, 32)
    request.external_req_id = "speech"
    scheduler.add_request(request)
    first = _schedule_chunk(scheduler, request, 8)
    [row] = scheduler.update_from_output(first, _audio_output(1))[0].outputs
    assert row.multimodal_output == {"audio": [1]}
    idle = scheduler.schedule()
    assert not idle.num_scheduled_tokens
    scheduler.update_from_output(idle, _output())
    assert request.status == RequestStatus.WAITING_FOR_CHUNK
    return scheduler, request


@pytest.mark.parametrize("window", ["waiting", "in_flight"])
def test_generation_reset_preserves_audio_until_delivery(window):
    """A rejected reset while waiting or computing must preserve the final output."""
    scheduler, request = _park_speech_stream()
    if window == "waiting":
        assert not scheduler.reset_prefix_cache(reset_running_requests=True)
        assert scheduler.running == [request]

    last = _schedule_chunk(scheduler, request, 9, terminal=True)
    assert request.status == RequestStatus.RUNNING
    assert request.num_in_flight_tokens == 9
    assert scheduler.reset_prefix_cache()
    if window == "in_flight":
        assert not scheduler.reset_prefix_cache(reset_running_requests=True, reset_connector=True)
    [row] = scheduler.update_from_output(last, _audio_output(2))[0].outputs
    assert row.request_id == "speech"
    assert row.multimodal_output == {"audio": [2]}
    assert row.finish_reason == FinishReason.STOP
    assert not scheduler.requests
    assert scheduler.reset_prefix_cache(reset_running_requests=True, reset_connector=True)


@pytest.mark.parametrize("before_eof", [True, False])
def test_generation_reset_preserves_delivered_chunk_through_empty_eof(before_eof):
    """An empty EOF must finish exactly once on either side of the reset attempt."""
    scheduler, request = _park_speech_stream()
    second = _schedule_chunk(scheduler, request, 9)
    [row] = scheduler.update_from_output(second, _audio_output(2))[0].outputs
    assert row.multimodal_output == {"audio": [2]} and row.finish_reason is None
    assert request.status == RequestStatus.RUNNING and request.num_in_flight_tokens == 0
    if before_eof:
        assert not scheduler.reset_prefix_cache(reset_running_requests=True)
        assert scheduler.running == [request] and request.num_computed_tokens == 9

    scheduler.enqueue_omni_connector_output(OmniConnectorOutput(chunk_finished_req_ids={"speech"}))
    eof = scheduler.schedule()
    assert not eof.num_scheduled_tokens
    if not before_eof:
        assert scheduler._pending_finish_reqs == [request]
        assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    [stop] = scheduler.update_from_output(eof, _output())[0].outputs
    assert stop.finish_reason == FinishReason.STOP and stop.multimodal_output is None
    assert not scheduler.requests and not scheduler.waiting and not scheduler.running
    assert scheduler.reset_prefix_cache(reset_running_requests=True)


def test_generation_reset_before_stateless_chunk_requeue():
    """The last prompt still holds delivered audio input until the next admission pass."""
    scheduler = _scheduler(generation=True, model_overrides=_chunk_receiver(retains_state_across_chunks=False))
    request = _request("speech", 1, 32)
    request.external_req_id = "speech"
    scheduler.add_request(request)
    first = _schedule_chunk(scheduler, request, 8)
    [row] = scheduler.update_from_output(first, _audio_output(1))[0].outputs
    assert row.multimodal_output == {"audio": [1]}
    assert request.status == RequestStatus.RUNNING and request.num_in_flight_tokens == 0
    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.running == [request] and request.num_computed_tokens == 8
    scheduler.enqueue_omni_connector_output(OmniConnectorOutput(chunk_finished_req_ids={"speech"}))
    eof = scheduler.schedule()
    assert not eof.num_scheduled_tokens
    [stop] = scheduler.update_from_output(eof, _output())[0].outputs
    assert stop.finish_reason == FinishReason.STOP and stop.multimodal_output is None


def test_generation_reset_preserves_model_owned_input():
    """The model must be able to finish its pending input after a refused reset."""
    scheduler, request = _park_speech_stream(supports_pending_generation=True)
    second = _schedule_chunk(scheduler, request, 9, terminal=True)
    [row] = scheduler.update_from_output(second, _audio_output(2, pending=True))[0].outputs
    assert row.multimodal_output == {"audio": [2]} and row.finish_reason is None
    assert request.status == RequestStatus.RUNNING and request.num_in_flight_tokens == 0
    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler._generation_pending_inputs == {"speech"}
    last = scheduler.schedule()
    assert last.num_scheduled_tokens == {"speech": 9}
    [stop] = scheduler.update_from_output(last, _audio_output(3))[0].outputs
    assert stop.finish_reason == FinishReason.STOP and stop.multimodal_output == {"audio": [3]}
    assert not scheduler._generation_pending_inputs and not scheduler.requests


@pytest.mark.parametrize("busy_first", [True, False])
def test_generation_reset_checks_all_slots_before_preemption(busy_first):
    """Neither slot nor the connector may change on rejection, regardless of queue order."""
    scheduler = _scheduler(generation=True, requires_kv_delivery=True)
    busy, ready = _request("busy", 4, 8), _request("ready", 4, 8)
    busy.status = ready.status = RequestStatus.RUNNING
    busy.num_in_flight_tokens = 4
    order = [busy, ready] if busy_first else [ready, busy]
    scheduler.running = list(order)
    assert not scheduler.reset_prefix_cache(reset_running_requests=True, reset_connector=True)
    scheduler.connector.reset_cache.assert_not_called()
    assert scheduler.running == order and not scheduler.waiting
    assert all(req.status == RequestStatus.RUNNING for req in order)
    assert busy.num_in_flight_tokens == 4


@pytest.mark.parametrize(
    ("options", "allowed"),
    [
        ({}, True),
        ({"supports_running_prefix_cache_reset": False}, False),
        ({"retains_state_across_chunks": True}, False),
        ({"supports_pending_generation": True}, False),
    ],
)
def test_plain_generation_reset_respects_model_capability(options, allowed):
    """A replayable prefill can finish after reset, while a model veto preserves its progress."""
    scheduler = _scheduler(generation=True, model_overrides=options)
    scheduler.max_num_scheduled_tokens = 4
    request = _request("plain", 8, 8)
    scheduler.add_request(request)
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"plain": 4}
    scheduler.update_from_output(step, _output(request))
    assert request.status == RequestStatus.RUNNING and request.num_in_flight_tokens == 0
    assert scheduler.reset_prefix_cache(reset_running_requests=True) is allowed
    if allowed:
        assert request in scheduler.waiting and request.status == RequestStatus.PREEMPTED
        replay = scheduler.schedule()
        assert replay.num_scheduled_tokens == {"plain": 4}
        assert request.status == RequestStatus.RUNNING
        scheduler.update_from_output(replay, _output(request))
        last = scheduler.schedule()
        assert last.num_scheduled_tokens == {"plain": 4}
        [stop] = scheduler.update_from_output(last, _output(request))[request.client_index].outputs
        assert stop.finish_reason == FinishReason.STOP and not scheduler.requests
    else:
        assert scheduler.running == [request] and request.num_computed_tokens == 4


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_ar_reset_preserves_parked_slot_and_reservation(async_scheduling):
    """Both AR variants must retain a parked request and its original admission."""
    scheduler = _scheduler(num_blocks=8, async_scheduling=async_scheduling, model_overrides=_chunk_receiver())
    request = _request("talk", 1, 16)
    request.external_req_id = "talk"
    scheduler.add_request(request)
    _step(scheduler, _schedule_chunk(scheduler, request, 4))
    assert not scheduler.schedule().num_scheduled_tokens
    assert request.status == RequestStatus.WAITING_FOR_CHUNK
    admission = scheduler._preemption_reserve.admitted["talk"]
    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.running == [request] and request.status == RequestStatus.WAITING_FOR_CHUNK
    assert scheduler._preemption_reserve.admitted["talk"] is admission


def _prefill(scheduler, prompt_len=16):
    request = Request("req-preempt", list(range(prompt_len)), SamplingParams(max_tokens=32), None, client_index=3)
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {request.request_id: prompt_len}
    scheduler.update_from_output(scheduled, _output(request))
    assert request.status == RequestStatus.RUNNING
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    return request


@pytest.mark.parametrize("requires_kv_delivery", [False, True])
@pytest.mark.parametrize("auxiliary", [False, True])
def test_capacity_preemption_emits_one_error_and_frees_state(requires_kv_delivery, auxiliary):
    scheduler = _scheduler(requires_kv_delivery=requires_kv_delivery, auxiliary=auxiliary)
    request = _prefill(scheduler)
    scheduled = scheduler.schedule()
    outputs = scheduler.update_from_output(scheduled, _output())

    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.request_id not in scheduler.requests
    assert not scheduler.running and not scheduler.waiting and not scheduler.kv_holding_waiting
    assert request not in scheduler.deferred_waiting
    assert request not in scheduler._inflight_prefills
    assert not any(scheduler.kv_cache_manager.get_block_ids(request.request_id))
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 1
    assert scheduled.finished_req_ids == {request.request_id}
    assert scheduled.num_scheduled_tokens == {}
    [terminal] = outputs[3].outputs
    assert terminal.finish_reason == FinishReason.ERROR
    assert terminal.new_token_ids == []
    assert "cannot replay" in terminal.stop_reason and "truncated" in terminal.stop_reason
    assert outputs[3].finished_requests == {request.request_id}
    if requires_kv_delivery:
        scheduler.connector.request_finished.assert_called_once()

    if auxiliary:
        assert request.request_id not in scheduler.aux_output_connector._sent_hash_counts
        assert scheduled.aux_output_connector_metadata.finished_requests == (request.request_id,)

    # A late repeat and subsequent empty engine step must not emit ERROR/ABORT twice.
    scheduler._preempt_request(request, 1.0)
    next_step = scheduler.schedule()
    if auxiliary:
        assert next_step.aux_output_connector_metadata.finished_requests == ()
    assert scheduler.update_from_output(next_step, _output()) == {}


@pytest.mark.parametrize("requires_kv_delivery", [False, True])
def test_allow_mode_capacity_preemption_requeues(requires_kv_delivery):
    scheduler = _scheduler("allow", requires_kv_delivery)
    request = _prefill(scheduler)
    scheduled = scheduler.schedule()
    assert request.status == RequestStatus.PREEMPTED
    assert request in scheduler.waiting
    assert request.num_computed_tokens == 0
    assert request.drop_stale_output is requires_kv_delivery
    assert scheduler.update_from_output(scheduled, _output()) == {}


@pytest.mark.parametrize("requires_kv_delivery", [False, True])
def test_explicit_prefix_cache_reset_preserves_resume(requires_kv_delivery):
    scheduler = _scheduler(requires_kv_delivery=requires_kv_delivery)
    # The prompt plus its first sampled token must still fit for reset replay.
    request = _prefill(scheduler, prompt_len=15)
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert request.status == RequestStatus.PREEMPTED
    assert request in scheduler.waiting
    assert request.drop_stale_output
    assert not scheduler._resetting_prefix_cache
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 1
    # The resumed prefill fills the only block, then capacity must fail again:
    # the reset exception cannot leak into a subsequent scheduler iteration.
    scheduled = scheduler.schedule()
    scheduler.update_from_output(scheduled, _output(request))
    outputs = scheduler.update_from_output(scheduler.schedule(), _output())
    [terminal] = outputs[3].outputs
    assert terminal.finish_reason == FinishReason.ERROR


def test_prefix_cache_reset_scope_is_cleared_on_error(monkeypatch):
    scheduler = _scheduler()
    _prefill(scheduler)
    monkeypatch.setattr(scheduler.kv_cache_manager, "reset_prefix_cache", lambda: False)
    with pytest.raises(RuntimeError, match="Failed to reset KV cache"):
        scheduler.reset_prefix_cache(reset_running_requests=True)
    assert not scheduler._resetting_prefix_cache


def _reserve_scheduler(monkeypatch, reserve=True, **kwargs):
    if not reserve:
        monkeypatch.setattr(omni_ar_scheduler, "install_preemption_reserve", lambda *args: None)
    kwargs.setdefault("max_model_len", 256)
    kwargs.setdefault("max_num_seqs", 8)
    kwargs.setdefault("max_num_batched_tokens", 256)
    return _scheduler(**kwargs)


def _request(rid, prompt_len, max_tokens, block_hasher=None, first_token=2):
    request = Request(
        rid,
        list(range(first_token, first_token + prompt_len)),
        SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        None,
        block_hasher=block_hasher,
    )
    request.additional_information = None
    return request


def _run(scheduler, requests, steps=200):
    """Drive schedule / update_from_output, sampling one token once a request's prompt is computed."""
    for request in requests:
        scheduler.add_request(request)
    for _ in range(steps):
        _step(scheduler, scheduler.schedule())
        if not scheduler.requests:
            return
    raise AssertionError("requests did not finish")


def _step(scheduler, scheduled):
    """Apply one step's output: one sampled token per request whose prompt is computed."""
    ids = list(scheduled.num_scheduled_tokens)
    sampled = [
        [1] if scheduler.requests[rid].num_computed_tokens >= scheduler.requests[rid].num_tokens else [] for rid in ids
    ]
    scheduler.update_from_output(
        scheduled,
        ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


@pytest.mark.parametrize("reserve", [True, False])
def test_reserve_queues_requests_that_would_be_preempted(monkeypatch, reserve):
    scheduler = _reserve_scheduler(monkeypatch, reserve, num_blocks=6)
    requests = [_request(f"r{i}", 16, 32) for i in range(3)]
    for request in requests:
        scheduler.add_request(request)
    first = scheduler.schedule()
    if reserve:
        assert set(first.num_scheduled_tokens) == {"r0"}
        assert all(r.status == RequestStatus.WAITING for r in requests[1:])
    else:
        assert set(first.num_scheduled_tokens) == {"r0", "r1", "r2"}
    _step(scheduler, first)
    _run(scheduler, [])
    statuses = [r.status for r in requests]
    if reserve:
        assert statuses == [RequestStatus.FINISHED_LENGTH_CAPPED] * 3
        assert not scheduler._preemption_reserve.admitted
    else:
        assert RequestStatus.FINISHED_ERROR in statuses


@pytest.mark.parametrize("reserve", [True, False])
def test_reserve_covers_the_rest_of_a_chunked_prompt(monkeypatch, reserve):
    scheduler = _reserve_scheduler(monkeypatch, reserve, num_blocks=7, max_num_batched_tokens=32)
    requests = [_request("a", 48, 16), _request("b", 48, 16)]
    _run(scheduler, requests)
    statuses = [r.status for r in requests]
    if reserve:
        assert statuses == [RequestStatus.FINISHED_LENGTH_CAPPED] * 2
    else:
        assert RequestStatus.FINISHED_ERROR in statuses


def test_reserve_admits_requests_that_fit_together_in_one_step(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=11)
    for request in (_request("a", 64, 16), _request("b", 64, 16)):
        scheduler.add_request(request)
    assert set(scheduler.schedule().num_scheduled_tokens) == {"a", "b"}


def test_reset_releases_admission_before_higher_priority_work(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=5, policy="priority")
    old, urgent = _request("old", 16, 32), _request("urgent", 16, 16)
    urgent.priority = -1
    scheduler.add_request(old)
    _step(scheduler, scheduler.schedule())
    scheduler.add_request(urgent)
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert old.status == RequestStatus.PREEMPTED
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 4
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {"urgent": 16}
    _step(scheduler, scheduled)
    _run(scheduler, [])
    assert [old.status, urgent.status] == [RequestStatus.FINISHED_LENGTH_CAPPED] * 2
    assert scheduler._preemption_reserve.max_growth == 32


@pytest.mark.parametrize("num_blocks, first_batch", [(5, {"a"}), (6, {"a"}), (7, {"a", "b"})])
def test_reserve_covers_decode_lookahead_at_block_boundary(monkeypatch, num_blocks, first_batch):
    monkeypatch.setattr(VllmConfig, "num_lookahead_tokens", property(lambda _: 4))
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=num_blocks)
    requests = [_request(rid, 16, 16) for rid in ("a", "b")]
    for request in requests:
        scheduler.add_request(request)
    first = scheduler.schedule()
    assert set(first.num_scheduled_tokens) == first_batch
    _step(scheduler, first)
    _run(scheduler, [])
    assert [r.status for r in requests] == [RequestStatus.FINISHED_LENGTH_CAPPED] * 2


@pytest.mark.parametrize("num_blocks, scheduled", [(6, {"a", "b"}), (7, {"a", "b", "c"})])
def test_reserve_counts_earlier_admissions_of_the_same_step(monkeypatch, num_blocks, scheduled):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=num_blocks)
    for rid in ("a", "b", "c"):
        scheduler.add_request(_request(rid, 16, 16))
    assert set(scheduler.schedule().num_scheduled_tokens) == scheduled


def test_reserve_total_follows_a_later_allocation_of_an_admitted_request(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=101, max_model_len=512, max_num_batched_tokens=512)
    manager, reserve = scheduler.kv_cache_manager, scheduler._preemption_reserve
    a = _request("a", 320, 160)
    assert manager.allocate_slots(a, 160) is not None
    assert reserve.reserved_blocks() == 20
    a.num_computed_tokens = 160
    assert manager.allocate_slots(a, 160) is not None
    assert reserve.reserved_blocks() == 10


def test_reserve_total_is_recomputed_after_a_free_and_at_a_new_step(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=101, max_model_len=512, max_num_batched_tokens=512)
    manager, reserve = scheduler.kv_cache_manager, scheduler._preemption_reserve
    a, b = _request("a", 160, 160), _request("b", 160, 160)
    assert manager.allocate_slots(a, 160) is not None
    assert manager.allocate_slots(b, 160) is not None
    assert reserve.reserved_blocks() == 20
    a.status = RequestStatus.FINISHED_ABORTED
    reserve.on_free(a)
    assert reserve.reserved_blocks() == 10
    b.append_output_token_ids([1] * 200)
    reserve.begin_step()
    assert reserve.reserved_blocks() == 13


def test_reserve_cached_total_matches_a_full_scan(monkeypatch):
    original = PreemptionReserve.reserved_blocks
    checked = 0

    def reserved_blocks(self, caller_reserved=0):
        nonlocal checked
        result = original(self, caller_reserved)
        if not caller_reserved:
            assert result == sum(self._need(entry) for entry in self.admitted.values())
            checked += 1
        return result

    monkeypatch.setattr(PreemptionReserve, "reserved_blocks", reserved_blocks)
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=24, max_num_batched_tokens=64)
    lengths = [(16 + 7 * i % 60, 4 + 11 * i % 44) for i in range(24)]
    _run(scheduler, [_request(f"r{i}", prompt, out) for i, (prompt, out) in enumerate(lengths)], steps=2000)
    assert checked > 50


def test_reserve_counts_held_blocks_and_adds_the_callers_reservation(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=101, max_model_len=512, max_num_batched_tokens=512)
    manager, reserve = scheduler.kv_cache_manager, scheduler._preemption_reserve
    a = _request("a", 160, 320)
    assert manager.allocate_slots(a, 160) is not None
    assert reserve.reserved_blocks() == 20
    assert manager.block_pool.get_num_free_blocks() == 90
    assert manager.allocate_slots(_request("b", 160, 320), 160, reserved_blocks=41) is None
    assert manager.allocate_slots(_request("b", 160, 320), 160, reserved_blocks=40) is not None


def test_reserve_learns_growth_from_normal_finishes_and_clears_on_abort(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=12)
    reserve = scheduler._preemption_reserve
    a, b = _request("a", 16, 32), _request("b", 16, 32)
    scheduler.add_request(a)
    scheduler.add_request(b)
    scheduler.schedule()
    assert set(reserve.admitted) == {"a", "b"}
    scheduler.finish_requests(["a", "b"], RequestStatus.FINISHED_ABORTED)
    assert not reserve.admitted and reserve.max_growth is None
    _run(scheduler, [_request("c", 16, 8)])
    assert reserve.max_growth == 8
    assert reserve.growth(_request("d", 16, 4)) == 4


def test_reserve_growth_beyond_the_estimate_can_still_be_preempted(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=6)
    reserve = scheduler._preemption_reserve
    _run(scheduler, [_request("short", 16, 2)])
    assert reserve.max_growth == 2
    requests = [_request(f"l{i}", 16, 48) for i in range(3)]
    _run(scheduler, requests)
    assert RequestStatus.FINISHED_ERROR in [r.status for r in requests]
    assert not reserve.admitted


def test_first_short_completion_preserves_the_running_request_budget(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=6)
    long = _request("long", 16, 48)
    short = _request("short", 8, 1)
    for request in (long, short):
        scheduler.add_request(request)
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"long": 16, "short": 8}
    _step(scheduler, first)
    assert scheduler._preemption_reserve.max_growth == 1

    later = _request("later", 16, 32)
    scheduler.add_request(later)
    second = scheduler.schedule()
    assert set(second.num_scheduled_tokens) == {"long"}
    assert later.status == RequestStatus.WAITING
    _step(scheduler, second)
    _run(scheduler, [])
    assert all(r.status == RequestStatus.FINISHED_LENGTH_CAPPED for r in (long, short, later))


def test_longer_completion_can_raise_a_running_request_budget(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=8)
    reserve = scheduler._preemption_reserve
    _run(scheduler, [_request("warm", 8, 1)])
    scheduler.add_request(_request("long", 16, 17))
    for _ in range(16):
        _step(scheduler, scheduler.schedule())

    scheduler.add_request(_request("new", 16, 48))
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {"long": 1, "new": 16}
    assert reserve.max_growth == 1
    _step(scheduler, scheduled)
    assert reserve.max_growth == 17
    assert reserve.reserved_blocks() == 2
    _run(scheduler, [])


@pytest.mark.parametrize("num_blocks, first_batch", [(7, {"a": 16, "b": 16}), (6, {"a": 16})])
def test_reserve_counts_prefix_cache_hits_as_covered(monkeypatch, num_blocks, first_batch):
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=num_blocks, enable_prefix_caching=True)
    reserve = scheduler._preemption_reserve
    _run(scheduler, [_request("warm", 48, 1, hasher)])
    requests = [_request("a", 48, 16, hasher), _request("b", 48, 16, hasher)]
    for request in requests:
        scheduler.add_request(request)
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == first_batch
    _step(scheduler, scheduled)
    _run(scheduler, [])
    assert [r.status for r in requests] == [RequestStatus.FINISHED_LENGTH_CAPPED] * 2
    assert not reserve.admitted


def test_reserve_passes_resumable_sessions_through_untracked(monkeypatch):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=101, max_model_len=512, max_num_batched_tokens=512)
    manager, reserve = scheduler.kv_cache_manager, scheduler._preemption_reserve
    manager.allocate_slots(_request("a", 160, 320), 160)
    session = _request("s", 160, 1)
    session.resumable = True
    assert manager.allocate_slots(session, 160, reserved_blocks=80) is not None
    assert "s" not in reserve.admitted


def _end_input(scheduler, rid):
    """Deliver the end-of-input marker for a resumable session through the connector-output consumer.

    The input coordinator is a stub that receives chunks: only the consumer's handling of the marker
    (which clears ``resumable``) is exercised, not chunk delivery.
    """
    from vllm_omni.outputs import OmniConnectorOutput, SchedulingMetadataUpdate

    coordinator, native = scheduler.input_coordinator, scheduler._native_resumable
    scheduler.input_coordinator = Mock(receives_chunks=True)
    scheduler._native_resumable = True
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        request_metadata={rid: SchedulingMetadataUpdate(input_terminal=True)}
    )
    try:
        scheduler._consume_pending_connector_output("ar")
    finally:
        scheduler.input_coordinator, scheduler._native_resumable = coordinator, native
    assert not scheduler.requests[rid].resumable


@pytest.mark.parametrize("reserve", [True, False])
def test_reserve_keeps_a_running_session_exempt_after_its_input_ends(monkeypatch, reserve):
    scheduler = _reserve_scheduler(monkeypatch, reserve=reserve, num_blocks=7, max_model_len=64)
    a, b = _request("a", 16, 32), _request("b", 16, 32, first_token=1000)
    for request in (a, b):
        request.resumable = True
        scheduler.add_request(request)
    _step(scheduler, scheduler.schedule())
    _end_input(scheduler, "a")
    _step(scheduler, scheduler.schedule())
    if reserve:
        assert "a" not in scheduler._preemption_reserve.admitted
    _end_input(scheduler, "b")
    _run(scheduler, [])
    assert [a.status, b.status] == [RequestStatus.FINISHED_LENGTH_CAPPED] * 2
    if reserve:
        assert scheduler._preemption_reserve.max_growth is None
        assert not scheduler._preemption_reserve.sessions
        assert not scheduler._preemption_reserve.admitted


@pytest.mark.parametrize("num_blocks, admitted", [(25, True), (24, False)])
def test_reserve_counts_an_in_flight_prefill_once_with_an_async_kv_load(monkeypatch, num_blocks, admitted):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=num_blocks, max_model_len=512, max_num_seqs=4)
    scheduler.scheduler_config.long_prefill_token_threshold = 16
    lookups = []

    def matched_tokens(request, _):
        if request.request_id != "b":
            return 0, False
        lookups.append(request.request_id)
        return (None, False) if len(lookups) == 1 else (32, True)

    scheduler.connector = _async_load_connector(matched_tokens)
    a, b = _request("a", 160, 160), _request("b", 48, 16, first_token=1000)
    scheduler.add_request(a)
    scheduler.add_request(b)
    _step(scheduler, scheduler.schedule())
    assert a.num_computed_tokens < a.num_prompt_tokens and b.status == RequestStatus.WAITING
    scheduler.schedule()
    assert b.status == (RequestStatus.WAITING_FOR_REMOTE_KVS if admitted else RequestStatus.WAITING)


def _async_load_connector(matched_tokens):
    connector = Mock(spec=KVConnectorBase_V1)
    connector.requires_kv_delivery = False
    connector.has_pending_block_frees.return_value = False
    connector.get_num_new_matched_tokens.side_effect = matched_tokens
    # The pin resolves the restored groups at the adopted prefix endpoint,
    # before block allocation (`skip_zeroing_group_ids` in `allocate_slots`).
    # Every scheduler here owns one full-attention group, id 0, and a load that
    # reports matched tokens restores it.
    connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    connector.get_loaded_kv_cache_group_ids_for_prefix.return_value = (0,)
    connector.request_finished.return_value = (False, None)
    connector.build_connector_meta.return_value = None
    connector.take_events.return_value = ()
    connector.get_kv_connector_stats.return_value = None
    return connector


@pytest.mark.parametrize("num_blocks, admitted", [(8, False), (9, True)])
def test_reserve_counts_async_speculative_headroom_once(monkeypatch, num_blocks, admitted):
    monkeypatch.setattr(VllmConfig, "num_scheduled_spec_tokens", property(lambda _: 2))
    monkeypatch.setattr(VllmConfig, "num_lookahead_tokens", property(lambda _: 4))
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=num_blocks)
    scheduler.connector = _async_load_connector(lambda request, _: (16, True))
    a, b = _request("a", 32, 12), _request("b", 32, 12, first_token=1000)
    scheduler.add_request(a)
    scheduler.add_request(b)
    scheduler.schedule()
    assert scheduler._spec_decode_step_blocks == 1
    assert a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert b.status == (RequestStatus.WAITING_FOR_REMOTE_KVS if admitted else RequestStatus.WAITING)


@pytest.mark.parametrize("mode", ["fail", "allow"])
@pytest.mark.parametrize("received_before_abort", [True, False])
@pytest.mark.parametrize("load_limit", [None, 1])
def test_aborting_parked_load_releases_reservation_for_next_load(mode, received_before_abort, load_limit):
    scheduler = _scheduler(mode=mode, num_blocks=8, max_model_len=128)
    scheduler.connector = _async_load_connector(lambda request, _: (16 if request.request_id == "a" else 32, True))
    scheduler.scheduler_config.max_num_inflight_kv_loads = load_limit
    scheduler._kv_fetch_stages = {}
    a, b = _request("a", 112, 1), _request("b", 48, 16, first_token=1000)
    scheduler.add_request(a)
    scheduler.schedule()
    assert a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler._parked_reserved_blocks == 6
    received = KVConnectorOutput(finished_recving={a.request_id})
    if received_before_abort:
        scheduler._update_from_kv_xfer_finished(received)
    scheduler.finish_requests([a.request_id], RequestStatus.FINISHED_ABORTED)
    pool = scheduler.kv_cache_manager.block_pool
    assert pool.get_num_free_blocks() == (7 if received_before_abort else 6)
    scheduler.add_request(b)
    scheduler.schedule()
    if load_limit == 1 and not received_before_abort:
        assert b.status == RequestStatus.WAITING
        scheduler._update_from_kv_xfer_finished(received)
        scheduler.schedule()
    assert b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert a not in scheduler._parked_reservations
    assert a not in scheduler._kv_fetch_stages
    assert scheduler._parked_reserved_blocks == 1
    if load_limit is None and not received_before_abort:
        scheduler._update_from_kv_xfer_finished(received)
    assert a.request_id not in scheduler.requests
    assert pool.get_num_free_blocks() == 5


@pytest.mark.parametrize("num_blocks, admitted", [(25, True), (24, False)])
def test_reserve_counts_a_parked_async_kv_load_once(monkeypatch, num_blocks, admitted):
    scheduler = _reserve_scheduler(monkeypatch, num_blocks=num_blocks, max_model_len=512, max_num_seqs=4)
    loaded = {"a": 32, "b": 32}
    scheduler.connector = _async_load_connector(lambda request, _: (loaded[request.request_id], True))
    a, b = _request("a", 160, 160), _request("b", 48, 16, first_token=1000)
    scheduler.add_request(a)
    scheduler.add_request(b)
    scheduler.schedule()
    assert a.status == RequestStatus.WAITING_FOR_REMOTE_KVS and scheduler._parked_reservations[a] == 8
    assert b.status == (RequestStatus.WAITING_FOR_REMOTE_KVS if admitted else RequestStatus.WAITING)


@pytest.mark.parametrize(
    "scheduler_blocks, caller_blocks, added",
    [
        (8, 9, 10),
        (20, 21, 0),
        (8, 3, 15),
        (0, 5, 18),
    ],
)
def test_reserve_adds_only_what_the_callers_reservation_does_not_cover(scheduler_blocks, caller_blocks, added):
    reserve = PreemptionReserve(16, 512, {"a": [None, None]}, lambda request: scheduler_blocks)
    reserve.record(_request("a", 160, 160), allocated=True, held=0)
    assert reserve.reserved_blocks(caller_blocks) == added
    assert reserve.reserved_blocks() == 18


@pytest.mark.parametrize("mode, sliding_window", [("allow", None), ("fail", 32)])
def test_reserve_is_installed_only_for_fail_mode_full_attention(mode, sliding_window):
    scheduler = _scheduler(mode, num_blocks=6, sliding_window=sliding_window)
    assert scheduler._preemption_reserve is None
