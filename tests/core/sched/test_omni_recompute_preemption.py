# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Production scheduling and capacity preemption with the real KV allocator.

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
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import FinishReason
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler, OmniARScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _scheduler(
    mode="fail",
    requires_kv_delivery=False,
    auxiliary=False,
    block_size=16,
    num_blocks=2,
    async_scheduling=False,
    split_prefill_decode=False,
    prefill_schedule_interval=1,
):
    config = VllmConfig()
    # Avoid downloading model weights/config; all scheduler/cache objects are real.
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=64,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        recompute_preemption=mode,
    )
    if split_prefill_decode:
        config.model_config.model_arch = "MiniCPMO45OmniForConditionalGeneration"
        config.model_config.model_stage = "llm"
        config.model_config.session_mode = "duplex"
        config.model_config.stage_id = 0
        config.additional_config = {
            "minicpmo_duplex_split_prefill_decode": True,
            "ar_default_generation_min_batch_size": 4,
            "generation_max_wait_ms": 8,
            "generation_always_wait_target_batch": True,
        }
    config.scheduler_config = SchedulerConfig(
        max_model_len=64,
        max_num_seqs=4 if split_prefill_decode else 2,
        max_num_batched_tokens=64,
        is_encoder_decoder=False,
        prefill_schedule_interval=prefill_schedule_interval,
    )
    config.aux_output_config.enable_return_routed_experts = auxiliary
    config.cache_config = CacheConfig(block_size=block_size, enable_prefix_caching=False)
    # By default: one null block and one usable block, enough only for prefill.
    config.cache_config.num_gpu_blocks = num_blocks
    # Upstream #61452 retired spec-registry manager selection: the group now
    # carries its manager via FullAttentionManager.layer_config, so nothing
    # needs to be pre-registered before constructing the scheduler.
    spec = AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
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
    scheduler_cls = OmniARAsyncScheduler if async_scheduling else OmniARScheduler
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


def _output(*requests):
    ids = [request.request_id for request in requests]
    return ModelRunnerOutput(
        req_ids=ids,
        # req_id_to_index was dropped upstream; the pin derives it from req_ids.
        sampled_token_ids=[[1] for _ in ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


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


@pytest.mark.parametrize("split_prefill_decode", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_split_prefill_decode_keeps_deferred_decode_eligible_for_kv_preemption(split_prefill_decode, async_scheduling):
    scheduler = _scheduler(mode="allow", num_blocks=4, async_scheduling=async_scheduling)
    scheduler._split_prefill_decode = split_prefill_decode
    scheduler._decode_next = False
    scheduler.scheduler_reserve_full_isl = True
    prefill = Request("prefill", list(range(31)), SamplingParams(max_tokens=16), None)
    decode = Request("decode", list(range(17)), SamplingParams(max_tokens=16), None)
    for request, computed in ((prefill, 16), (decode, 17)):
        scheduler.add_request(request)
        scheduler.waiting.remove_requests([request])
        assert scheduler.kv_cache_manager.allocate_slots(request, computed)
        request.num_computed_tokens = computed
        request.status = RequestStatus.RUNNING
        scheduler.running.append(request)
    prefill.is_prefill_chunk = True
    decode.is_prefill_chunk = False
    decode.append_output_token_ids(1)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0

    scheduled = scheduler.schedule()

    assert scheduled.num_scheduled_tokens == {"prefill": 15}
    assert scheduler.running == [prefill]
    assert list(scheduler.waiting) == [decode]
    assert prefill.num_computed_tokens == 31
    assert decode.status == RequestStatus.PREEMPTED
    assert not any(scheduler.kv_cache_manager.get_block_ids(decode.request_id))


def test_split_prefill_decode_coalesces_across_phases_before_selecting_decode():
    scheduler = _scheduler(mode="allow", num_blocks=8, split_prefill_decode=True)
    assert scheduler._generation_min_batch_size == 4
    assert scheduler._generation_max_wait_s == 0.008

    def add(name):
        request = Request(name, [1, 2, 3], SamplingParams(max_tokens=8), None)
        scheduler.add_request(request)
        return request

    first, second = add("decode-1"), add("decode-2")
    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens == {"decode-1": 3, "decode-2": 3}
    scheduler.update_from_output(prefill, _output(first, second))

    add("prefill-1")
    add("prefill-2")
    decode = scheduler.schedule()
    assert decode.num_scheduled_tokens == {"decode-1": 1, "decode-2": 1}
    scheduler.update_from_output(decode, _output(first, second))
    assert scheduler.schedule().num_scheduled_tokens == {"prefill-1": 3, "prefill-2": 3}


def test_decode_continues_until_waiting_prefill_fits_in_kv():
    scheduler = _scheduler(mode="allow", num_blocks=3, split_prefill_decode=True)
    decode = Request("decode", [1, 2, 3], SamplingParams(max_tokens=6), None)
    scheduler.add_request(decode)
    scheduler.update_from_output(scheduler.schedule(), _output(decode))
    prefill = Request("prefill", list(range(25)), SamplingParams(max_tokens=8), None)
    scheduler.add_request(prefill)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 1
    for _ in range(5):
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"decode": 1}
        scheduler.update_from_output(step, _output(decode))
    assert scheduler.schedule().num_scheduled_tokens == {"prefill": 25}


def test_decode_phase_preserves_prefill_throttle():
    scheduler = _scheduler(mode="allow", num_blocks=32, split_prefill_decode=True)
    decodes = [Request(f"d{i}", [1, 2, 3], SamplingParams(max_tokens=8), None) for i in range(2)]
    for request in decodes:
        scheduler.add_request(request)
    scheduler.update_from_output(scheduler.schedule(), _output(*decodes))
    for i in range(2):
        scheduler.add_request(Request(f"p{i}", [4, 5, 6], SamplingParams(max_tokens=8), None))
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"d0": 1, "d1": 1}
    scheduler.update_from_output(first, _output(*decodes))
    assert not scheduler.prefill_capacity_bound
    throttled = scheduler.schedule(throttle_prefills=True)
    assert throttled.num_scheduled_tokens == {"d0": 1, "d1": 1}
    scheduler.update_from_output(throttled, _output(*decodes))
    assert scheduler.schedule().num_scheduled_tokens == {"p0": 3, "p1": 3}


def test_ready_prefill_runs_while_decode_waits_for_its_eligible_step():
    scheduler = _scheduler(mode="allow", num_blocks=8, split_prefill_decode=True)
    decode = Request("decode", [1, 2, 3], SamplingParams(max_tokens=8), None)
    scheduler.add_request(decode)
    initial = scheduler.schedule()
    scheduler.update_from_output(initial, _output(decode))
    decode.next_decode_eligible_step = scheduler.current_step + 2

    prefill = Request("prefill", [4, 5, 6], SamplingParams(max_tokens=8), None)
    scheduler.add_request(prefill)
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"prefill": 3}
    scheduler.update_from_output(step, _output(prefill))
    assert scheduler.schedule().num_scheduled_tokens == {"decode": 1, "prefill": 1}


@pytest.mark.parametrize("max_tokens", [1, 2])
def test_split_prefill_decode_only_selects_async_decode_with_output_budget(max_tokens):
    scheduler = _scheduler(mode="allow", num_blocks=8, split_prefill_decode=True, async_scheduling=True)
    first = Request("first", [1, 2, 3], SamplingParams(max_tokens=max_tokens), None)
    scheduler.add_request(first)
    assert scheduler.schedule().num_scheduled_tokens == {"first": 3}
    assert first.num_output_placeholders == 1

    scheduler.add_request(Request("next", [4, 5, 6], SamplingParams(max_tokens=8), None))
    expected = {"next": 3} if max_tokens == 1 else {"first": 1}
    assert scheduler.schedule().num_scheduled_tokens == expected


@pytest.mark.parametrize(("interval", "throttle"), [(4, False), (1, True)], ids=["local-cadence", "explicit-throttle"])
def test_split_prefill_decode_runs_decode_until_prefill_can_be_admitted(interval, throttle):
    scheduler = _scheduler(mode="allow", num_blocks=8, split_prefill_decode=True, prefill_schedule_interval=interval)
    decoder = Request("decode", [1, 2, 3], SamplingParams(max_tokens=8), None)
    scheduler.add_request(decoder)
    initial = scheduler.schedule()
    assert initial.num_scheduled_tokens == {"decode": 3}
    scheduler.update_from_output(initial, _output(decoder))

    scheduler.add_request(Request("prefill", [4, 5, 6], SamplingParams(max_tokens=8), None))
    engine = EngineCore.__new__(EngineCore)
    engine.prefill_schedule_interval = interval
    engine.num_executed_steps = 1
    for _ in range(3):
        step = scheduler.schedule(throttle_prefills=throttle or engine._should_throttle_prefills())
        engine.num_executed_steps += 1
        assert step.num_scheduled_tokens == {"decode": 1}
        scheduler.update_from_output(step, _output(decoder))
    assert scheduler.schedule(throttle_prefills=engine._should_throttle_prefills()).num_scheduled_tokens == {
        "prefill": 3
    }


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_split_prefill_decode_defers_running_prefill_chunk_during_decode(async_scheduling):
    scheduler = _scheduler(mode="allow", num_blocks=16, split_prefill_decode=True, async_scheduling=async_scheduling)
    decode = Request("decode", list(range(16)), SamplingParams(max_tokens=8), None)
    prefill = Request("prefill", list(range(56)), SamplingParams(max_tokens=8), None)
    scheduler.add_request(decode)
    scheduler.add_request(prefill)

    initial = scheduler.schedule()
    assert initial.num_scheduled_tokens == {"decode": 16, "prefill": 48}
    output = _output(decode, prefill)
    output.sampled_token_ids[1] = []
    scheduler.update_from_output(initial, output)
    assert prefill.status == RequestStatus.RUNNING and prefill.is_prefill_chunk

    decode_step = scheduler.schedule()
    assert decode_step.num_scheduled_tokens == {"decode": 1}
    assert prefill.num_computed_tokens == 48
    scheduler.update_from_output(decode_step, _output(decode))
    assert scheduler.schedule().num_scheduled_tokens == {"prefill": 8}
