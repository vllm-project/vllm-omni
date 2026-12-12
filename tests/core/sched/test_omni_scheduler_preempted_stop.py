# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import OmniChunkTransferAdapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _scheduler(mocker, cls=OmniARAsyncScheduler):
    config = VllmConfig(device_config=DeviceConfig("cpu"))
    model_fields = {
        "stage_id": 0,
        "session_mode": "duplex",
        "async_chunk": False,
        "multimodal_config": None,
        "uses_mrope": False,
        "is_encoder_decoder": False,
        "max_model_len": 64,
        "runner_type": "generate",
        "is_diffusion": False,
        "supports_multimodal_inputs": False,
        "return_sampling_mask": False,
        "skip_tokenizer_init": True,
    }
    config.model_config = mocker.Mock(spec=list(model_fields), **model_fields)
    config.scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=64,
        max_model_len=64,
        is_encoder_decoder=False,
        async_scheduling=cls is OmniARAsyncScheduler,
    )
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = 16
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    cache = KVCacheConfig(
        num_blocks=16,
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
    return cls(config, cache, StructuredOutputManager(config), block_size=16)


def _request(tokens, *, resumable=True):
    return Request("stream", tokens, SamplingParams(max_tokens=16, stop_token_ids=[99]), None, resumable=resumable)


def _output(tokens):
    return ModelRunnerOutput(
        req_ids=["stream"], sampled_token_ids=[tokens], logprobs=None, prompt_logprobs_dict={}, pooler_output=[]
    )


def _waiting(scheduler):
    return [*scheduler.waiting, *scheduler.kv_holding_waiting, *scheduler.async_kv_waiting]


def _preempt_ar_step(scheduler, *, resumable=True):
    request = _request([1, 2, 3], resumable=resumable)
    scheduler.add_request(request)
    scheduler.update_from_output(scheduler.schedule(), _output([10]))
    in_flight = scheduler.schedule()
    scheduler.running.remove(request)
    scheduler._preempt_request(request, timestamp=0.0)
    assert request.status == RequestStatus.PREEMPTED
    assert list(scheduler.waiting) == [request]
    return request, in_flight


@pytest.mark.parametrize("queued_update", [False, True])
def test_preempted_stream_resumes(queued_update, mocker):
    scheduler = _scheduler(mocker)
    assert isinstance(scheduler.waiting, FCFSRequestQueue)
    request, in_flight = _preempt_ar_step(scheduler)
    update = _request([20, 21])
    if queued_update:
        scheduler.add_request(update)
    scheduler.update_from_output(in_flight, _output([99]))
    parked = list(scheduler.waiting)
    if not queued_update:
        assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        scheduler.add_request(update)
    assert request.status == RequestStatus.WAITING
    resumed = scheduler.schedule()
    assert parked == [request]
    assert resumed.num_scheduled_tokens == {"stream": 6}
    assert request.status == RequestStatus.RUNNING
    assert scheduler.running == [request] and not _waiting(scheduler)


@pytest.mark.parametrize("queued_update", [False, True])
def test_preempted_stream_resumes_in_async_kv_waiting(queued_update, mocker):
    scheduler = _scheduler(mocker)
    request, in_flight = _preempt_ar_step(scheduler)
    scheduler.async_kv_waiting.add_request(scheduler.waiting.pop_request())
    update = _request([20, 21])
    if queued_update:
        scheduler.add_request(update)
    scheduler.scheduler_config.max_num_inflight_kv_loads = 1
    connector = mocker.Mock(
        spec=[
            "may_load_async",
            "supports_divergent_local_hybrid_hits",
            "get_num_new_matched_tokens",
            "update_state_after_alloc",
            "get_kv_connector_stats",
            "take_events",
            "build_connector_meta",
        ]
    )
    connector.may_load_async.return_value = True
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.update_state_after_alloc.return_value = None
    connector.get_kv_connector_stats.return_value = None
    connector.take_events.return_value = None
    connector.build_connector_meta.return_value = None
    scheduler.connector = connector

    remove_spy = mocker.spy(scheduler.async_kv_waiting, "remove_requests")
    enqueue_spy = mocker.spy(scheduler, "_enqueue_waiting_request")
    scheduler.update_from_output(in_flight, _output([99]))

    remove_spy.assert_called_once_with({request})
    enqueue_spy.assert_called_once_with(request)
    assert list(scheduler.async_kv_waiting) == [request]
    assert not scheduler.waiting and not scheduler.kv_holding_waiting
    if queued_update:
        assert request.status == RequestStatus.WAITING
        assert not scheduler.deferred_waiting
    else:
        assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        assert scheduler.deferred_waiting == {request}
        assert scheduler.num_waiting_for_streaming_input == 1
        assert not scheduler.schedule().num_scheduled_tokens
        assert scheduler.num_waiting_for_streaming_input == 1
        assert list(scheduler.async_kv_waiting) == [request]
        scheduler.add_request(update)
        assert request.status == RequestStatus.WAITING
        assert scheduler.num_waiting_for_streaming_input == 0
        assert list(scheduler.async_kv_waiting) == [request]
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == {"stream": 6}
    assert request.status == RequestStatus.RUNNING
    assert scheduler.running == [request] and not _waiting(scheduler) and not scheduler.deferred_waiting


@pytest.mark.parametrize("end", ["nonresumable", "sentinel", "overflow"])
def test_preempted_stream_finishes(end, mocker):
    scheduler = _scheduler(mocker)
    request, in_flight = _preempt_ar_step(scheduler, resumable=end != "nonresumable")
    if end == "sentinel":
        scheduler.async_kv_waiting.add_request(scheduler.waiting.pop_request())
        scheduler.deferred_waiting.add(request)
        scheduler.add_request(_request([], resumable=False))
    elif end == "overflow":
        scheduler.add_request(_request([20] * scheduler.max_model_len))
    outputs = scheduler.update_from_output(in_flight, _output([99]))
    expected = FinishReason.ERROR if end == "overflow" else FinishReason.STOP
    assert any(output.finish_reason == expected for output in outputs[0].outputs)
    assert request.request_id not in scheduler.requests
    assert not _waiting(scheduler) and not scheduler.deferred_waiting
    assert not scheduler.schedule().num_scheduled_tokens


@pytest.mark.parametrize("cls", [OmniARAsyncScheduler, OmniGenerationScheduler])
@pytest.mark.parametrize("native", [False, True], ids=["legacy", "native"])
def test_chunk_receiver_resumes_once(cls, native, mocker):
    scheduler = _scheduler(mocker, cls)
    request = _request([1, 2, 3])
    scheduler.add_request(request)
    step = scheduler.schedule()
    scheduler.vllm_config.model_config.stage_id = 1
    if native:
        scheduler._native_resumable = scheduler._native_data_plane = True
        scheduler.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
        scheduler.input_coordinator.segment_finished_req_ids.add("stream")
    else:
        adapter = scheduler.chunk_transfer_adapter = mocker.Mock(spec=OmniChunkTransferAdapter)
        adapter.receives_chunks = True
        adapter.segment_finished_requests = {"stream"}
        adapter.is_done_receiving_chunks.return_value = False
    step.input_segment_finished_req_ids = {"stream"}
    request.status = RequestStatus.WAITING_FOR_CHUNK
    scheduler.running.remove(request)
    scheduler.kv_holding_waiting.add_request(request)
    scheduler.deferred_waiting.add(request)

    enqueue = mocker.spy(scheduler, "_enqueue_waiting_request")
    outputs = scheduler.update_from_output(step, _output([99]))
    enqueue.assert_called_once_with(request)
    assert outputs[0].outputs[0].is_segment_finished
    assert request.status == RequestStatus.WAITING
    assert _waiting(scheduler) == [request] and not scheduler.deferred_waiting


@pytest.mark.parametrize("pending_finish", [False, True])
@pytest.mark.parametrize("resumable", [False, True])
def test_generation_preempted_stop(pending_finish, resumable, mocker):
    scheduler = _scheduler(mocker, OmniGenerationScheduler)
    request = _request([], resumable=resumable)
    scheduler.add_request(request)
    request.status = RequestStatus.PREEMPTED
    step = SchedulerOutput.make_empty()
    if pending_finish:
        scheduler._pending_finish_reqs.append(request)
    else:
        request.num_in_flight_tokens = 1
        step.total_num_scheduled_tokens = 1
        step.num_scheduled_tokens = {"stream": 1}
    if resumable:
        scheduler.add_request(_request([20]))
    outputs = scheduler.update_from_output(step, _output([]))
    [output] = outputs[0].outputs
    assert output.is_segment_finished is resumable
    assert _waiting(scheduler) == ([request] if resumable else [])
    assert not scheduler.deferred_waiting and not scheduler.running
    if resumable:
        assert request.status == RequestStatus.WAITING
        assert scheduler.schedule().num_scheduled_tokens == {"stream": 1}
    else:
        assert request.request_id not in scheduler.requests


@pytest.mark.parametrize("resumable", [False, True], ids=["terminal", "queued-update"])
def test_generation_fast_path_stop(resumable, mocker):
    scheduler = _scheduler(mocker, OmniGenerationScheduler)
    request = _request([1, 2, 3], resumable=resumable)
    scheduler.add_request(request)
    step = scheduler.schedule()
    if resumable:
        scheduler.add_request(_request([20]))
    assert scheduler.running == [request]
    assert request.status == RequestStatus.WAITING

    scheduler.update_from_output(step, _output([]))
    assert request not in scheduler.running
    if resumable:
        assert [*scheduler.waiting, *scheduler.kv_holding_waiting] == [request]
        assert scheduler.schedule().num_scheduled_tokens == {"stream": 1}
        assert scheduler.running == [request]
        assert not _waiting(scheduler)
    else:
        assert request not in _waiting(scheduler)
        assert request.request_id not in scheduler.requests
