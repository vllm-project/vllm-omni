# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression coverage for importing a producer's first AR output."""

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import FinishReason
from vllm.v1.engine.detokenizer import BaseIncrementalDetokenizer, IncrementalDetokenizer
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler, OmniARScheduler
from vllm_omni.core.sched.output import OmniNewRequestData
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.pd_continuation import (
    PD_PREFILL_KEY,
    PD_RESUME_KEY,
    PDContinuation,
    apply_pd_sampling_intent,
    apply_pd_sampling_intent_to_pair,
    initial_output_tokens,
    prepend_initial_output,
    validate_pd_sampling,
)
from vllm_omni.entrypoints.pd_utils import PDDisaggregationMixin
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor, OmniRequestState
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _params(**kwargs):
    return SamplingParams(
        temperature=0,
        max_tokens=kwargs.pop("max_tokens", 5),
        extra_args={PD_RESUME_KEY: True, "kv_transfer_params": {"do_remote_prefill": True}},
        **kwargs,
    )


def _request(length=1236, params=None, token=791, stop_string=None, request_id="req"):
    return OmniRequest(
        request_id=request_id,
        prompt_token_ids=list(range(length)),
        sampling_params=params or _params(),
        pooling_params=None,
        pd_continuation=PDContinuation(length, [token], stop_string),
    )


@pytest.mark.parametrize("length", [1, 127, 128, 129, 1236])
def test_consumer_history_extends_sequence_without_claiming_kv_ready(length):
    req = _request(length)
    assert req.num_prompt_tokens == length
    assert req.num_tokens == length + 1
    assert list(req.all_token_ids) == list(range(length)) + [791]
    assert list(req.output_token_ids) == [791]
    assert req.num_computed_tokens == 0
    assert req.max_tokens == 5
    req.num_computed_tokens = length  # Connector acknowledgement.
    assert req.all_token_ids[req.num_computed_tokens] == 791
    assert req.num_tokens - req.num_computed_tokens == 1
    data = OmniNewRequestData.from_request(req, ([1],))
    assert data.prompt_token_ids == list(range(length))
    assert data.initial_output_token_ids == [791]
    data.initial_output_token_ids.append(42)
    assert list(req.output_token_ids) == [791]


def test_continuation_survives_wire_and_request_clone():
    core = OmniEngineCoreRequest(
        request_id="req",
        prompt_token_ids=np.array([1, 2, 3], dtype=np.int32),
        mm_features=None,
        sampling_params=_params(),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        pd_continuation=PDContinuation(3, [791]),
    )
    clone = OmniEngineCoreRequest.from_request(core)
    # v0.34 wire: np.ndarray prompt ids need the production Encoder pairing.
    decoded = MsgpackDecoder(t=OmniEngineCoreRequest).decode(MsgpackEncoder().encode(clone))
    assert decoded.pd_continuation == PDContinuation(3, [791])
    req = OmniRequest.from_engine_core_request(decoded, block_hasher=None)
    assert list(req.output_token_ids) == [791]
    assert req.num_computed_tokens == 0


def test_producer_preserves_logical_sampling_masks_and_limits():
    sp = _params(max_tokens=19, min_tokens=7, stop_token_ids=[42], stop=["STOP"], repetition_penalty=1.1)
    p = PDDisaggregationMixin._prepare_prefill_sampling_params("req", sp)
    assert (p.max_tokens, p.min_tokens, p.stop_token_ids) == (19, 7, [42])
    assert p.all_stop_token_ids == sp.all_stop_token_ids
    assert p.repetition_penalty == 1.1
    assert p.stop == []
    assert not p.detokenize
    assert p.extra_args[PD_PREFILL_KEY]
    assert p.extra_args["kv_transfer_params"]["do_remote_decode"]
    assert not p.extra_args["kv_transfer_params"]["do_remote_prefill"]
    assert sp.stop == ["STOP"]
    assert PD_PREFILL_KEY not in sp.extra_args


def test_legacy_pd_preparation_unchanged():
    original = SamplingParams(max_tokens=9, stop_token_ids=[42], stop=["STOP"])
    p = PDDisaggregationMixin._prepare_prefill_sampling_params("req", original)
    assert p.max_tokens == p.min_tokens == 1
    assert p.stop == p.stop_token_ids == []
    assert original.max_tokens == 9


@pytest.mark.parametrize("first_token", [42, 791])
def test_producer_stops_after_one_sample_with_transport_length_reason(first_token):
    p = PDDisaggregationMixin._prepare_prefill_sampling_params("req", _params(stop_token_ids=[42]))
    req = OmniRequest("req", [1, 2, 3], p, None)
    req.status = RequestStatus.RUNNING
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler._spec_token_placeholders = []
    scheduler.max_model_len = 4096
    tokens, stopped = scheduler._update_request_with_output(req, [first_token])
    assert tokens == [first_token] and stopped
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert list(req.output_token_ids) == [first_token]


def test_initial_token_emitted_once_and_included_in_limit():
    req = _request(params=_params(max_tokens=2))
    assert prepend_initial_output(req, [], False) == []  # Connector progress is not an output.
    req.append_output_token_ids(1217)
    assert check_stop(req, 4096)
    assert prepend_initial_output(req, [1217], True) == [791, 1217]
    assert list(req.output_token_ids) == [791, 1217]
    assert prepend_initial_output(req, [], True) == []
    assert req.num_output_tokens == req.max_tokens == 2


def test_history_is_preserved_after_recompute_preemption():
    req = _request()
    req.append_output_token_ids([1217, 596])
    req.num_computed_tokens = 0
    assert initial_output_tokens(req) == [791, 1217, 596]
    assert OmniNewRequestData.from_request(req, ([2, 3],)).initial_output_token_ids == [791, 1217, 596]


def test_non_pd_history_and_outputs_are_unchanged():
    req = OmniRequest("normal", [1, 2], SamplingParams(), None)
    assert initial_output_tokens(req) == []
    assert prepend_initial_output(req, [791], False) == [791]
    assert req.num_output_tokens == 0


class _Queue(list):
    def remove_requests(self, requests):
        for req in requests:
            if req in self:
                self.remove(req)


def _receiver(req, scheduler_cls=OmniARScheduler):
    scheduler = scheduler_cls.__new__(scheduler_cls)
    scheduler.vllm_config = SimpleNamespace(kv_transfer_config=None)
    scheduler.defer_block_free = False
    scheduler._hold_payloadless_outputs = False
    scheduler._spec_token_placeholders = []
    scheduler.max_model_len = 4096
    scheduler.prefix_replay_tokens = 0
    scheduler.prefix_replay_group_ids = ()
    scheduler._new_prompt_len_snapshot = {}
    scheduler.requests = {req.request_id: req}
    scheduler.waiting = _Queue([req])
    scheduler.skipped_waiting = _Queue()
    scheduler.finished_recving_kv_req_ids = set()
    scheduler.failed_recving_kv_req_ids = set()
    scheduler._pd_completed_outputs = []
    scheduler._outputs_awaiting_stage_payload = {}
    scheduler._kv_wait_start_ts = {}
    scheduler._free_request = Mock(return_value=({"kv_ready": True}, None))
    scheduler.connector = Mock(spec=KVConnectorBase_V1)
    scheduler.connector.get_loaded_kv_cache_group_ids_for_prefix.return_value = ()
    scheduler.kv_cache_manager = SimpleNamespace(cache_blocks=Mock(), estimate_cached_tokens=Mock(return_value=0))
    req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    req.num_computed_tokens = req.pd_continuation.prompt_len
    return scheduler


def _real_receive_scheduler():
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=4096,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        recompute_preemption="fail",
        enforce_eager=False,
        stage_id=1,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        is_encoder_decoder=False,
        policy="fcfs",
    )
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = 256
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    kv_config = KVCacheConfig(
        num_blocks=256,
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
    scheduler = OmniARScheduler(config, kv_config, Mock(spec=StructuredOutputManager), 16)
    scheduler.connector = None
    scheduler.requires_kv_delivery = False
    return scheduler


def test_first_decode_step_is_receive_only_until_kv_ack():
    scheduler = _real_receive_scheduler()
    req = _request()
    scheduler.add_request(req)
    assert req._pd_kv_pending is True

    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {"req": 1}
    assert scheduled.pd_receive_only_req_ids == {"req"}
    assert scheduled.pd_kv_expected_seq_lens == {"req": req.pd_continuation.prompt_len}

    outputs = scheduler.update_from_output(
        scheduled,
        OmniModelRunnerOutput(
            req_ids=["req"],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            pd_kv_ready_req_ids={"req"},
        ),
    )
    assert not outputs
    assert req._pd_kv_pending is False
    assert req.num_computed_tokens == req.pd_continuation.prompt_len

    next_scheduled = scheduler.schedule()
    assert next_scheduled.num_scheduled_tokens == {"req": 1}
    assert not next_scheduled.pd_receive_only_req_ids


def test_pd_receive_step_is_isolated_from_ordinary_requests():
    scheduler = _real_receive_scheduler()
    pd_request = _request(length=16)
    ordinary = OmniRequest(
        request_id="other",
        prompt_token_ids=list(range(8)),
        sampling_params=SamplingParams(temperature=0, max_tokens=5),
        pooling_params=None,
    )
    scheduler.add_request(pd_request)
    scheduler.add_request(ordinary)

    scheduled = scheduler.schedule()

    assert scheduled.num_scheduled_tokens == {"req": 1}
    assert scheduled.pd_receive_only_req_ids == {"req"}
    assert "other" not in scheduled.num_scheduled_tokens
    assert any(request.request_id == "other" for request in scheduler.waiting)


def test_pd_started_receive_overlaps_ordinary_decode_and_polls_pending():
    scheduler = _real_receive_scheduler()
    pd_request = _request(length=16)
    ordinary = OmniRequest(
        request_id="other",
        prompt_token_ids=list(range(8)),
        sampling_params=SamplingParams(temperature=0, max_tokens=5),
        pooling_params=None,
    )
    scheduler.add_request(pd_request)
    scheduler.add_request(ordinary)

    start = scheduler.schedule()
    assert start.num_scheduled_tokens == {"req": 1}
    scheduler.update_from_output(
        start,
        OmniModelRunnerOutput(
            req_ids=["req"],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            pd_kv_pending_req_ids={"req"},
        ),
    )
    assert pd_request._pd_kv_pending is True
    assert pd_request._pd_kv_receive_started is True
    assert pd_request.num_computed_tokens == pd_request.pd_continuation.prompt_len

    overlap = scheduler.schedule()

    assert overlap.pd_receive_only_req_ids == {"req"}
    assert "req" in overlap.num_scheduled_tokens
    assert "other" in overlap.num_scheduled_tokens

    # The worker drops the still-pending continuation row but forwards the
    # ordinary request. Its pending ack must not make scheduler index a missing
    # sampled-token row for the continuation.
    scheduler.update_from_output(
        overlap,
        OmniModelRunnerOutput(
            req_ids=["other"],
            sampled_token_ids=[[123]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            pd_kv_pending_req_ids={"req"},
        ),
    )

    assert pd_request._pd_kv_pending is True
    assert pd_request._pd_kv_receive_started is True
    assert pd_request.num_computed_tokens == pd_request.pd_continuation.prompt_len
    assert ordinary.num_computed_tokens > 0 or ordinary.num_output_tokens > 0


def test_pending_pd_receive_preemption_restarts_receive_admission():
    scheduler = _real_receive_scheduler()
    # The helper models an AR stage that cannot replay; preemption would finish
    # the request.  This test exercises the requeueing path instead.
    scheduler.recompute_preemption_fails = False
    req = _request(length=16)
    scheduler.add_request(req)

    start = scheduler.schedule()
    scheduler.update_from_output(
        start,
        OmniModelRunnerOutput(
            req_ids=["req"],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            pd_kv_pending_req_ids={"req"},
        ),
    )
    assert req in scheduler.running
    assert req._pd_kv_pending is True
    assert req._pd_kv_receive_started is True

    # The base scheduler expects the caller to remove the victim before
    # calling _preempt_request().
    scheduler.running.remove(req)
    scheduler._preempt_request(req, 0.0)

    assert req.status == RequestStatus.PREEMPTED
    assert req._pd_kv_pending is True
    assert req._pd_kv_receive_started is False
    assert req in scheduler.waiting

    resumed = scheduler.schedule()

    assert resumed.pd_receive_only_req_ids == {"req"}
    assert "req" in resumed.num_scheduled_tokens


def test_pd_receive_step_yields_when_worker_slots_are_full():
    scheduler = _real_receive_scheduler()  # max_num_seqs=4
    for i in range(4):
        scheduler.add_request(
            OmniRequest(
                request_id=f"other{i}",
                prompt_token_ids=list(range(8)),
                sampling_params=SamplingParams(temperature=0, max_tokens=5),
                pooling_params=None,
            )
        )
    first = scheduler.schedule()
    assert set(first.num_scheduled_tokens) == {f"other{i}" for i in range(4)}
    scheduler.update_from_output(
        first,
        OmniModelRunnerOutput(
            req_ids=list(first.num_scheduled_tokens),
            sampled_token_ids=[[123] for _ in first.num_scheduled_tokens],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    pd_request = _request(length=16, request_id="pd-full")
    scheduler.add_request(pd_request)
    full = scheduler.schedule()

    # The worker is at capacity: let ordinary decode make progress and leave
    # the continuation waiting rather than admitting an unready row it cannot
    # hold in its request-state pool.
    assert set(full.num_scheduled_tokens) == {f"other{i}" for i in range(4)}
    assert not full.pd_receive_only_req_ids
    assert "pd-full" not in scheduler.running
    scheduler.update_from_output(
        full,
        OmniModelRunnerOutput(
            req_ids=list(full.num_scheduled_tokens),
            sampled_token_ids=[[123] for _ in full.num_scheduled_tokens],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    scheduler.finish_requests("other0", RequestStatus.FINISHED_ABORTED)
    receive = scheduler.schedule()
    assert receive.pd_receive_only_req_ids == {"pd-full"}
    assert receive.num_scheduled_tokens == {"pd-full": 1}


def test_pd_receive_step_admits_only_free_worker_slots():
    scheduler = _real_receive_scheduler()  # max_num_seqs=4
    for i in range(3):
        scheduler.add_request(
            OmniRequest(
                request_id=f"other{i}",
                prompt_token_ids=list(range(8)),
                sampling_params=SamplingParams(temperature=0, max_tokens=5),
                pooling_params=None,
            )
        )
    first = scheduler.schedule()
    scheduler.update_from_output(
        first,
        OmniModelRunnerOutput(
            req_ids=list(first.num_scheduled_tokens),
            sampled_token_ids=[[123] for _ in first.num_scheduled_tokens],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    scheduler.add_request(_request(length=16, request_id="pd-a"))
    scheduler.add_request(_request(length=16, request_id="pd-b"))

    receive = scheduler.schedule()

    assert len(receive.pd_receive_only_req_ids) == 1
    assert receive.pd_receive_only_req_ids <= {"pd-a", "pd-b"}
    assert not any(req_id.startswith("other") for req_id in receive.num_scheduled_tokens)


def test_terminal_y1_from_stop_string_emits_y1_as_length():
    scheduler = _real_receive_scheduler()
    req = _request(length=16, stop_string="STOP")
    scheduler.add_request(req)

    receive = scheduler.schedule()
    assert receive.pd_receive_only_req_ids == {"req"}
    scheduler.update_from_output(
        receive,
        OmniModelRunnerOutput(
            req_ids=["req"],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            pd_kv_ready_req_ids={"req"},
        ),
    )
    assert req._pd_terminal_y1 is True

    decode = scheduler.schedule()
    assert decode.num_scheduled_tokens == {"req": 1}
    assert not decode.pd_receive_only_req_ids
    result = scheduler.update_from_output(
        decode,
        OmniModelRunnerOutput(
            req_ids=["req"],
            sampled_token_ids=[[123]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    output = result[req.client_index].outputs[0]
    assert output.new_token_ids == [791]
    assert output.finish_reason == FinishReason.LENGTH
    assert output.stop_reason is None
    assert req.status == RequestStatus.FINISHED_STOPPED
    assert req.stop_reason == "STOP"


def test_failed_pd_receive_emits_error_and_unblocks_scheduler():
    scheduler = _real_receive_scheduler()
    req = _request(length=16)
    scheduler.add_request(req)
    scheduled = scheduler.schedule()
    assert scheduled.pd_receive_only_req_ids == {"req"}

    outputs = scheduler.update_from_output(
        scheduled,
        OmniModelRunnerOutput(
            req_ids=["req"],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            pd_kv_failed_req_ids={"req": "shape_mismatch"},
        ),
    )

    assert "req" not in scheduler.requests
    assert req._pd_kv_pending is False
    assert req.num_computed_tokens == req.pd_continuation.prompt_len
    output = outputs[req.client_index].outputs[0]
    assert output.finish_reason == FinishReason.ERROR
    assert output.stop_reason == "shape_mismatch"
    assert not scheduler.schedule().num_scheduled_tokens


@pytest.mark.parametrize(
    "params,token,stop_string,reason",
    [
        ({"max_tokens": 1}, 791, None, FinishReason.LENGTH),
        ({"stop_token_ids": [42]}, 42, None, FinishReason.STOP),
        ({"stop": ["STOP"]}, 791, "STOP", FinishReason.LENGTH),
    ],
)
@pytest.mark.parametrize("scheduler_cls", [OmniARScheduler, OmniARAsyncScheduler])
def test_terminal_first_token_waits_for_kv_then_finishes_without_forward(
    params, token, stop_string, reason, scheduler_cls
):
    req = _request(params=_params(**params), token=token, stop_string=stop_string)
    scheduler = _receiver(req, scheduler_cls)
    scheduler._finish_pd_terminal_receives()
    scheduler._free_request.assert_not_called()
    assert scheduler.waiting == [req]
    scheduler.finished_recving_kv_req_ids.add("req")
    scheduler._finish_pd_terminal_receives()
    assert not scheduler.waiting
    scheduler._free_request.assert_called_once_with(req)
    client, output = scheduler._pd_completed_outputs[0]
    assert client == req.client_index
    assert output.new_token_ids == [token]
    assert output.finish_reason == reason
    assert req.num_computed_tokens == 1236  # No y1 forward or extra sampling.
    assert req.num_output_placeholders == 0
    assert not req.pd_output_prefix_pending
    scheduler._finish_pd_terminal_receives()
    assert len(scheduler._pd_completed_outputs) == 1


@pytest.mark.parametrize("token", [2, 3])
@pytest.mark.parametrize("scheduler_cls", [OmniARScheduler, OmniARAsyncScheduler])
def test_processed_eos_first_token_waits_for_kv_then_finishes(token, scheduler_cls):
    logical = _params(max_tokens=8)
    producer = PDDisaggregationMixin._prepare_prefill_sampling_params("req", logical)
    producer.update_from_generation_config({"eos_token_id": [2, 3]}, eos_token_id=2)
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator._pd_kv_params = {}
    orchestrator._pd_bootstrap_addr = "127.0.0.1:25201"
    orchestrator._pd_prefill_engine_id = "prefill-engine"
    decode = orchestrator._build_pd_decode_params("req", logical, SimpleNamespace(sampling_params=producer))
    req = _request(params=decode, token=token)
    scheduler = _receiver(req, scheduler_cls)

    scheduler._finish_pd_terminal_receives()
    scheduler._free_request.assert_not_called()
    assert scheduler.waiting == [req]

    scheduler.finished_recving_kv_req_ids.add("req")
    scheduler._finish_pd_terminal_receives()
    assert not scheduler.waiting
    assert req.num_computed_tokens == req.pd_continuation.prompt_len
    assert req.num_output_tokens == 1
    assert not req.pd_output_prefix_pending
    assert scheduler._pd_completed_outputs[0][1].new_token_ids == [token]
    assert scheduler._pd_completed_outputs[0][1].finish_reason == FinishReason.STOP
    scheduler._finish_pd_terminal_receives()
    assert len(scheduler._pd_completed_outputs) == 1


def test_nonterminal_continuation_uses_upstream_full_kv_receive():
    req = _request()
    scheduler = _receiver(req)
    scheduler.finished_recving_kv_req_ids.add("req")
    scheduler._finish_pd_terminal_receives()
    assert scheduler.waiting == [req]
    scheduler._update_waiting_for_remote_kv(req)
    assert req.num_computed_tokens == 1236  # Upstream must not back off to 1235.
    assert "req" not in scheduler.finished_recving_kv_req_ids


def test_incomplete_receive_rejected(monkeypatch):
    req = _request()
    scheduler = _receiver(req)
    monkeypatch.setattr(Scheduler, "_update_waiting_for_remote_kv", lambda self, req: None)
    req.num_computed_tokens = 1235
    with pytest.raises(RuntimeError, match="complete prompt KV"):
        scheduler._update_waiting_for_remote_kv(req)


@pytest.mark.parametrize("tokens", [[], [1, 2], [-1], [True]])
def test_malformed_handoff_rejected(tokens):
    with pytest.raises(ValueError, match="exactly one"):
        PDContinuation(3, tokens).validate([1, 2, 3])


@pytest.mark.parametrize("kwargs", [{"temperature": 0.5}, {"n": 2}, {"logprobs": 1}, {"prompt_logprobs": 1}])
def test_unsupported_sampling_is_explicit(kwargs):
    params = SamplingParams(temperature=0)
    for key, value in kwargs.items():
        setattr(params, key, value)
    with pytest.raises(ValueError):
        validate_pd_sampling(params)


@pytest.mark.parametrize("cumulative", [None, [791]])
def test_handoff_extracts_actual_completion(cumulative):
    completion = SimpleNamespace(token_ids=[791], cumulative_token_ids=cumulative, finish_reason="length")
    output = SimpleNamespace(outputs=[completion])
    handoff = PDContinuation.from_output(output, [1, 2, 3])
    assert handoff.token_ids == [791]
    assert handoff.prompt_len == 3
    handoff.token_ids.append(42)
    assert completion.token_ids == [791]


@pytest.mark.parametrize("outputs", [[], [SimpleNamespace(finish_reason="abort", token_ids=[791])]])
def test_missing_or_failed_producer_cannot_resume(outputs):
    with pytest.raises(ValueError):
        PDContinuation.from_output(SimpleNamespace(outputs=outputs), [1, 2, 3])


def test_prompt_length_mismatch_rejected():
    with pytest.raises(ValueError, match="complete original prompt"):
        PDContinuation(4, [791]).validate([1, 2, 3])


def test_failed_receive_does_not_allow_recomputation():
    scheduler = _receiver(_request())
    scheduler.failed_recving_kv_req_ids.add("req")
    with pytest.raises(RuntimeError, match="KV load failed"):
        scheduler._update_waiting_for_remote_kv(scheduler.requests["req"])


@pytest.mark.parametrize("unsupported", ["speculation", "pp", "dcp", "pcp", "resumable"])
def test_unsupported_scheduler_modes_rejected_before_admission(monkeypatch, unsupported):
    scheduler = _receiver(_request())
    scheduler.scheduler_config = SimpleNamespace(async_scheduling=False)
    scheduler.vllm_config = SimpleNamespace(
        speculative_config=object() if unsupported == "speculation" else None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2 if unsupported == "pp" else 1,
            decode_context_parallel_size=2 if unsupported == "dcp" else 1,
            prefill_context_parallel_size=2 if unsupported == "pcp" else 1,
        ),
    )
    scheduler.requests["req"].resumable = unsupported == "resumable"
    admitted = Mock()
    monkeypatch.setattr(Scheduler, "add_request", admitted)
    with pytest.raises(ValueError, match="PP/CP=1"):
        scheduler.add_request(scheduler.requests["req"])
    admitted.assert_not_called()


@pytest.mark.parametrize(
    ("producer", "message"),
    [
        (False, "continuation decode requires synchronous scheduling"),
        (True, "producer requires synchronous scheduling"),
    ],
)
def test_async_admission_rejects_pd_continuation(monkeypatch, producer, message):
    req = _request()
    if producer:
        params = PDDisaggregationMixin._prepare_prefill_sampling_params("req", _params())
        req = OmniRequest("req", [1, 2, 3], params, None)
    scheduler = OmniARAsyncScheduler.__new__(OmniARAsyncScheduler)
    scheduler.requests = {}
    scheduler.max_model_len = 4096
    scheduler.scheduler_config = SimpleNamespace(async_scheduling=True)
    scheduler.vllm_config = SimpleNamespace(
        speculative_config=None, parallel_config=SimpleNamespace(pipeline_parallel_size=1)
    )
    admitted = Mock()
    monkeypatch.setattr(Scheduler, "add_request", admitted)
    with pytest.raises(ValueError, match=message):
        scheduler.add_request(req)
    admitted.assert_not_called()


def _async_decode_step(scheduler, req):
    # Exercise the real AsyncScheduler MRO, including upstream computed-token
    # advancement and one placeholder for each scheduled (not imported) output.
    scheduler.defer_block_free = False
    scheduler.current_step = 0  # v0.34 async scheduler reads next_decode_eligible_step
    scheduler.decode_stagger = 1
    scheduler._inflight_prefills = set()
    scheduler.enable_return_routed_experts = False
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.use_v2_model_runner = False
    output = SimpleNamespace(
        num_scheduled_tokens={req.request_id: 1},
        scheduled_spec_decode_tokens={},
        num_spec_tokens_to_schedule=0,
        has_structured_output_requests=False,
        has_structured_output_spec_decode=False,
        pending_structured_output_tokens=False,
    )
    scheduler._update_after_schedule(output)


@pytest.mark.parametrize("length", [1279, 1280, 1281])
def test_async_two_token_limit_counts_imported_token_without_placeholder(length):
    req = _request(length, params=_params(max_tokens=2))
    scheduler = _receiver(req, OmniARAsyncScheduler)
    scheduler.finished_recving_kv_req_ids.add("req")
    scheduler._update_waiting_for_remote_kv(req)
    req.status = RequestStatus.RUNNING
    assert req.num_output_placeholders == 0
    _async_decode_step(scheduler, req)
    assert req.num_computed_tokens == length + 1
    assert req.num_output_placeholders == 1
    tokens, stopped = scheduler._update_request_with_output(req, [1217])
    assert stopped and req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert req.num_output_placeholders == 0
    assert scheduler._get_confirmed_num_computed_tokens(req) == length + 1
    assert prepend_initial_output(req, tokens, stopped) == [791, 1217]
    assert req.num_output_tokens == 2


def test_async_inflight_decode_keeps_confirmed_kv_and_emits_prefix_once():
    req = _request(params=_params(max_tokens=8, stop_token_ids=[42]))
    scheduler = _receiver(req, OmniARAsyncScheduler)
    req.status = RequestStatus.RUNNING
    _async_decode_step(scheduler, req)
    _async_decode_step(scheduler, req)  # Another step submitted before y2 arrives.
    assert req.num_output_placeholders == 2
    tokens, stopped = scheduler._update_request_with_output(req, [1217])
    assert not stopped
    assert req.num_output_placeholders == 1
    assert scheduler._get_confirmed_num_computed_tokens(req) == 1237
    assert prepend_initial_output(req, tokens, stopped) == [791, 1217]
    _async_decode_step(scheduler, req)
    tokens, stopped = scheduler._update_request_with_output(req, [42])
    assert stopped
    assert prepend_initial_output(req, tokens, stopped) == [42]
    assert list(req.output_token_ids) == [791, 1217, 42]
    # The extra in-flight forward is not part of the KV exported at the stop.
    # v0.34 async path does not publish cache blocks here (upstream
    # AsyncScheduler has no cache_blocks call; block publication happens via
    # the KV extraction/free path), so only the confirmed count is asserted.
    assert scheduler._get_confirmed_num_computed_tokens(req) == 1238


# v0.34 removed the V1 ``OmniGPUModelRunner._build_model_sampler_output_
# token_ids`` (worker/gpu_model_runner.py) that the v0.32-era
# ``test_async_model_sampler_history_preserves_imported_token_across_batch_
# reorder`` pinned; that test was dropped in the v0.34 rebase. Imported y1
# history for PD decode is preserved by the scheduler/output path covered in
# ``test_async_inflight_decode_keeps_confirmed_kv_and_emits_prefix_once``.


def test_terminal_prefill_stats_are_finalized_before_kv_release():
    req = _request(params=_params(max_tokens=1))
    scheduler = _receiver(req)
    scheduler.finished_recving_kv_req_ids.add("req")
    stats = Mock()
    req.prefill_stats = stats

    def free(request):
        scheduler.kv_cache_manager.estimate_cached_tokens.assert_called_once_with(request)
        stats.finalize.assert_called_once_with(0)
        return {"kv_ready": True}, None

    scheduler._free_request.side_effect = free
    scheduler._finish_pd_terminal_receives()
    assert scheduler._pd_completed_outputs[0][1].prefill_stats is stats


class _TextDetokenizer(BaseIncrementalDetokenizer):
    def decode_next(self, next_token_id):
        return {791: "beforeSTOPafter", 1217: " next"}[next_token_id]


@pytest.mark.parametrize("include_stop", [False, True])
@pytest.mark.parametrize("min_tokens", [0, 1])
def test_first_token_string_stop_uses_normal_detokenizer_semantics(monkeypatch, include_stop, min_tokens):
    req = _request(params=_params(stop=["STOP"], include_stop_str_in_output=include_stop, min_tokens=min_tokens))
    processor = MultimodalOutputProcessor.__new__(MultimodalOutputProcessor)
    processor.request_states = {}
    processor.external_req_ids = defaultdict(list)
    processor.tokenizer = object()
    processor.log_stats, processor.tracing_enabled, processor.stream_interval = False, False, 1
    processor.collect_stats = False
    processor.admission_stats = None
    state = SimpleNamespace(external_req_id="req")
    monkeypatch.setattr(OmniRequestState, "from_new_request", Mock(return_value=state))
    monkeypatch.setattr(
        IncrementalDetokenizer,
        "from_new_request",
        classmethod(lambda cls, tokenizer, request: _TextDetokenizer(request)),
    )
    processor.add_request(req, prompt=None)
    assert processor.request_states["req"] is state
    assert req.pd_continuation.stop_string == ("STOP" if min_tokens == 0 else None)
    if min_tokens == 0:
        scheduler = _receiver(req)
        scheduler.finished_recving_kv_req_ids.add("req")
        scheduler._finish_pd_terminal_receives()
        output = scheduler._pd_completed_outputs[0][1]
        detector = _TextDetokenizer(req)
        stop = detector.update(output.new_token_ids, stop_terminated=output.finish_reason == FinishReason.STOP)
        assert stop == "STOP"
        assert detector.output_token_ids == [791]
        assert detector.get_next_output_text(True, True) == ("beforeSTOP" if include_stop else "before")
        assert detector.get_next_output_text(True, True) == ""  # No duplicate delta.


@pytest.mark.parametrize("scheduler_cls", [OmniARScheduler, OmniARAsyncScheduler])
def test_terminal_output_flushes_on_transfer_only_step_and_releases_kv_once(scheduler_cls):
    req = _request(params=_params(max_tokens=1))
    scheduler = _receiver(req, scheduler_cls)
    scheduler.finished_recving_kv_req_ids.add("req")
    scheduler._finish_pd_terminal_receives()
    scheduler.perf_metrics = None
    scheduler.connector = None
    scheduler.active_kv_transfers = {"req"}
    scheduler.waiting_for_transfer_free = {"req"}
    scheduler._kv_transfer_req_ids = set()
    scheduler.transfer_triggered_requests = {"req"}
    scheduler.pending_stop_after_extraction = set()
    scheduler.finished_req_ids_dict = defaultdict(set, {req.client_index: {"req"}})
    scheduler.kv_cache_manager.free = Mock()
    scheduler.kv_cache_manager.take_events = Mock(return_value=None)
    scheduler.make_stats = Mock(return_value=None)
    scheduler._capture_omni_connector_output = Mock()
    schedule = SimpleNamespace(num_scheduled_tokens={})
    worker = SimpleNamespace(
        sampled_token_ids=[],
        req_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        kv_extracted_req_ids=["req"],
    )
    result = scheduler.update_from_output(schedule, worker)
    assert len(result[req.client_index].outputs) == 1
    output = result[req.client_index].outputs[0]
    assert output.new_token_ids == [791]
    assert output.finish_reason == FinishReason.LENGTH
    scheduler.kv_cache_manager.free.assert_called_once_with(req)
    assert "req" not in scheduler.requests
    assert not scheduler.active_kv_transfers
    assert not scheduler.waiting_for_transfer_free
    assert not scheduler._pd_completed_outputs
    # A late result for the completed request must not emit or free it again.
    if scheduler_cls is OmniARAsyncScheduler:
        schedule.num_scheduled_tokens = {"req": 1}
        worker.sampled_token_ids = [[1217]]
        worker.kv_extracted_req_ids = []
        scheduler.finished_req_ids_dict.clear()
        assert not scheduler.update_from_output(schedule, worker)
        scheduler.kv_cache_manager.free.assert_called_once_with(req)


def test_random_continuation_builds_without_explicit_rng_state():
    # v0.34 MRv2 has no per-request generator to capture: random continuation
    # stays reproducible via seed sharing + sampling-position continuity (see
    # the comment in OmniRequest.__init__).
    params = SamplingParams(
        temperature=1,
        seed=42,
        extra_args={PD_RESUME_KEY: True, "kv_transfer_params": {"do_remote_prefill": True}},
    )
    validate_pd_sampling(params)
    req = _request(params=params)
    assert req.pd_output_prefix_pending
    assert list(req.output_token_ids) == [791]


@pytest.mark.parametrize(
    "prefill_temp,decode_temp,requested_temp",
    [
        (0.0, 0.0, 0.7),
        (1.0, 1.0, 0.0),
        (0.8, 0.2, 0.0),
    ],
)
def test_apply_pd_sampling_intent_reaches_both_prefill_and_decode(prefill_temp, decode_temp, requested_temp):
    prefill = SamplingParams(
        temperature=prefill_temp, seed=42, extra_args={PD_RESUME_KEY: True, "temperature": requested_temp}
    )
    decode = SamplingParams(temperature=decode_temp, seed=42)

    params_list = [prefill, decode]
    apply_pd_sampling_intent_to_pair(params_list, (0, 1))

    assert prefill.temperature == prefill_temp
    assert decode.temperature == decode_temp
    prefill, decode = params_list
    assert prefill.temperature == requested_temp
    assert decode.temperature == requested_temp
    if requested_temp == 0:
        assert prefill.top_k == 0 and decode.top_k == 0


def test_apply_pd_sampling_intent_explicit_zero_overrides_default_random():
    params = SamplingParams(temperature=1.0, seed=42, extra_args={"temperature": 0})

    apply_pd_sampling_intent(params)

    assert params.temperature == 0.0
    assert params.top_p == 1.0
    assert params.top_k == 0
    assert params.min_p == 0.0
