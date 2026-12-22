# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression coverage for importing a producer's first AR output."""

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.engine import FinishReason
from vllm.v1.engine.detokenizer import BaseIncrementalDetokenizer, IncrementalDetokenizer
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler, OmniARScheduler
from vllm_omni.core.sched.output import OmniNewRequestData
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.pd_continuation import (
    PD_PREFILL_KEY,
    PD_RESUME_KEY,
    PD_RNG_STATE_KEY,
    PDContinuation,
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


def _request(length=1236, params=None, token=791, stop_string=None):
    return OmniRequest(
        request_id="req",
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
    scheduler.chunk_transfer_adapter = None
    scheduler._free_request = Mock(return_value=({"kv_ready": True}, None))
    scheduler.connector = object()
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
    scheduler = _receiver(_request(), OmniARAsyncScheduler)
    scheduler.scheduler_config = SimpleNamespace(async_scheduling=True)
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


@pytest.mark.parametrize("producer", [False, True])
def test_async_admission_allows_consumer_only(monkeypatch, producer):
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
    if producer:
        with pytest.raises(ValueError, match="producer requires synchronous scheduling"):
            scheduler.add_request(req)
        admitted.assert_not_called()
    else:
        scheduler.add_request(req)
        admitted.assert_called_once_with(req)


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


@pytest.mark.parametrize("rng_state", [b"serialized TP RNG states", None])
def test_producer_output_carries_rng_with_connector_completion(rng_state):
    params = SamplingParams(temperature=1, seed=42, extra_args={PD_RESUME_KEY: True})
    params = PDDisaggregationMixin._prepare_prefill_sampling_params("req", params)
    req = OmniRequest("req", [1, 2, 3], params, None)
    req.status = RequestStatus.RUNNING
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler.requests = {"req": req}
    scheduler.running = [req]
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace())
    scheduler._native_data_plane = False
    scheduler._hold_payloadless_outputs = False
    scheduler.max_model_len = 4096
    scheduler.perf_metrics = None
    scheduler.connector = None
    scheduler._pd_completed_outputs = []
    scheduler._outputs_awaiting_stage_payload = {}
    scheduler._maybe_decode_pooling_output = Mock(return_value=None)
    scheduler._handle_stopped_request = Mock(return_value=True)
    connector_params = {"remote_engine_id": "P", "transfer_id": "xfer-req"}
    scheduler._free_request = Mock(return_value=(connector_params, None))
    scheduler.structured_output_manager = SimpleNamespace(
        should_advance=lambda req: False,
        accept_tokens=lambda req, token_ids: True,
    )
    scheduler.chunk_transfer_adapter = None
    scheduler._new_prompt_len_snapshot = {}
    scheduler.waiting_for_transfer_free = set()
    scheduler.transfer_triggered_requests = set()
    scheduler.active_kv_transfers = set()
    scheduler.pending_stop_after_extraction = set()
    scheduler.kv_cache_manager = SimpleNamespace(take_events=lambda: None, estimate_cached_tokens=lambda req: 0)
    scheduler.finished_req_ids_dict = defaultdict(set)
    scheduler.make_stats = Mock(return_value=None)
    scheduler._capture_omni_connector_output = Mock()
    schedule = SimpleNamespace(num_scheduled_tokens={"req": 3}, scheduled_spec_decode_tokens={})
    req.num_computed_tokens = req.num_in_flight_tokens = 3
    worker = SimpleNamespace(
        sampled_token_ids=[[791]],
        req_ids=["req"],
        req_id_to_index={"req": 0},
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        routed_experts=None,
        pd_rng_states={"req": rng_state} if rng_state else None,
    )
    if rng_state is None:
        # v0.34 MRv2: sampling is a pure (seed, pos) Philox stream; explicit
        # RNG state is optional, so a missing state must not fail the handoff.
        result = scheduler.update_from_output(schedule, worker)
        output = result[req.client_index].outputs[0]
        assert output.new_token_ids == [791] and output.finish_reason == FinishReason.LENGTH
        assert output.kv_transfer_params == connector_params
        assert PD_RNG_STATE_KEY not in output.kv_transfer_params
        return
    result = scheduler.update_from_output(schedule, worker)
    output = result[req.client_index].outputs[0]
    assert output.new_token_ids == [791] and output.finish_reason == FinishReason.LENGTH
    assert output.kv_transfer_params == {**connector_params, PD_RNG_STATE_KEY: rng_state}
    wire = msgspec.msgpack.decode(msgspec.msgpack.encode(output))
    # EngineCoreOutput is an array-like wire struct in upstream vLLM.
    wire_params = (
        wire["kv_transfer_params"]
        if isinstance(wire, dict)
        else wire[type(output).__struct_fields__.index("kv_transfer_params")]
    )
    assert wire_params[PD_RNG_STATE_KEY] == rng_state
    assert PD_RNG_STATE_KEY not in connector_params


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
