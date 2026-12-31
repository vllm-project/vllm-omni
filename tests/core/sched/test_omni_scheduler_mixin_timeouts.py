# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit coverage for stage-input timeout handling.

``_process_pending_input_timeouts`` covers both full-payload and async-chunk
input waits via ``VLLM_OMNI_INPUT_WAIT_TIMEOUT_S``.

Verifies scheduler cleanup and explicit client-facing ERROR outputs. Upstream
``finish_requests`` frees requests but does not emit their terminal output.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.v1.engine import EngineCoreOutputs, FinishReason
from vllm.v1.request import Request

from vllm_omni.core.sched.omni_scheduler_mixin import OmniSchedulerMixin
from vllm_omni.outputs import OmniConnectorOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeCoordinator:
    def __init__(self, timed_out_ids):
        self._timed_out_ids = set(timed_out_ids)
        self.calls = []

    def collect_timed_out_request_ids(self, timeout_s):
        self.calls.append(timeout_s)
        return set(self._timed_out_ids)


class _FakeScheduler(OmniSchedulerMixin):
    def __init__(self, requests, coordinator):
        self.requests = requests
        self.input_coordinator = coordinator
        self.finish_calls = []
        self._outputs_awaiting_stage_payload = {}

    def finish_requests(self, req_ids, status):
        self.finish_calls.append((set(req_ids), status))


def test_process_pending_input_timeouts_delegates_to_finish_requests():
    """Timed-out request present in self.requests is forwarded to finish_requests."""
    req_id = "stuck-req"
    requests = {req_id: SimpleNamespace(request_id=req_id, client_index=0)}
    coord = _FakeCoordinator(timed_out_ids={req_id})
    scheduler = _FakeScheduler(requests, coord)

    scheduler._process_pending_input_timeouts()

    assert len(coord.calls) == 1, "coordinator should be polled once"
    assert coord.calls[0] > 0, "timeout must be positive when enabled"

    assert len(scheduler.finish_calls) == 1
    finished_ids, status = scheduler.finish_calls[0]
    assert finished_ids == {req_id}
    # RequestStatus is the upstream enum; the mixin imports it as
    # RequestStatus.FINISHED_ERROR.  Check by name to avoid hard import here.
    assert getattr(status, "name", str(status)).endswith("FINISHED_ERROR")


def test_process_pending_input_timeouts_skips_already_freed_request():
    """Timed-out id no longer in self.requests must not be forwarded."""
    coord = _FakeCoordinator(timed_out_ids={"already-freed"})
    scheduler = _FakeScheduler(requests={}, coordinator=coord)

    scheduler._process_pending_input_timeouts()

    assert coord.calls == [coord.calls[0]] and coord.calls[0] > 0
    assert scheduler.finish_calls == []


def test_process_pending_input_timeouts_noop_without_coordinator():
    """No coordinator => no finish_requests call, no crash."""

    class _NoCoord(OmniSchedulerMixin):
        def __init__(self):
            self.requests = {}
            self.input_coordinator = None
            self.finish_calls = []

        def finish_requests(self, req_ids, status):
            self.finish_calls.append((set(req_ids), status))

    scheduler = _NoCoord()
    scheduler._process_pending_input_timeouts()
    assert scheduler.finish_calls == []


def test_process_pending_input_timeouts_disabled_when_timeout_zero(monkeypatch):
    """Setting DEFAULT_INPUT_WAIT_TIMEOUT_S <= 0 disables the safety net."""
    from vllm_omni.core.sched import omni_scheduler_mixin

    monkeypatch.setattr(omni_scheduler_mixin, "DEFAULT_INPUT_WAIT_TIMEOUT_S", 0.0)

    coord = _FakeCoordinator(timed_out_ids={"r1"})
    scheduler = _FakeScheduler(requests={"r1": SimpleNamespace(request_id="r1")}, coordinator=coord)
    scheduler._process_pending_input_timeouts()
    assert coord.calls == [], "coordinator must not be polled when timeout is disabled"
    assert scheduler.finish_calls == []


@pytest.mark.parametrize("synthesize_abort_outputs", [False, True])
def test_timeout_emits_error_once_even_without_model_outputs(synthesize_abort_outputs):
    from vllm.v1.engine import FinishReason

    request = Request(
        request_id="stuck",
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        client_index=3,
    )
    scheduler = _FakeScheduler({"stuck": request}, _FakeCoordinator({"stuck"}))
    scheduler._process_pending_input_timeouts()
    # Model upstream's finish_requests cleanup. Generation must still emit
    # ERROR, and AR's synthetic ABORT must not replace or duplicate it.
    scheduler.requests.clear()
    scheduler.finished_req_ids_dict = {3: {"stuck"}}
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=synthesize_abort_outputs)

    [error] = outputs[3].outputs
    assert error.request_id == "stuck"
    assert error.finish_reason == FinishReason.ERROR
    assert "connector input" in error.stop_reason
    assert outputs[3].finished_requests == {"stuck"}
    outputs = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=synthesize_abort_outputs)
    assert outputs == {}


# --- R1.4: VLLM_OMNI_INPUT_WAIT_TIMEOUT_S is parsed at import time, so each of
# these reloads the module under a different environment. One knob now gates the
# deadline on both transports, which is why a silent 0 matters more than it did
# when only the full-payload path used it.


@pytest.fixture
def reload_with(monkeypatch):
    """Reload the mixin module under a given env value, then put it back.

    ``importlib.reload`` re-executes into the live module dict, so whatever the
    last test parsed is what every later test in the session sees -- ``-k
    zero_warns`` alone would leave ``DEFAULT_INPUT_WAIT_TIMEOUT_S = 0.0`` and
    silently disable both deadlines. The rejection cases are worse: the
    ValueError fires *after* the rebind, so ``nan`` lingers in the module.
    ``monkeypatch`` restores the environment but not the module, so reload once
    more on the way out.
    """
    import vllm_omni.core.sched.omni_scheduler_mixin as mod

    def _reload(raw):
        if raw is None:
            monkeypatch.delenv("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", raising=False)
        else:
            monkeypatch.setenv("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", raw)
        return importlib.reload(mod)

    yield _reload

    monkeypatch.undo()
    importlib.reload(mod)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, 600.0),
        ("30", 30.0),
        ("0.5", 0.5),
        ("0", 0.0),  # explicit opt-out is still honoured
    ],
)
def test_timeout_accepts_valid_values(reload_with, raw, expected):
    mod = reload_with(raw)
    assert mod.DEFAULT_INPUT_WAIT_TIMEOUT_S == expected


@pytest.mark.parametrize("raw", ["-1", "-600", "-0.5"])
def test_negative_timeout_is_rejected(reload_with, raw):
    """`-1` is a common "no limit" idiom; substituting 600 would give an operator
    who meant "never time out" mysterious failures ten minutes in. Fail loudly."""
    with pytest.raises(ValueError, match="negative"):
        reload_with(raw)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "1e999"])
def test_non_finite_timeout_is_rejected(reload_with, raw):
    """nan compares false against every deadline check and inf is unreachable;
    both disable the net while looking like a number."""
    with pytest.raises(ValueError, match="not finite"):
        reload_with(raw)


def test_zero_warns_and_names_both_transports(reload_with, caplog):
    with caplog.at_level(logging.WARNING):
        mod = reload_with("0")
    assert mod.DEFAULT_INPUT_WAIT_TIMEOUT_S == 0.0
    text = caplog.text
    assert "DISABLED" in text
    assert "WAITING_FOR_INPUT" in text and "WAITING_FOR_CHUNK" in text


def test_unparsable_timeout_falls_back(reload_with):
    mod = reload_with("not-a-number")
    assert mod.DEFAULT_INPUT_WAIT_TIMEOUT_S == 600.0


def test_a_rejected_value_does_not_outlive_its_test(monkeypatch):
    """The reason ``reload_with`` reloads on the way out, done here by hand.

    ``nan`` is bound before the ValueError fires, so the reload that rejects it
    still leaves it in the module -- and nan compares false against every
    deadline check, which is exactly the silent-disable this item exists to
    stop. Restoring the environment is not enough; the module has to be reloaded
    too.
    """
    import vllm_omni.core.sched.omni_scheduler_mixin as mod

    ambient = float(os.environ.get("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", "600"))

    monkeypatch.setenv("VLLM_OMNI_INPUT_WAIT_TIMEOUT_S", "nan")
    with pytest.raises(ValueError, match="not finite"):
        importlib.reload(mod)
    assert math.isnan(mod.DEFAULT_INPUT_WAIT_TIMEOUT_S)

    monkeypatch.undo()
    importlib.reload(mod)
    assert mod.DEFAULT_INPUT_WAIT_TIMEOUT_S == ambient


class _PermanentSendScheduler(OmniSchedulerMixin):
    def __init__(self, requests):
        self.requests = requests
        self.input_coordinator = None
        self._outputs_awaiting_stage_payload = {}
        self._latest_omni_connector_output = None
        self.finished_req_ids_dict = {}
        self.finish_calls = []

    def finish_requests(self, req_ids, status):
        self.finish_calls.append((set(req_ids), status))
        for req_id in req_ids:
            self.requests.pop(req_id, None)


def test_permanent_send_failure_emits_error_after_request_left_scheduler():
    """A full-payload give-up still fails the request after the producer finished."""
    reason = "Stage-1 connector send failed permanently for request 'req-gone'"
    scheduler = _PermanentSendScheduler({})
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        permanent_send_failures={"req-gone": (3, reason)},
    )

    scheduler._process_pending_omni_inputs("ar")

    assert scheduler.finish_calls == []
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    assert list(outputs) == [3]
    eco = outputs[3].outputs[0]
    assert eco.request_id == "req-gone"
    assert eco.finish_reason == FinishReason.ERROR
    assert eco.stop_reason.startswith("Stage-1")


def test_permanent_recv_failure_emits_error_for_waiting_request():
    reason = "Stage-2 connector receive failed for request 'req-wait'"
    request = SimpleNamespace(request_id="req-wait", client_index=5, stop_reason=None)
    scheduler = _PermanentSendScheduler({"req-wait": request})
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        permanent_recv_failures={"req-wait": (5, reason)},
    )

    scheduler._process_pending_omni_inputs("ar")

    assert scheduler.finish_calls
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    eco = outputs[5].outputs[0]
    assert eco.finish_reason == FinishReason.ERROR
    assert eco.stop_reason.startswith("Stage-2")


def test_permanent_send_failure_finishes_request_still_scheduled():
    request = SimpleNamespace(request_id="req-live", client_index=2, stop_reason=None)
    scheduler = _PermanentSendScheduler({"req-live": request})
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        permanent_send_failures={"req-live": (9, "Stage-0 connector send failed")},
    )

    scheduler._process_pending_omni_inputs("ar")

    assert len(scheduler.finish_calls) == 1
    finished_ids, status = scheduler.finish_calls[0]
    assert finished_ids == {"req-live"}
    assert getattr(status, "name", str(status)).endswith("FINISHED_ERROR")
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    eco = outputs[2].outputs[0]
    assert eco.request_id == "req-live"
    assert eco.finish_reason == FinishReason.ERROR
    assert "Stage-0" in eco.stop_reason


def test_idle_producer_stays_runnable_until_send_failure_is_emitted():
    """A give-up stashed on the last runner output must still reach the client."""
    reason = "Stage-0 connector send failed permanently for request 'req-idle'"
    scheduler = _PermanentSendScheduler({})
    scheduler._latest_omni_connector_output = OmniConnectorOutput(
        permanent_send_failures={"req-idle": (7, reason)},
    )

    assert scheduler.has_requests() is True
    scheduler._process_pending_omni_inputs("ar")
    # The ERROR stays in _pending_input_timeout_outputs until attach emits it.
    assert scheduler.has_requests() is True
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    assert scheduler.has_requests() is False
    eco = outputs[7].outputs[0]
    assert eco.finish_reason == FinishReason.ERROR
    assert eco.stop_reason == reason


def test_give_up_enqueued_from_the_runner_keeps_idle_producer_runnable():
    """The runner thread can fail a send after the producer request has left."""
    scheduler = _PermanentSendScheduler({})
    scheduler._init_omni_connector_output_inbox()
    reason = "Stage-0 connector send failed permanently for request 'req-late'"
    assert scheduler.has_requests() is False
    scheduler.enqueue_omni_connector_output(OmniConnectorOutput(permanent_send_failures={"req-late": (4, reason)}))
    assert scheduler.has_requests() is True
    scheduler._process_pending_omni_inputs("ar")
    assert scheduler.has_requests() is True
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    assert scheduler.has_requests() is False
    assert outputs[4].outputs[0].stop_reason == reason


def test_late_terminal_client_error_routes_to_originating_client_after_free():
    """A late terminal OmniClientError reaches client 1 after scheduler free."""
    import threading
    from collections import defaultdict
    from unittest.mock import Mock

    import torch
    from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.structured_output import StructuredOutputManager

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
    from vllm_omni.errors import OmniClientError
    from vllm_omni.outputs import OmniModelRunnerOutput
    from vllm_omni.worker.delivery import OmniDeliveryManager
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    def rejecting_terminal_processor(transfer_manager, multimodal_output, request, is_finished=False):
        del multimodal_output
        transfer_manager.request_payload[request.external_req_id] = {"seen": True}
        if is_finished or request.is_finished():
            raise OmniClientError(f"no valid stream tokens for request {request.external_req_id}")
        return None

    rejecting_terminal_processor._requires_full_token_history = True  # type: ignore[attr-defined]

    config = VllmConfig()
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=64,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        stage_id=0,
        async_chunk=True,
        use_v2_model_runner=True,
        final_output=False,
        stage_connector_config={"extra": {"role": "sender"}},
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=64,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        is_encoder_decoder=False,
    )
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = 4
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    kv_config = KVCacheConfig(
        num_blocks=4,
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

    plane = object.__new__(OmniRunnerDataPlane)
    plane.init_omni_connectors(
        model_config=SimpleNamespace(
            stage_id=0,
            async_chunk=True,
            worker_type="ar",
            stage_connector_config=None,
            custom_process_next_stage_input_func=None,
        )
    )
    plane.__dict__.update(
        _native_requests={},
        _native_output_lock=threading.RLock(),
        _native_send_lock=threading.Lock(),
        _native_output_error=None,
        _native_output_error_lock=threading.Lock(),
        _native_output_closed=False,
        _native_outputs_in_flight=defaultdict(int),
        _native_terminal_pending=set(),
        _native_resumable=False,
        _uncommitted_payloads={},
        _paused_chunk_receivers=set(),
        _chunk_receiver_handles={},
        _pending_streaming_prefills={},
        _deferred_shm_releases=set(),
        _can_send=True,
        _custom_process_func=rejecting_terminal_processor,
        _custom_process_batch_func=None,
        _omni_connector=SimpleNamespace(config={}),
        _omni_connector_output_sink=scheduler.enqueue_omni_connector_output,
        _delivery_manager=OmniDeliveryManager(delivery_timeout_s=1.0, shutdown_timeout_s=1.0),
    )

    request = Request(
        request_id="req-late-c1",
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=1, stop_token_ids=[99]),
        pooling_params=None,
        arrival_time=1.0,
        client_index=1,
    )
    request.external_req_id = "ext-late-c1"
    scheduler.add_request(request)

    # Step 1: schedule and finish on a stop token; scheduler frees request.
    sched_out_1 = scheduler.schedule()
    assert len(sched_out_1.scheduled_new_reqs) == 1
    assert sched_out_1.scheduled_new_reqs[0].client_index == 1
    plane.register_request(sched_out_1.scheduled_new_reqs[0])
    plane.complete_outputs(
        req_ids=["req-late-c1"],
        inter_stage_outputs=None,
        sampled_token_ids=[[99]],
    )
    scheduler.update_from_output(
        sched_out_1,
        OmniModelRunnerOutput(
            req_ids=["req-late-c1"],
            sampled_token_ids=[[99]],
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert "req-late-c1" not in scheduler.requests

    # Step 2: scheduler hands terminal to the data plane; builder raises OmniClientError.
    sched_out_2 = scheduler.schedule()
    assert sched_out_2.data_plane_terminal_req_ids == {"req-late-c1"}
    plane.request_terminal(sched_out_2.data_plane_terminal_req_ids)
    assert "ext-late-c1" not in plane.request_payload
    assert "req-late-c1" not in plane._request_ids_mapping
    outputs_2 = scheduler.update_from_output(
        sched_out_2,
        OmniModelRunnerOutput(req_ids=[], sampled_token_ids=[], prompt_logprobs_dict={}, pooler_output=[]),
    )

    # Step 3: drain the late connector failure and verify routing strictly to client 1.
    all_outputs = {cid: list(batch.outputs) for cid, batch in outputs_2.items()}
    if scheduler.has_requests():
        sched_out_3 = scheduler.schedule()
        outputs_3 = scheduler.update_from_output(
            sched_out_3,
            OmniModelRunnerOutput(req_ids=[], sampled_token_ids=[], prompt_logprobs_dict={}, pooler_output=[]),
        )
        for cid, batch in outputs_3.items():
            all_outputs.setdefault(cid, []).extend(batch.outputs)

    assert scheduler.has_requests() is False
    assert 0 not in all_outputs
    errors = [eco for eco in all_outputs.get(1, []) if eco.finish_reason == FinishReason.ERROR]
    assert len(errors) == 1
    assert errors[0].request_id == "req-late-c1"
    assert "no valid stream tokens" in (errors[0].stop_reason or "")


def test_scheduling_coordinator_preserves_client_index_on_recv_handles():
    from vllm.v1.request import RequestStatus

    from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator

    req = Request(
        request_id="req-recv-c2",
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=1.0,
        client_index=2,
    )
    req.external_req_id = "ext-recv-c2"

    class _Queue(list):
        def remove_requests(self, items):
            for item in items:
                self.remove(item)

    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=4, stage_id=1, async_chunk=True)
    waiting = _Queue([req])
    coord.process_pending_chunks(waiting, [], set(), set())
    assert req.status == RequestStatus.WAITING_FOR_CHUNK
    [handle] = coord.pending_chunk_registrations
    assert handle.client_index == 2


def test_process_pending_input_timeouts_real_coordinator_clears_credits_and_readiness():
    import time

    from vllm.v1.request import RequestStatus

    from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
    from vllm_omni.outputs import SchedulingMetadataUpdate

    req = Request(
        request_id="req-timeout-credits",
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        arrival_time=1.0,
        client_index=0,
    )
    req.external_req_id = "ext-timeout-credits"
    req_id = req.request_id

    class _Queue(list):
        def remove_requests(self, items):
            for item in items:
                self.remove(item)

    coord = OmniSchedulingCoordinator(scheduler_max_num_seqs=4, stage_id=1, async_chunk=True)
    waiting = _Queue([req])
    coord.process_pending_chunks(waiting, [], set(), set())
    assert req.status == RequestStatus.WAITING_FOR_CHUNK

    coord.update_request_metadata({req_id: req}, {req_id: SchedulingMetadataUpdate(chunk_step_credits=4)})
    assert coord._chunk_credits[req_id] == 4
    assert req_id in coord._credited_in_cycle
    assert req_id in coord.requests_with_ready_chunks

    coord._waiting_since[req_id] = time.monotonic() - 10_000.0

    class _FreeingScheduler(OmniSchedulerMixin):
        def __init__(self, requests, coordinator):
            self.requests = requests
            self.input_coordinator = coordinator
            self.finish_calls = []
            self._outputs_awaiting_stage_payload = {}

        def finish_requests(self, req_ids, status):
            self.finish_calls.append((set(req_ids), status))
            for rid in req_ids:
                self.requests.pop(rid, None)
                self.input_coordinator.free_finished_request(rid)

    scheduler = _FreeingScheduler({req_id: req}, coord)
    scheduler._process_pending_input_timeouts()

    assert len(scheduler.finish_calls) == 1
    assert scheduler.finish_calls[0][0] == {req_id}
    assert scheduler.finish_calls[0][1] == RequestStatus.FINISHED_ERROR
    assert req_id not in coord._chunk_credits
    assert req_id not in coord._credited_in_cycle
    assert req_id not in coord.requests_with_ready_chunks
    assert req_id not in coord.finished_requests
    assert req_id not in coord.segment_finished_req_ids
    assert req_id not in coord.input_terminal_req_ids
    assert req_id not in coord._waiting_since


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
