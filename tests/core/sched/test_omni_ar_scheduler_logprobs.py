# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for the AR sampled-token logprob contract."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from vllm.v1.engine import FinishReason
from vllm.v1.outputs import LogprobsLists, LogprobsTensors
from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler, _slice_sampled_logprobs
from vllm_omni.core.sched.omni_scheduler_mixin import OmniSchedulerMixin
from vllm_omni.outputs import OmniModelRunnerOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Shared update_from_output helpers moved onto OmniSchedulerMixin; bind them on
# the lightweight stub so direct method calls still exercise the real paths.
_MIXIN_UPDATE_HELPERS = (
    "_remove_stopped_requests_from_queues",
    "_handle_failed_kv_load_outputs",
    "_aggregate_kv_connector_stats",
    "_publish_kv_cache_events",
    "_attach_finished_request_sets",
    "_attach_scheduler_stats",
    "_capture_omni_connector_output",
    "_maybe_decode_pooling_output",
)


def _logprobs(
    token_ids: list[list[int]],
    values: list[list[float]],
    *,
    cumulative_rows: list[int] | None = None,
) -> LogprobsLists:
    return LogprobsLists(
        logprob_token_ids=np.asarray(token_ids, dtype=np.int32),
        logprobs=np.asarray(values, dtype=np.float32),
        sampled_token_ranks=np.zeros(len(token_ids), dtype=np.int32),
        cu_num_generated_tokens=cumulative_rows,
    )


def test_slices_requested_rows_and_preserves_sampled_token_values() -> None:
    all_logprobs = _logprobs(
        [[3, 8], [4, 9], [11, 2], [12, 1]],
        [[-0.3, -1.0], [-0.4, -1.1], [-0.11, -2.0], [-0.12, -2.1]],
        cumulative_rows=[0, 2],
    )

    sliced = _slice_sampled_logprobs(all_logprobs, req_index=1, sampled_token_ids=[11, 12])

    np.testing.assert_array_equal(sliced.logprob_token_ids[:, 0], [11, 12])
    np.testing.assert_allclose(sliced.logprobs[:, 0], [-0.11, -0.12])


def test_rejects_missing_logprobs() -> None:
    with pytest.raises(RuntimeError, match="model runner returned none"):
        _slice_sampled_logprobs(None, req_index=0, sampled_token_ids=[7])


def test_rejects_row_count_mismatch() -> None:
    logprobs = _logprobs([[7, 1]], [[-0.7, -1.0]])

    with pytest.raises(RuntimeError, match="row count does not match"):
        _slice_sampled_logprobs(logprobs, req_index=0, sampled_token_ids=[7, 8])


def test_rejects_sampled_token_mismatch() -> None:
    logprobs = _logprobs([[9, 7]], [[-0.9, -1.0]])

    with pytest.raises(RuntimeError, match="generated_token=7 logprob_token=9"):
        _slice_sampled_logprobs(logprobs, req_index=0, sampled_token_ids=[7])


def test_rejects_non_finite_sampled_logprob() -> None:
    logprobs = _logprobs([[7, 1]], [[float("nan"), -1.0]])

    with pytest.raises(RuntimeError, match="non-finite values at rows \\[0\\]"):
        _slice_sampled_logprobs(logprobs, req_index=0, sampled_token_ids=[7])


class _Request:
    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.client_index = 0
        self.status = RequestStatus.RUNNING
        self.sampling_params = SimpleNamespace(num_logprobs=1)
        self.num_computed_tokens = 0
        self.num_in_flight_tokens = 0
        self.num_output_placeholders = 0
        self.output_token_ids: list[int] = []
        # vLLM 0.27 (a0c092ee72): Request gained num_stale_output_tokens to
        # track in-flight outputs discarded at preemption/streaming-stop.
        self.num_stale_output_tokens = 0
        self.drop_stale_output = False
        self.has_encoder_inputs = False
        self.use_structured_output = False
        self.pooling_params: Any = None
        self.resumable = True
        self.stop_reason = None
        self.trace_headers = None
        self.num_nans_in_logits = 0
        self.additional_information = None

    def is_finished(self) -> bool:
        return RequestStatus.is_finished(self.status)

    def get_finished_reason(self):
        return RequestStatus.get_finished_reason(self.status)

    def take_events(self):
        return None

    def take_prefill_stats(self):
        return None


class _RequestQueue(list):
    def remove_requests(self, requests) -> None:
        for request in requests:
            if request in self:
                self.remove(request)


def _make_scheduler_stub(requests: list[_Request]) -> SimpleNamespace:
    """Build a minimal stub for OmniARScheduler.update_from_output()."""
    # update_from_output gates its K-step empty-row rollback on
    # _talker_kstep_armed (omni_ar_scheduler.py); the stub models an
    # un-armed scheduler so the rollback branch stays out of these
    # generic logprob-behavior tests.
    scheduler = SimpleNamespace(
        _talker_kstep_armed=lambda: False,
        _prefix_policy=None,
        collect_stats=False,
        perf_metrics=None,
        connector=None,
        aux_output_connector=None,
        requests={request.request_id: request for request in requests},
        running=list(requests),
        waiting=_RequestQueue(),
        kv_holding_waiting=_RequestQueue(),
        deferred_waiting=set(),
        structured_output_manager=SimpleNamespace(accept_tokens=lambda _request, _token_ids: True),
        transfer_triggered_requests=set(),
        active_kv_transfers=set(),
        pending_stop_after_extraction=set(),
        waiting_for_transfer_free=set(),
        _new_prompt_len_snapshot={},
        _hold_payloadless_outputs=False,
        _pooling_output_decoder=None,
        _outputs_awaiting_stage_payload={},
        finished_req_ids=set(),
        finished_req_ids_dict=defaultdict(set),
        kv_cache_manager=SimpleNamespace(take_events=lambda: None),
        kv_event_publisher=SimpleNamespace(publish=lambda _events: None),
        recompute_kv_load_failures=False,
        _native_data_plane=False,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                use_v2_model_runner=False,
                async_chunk=False,
                final_output=True,
            )
        ),
    )
    for name in _MIXIN_UPDATE_HELPERS:
        setattr(scheduler, name, MethodType(getattr(OmniSchedulerMixin, name), scheduler))
    scheduler._cleanup_kv_tracking = MethodType(OmniARScheduler._cleanup_kv_tracking, scheduler)
    scheduler._emit_streaming_context_overflow_outputs = MethodType(
        OmniARScheduler._emit_streaming_context_overflow_outputs, scheduler
    )
    scheduler.make_spec_decoding_stats = lambda *args, **kwargs: None
    scheduler.make_stats = lambda *args, **kwargs: None
    return scheduler


def _bind_request_lifecycle(
    scheduler: SimpleNamespace,
    *,
    update_request: Callable,
    handle_stopped: Callable | None = None,
) -> None:
    def free_request(request):
        scheduler.requests.pop(request.request_id, None)
        scheduler.finished_req_ids.add(request.request_id)
        scheduler.finished_req_ids_dict[request.client_index].add(request.request_id)
        # Current vLLM contract: (kv_xfer_params, ec_xfer_params)
        return None, None

    def update_with_history(request, token_ids):
        accepted, stopped = update_request(request, token_ids)
        request.output_token_ids.extend(accepted)
        return accepted, stopped

    scheduler._update_request_with_output = update_with_history
    scheduler._process_kv_transfer_trigger = lambda _request, _tokens: False
    scheduler._handle_stopped_request = handle_stopped or (lambda _request: True)
    scheduler._free_request = free_request


def test_mid_step_stop_trims_logprob_rows_with_token_ids() -> None:
    """Spec decode can sample tokens past a stop; the trailing tokens are
    trimmed by _update_request_with_output, and the emitted logprob rows must
    be trimmed with them (upstream slices logprobs after the trim)."""
    request = _Request("req")
    request.num_computed_tokens = 8
    scheduler = _make_scheduler_stub([request])

    def update_request_trimming(req, token_ids):
        # Mirror vllm Scheduler._update_request_with_output: the first sampled
        # token hits EOS, so the spec-accepted tokens behind it are trimmed
        # in place and the request stops.
        del token_ids[1:]
        req.status = RequestStatus.FINISHED_STOPPED
        return token_ids, True

    _bind_request_lifecycle(scheduler, update_request=update_request_trimming)

    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"req": 3},
        scheduled_spec_decode_tokens={"req": [8, 9]},
        num_invalid_spec_tokens=0,
    )
    model_runner_output = SimpleNamespace(
        sampled_token_ids=[[7, 8, 9]],
        logprobs=_logprobs(
            [[7, 1], [8, 2], [9, 3]],
            [[-0.7, -1.0], [-0.8, -1.1], [-0.9, -1.2]],
            cumulative_rows=[0],
        ),
        prompt_logprobs_dict={},
        pooler_output=None,
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        # req_id_to_index was dropped upstream; the pin derives it from req_ids.
        req_ids=["req"],
        routed_experts=None,
    )

    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    (output,) = outputs[0].outputs

    assert output.new_token_ids == [7]
    assert output.num_generation_tokens == 1
    assert output.finish_reason is FinishReason.STOP
    token_rows = np.asarray(output.new_logprobs.logprob_token_ids)
    value_rows = np.asarray(output.new_logprobs.logprobs)
    assert token_rows.shape[0] == len(output.new_token_ids)
    assert value_rows.shape[0] == len(output.new_token_ids)
    np.testing.assert_array_equal(token_rows[:, 0], [7])


@pytest.mark.parametrize(
    "failure,num_logprobs",
    [("logprobs", 1), ("logits", 1), ("logits", None), ("model", None), ("model_and_logits", None)],
)
def test_invalid_sampling_finishes_only_the_affected_scheduler_request(failure, num_logprobs) -> None:
    """A bad runner response must not bring down unrelated batch requests."""
    bad = _Request("bad")
    good = _Request("good")
    bad.sampling_params.num_logprobs = good.sampling_params.num_logprobs = num_logprobs
    scheduler = _make_scheduler_stub([bad, good])
    update_calls: list[str] = []

    def update_request(request, token_ids):
        update_calls.append(request.request_id)
        return token_ids, False

    _bind_request_lifecycle(scheduler, update_request=update_request)

    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"bad": 1, "good": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    model_runner_output = SimpleNamespace(
        sampled_token_ids=[[7], [8]],
        invalid_logits_req_ids={"bad"} if failure in ("logits", "model_and_logits") else set(),
        request_errors={"bad": "Non-finite Ming3 flow-head output in decode step."}
        if failure in ("model", "model_and_logits")
        else None,
        logprobs=_logprobs(
            [[9, 1], [8, 2]],
            [[-0.9, -1.0], [-0.8, -1.0]],
            cumulative_rows=[0, 1],
        ),
        prompt_logprobs_dict={},
        pooler_output=None,
        multimodal_outputs=[{"audio": "bad"}, {"audio": "good"}],
        inter_stage_outputs=[{"hidden": "bad"}, {"hidden": "good"}],
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        # req_id_to_index was dropped upstream; the pin derives it from req_ids.
        req_ids=["bad", "good"],
        routed_experts=None,
    )

    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    output_by_id = {output.request_id: output for output in outputs[0].outputs}

    assert update_calls == ["good"]
    assert bad.status is RequestStatus.FINISHED_ERROR
    assert bad.stop_reason is not None
    expected_reason = (
        "Non-finite Ming3"
        if failure.startswith("model")
        else ("no finite logits" if failure == "logits" else "misaligned")
    )
    assert expected_reason in bad.stop_reason
    assert "bad" not in scheduler.requests
    assert output_by_id["bad"].finish_reason is FinishReason.ERROR
    assert output_by_id["bad"].new_token_ids == []
    assert output_by_id["bad"].multimodal_output is None
    assert bad.output_token_ids == []
    assert good.output_token_ids == [8]
    assert output_by_id["good"].new_token_ids == [8]
    assert output_by_id["good"].multimodal_output == {"audio": "good"}
    if num_logprobs is not None:
        np.testing.assert_array_equal(output_by_id["good"].new_logprobs.logprob_token_ids[:, 0], [8])


@pytest.mark.parametrize(("role", "stage_id"), [("receiver", 1), ("sender", 0), (None, 1)])
@pytest.mark.parametrize("kind", ["prompt", "fixed", "sampled"])
def test_async_producer_emits_only_rows_with_logprobs_when_stats_disabled(
    kind: str, role: str | None, stage_id: int
) -> None:
    scored, plain = _Request("scored"), _Request("plain")
    scored.sampling_params.num_logprobs = 1 if kind == "sampled" else None
    plain.sampling_params.num_logprobs = None
    scheduler = _make_scheduler_stub([scored, plain])
    config = scheduler.vllm_config.model_config
    config.async_chunk = True
    config.final_output = False
    config.stage_id = stage_id
    config.stage_connector_config = {"extra": {"role": role}} if role else {}
    config.custom_process_next_stage_input_func = "pipeline.send_chunk"
    _bind_request_lifecycle(scheduler, update_request=lambda req, tokens: (tokens, False))
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"scored": 3, "plain": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    scores = torch.tensor([[-0.5, -1.5], [-0.2, -2.2]])
    prompt = LogprobsTensors(torch.tensor([[1, 2], [2, 3]]), scores, torch.tensor([1, 1]))
    runner_output = OmniModelRunnerOutput(
        req_ids=["scored", "plain"],
        sampled_token_ids=[[7], [8]],
        prompt_logprobs_dict={"scored": prompt} if kind == "prompt" else {},
        prompt_token_id_logprobs_dict={"scored": scores} if kind == "fixed" else {},
        logprobs=_logprobs([[7], [8]], [[-0.7], [-0.8]]) if kind == "sampled" else None,
    )

    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, runner_output)
    (output,) = outputs[0].outputs
    assert output.request_id == "scored"
    assert output.new_token_ids == [7]
    assert plain.output_token_ids == [8]
    if kind == "prompt":
        assert output.new_prompt_logprobs_tensors is prompt
    elif kind == "fixed":
        torch.testing.assert_close(output.prompt_token_id_logprobs, scores)
    else:
        np.testing.assert_allclose(output.new_logprobs.logprobs, [[-0.7]])


@pytest.mark.parametrize("scored", [False, True])
def test_fixed_token_scores_reach_engine_output(scored) -> None:
    request = _Request("req")
    request.sampling_params.num_logprobs = None
    scheduler = _make_scheduler_stub([request])
    _bind_request_lifecycle(scheduler, update_request=lambda req, tokens: (tokens, False))
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"req": 3},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    scores = torch.tensor([[-0.5, -1.5], [-0.2, -2.2]])
    model_runner_output = OmniModelRunnerOutput(
        req_ids=["req"],
        sampled_token_ids=[[7]],
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={"req": scores} if scored else {},
    )

    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    (output,) = outputs[0].outputs

    assert output.new_token_ids == [7]
    if scored:
        torch.testing.assert_close(output.prompt_token_id_logprobs, scores)
    else:
        assert output.prompt_token_id_logprobs is None


def _pooling_model_runner_output(pooler_tensor) -> SimpleNamespace:
    return SimpleNamespace(
        sampled_token_ids=[[]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[pooler_tensor],
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        # req_id_to_index was dropped upstream; the pin derives it from req_ids.
        req_ids=["req"],
        routed_experts=None,
    )


def _make_pooling_stub(decoder) -> tuple[_Request, SimpleNamespace]:
    request = _Request("req")
    request.sampling_params = SimpleNamespace(num_logprobs=None)
    request.pooling_params = SimpleNamespace()
    scheduler = _make_scheduler_stub([request])
    scheduler._pooling_output_decoder = decoder
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=None))
    _bind_request_lifecycle(scheduler, update_request=lambda req, tokens: (tokens, False))
    return request, scheduler


def test_pooling_decode_success_emits_decoded_payload() -> None:
    import torch

    decoded = torch.tensor([[1, 2]], dtype=torch.int32)
    request, scheduler = _make_pooling_stub(lambda logits, req, hf: decoded)

    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"req": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    outputs = OmniARScheduler.update_from_output(
        scheduler, scheduler_output, _pooling_model_runner_output(torch.zeros(2, 4))
    )
    (output,) = outputs[0].outputs

    assert output.finish_reason is FinishReason.STOP
    assert output.pooling_output is decoded


def test_pooling_decode_failure_finishes_request_with_error() -> None:
    import torch

    def raising_decoder(logits, req, hf):
        raise ValueError("boom")

    request, scheduler = _make_pooling_stub(raising_decoder)

    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"req": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    outputs = OmniARScheduler.update_from_output(
        scheduler, scheduler_output, _pooling_model_runner_output(torch.zeros(2, 4))
    )
    (output,) = outputs[0].outputs

    # Decoder failure is a request error (500), not an empty success.
    assert output.finish_reason is FinishReason.ERROR
    assert output.pooling_output is None
    assert "pooling output decode failed" in str(request.stop_reason)
