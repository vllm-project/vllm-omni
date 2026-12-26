# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The plain-decode short path of update_from_output publishes what the general path does."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus

from tests.core.sched.test_omni_ar_scheduler_logprobs import (
    _bind_request_lifecycle,
    _make_scheduler_stub,
    _Request,
)
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

EOS = 99
AUDIO = torch.arange(6, dtype=torch.float32)
_NOT_SENDER = object()


def _run(
    spec_decode_tokens: dict, sender_config: object = _NOT_SENDER
) -> tuple[list, dict[str, _Request], SimpleNamespace]:
    requests = [_Request(f"r{i}") for i in range(4)]
    for request in requests:
        request.sampling_params = SimpleNamespace(num_logprobs=None)
        request.num_computed_tokens = 10
        request.num_in_flight_tokens = 1
    # r3 is still being decoded but its output belongs to a later segment.
    requests[3].num_stale_output_tokens = 1
    requests[3].drop_stale_output = True
    scheduler = _make_scheduler_stub(requests)
    if sender_config is not _NOT_SENDER:
        scheduler.vllm_config.additional_config = sender_config
        model_config = scheduler.vllm_config.model_config
        model_config.async_chunk = True
        model_config.final_output = False
        model_config.stage_connector_config = {"extra": {"role": "sender"}}
    calls: list[str] = []

    def update_request(request, token_ids):
        calls.append(request.request_id)
        if token_ids[-1] == EOS:
            request.status = RequestStatus.FINISHED_STOPPED
            return token_ids, True
        return token_ids, False

    _bind_request_lifecycle(scheduler, update_request=update_request)
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={request.request_id: 1 for request in requests},
        scheduled_spec_decode_tokens=spec_decode_tokens,
        num_invalid_spec_tokens=0,
    )
    model_runner_output = SimpleNamespace(
        sampled_token_ids=[[5], [EOS], [6], [7]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        multimodal_outputs=[{"model_outputs": AUDIO}, {}, {}, {}],
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        # req_id_to_index was dropped upstream; the pin derives it from req_ids.
        req_ids=[request.request_id for request in requests],
        routed_experts=None,
    )
    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    return (
        list(outputs[0].outputs),
        {request.request_id: request for request in requests},
        SimpleNamespace(scheduler=scheduler, calls=calls),
    )


def _fields(output) -> tuple:
    return (
        output.request_id,
        list(output.new_token_ids),
        output.finish_reason,
        output.stop_reason,
        output.events,
        output.prefill_stats,
        output.kv_transfer_params,
        output.num_generation_tokens,
        output.new_prompt_len_snapshot,
        output.is_segment_finished,
        output.num_nans_in_logits,
        output.pooling_output,
        output.pooling_output_payload,
        None if output.multimodal_output is None else {k: id(v) for k, v in output.multimodal_output.items()},
    )


@pytest.mark.parametrize("spec_tokens", [{}, {"elsewhere": [1]}])
@pytest.mark.parametrize("config", [None, SimpleNamespace(emit_every_step=True)])
def test_intermediate_sender_ignores_non_mapping_config(spec_tokens, config):
    outputs, _, _ = _run(spec_tokens, sender_config=config)
    assert [output.request_id for output in outputs] == ["r1"]


@pytest.mark.parametrize("spec_tokens", [{}, {"elsewhere": [1]}])
def test_intermediate_sender_can_emit_each_decode_step(spec_tokens):
    default, _, _ = _run(spec_tokens, sender_config={})
    enabled, _, _ = _run(spec_tokens, sender_config={"emit_every_step": True})

    assert [output.request_id for output in default] == ["r1"]
    assert [(output.request_id, list(output.new_token_ids)) for output in enabled] == [
        ("r0", [5]),
        ("r1", [EOS]),
        ("r2", [6]),
    ]
    assert enabled[1].finish_reason is FinishReason.STOP


def test_fast_decode_matches_the_general_path():
    fast_outputs, fast_requests, fast = _run({})
    # Any scheduled spec token sends the whole step down the general path.
    general_outputs, general_requests, general = _run({"elsewhere": [1]})

    assert [_fields(o) for o in fast_outputs] == [_fields(o) for o in general_outputs]
    assert fast.calls == general.calls == ["r0", "r1", "r2"]
    for req_id in fast_requests:
        a, b = fast_requests[req_id], general_requests[req_id]
        assert (a.status, a.output_token_ids, a.num_in_flight_tokens, a.num_stale_output_tokens) == (
            b.status,
            b.output_token_ids,
            b.num_in_flight_tokens,
            b.num_stale_output_tokens,
        )
    assert fast.scheduler.finished_req_ids == general.scheduler.finished_req_ids == {"r1"}
    by_id = {o.request_id: o for o in fast_outputs}
    assert by_id["r1"].finish_reason is FinishReason.STOP
    assert by_id["r0"].multimodal_output["model_outputs"] is AUDIO
    assert "r3" not in by_id


def test_fast_decode_forwards_action_capture():
    """A token-only step still has to carry the capture payload.

    The short path used to emit without it, so ingest treated the step as a
    poll and the ledger never opened a row.
    """
    requests = [_Request("r0")]
    requests[0].sampling_params = SimpleNamespace(num_logprobs=None)
    requests[0].num_computed_tokens = 10
    requests[0].num_in_flight_tokens = 1
    scheduler = _make_scheduler_stub(requests)
    _bind_request_lifecycle(scheduler, update_request=lambda request, token_ids: (token_ids, False))
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    payload = b"unit"
    model_runner_output = SimpleNamespace(
        sampled_token_ids=[[5]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        multimodal_outputs=[{}],
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        req_ids=["r0"],
        routed_experts=None,
        action_capture_payloads=[payload],
        action_capture_expected=[True],
    )
    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    emitted = list(outputs[0].outputs)
    assert len(emitted) == 1
    assert emitted[0].action_capture_payload == payload
    assert emitted[0].action_capture_expected is True


def test_fast_decode_without_capture_carries_none() -> None:
    """A step that published no capture payload emits the off defaults, never a stale one."""
    requests = [_Request("r0")]
    requests[0].sampling_params = SimpleNamespace(num_logprobs=None)
    requests[0].num_computed_tokens = 10
    requests[0].num_in_flight_tokens = 1
    scheduler = _make_scheduler_stub(requests)
    _bind_request_lifecycle(scheduler, update_request=lambda request, token_ids: (token_ids, False))
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    model_runner_output = SimpleNamespace(
        sampled_token_ids=[[5]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        multimodal_outputs=[{}],
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        req_ids=["r0"],
        routed_experts=None,
        action_capture_payloads=None,
        action_capture_expected=[False],
    )
    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    emitted = list(outputs[0].outputs)
    assert len(emitted) == 1
    assert emitted[0].action_capture_payload is None
    assert emitted[0].action_capture_expected is False


def _capture_step_runner_output(payload: bytes | None, *, sampled: list, expected: list[bool]) -> SimpleNamespace:
    return SimpleNamespace(
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        multimodal_outputs=None,
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        req_ids=["r0"],
        routed_experts=None,
        action_capture_payloads=[payload],
        action_capture_expected=expected,
    )


def test_capture_only_step_is_emitted_on_the_general_arm() -> None:
    """A step that sampled a capture unit but no token still reaches the ledger.

    The general arm emits only when the step has stage output; the capture
    payload counts as stage output, or the unit is lost before ingest.
    """
    requests = [_Request("r0")]
    requests[0].sampling_params = SimpleNamespace(num_logprobs=None)
    requests[0].num_computed_tokens = 10
    requests[0].num_in_flight_tokens = 1
    scheduler = _make_scheduler_stub(requests)
    _bind_request_lifecycle(scheduler, update_request=lambda request, token_ids: (token_ids, False))
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    payload = b"unit"
    model_runner_output = _capture_step_runner_output(payload, sampled=[[]], expected=[True])
    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    [output] = outputs[requests[0].client_index].outputs
    assert list(output.new_token_ids) == []
    assert output.action_capture_payload == payload
    assert output.action_capture_expected is True


def test_capture_step_is_emitted_when_per_step_outputs_are_withheld(monkeypatch) -> None:
    """The fast-decode arm withholds a step the client need not see; capture forbids that."""
    import vllm_omni.core.sched.omni_ar_scheduler as module

    monkeypatch.setattr(module, "_should_emit_engine_output", lambda *args, **kwargs: False)
    requests = [_Request("r0")]
    requests[0].sampling_params = SimpleNamespace(num_logprobs=None)
    requests[0].num_computed_tokens = 10
    requests[0].num_in_flight_tokens = 1
    scheduler = _make_scheduler_stub(requests)
    _bind_request_lifecycle(scheduler, update_request=lambda request, token_ids: (token_ids, False))
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    payload = b"unit"
    model_runner_output = _capture_step_runner_output(payload, sampled=[[5]], expected=[True])
    model_runner_output.multimodal_outputs = [{}]
    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    [output] = outputs[requests[0].client_index].outputs
    assert output.action_capture_payload == payload
    assert output.action_capture_expected is True


def test_withheld_token_only_step_stays_withheld_without_capture(monkeypatch) -> None:
    """Capture off keeps the optimization: nothing is emitted for a withheld step."""
    import vllm_omni.core.sched.omni_ar_scheduler as module

    monkeypatch.setattr(module, "_should_emit_engine_output", lambda *args, **kwargs: False)
    requests = [_Request("r0")]
    requests[0].sampling_params = SimpleNamespace(num_logprobs=None)
    requests[0].num_computed_tokens = 10
    requests[0].num_in_flight_tokens = 1
    scheduler = _make_scheduler_stub(requests)
    _bind_request_lifecycle(scheduler, update_request=lambda request, token_ids: (token_ids, False))
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    model_runner_output = _capture_step_runner_output(None, sampled=[[5]], expected=[False])
    model_runner_output.multimodal_outputs = [{}]
    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    emitted = outputs.get(requests[0].client_index)
    assert emitted is None or emitted.outputs == []


def test_capture_step_is_emitted_on_the_general_arm_when_per_step_outputs_are_withheld(monkeypatch) -> None:
    """A resumable speech stage never takes the fast arm; capture still forbids dropping the step."""
    import vllm_omni.core.sched.omni_ar_scheduler as module

    monkeypatch.setattr(module, "_should_emit_engine_output", lambda *args, **kwargs: False)
    requests = [_Request("r0")]
    requests[0].sampling_params = SimpleNamespace(num_logprobs=None)
    requests[0].num_computed_tokens = 10
    requests[0].num_in_flight_tokens = 1
    scheduler = _make_scheduler_stub(requests)
    scheduler._native_resumable = True
    scheduler._pending_chunk_commits = []
    _bind_request_lifecycle(scheduler, update_request=lambda request, token_ids: (token_ids, False))
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    payload = b"unit"
    model_runner_output = _capture_step_runner_output(payload, sampled=[[5]], expected=[True])
    outputs = OmniARScheduler.update_from_output(scheduler, scheduler_output, model_runner_output)
    [output] = outputs[requests[0].client_index].outputs
    assert list(output.new_token_ids) == [5]
    assert output.action_capture_payload == payload
    assert output.action_capture_expected is True
    [commit] = scheduler._pending_chunk_commits
    assert commit.request_id == "r0" and commit.token_ids == [5]
