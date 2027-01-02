# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU checks for scheduled function rows; no model or CUDA execution."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.nemotron_voicechat.duplex.data_plane import NemotronVoiceChatDataPlaneSession
from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_thinker import (
    NemotronVoiceChatThinkerForConditionalGeneration as Thinker,
)
from vllm_omni.model_executor.models.nemotron_voicechat.runtime_info import FAST_PATH_RESPONSE
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, _client_multimodal_output_keys

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def thinker_shell(*, forced=None):
    thinker = Thinker.__new__(Thinker)
    torch.nn.Module.__init__(thinker)
    thinker._use_function_head, thinker._dtype = True, torch.float32
    thinker.function_head = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        thinker.function_head.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]))
    thinker._sessions = {"one": {}, "other": {}}
    if forced is not None:
        thinker._sessions["one"].update(forced_function_token=forced, forced_function_tokens=[forced])
    return thinker


@pytest.mark.parametrize("valid_rows", [1, 3])
@pytest.mark.parametrize("forced", [None, 99])
def test_function_projection_ignores_trailing_padding(valid_rows, forced):
    thinker = thinker_shell(forced=forced)
    hidden = torch.zeros(valid_rows + 1, 2)
    hidden[valid_rows - 1] = torch.tensor([1.0, 0.0])
    hidden[-1] = torch.tensor([0.0, 1.0])
    envelope = thinker.make_omni_output(
        hidden, model_intermediate_buffer=[{"request_id": "one"}], request_token_spans=[(0, valid_rows)]
    )
    # The same real linear head chooses 0 on the scheduled row and 1 on
    # padding. The projection must never turn the padding row into a call.
    expected = 0 if forced is None else forced
    assert int(envelope.multimodal_outputs["nvc_function_token"]) == expected
    output = thinker.postprocess(hidden[:valid_rows], request_id="one", multimodal_outputs=envelope.multimodal_outputs)
    assert int(output["nvc_prev_function_token"]) == expected


@pytest.mark.parametrize("spans", [None, [], [(0, 3)], [(1, 1)], [(True, 1)], ["invalid"]])
@pytest.mark.parametrize("forced", [None, 99])
def test_missing_or_invalid_span_uses_request_local_fallback(spans, forced):
    thinker = thinker_shell(forced=forced)
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    kwargs = {"model_intermediate_buffer": [{"request_id": "one"}]}
    if spans is not None:
        kwargs["request_token_spans"] = spans
    envelope = thinker.make_omni_output(hidden, **kwargs)
    assert "nvc_function_token" not in envelope.multimodal_outputs
    output = thinker.postprocess(hidden[:1], request_id="one", multimodal_outputs=envelope.multimodal_outputs)
    assert int(output["nvc_prev_function_token"]) == (0 if forced is None else forced)


def test_multi_request_projection_keeps_each_local_row():
    thinker = thinker_shell()
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]])
    envelope = thinker.make_omni_output(
        hidden,
        model_intermediate_buffer=[{"request_id": "one"}, {"request_id": "other"}],
        request_token_spans=[(0, 1), (1, 2)],
    )
    tokens = envelope.multimodal_outputs["nvc_function_token"]
    assert [int(token) for token in tokens] == [0, 1]
    for index, request_id in enumerate(["one", "other"]):
        output = thinker.postprocess(
            hidden[index : index + 1], request_id=request_id, multimodal_outputs=envelope.multimodal_outputs
        )
        assert int(output["nvc_prev_function_token"]) == index


def test_forced_response_does_not_charge_a_pending_call_ack_budget():
    thinker = thinker_shell()
    thinker._sessions["one"].update(
        nvc_text_pad_id=12,
        nvc_function_sotc_id=0,
        nvc_function_eotc_id=1,
        forced_function_token=42,
        forced_function_tokens=[42],
        nvc_tool_ack_queues={"call_b": [101, 102]},
        nvc_tool_ack_order=["call_b"],
        sampling_frame_eligible=True,
    )
    hidden = torch.tensor([[0.0, 1.0]])
    envelope = thinker.make_omni_output(
        hidden,
        model_intermediate_buffer=[{"request_id": "one"}],
        request_token_spans=[(0, 1)],
    )

    assert int(envelope.multimodal_outputs["nvc_function_fast_path"][0]) == FAST_PATH_RESPONSE
    assert "nvc_ack_continuation" not in envelope.multimodal_outputs

    thinker._sessions["one"].pop("forced_function_token")
    thinker._sessions["one"]["forced_function_tokens"] = []
    hidden = torch.tensor([[0.0, 1.0]])
    envelope = thinker.make_omni_output(
        hidden,
        model_intermediate_buffer=[{"request_id": "one"}],
        request_token_spans=[(0, 1)],
    )
    assert "nvc_function_fast_path" not in envelope.multimodal_outputs
    assert int(envelope.multimodal_outputs["nvc_ack_continuation"][0]) == 1


def test_ack_continuation_survives_the_client_payload_split():
    thinker = thinker_shell()
    thinker._sessions["one"].update(
        nvc_text_pad_id=12,
        nvc_function_sotc_id=0,
        nvc_function_eotc_id=1,
        nvc_tool_ack_queues={"call": [101, 102]},
        nvc_tool_ack_order=["call"],
        sampling_frame_eligible=True,
    )
    hidden = torch.tensor([[0.0, 1.0]])
    envelope = thinker.make_omni_output(
        hidden,
        model_intermediate_buffer=[{"request_id": "one"}],
        request_token_spans=[(0, 1)],
    )
    assert int(envelope.multimodal_outputs["nvc_ack_continuation"][0]) == 1

    payload = request_payload(envelope, ["one"], [(0, 1)], 0)
    assert int(payload["nvc_ack_continuation"]) == 1


def test_intermediate_prefill_does_not_publish_or_consume_a_forced_token():
    thinker = thinker_shell(forced=99)
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    info = {
        "request_id": "one",
        "_omni_is_prefill": True,
        "_omni_num_computed_tokens": 0,
        "_omni_prompt_len": 4,
    }
    envelope = thinker.make_omni_output(hidden, model_intermediate_buffer=[info], request_token_spans=[(0, 2)])
    assert "nvc_function_token" not in envelope.multimodal_outputs
    assert thinker._sessions["one"]["forced_function_token"] == 99

    final_info = dict(info, _omni_num_computed_tokens=2)
    final = thinker.make_omni_output(hidden, model_intermediate_buffer=[final_info], request_token_spans=[(0, 2)])
    assert int(final.multimodal_outputs["nvc_function_token"]) == 99
    assert thinker._sessions["one"]["forced_function_token"] == 99


def test_mixed_prefill_keeps_the_other_requests_token():
    thinker = thinker_shell()
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    envelope = thinker.make_omni_output(
        hidden,
        model_intermediate_buffer=[
            {
                "request_id": "one",
                "_omni_is_prefill": True,
                "_omni_num_computed_tokens": 0,
                "_omni_prompt_len": 8,
            },
            {"request_id": "other"},
        ],
        request_token_spans=[(0, 1), (1, 2)],
    )
    tokens = envelope.multimodal_outputs["nvc_function_token"]
    assert tokens[0].numel() == 0
    assert int(tokens[1]) == 1


def test_single_row_legacy_projection_is_unambiguous():
    thinker = thinker_shell()
    envelope = thinker.make_omni_output(torch.tensor([[1.0, 0.0]]), model_intermediate_buffer=[{"request_id": "one"}])
    assert int(envelope.multimodal_outputs["nvc_function_token"]) == 0


def request_payload(envelope, request_ids, spans, index):
    """Request ``index``'s client payload, split the way the MRv2 async-chunk runner does."""
    total = spans[-1][1]
    _, client = OmniARModelRunner._build_async_chunk_outputs_from_mm(
        envelope.multimodal_outputs,
        np.array([start for start, _ in spans] + [total]),
        np.array([end - start for start, end in spans]),
        len(spans),
        total,
        len(envelope.text_hidden_states),
        list(request_ids),
        "latent",  # Stage 0's engine_output_type.
        client_output_keys=_client_multimodal_output_keys(Thinker),
    )
    return (client[index] if client else None) or {}


def client_events(projector, request_id, payload):
    output = SimpleNamespace(
        stage_id=0,
        request_output=SimpleNamespace(request_id=request_id, outputs=[SimpleNamespace(multimodal_output=payload)]),
    )
    return list(projector.project_output(output))


@pytest.mark.parametrize("first_rows", [1, 3])
@pytest.mark.parametrize("request_ids", [("one",), ("one", "other"), ("other", "one")])
def test_batched_function_boundaries_reach_each_data_plane(first_rows, request_ids):
    """Each session's call and tool-result acknowledgement reach its own client through the MRv2 split."""
    thinker = thinker_shell()
    generations = {"one": 3, "other": 5}
    for request_id in request_ids:
        thinker._sessions[request_id]["function_response_generation"] = generations[request_id]
    spans = [(0, first_rows), (first_rows, first_rows + 1)][: len(request_ids)]
    projectors = {request_id: NemotronVoiceChatDataPlaneSession(lambda *_: None) for request_id in request_ids}
    calls: dict[str, list[dict[str, object]]] = {request_id: [] for request_id in request_ids}
    for request_id, projector in projectors.items():
        projector.configure_runtime(
            {
                "nvc_text_bos_id": 10,
                "nvc_text_eos_id": 11,
                "nvc_text_pad_id": 12,
                "nvc_function_sotc_id": 0,
                "nvc_function_eotc_id": 1,
                "nvc_tokenizer_ref": "test",
            },
            tokenizer=SimpleNamespace(decode=lambda *_args, **_kwargs: ""),
        )
        projector._decode = lambda ids, name=request_id: (
            '[{"name":"' + name + '","arguments":{"value":37}}]' if ids == [2] else ""
        )
    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    # Staggered calls expose cross-request starts, bodies and ends.
    for frame, decisions in enumerate(((0, 2), (2, 0), (1, 2), (2, 1))):
        hidden = torch.zeros(spans[-1][1] + 1, 2)
        for (_, end), decision in zip(spans, decisions):
            hidden[end - 1] = vectors[decision]
        hidden[-1] = vectors[1]  # Padding must never close either call.
        envelope = thinker.make_omni_output(
            hidden, model_intermediate_buffer=[{"request_id": rid} for rid in request_ids], request_token_spans=spans
        )
        for index, request_id in enumerate(request_ids):
            payload = request_payload(envelope, request_ids, spans, index)
            update = thinker.postprocess(
                hidden[slice(*spans[index])], request_id=request_id, multimodal_outputs=envelope.multimodal_outputs
            )
            assert int(update["nvc_prev_function_token"]) == decisions[index]
            assert int(payload["nvc_function_token"]) == decisions[index]
            assert int(payload["nvc_function_response_consumed_generation"]) == generations[request_id]
            calls[request_id].extend(
                event
                for event in client_events(projectors[request_id], request_id, payload)
                if event.get("function_call") is True
            )
        expected = [0, 0] if frame < 2 else [1, frame - 2]
        assert [len(calls[rid]) for rid in request_ids] == expected[: len(request_ids)]
    for request_id in request_ids:
        assert calls[request_id][0]["name"] == request_id
        assert calls[request_id][0]["arguments"] == '{"value":37}'
    assert len({calls[rid][0]["call_id"] for rid in request_ids}) == len(request_ids)


@pytest.mark.parametrize("forced", [None, 99])
def test_intermediate_prefill_does_not_publish_or_consume_function_token(forced):
    thinker = thinker_shell(forced=forced)
    info = {"request_id": "one", "_omni_is_prefill": True, "_omni_num_computed_tokens": 0, "_omni_prompt_len": 4}
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    spans = [(0, 2)]
    projector = NemotronVoiceChatDataPlaneSession(lambda *_: None)
    projector.configure_runtime(
        {
            "nvc_text_bos_id": 10,
            "nvc_text_eos_id": 11,
            "nvc_text_pad_id": 12,
            "nvc_function_sotc_id": 0,
            "nvc_function_eotc_id": 1 if forced is None else forced,
            "nvc_tokenizer_ref": "test",
        },
        tokenizer=SimpleNamespace(decode=lambda *_args, **_kwargs: ""),
    )
    projector._decode = lambda ids: '[{"name":"one","arguments":{}}]' if ids == [2] else ""
    for function_id in (0, 2):
        assert client_events(projector, "one", {"nvc_function_token": torch.tensor([function_id])}) == []
    for computed, expected in ((0, None), (2, 1 if forced is None else forced)):
        info["_omni_num_computed_tokens"] = computed
        envelope = thinker.make_omni_output(hidden, model_intermediate_buffer=[info], request_token_spans=spans)
        payload = request_payload(envelope, ["one"], spans, 0)
        token = payload.get("nvc_function_token")
        if expected is None:
            assert token is None or token.numel() == 0
            assert client_events(projector, "one", payload) == []
        else:
            assert int(token) == expected
            events = client_events(projector, "one", payload)
            assert len(events) == 1 and events[0].get("function_call") is True
        update = thinker.postprocess(hidden[:2], multimodal_outputs=envelope.multimodal_outputs, **info)
        if expected is None:
            assert update == {}
            if forced is not None:
                assert thinker._sessions["one"]["forced_function_tokens"] == [forced]
        else:
            assert int(update["nvc_prev_function_token"]) == expected
            assert thinker._sessions["one"].get("forced_function_tokens", []) == []
    info["_omni_is_prefill"] = False
    envelope = thinker.make_omni_output(hidden[:1], model_intermediate_buffer=[info], request_token_spans=[(0, 1)])
    payload = request_payload(envelope, ["one"], [(0, 1)], 0)
    assert int(payload["nvc_function_token"]) == 0  # The forced token is not emitted again.


@pytest.mark.parametrize("request_ids", [("one", "other"), ("other", "one")])
def test_mixed_prefill_decode_keeps_empty_slots_and_forced_ownership(request_ids):
    thinker = thinker_shell(forced=99)
    thinker._sessions["other"].update(forced_function_token=98, forced_function_tokens=[98])
    infos, spans, hidden_parts = [], [], []
    cursor = 0
    for request_id in request_ids:
        rows = 2 if request_id == "one" else 1
        infos.append(
            {
                "request_id": request_id,
                "_omni_is_prefill": request_id == "one",
                "_omni_num_computed_tokens": 0,
                "_omni_prompt_len": 4,
            }
        )
        spans.append((cursor, cursor + rows))
        cursor += rows
        hidden_parts.append(torch.ones(rows, 2))
    hidden = torch.cat([*hidden_parts, torch.zeros(1, 2)])
    envelope = thinker.make_omni_output(hidden, model_intermediate_buffer=infos, request_token_spans=spans)
    for index, info in enumerate(infos):
        request_id = info["request_id"]
        payload = request_payload(envelope, request_ids, spans, index)
        update = thinker.postprocess(
            hidden[slice(*spans[index])], multimodal_outputs=envelope.multimodal_outputs, **info
        )
        if request_id == "one":
            assert payload["nvc_function_token"].numel() == 0
            assert update == {}
            assert thinker._sessions["one"]["forced_function_tokens"] == [99]
        else:
            assert int(payload["nvc_function_token"]) == int(update["nvc_prev_function_token"]) == 98
            assert thinker._sessions["other"]["forced_function_tokens"] == []


@pytest.mark.parametrize("tail", [False, True])
def test_talker_boundary_during_paced_ack_result(tail: bool) -> None:
    thinker = thinker_shell()
    session = thinker._sessions["one"]
    session.update(
        nvc_text_pad_id=12,
        nvc_text_eos_id=2,
        nvc_speaking_pad=12,
        nvc_speaking_call="call",
        nvc_ack_finish_pads=int(tail),
        nvc_tool_ack_queues={"call": [12] * 49},
        nvc_tool_ack_order=["call"],
    )
    runtime = {
        "nvc_function_response_generation": 1,
        "nvc_function_response_batches": [{"generation": 1, "token_ids": [42] * 30}],
    }
    thinker._sync_tool_ack(session, runtime)
    session.pop("nvc_finishing_ack", None)
    boundaries = []
    for frame in range(1, 31):
        thinker._sync_forced_function_response(session, runtime)
        envelope = thinker.make_omni_output(
            torch.tensor([[0.0, 1.0]]), model_intermediate_buffer=[{"request_id": "one"}], request_token_spans=[(0, 1)]
        )
        marker = envelope.multimodal_outputs.get("nvc_ack_talker_eos")
        if marker is not None:
            boundaries.append((frame, int(marker[0])))
        session["forced_function_tokens"].pop(0)
        session.pop("forced_function_token")
    assert boundaries == ([(8, 2)] if tail else [])
