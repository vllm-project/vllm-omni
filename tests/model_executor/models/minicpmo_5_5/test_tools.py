# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 5.5 tool sessions require neither weights nor a running engine here."""

import json
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.tool_calls import ToolCallLedger, ToolCallOrigin
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tool_sampling import SlotDecoder
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tools import EVENTS, ToolStream, tool_definitions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.units import parse_unit
from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import spoken_tokens

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_tool_declarations():
    flat = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    wrapped = {"type": "function", "function": {"name": "lookup", "parameters": flat["parameters"]}}
    assert tool_definitions([flat]) == tool_definitions([wrapped]) == [wrapped]
    with pytest.raises(DuplexRuntimeConfigError):
        tool_definitions([flat, wrapped])
    with pytest.raises(DuplexRuntimeConfigError):
        tool_definitions([{"type": "other"}])


def test_spoken_only_handoff():
    special = {"spoken_end_token_id": 248160, "non_spoken_end_token_id": 248162, "listen_token_id": 1}
    listen = [1, 248160, 248161, 8, 248162]
    speak = [2, 3, 4, 248160, 248161, 9, 248162]
    assert spoken_tokens([2, 3, 4], special) == [2, 3, 4]
    assert spoken_tokens(listen + speak, special) == [2, 3, 4]
    with pytest.raises(ValueError, match="spoken slot"):
        spoken_tokens([2, 248162], special)


@pytest.mark.parametrize("first,spoken,budget", [(1, [1], 3), (2, [2, 4, 3], 2)])
def test_tool_unit_boundaries(first, spoken, budget):
    decoder = SlotDecoder(5, 6, 7, 8, frozenset({9}), abort=0)
    sampler = SimpleNamespace(listen=1, chunk_eos=3, turn_eos=4)
    opts = DuplexOptions(temperature=0.0, listening_budget=3, speaking_budget=2)

    def sample(ids):
        return decoder.sample(torch.arange(11), ids, sampler, opts, None)

    if first == 2:
        assert sample([2, 4]) == 3
    assert sample(spoken) == 5
    assert sample([*spoken, 5]) == 6
    prefix = [*spoken, 5, 6]
    assert sample(prefix) == 10
    assert sample([*prefix, 9]) == 7
    limited = [*prefix, *([10] * budget)]
    assert sample(limited) == 8
    assert sample([*limited, 8]) == 7


@pytest.fixture
def lookup_protocol():
    class Codec:
        def parse_and_validate_tools(self, tools):
            return [SimpleNamespace(function=SimpleNamespace(name="lookup"))]

        def deserialize_tool_call(self, wire, definition):
            assert wire == '<function name="lookup"/>'
            return SimpleNamespace(function=SimpleNamespace(arguments={"count": 3}))

    codec = Codec()
    return SimpleNamespace(
        start=1000,
        end=1001,
        budget_reached=1002,
        abort=1003,
        stop=7,
        spoken_end=5,
        listen=1,
        spoken_boundaries={1, 5},
        parse_unit=partial(parse_unit, spoken_end=5, stop=7, listen=1, spoken_boundaries={1, 5}),
        codec=codec,
        serializer=codec,
        ordinary=SimpleNamespace(
            decode_ordinary=lambda ids: bytes(ids).decode(), is_ordinary_token_id=lambda i: i < 256
        ),
    )


def test_tool_fragments_are_request_local(lookup_protocol):
    one, other = (ToolStream.create(lookup_protocol, []) for _ in range(2))
    assert not list(one.feed([1000, *b"<function ", 1002]))
    assert not list(other.feed([*b'name="lookup"/>', 1001]))
    (result,) = one.feed([*b'name="lookup"/>', 1001])
    call = result["function_call"]
    assert call["name"] == "lookup"
    assert json.loads(call["arguments"]) == {"count": 3}
    (invalid,) = one.feed([1000, *b'<function name="other"/>', 1001])
    assert invalid["error_code"] == "invalid_tool_call"


def test_tool_call_ids_survive_epoch_change(lookup_protocol):
    plane = MiniCPMO55DuplexPlugin(lambda *args: None).data_plane
    ledger = ToolCallLedger(max_calls=4, clock=lambda: 0.0)

    def call(session_id, epoch):
        request_id = duplex_resource_request_id(DuplexFence(session_id, epoch=epoch), "stage0")
        plane.start_tool_stream(session_id, request_id, lookup_protocol, [])
        stream = plane.streams[request_id]
        (event,) = stream.feed([1000, *b'<function name="lookup"/>', 1001])
        plane.close_request(request_id)
        return event["function_call"]["call_id"]

    for epoch in range(2):
        ledger.invalidate_epoch(epoch)
        call_id = call("a", epoch)
        ledger.register(ToolCallOrigin(call_id, epoch, epoch, None, f"item_{epoch}"))
        assert call_id == f"fc_call_{epoch + 1:06d}"
    assert call("b", 0) == "fc_call_000001"
    plane.close_session("a")
    assert call("a", 0) == "fc_call_000001"
    assert call("b", 1) == "fc_call_000002"


def test_late_tool_response_survives_an_inflight_append():
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    sent = plugin.note_published_function_call({}, call_id="first", history_len=0)
    output = {"call_id": "first", "output": "ok"}
    latest = plugin.runtime_config_for_function_output(None, sent, output)
    remaining = plugin.reconcile_submitted_runtime(latest, sent)
    assert remaining[EVENTS] == [output]
    assert plugin.reconcile_submitted_runtime(remaining, remaining)[EVENTS] == []


def test_listen_decision_uses_most_recent_slot_and_not_just_stop_token(lookup_protocol):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    protocol = lookup_protocol
    plugin.protocol = protocol
    plugin.data_plane.streams["session"] = ToolStream(protocol, {})
    completion = SimpleNamespace(token_ids=[7], cumulative_token_ids=[2, 5, 6, 9, 7, 1, 5, 6, 9, 7])
    output = SimpleNamespace(request_id="session", outputs=[completion])
    kwargs = dict(output=output, stage_id=0, segment_finished=True, segment_token_ids=(7,))
    decision = plugin.decide_output(**kwargs)
    assert decision.metadata["model_listen"]
    completion.cumulative_token_ids.extend([2, 5, 6, 9, 7])
    empty = plugin.decide_output(**kwargs)
    assert not empty.metadata["model_listen"]
    assert plugin.unit_decision(stage_id=0, decision=empty).ends_unit
    completion.cumulative_token_ids.extend([2, 8, 5, 6, 9, 7])
    assert plugin.decide_output(**kwargs) is None
    plugin.data_plane.close_request("session")
    assert "session" not in plugin.data_plane.streams


def test_two_calls_in_listen_unit_published_once_and_no_private_text(lookup_protocol):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    protocol = lookup_protocol
    plugin.data_plane.streams["session"] = ToolStream(protocol, {"lookup": object()})
    call = [1000, *b'<function name="lookup"/>', 1001]
    ids = [1, 5, 6, *b"private", *call, *call, 7]
    output = SimpleNamespace(request_id="session", stage_id=0, outputs=[SimpleNamespace(token_ids=ids)])
    results = list(plugin.data_plane.project_output(output))
    assert [r["function_call"]["call_id"] for r in results[:-1]] == ["fc_call_000001", "fc_call_000002"]
    assert results[-1]["is_listen"]
    assert "private" not in str(results)
    assert not list(plugin.data_plane.project_output(output))


def test_final_stage0_is_listen_in_tool_mode():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.units import parse_unit

    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    protocol = SimpleNamespace(
        stop=7,
        listen=1,
        spoken_end=5,
        turn_end=4,
        parse_unit=lambda ids: parse_unit(ids, spoken_end=5, stop=7, listen=1),
    )
    stream = ToolStream(protocol, {})
    stream.consumed = 6
    plugin.data_plane.streams["req1"] = stream

    listen_out = SimpleNamespace(
        request_id="req1",
        outputs=[SimpleNamespace(token_ids=[2, 8, 5, 6, 9, 7, 1, 5, 6, 9, 7])],
    )
    assert plugin.data_plane.final_stage0_is_listen(listen_out) is True

    stream.consumed = 5
    speak_out = SimpleNamespace(
        request_id="req1",
        outputs=[SimpleNamespace(token_ids=[1, 5, 6, 9, 7, 2, 8, 5, 6, 9, 7])],
    )
    assert plugin.data_plane.final_stage0_is_listen(speak_out) is False
