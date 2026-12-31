# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models

from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import unpack_handoff_tensor
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tools import ToolProtocol, ToolStream
from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import _native_duplex_segment_output_ids
from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import llm2tts, spoken_tokens

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CALL = [1000, *b'<function name="lookup"/>', 1001]
SPEAK = [2, 20, 3, 5, 6, 99, 7]
LISTEN = [1, 5, 6, *CALL, 7]


@pytest.fixture
def plugin():
    tokens = {
        "<tool_call>": 1000,
        "</tool_call>": 1001,
        "<|listen|>": 1,
        "<|chunk_eos|>": 3,
        "</ai_spoken_slot>": 5,
        "</ai_non_spoken_slot>": 7,
        "<|non_spoken_abort|>": 1002,
        "<|non_spoken_budget_reached|>": 1003,
        "<|turn_eos|>": 4,
    }
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=lambda s: tokens.setdefault(s, 500 + len(tokens)), unk_token_id=None
    )
    serializer = SimpleNamespace(
        deserialize_tool_call=lambda *args: SimpleNamespace(function=SimpleNamespace(arguments={}))
    )
    codec = SimpleNamespace(
        get_tool_serializer=lambda _: serializer,
        OrdinaryTokenizer=lambda _: SimpleNamespace(
            decode_ordinary=lambda ids: bytes(ids).decode(), is_ordinary_token_id=lambda i: 32 <= i < 256
        ),
    )
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    plugin.protocol = ToolProtocol(tokenizer, codec)
    plugin.data_plane.streams["r"] = ToolStream(plugin.protocol, {"lookup": object()})
    return plugin


def test_legacy_tool_codec(plugin):
    protocol = plugin.protocol
    legacy = SimpleNamespace(
        get_o5_tool_serializer=protocol.codec.get_tool_serializer,
        O5OrdinaryTokenizer=protocol.codec.OrdinaryTokenizer,
    )
    restored = ToolProtocol(protocol.tokenizer, legacy)
    assert restored.serializer is protocol.serializer
    assert restored.ordinary.decode_ordinary([65]) == "A"


def snapshot(ids, reason=None):
    completion = SimpleNamespace(token_ids=ids[-1:], cumulative_token_ids=ids, finish_reason=reason)
    return SimpleNamespace(
        request_id="r", outputs=[completion], stage_id=0, metrics={"stage_metrics": {0: {"tokens": len(ids)}}}
    )


def test_cumulative_listen(plugin):
    plane = plugin.data_plane
    output = snapshot(SPEAK + LISTEN)
    decision = plugin.decide_output(stage_id=0, output=output, segment_finished=True, segment_token_ids=(7,))
    assert decision.metadata["model_listen"]
    assert plane.final_stage0_is_listen(output)
    call, listen = plane.project_output(output)
    assert call["function_call"]["name"] == "lookup"
    assert listen["model_listen"]
    assert sum("stage_metrics" in item for item in (call, listen)) == 1
    assert not list(plane.project_output(output))
    assert handoff(SPEAK + LISTEN) == ([1], "")


def handoff(ids):
    return _native_duplex_segment_output_ids(
        ids,
        "private",
        SimpleNamespace(bridge_states={}),
        request_id="r",
        special_token_ids={"spoken_end_token_id": 5, "non_spoken_end_token_id": 7, "listen_token_id": 1},
        spoken_tokens=spoken_tokens,
    )[:2]


def test_checkpoint_handoff():
    assert handoff(LISTEN + SPEAK) == ([2, 20, 3], "")


@pytest.mark.parametrize(
    "control,expected",
    [("non_spoken_abort", 0), ("non_spoken_budget_reached", 1), ("no_action", 0), ("non_spoken_eos", 0)],
)
def test_cancel_or_resume(plugin, control, expected):
    plane = plugin.data_plane
    first = [1, 5, 6, *CALL[:-1], plugin.protocol.token(f"<|{control}|>"), 7]
    list(plane.project_output(snapshot(first)))
    results = list(plane.project_output(snapshot(first + [1, 5, 6, 1001, 7])))
    assert sum("function_call" in item for item in results) == expected


def test_codec_type_error(plugin):
    def invalid(*args):
        raise TypeError

    plugin.protocol.serializer.deserialize_tool_call = invalid
    error, listen = plugin.data_plane.project_output(snapshot(LISTEN))
    assert error["error_code"] == "invalid_tool_call"
    assert error["error"] == "Invalid MiniCPM-o tool call"


def test_empty_audio_unit(plugin):
    (result,) = plugin.data_plane.project_output(
        snapshot([2, 3, 5, 6, 7]), context=DuplexDataPlaneContext(model_turn_id=9)
    )
    assert result["is_listen"] and not result["model_listen"]
    assert result["model_turn_id"] == 9
    assert result["stage_metrics"]["0"]["tokens"] == 5


def test_split_utf8(plugin):
    plane = plugin.data_plane
    plane.thinker_only = True
    plane.tokenizer = Tokenizer(models.WordLevel({"<0xE4>": 20, "<0xB8>": 21, "<0xAD>": 22}))
    plane.tokenizer.decoder = decoders.ByteFallback()
    plugin.protocol.tokenizer.decode = plane.tokenizer.decode
    (first,) = plane.project_output(snapshot(SPEAK))
    second, done = plane.project_output(snapshot(SPEAK + [2, 21, 22, 4, 3, 5, 6, 99, 7]))
    assert first["text"] + second["text"] == "中"
    assert first["segment_complete"] and done["end_of_turn"]


def test_length_cap_recovery(plugin):
    plane = plugin.data_plane
    partial = SPEAK[:-1]
    assert not list(plane.project_output(snapshot(partial)))
    (error,) = plane.project_output(snapshot(partial, "length"))
    assert error["error_code"] == "runtime_data_plane_unterminated_unit"
    call, listen = plane.project_output(snapshot(partial + LISTEN))
    assert listen["model_listen"] and "function_call" in call


def _talker_source(history, unit, tools):
    source = snapshot(history.copy())
    source.prompt_token_ids = [101]
    rows = [101, *unit[:-1]]
    latent = torch.arange(len(rows) * 4, dtype=torch.float32).reshape(-1, 4)
    source.outputs[0].text = "private"
    source.outputs[0].multimodal_output = {
        "duplex_prompt_token_ids": [101],
        "latent": latent,
        "latent_input_ids": torch.tensor(rows).reshape(-1, 1),
        "latent_positions": torch.arange(len(rows)).reshape(-1, 1),
        "meta": {
            "duplex_tools_enabled": int(tools),
            "tts_bos_token_id": 10,
            "tts_eos_token_id": 11,
            "listen_token_id": 1,
            "speak_token_id": 2,
            "chunk_eos_token_id": 3,
            "turn_eos_token_id": 4,
            "spoken_end_token_id": torch.tensor([5]),
            "non_spoken_end_token_id": torch.tensor([7]),
        },
    }
    return source


def test_talker_decodes_only_spoken_rows():
    source = _talker_source(LISTEN + SPEAK, SPEAK, True)
    latent = source.outputs[0].multimodal_output["latent"]
    decoded = []

    def decode(ids, **kwargs):
        decoded.append(ids)
        return "spoken"

    context = SimpleNamespace(bridge_states={}, source_token_decoder=decode)
    (prompt,) = llm2tts([source], prompt=[{}], _streaming_context=context)
    info = prompt["model_intermediate_buffer"]
    assert decoded[0] == [2, 20, 3]
    assert all(set(ids) <= {2, 20, 3} for ids in decoded)
    assert info["ids"]["tts"] == [20]
    assert torch.equal(unpack_handoff_tensor(info["hidden_states"]["tts"]), latent[2:3])


def test_malformed_slots_fail_closed(plugin):
    ids = [2, 20, 3, 6, 99, 7]
    with pytest.raises(ValueError, match="spoken slot"):
        handoff(ids)
    with pytest.raises(ValueError, match="spoken slot"):
        handoff(SPEAK[:-1])
    (error,) = plugin.data_plane.project_output(snapshot(ids))
    assert error["error_code"] == "runtime_data_plane_unterminated_unit"
    assert not list(plugin.data_plane.project_output(snapshot(ids)))


def test_tool_handoff_rejects_unframed_tokens():
    meta = {"duplex_tools_enabled": 1, "spoken_end_token_id": 5, "non_spoken_end_token_id": 7}
    with pytest.raises(ValueError, match="spoken slot"):
        spoken_tokens([2, 20, 6, 99], meta)
    with pytest.raises(ValueError, match="metadata"):
        spoken_tokens([2, 20, 6, 99], {"duplex_tools_enabled": 1})
    assert spoken_tokens([2, 20, 3], {"duplex_tools_enabled": 0}) == [2, 20, 3]


@pytest.mark.parametrize("tools", [False, True])
def test_spoken_utf8_across_talker_units(tools):
    tokenizer = Tokenizer(models.WordLevel({"<0xE4>": 20, "<0xB8>": 21, "<0xAD>": 22}))
    tokenizer.decoder = decoders.ByteFallback()
    context = SimpleNamespace(bridge_states={"duplex": {"turn_id": 0}}, source_token_decoder=tokenizer.decode)
    history = []

    def send(tokens):
        unit = [2, *tokens, 3]
        if tools:
            unit.extend([5, 6, 99, 7])
        history.extend(unit)
        source = _talker_source(history, unit, tools)
        (prompt,) = llm2tts([source], prompt=[{}], _streaming_context=context)
        return prompt["model_intermediate_buffer"]["meta"]["native_duplex_segment_text"]

    assert send([20]) == ""
    assert send([21, 22]) == "中"
    assert send([20]) == ""
    context.bridge_states["duplex"]["model_turn_id"] = 1
    assert "中" not in send([21, 22])


def test_manual_tool_call_after_prefix_listen(plugin):
    plane = plugin.data_plane
    plane.streams["r"].unit_finals.extend([False, False, True])
    prefix = [1, 5, 6, 7]
    assert not list(plane.project_output(snapshot(prefix)))
    (call,) = plane.project_output(snapshot(prefix + LISTEN))
    assert call["function_call"]["name"] == "lookup"
    (event,) = plane.project_output(snapshot(prefix + LISTEN + prefix))
    assert event["is_listen"]
    assert not plane.streams["r"].unit_finals
