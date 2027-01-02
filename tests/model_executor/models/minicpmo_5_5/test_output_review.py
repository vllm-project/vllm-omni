# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models

from tests.engine.duplex.test_session_runner import _fake_encode_audio, close_harness, open_harness
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import plugin as minicpm45_plugin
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


def _stage2_waveform(turn_id: int, epoch: int = 0) -> SimpleNamespace:
    mm = {
        "audio": np.zeros(240, dtype=np.float32),
        "sr": 24000,
        "meta": {
            "duplex_turn_id": turn_id,
            "duplex_epoch": epoch,
            "tts_is_last_chunk": np.array([True]),
        },
    }
    return SimpleNamespace(
        request_id="r",
        stage_id=2,
        finished=False,
        outputs=[SimpleNamespace(text="", token_ids=[], multimodal_output=mm)],
        multimodal_output=mm,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("modalities", [("audio", "text"), ("text",)], ids=["audio_text", "text_only"])
@pytest.mark.parametrize("unit_final", [False, True], ids=["streaming_append", "final_append"])
@pytest.mark.parametrize(
    ("unit_tokens", "expected_model_listen"),
    [([1, 5, 6, 7], True), ([2, 3, 5, 6, 7], False)],
    ids=["model_listen", "empty_spoken_slot"],
)
async def test_future_turn_non_terminal_listen_keeps_active_response_and_drains_stage2_audio(
    monkeypatch, plugin, modalities, unit_final, unit_tokens, expected_model_listen
):
    async def fake_ref_audio(model_config, prompt_names=()):
        del model_config, prompt_names
        return np.zeros(160, dtype=np.float32), 16000

    monkeypatch.setattr(minicpm45_plugin, "resolve_default_ref_audio", fake_ref_audio)
    plugin.data_plane._encode_audio = _fake_encode_audio
    seen: list[dict[str, object]] = []
    project_output = plugin.data_plane.project_output

    def capture(output, *, context=None):
        items = list(project_output(output, context=context))
        if getattr(output, "stage_id", None) == 0:
            seen.extend(items)
        return iter(items)

    monkeypatch.setattr(plugin.data_plane, "project_output", capture)
    h = await open_harness(
        plugin=plugin,
        stage_count=3,
        modalities=modalities,
        auto_response=True,
        model="openbmb/MiniCPM-o-5_5",
    )
    try:
        recorded_listen_turns: list[int | None] = []
        record_unit_listened = h.runner.model._record_unit_listened

        def capture_listened(model_result, *, model_turn_id):
            recorded_listen_turns.append(model_turn_id)
            return record_unit_listened(model_result, model_turn_id=model_turn_id)

        monkeypatch.setattr(h.runner.model, "_record_unit_listened", capture_listened)
        h.session.complete_model_turn(2)
        response_id = h.session.begin_response(turn_id=3)
        h.session.bind_request("r")
        plugin.data_plane.streams["r"].unit_finals.append(unit_final)
        h.deliver(
            snapshot(unit_tokens),
            stage_id=0,
            segment_finished=True,
            segment_token_ids=(unit_tokens[-1],),
            model_turn_id=4,
        )
        events = await h.settle()

        assert not plugin.data_plane.streams["r"].unit_finals
        assert len(seen) == 1
        assert seen[0]["is_listen"] and not seen[0]["end_of_turn"]
        assert seen[0]["model_listen"] is expected_model_listen
        assert "model_turn_id" not in seen[0]
        assert recorded_listen_turns == [4]
        assert not [event for event in events if event.type in {"response.done", "response.listen"}]
        assert h.session.active_response_id == response_id
        assert h.session.active_response_turn_id == 3

        post_listen_context = plugin.data_plane_context(
            epoch=h.session.epoch,
            turn_id=h.session.turn_id,
            active_response_turn_id=h.session.active_response_turn_id,
            active_response_id=h.session.active_response_id,
            auto_responds=True,
            response_format="wav",
            speed=None,
            modalities=modalities,
        )
        (chunk,) = plugin.data_plane.project_output(
            _stage2_waveform(turn_id=3, epoch=h.session.epoch), context=post_listen_context
        )
        assert chunk["audio_data"] == "wav-240"
        assert chunk["model_turn_id"] == 3
        assert (
            list(
                plugin.data_plane.project_output(
                    _stage2_waveform(turn_id=2, epoch=h.session.epoch), context=post_listen_context
                )
            )
            == []
        )

        next_epoch = plugin.data_plane_context(
            epoch=h.session.epoch + 1,
            turn_id=h.session.turn_id,
            active_response_turn_id=h.session.active_response_turn_id,
            active_response_id=h.session.active_response_id,
            auto_responds=True,
            response_format="wav",
            speed=None,
            modalities=modalities,
        )
        assert (
            list(
                plugin.data_plane.project_output(_stage2_waveform(turn_id=3, epoch=h.session.epoch), context=next_epoch)
            )
            == []
        )
    finally:
        await close_harness(h)


def test_future_turn_tool_call_keeps_model_turn_id_while_listen_omits_it(plugin):
    context = DuplexDataPlaneContext(
        turn_id=3,
        active_response_turn_id=3,
        active_response_id="r",
        model_turn_id=4,
        auto_responds=True,
        modalities=("audio", "text"),
    )
    call, listen = plugin.data_plane.project_output(snapshot(LISTEN), context=context)
    assert call["function_call"]["name"] == "lookup"
    assert call["model_turn_id"] == 4
    assert listen["model_listen"] and not listen["end_of_turn"]
    assert "model_turn_id" not in listen


@pytest.mark.parametrize(
    ("thinker_only", "auto_responds", "turn_id", "active_response_id", "active_turn", "model_turn", "expected_turn"),
    [
        (True, True, 3, "r", 3, 4, 4),
        (False, False, 3, "r", 3, 4, 4),
        (False, True, 3, None, 3, 4, 4),
        (False, True, 3, "r", None, 4, 4),
        (False, True, 5, "r", 3, None, 3),
        (False, True, 4, "r", 4, 4, 4),
    ],
    ids=[
        "thinker_only",
        "manual_response",
        "missing_active_response_id",
        "missing_active_response_turn_id",
        "missing_model_turn_id",
        "same_turn",
    ],
)
def test_non_draining_non_terminal_listen_preserves_model_turn_id(
    plugin, thinker_only, auto_responds, turn_id, active_response_id, active_turn, model_turn, expected_turn
):
    plugin.data_plane.thinker_only = thinker_only
    context = DuplexDataPlaneContext(
        turn_id=turn_id,
        active_response_turn_id=active_turn,
        active_response_id=active_response_id,
        model_turn_id=model_turn,
        auto_responds=auto_responds,
        modalities=("audio", "text"),
    )
    (listen,) = plugin.data_plane.project_output(snapshot([1, 5, 6, 7]), context=context)
    assert listen["is_listen"] and listen["model_listen"]
    assert listen["model_turn_id"] == expected_turn
