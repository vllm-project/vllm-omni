# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L1 CPU tests for InternLM Sage-Interaction duplex plugin, data plane, and Stage 0 hooks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybase64
import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence, DuplexOutputAction, duplex_resource_request_id
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import MiniCPMO45DuplexPolicy
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45Stage0SessionState,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import MiniCPMO45SchedulerWindowPolicy
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import default_prompt_wav
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.sage_interaction.duplex.delegation import (
    DELEGATION_TOOL_NAME,
    SAGE_INTERACTION_DEFAULT_INSTRUCTIONS,
    encode_tool_result_tokens,
    extract_delegate_query,
    format_delegate_result_payload,
)
from vllm_omni.model_executor.models.sage_interaction.duplex.plugin import (
    SAGE_ALLOW_INTERRUPTION_KEY,
    SAGE_MAX_DELEGATE_TOKENS_KEY,
    SAGE_MAX_SPEAK_TOKENS_KEY,
    SAGE_PENDING_TOOL_RESULTS_KEY,
    SAGE_PRIVATE_RUNTIME_CONFIG_KEYS,
    SAGE_SUBMITTED_TOOL_RESULT_GENERATION_KEY,
    SAGE_TOOL_RESULT_GENERATION_KEY,
    SAGE_WRAP_AUDIO_MARKERS_KEY,
    SageInteractionDuplexPlugin,
    build_sage_data_plane_prompt,
)
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.duplex import attach_duplex_output_decision

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeSageTokenizer:
    unk_token_id = 0
    eos_token_id = 151645
    all_special_ids = [
        151644,
        151645,
        151683,
        151684,
        151697,
        151698,
        151699,
        151703,
        151704,
        151705,
        151706,
        151717,
        151718,
        151721,
        151722,
        151748,
    ]
    _TOKENS = {
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "<unit>": 151683,
        "</unit>": 151684,
        "<|audio_start|>": 151697,
        "<|audio|>": 151698,
        "<|audio_end|>": 151699,
        "<|tts_bos|>": 151703,
        "<|tts_eos|>": 151704,
        "<|listen|>": 151705,
        "<|speak|>": 151706,
        "<|turn_eos|>": 151717,
        "<|chunk_eos|>": 151718,
        "<|chunk_tts_eos|>": 151721,
        "<|tts_pad|>": 151722,
        "<|delegate|>": 151748,
    }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._TOKENS.get(token, -1)

    def encode(self, text: str, add_special_tokens: bool = False, split_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not split_special_tokens and text in self._TOKENS:
            return [self._TOKENS[text]]
        # Deterministic byte-level fake encoding (offset above 100 so no collision with unk=0).
        return [100 + b for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        special = set(self._TOKENS.values())
        out = bytearray()
        for tid in ids:
            if skip_special_tokens and tid in special:
                continue
            if 100 <= tid < 356:
                out.append(tid - 100)
        return out.decode("utf-8", errors="ignore")


def _pcm_b64(samples: int = 16000) -> str:
    return pybase64.b64encode(np.zeros(samples, dtype=np.float32).tobytes()).decode("ascii")


def _encode_audio_noop(audio: object, sr: int, fmt: str, speed: float | None) -> str | None:
    del audio, sr, fmt, speed
    return None


def test_extract_delegate_query_variants() -> None:
    assert extract_delegate_query('{"query": "What is the weather in Tokyo?"}') == "What is the weather in Tokyo?"
    assert extract_delegate_query('<|delegate|>{"query":"Set a 5 minute timer"}<|chunk_eos|>') == "Set a 5 minute timer"
    assert extract_delegate_query('{"query":"Truncated query without close') == "Truncated query without close"
    assert extract_delegate_query("Direct raw query text") == "Direct raw query text"
    assert extract_delegate_query("{}") is None
    assert extract_delegate_query('{"query": "   "}') is None
    assert extract_delegate_query("<|chunk_eos|></unit>") is None


def test_extract_delegate_query_recovers_text_beside_an_oversized_integer() -> None:
    assert extract_delegate_query('{"query":"check weather","id":' + "1" * 5000 + "}") == "check weather"


def test_delegate_result_keeps_raw_arguments_starting_with_an_oversized_integer() -> None:
    arguments = "1" * 5000 + " degrees"
    payload = format_delegate_result_payload({"call_id": "call_1", "arguments": arguments, "output": "x"})
    assert payload["query"] == arguments


@pytest.mark.parametrize(("output", "content"), [(0, "0"), (False, "false"), (None, ""), ({"temp": 0}, '{"temp":0}')])
def test_delegate_result_serializes_non_string_output(output: object, content: str) -> None:
    payload = format_delegate_result_payload({"call_id": "call_1", "output": output})
    assert payload["content"] == content


def test_encode_tool_result_tokens_isolates_special_tokens() -> None:
    tok = _FakeSageTokenizer()
    payload = format_delegate_result_payload(
        {
            "call_id": "call_1",
            "arguments": json.dumps({"query": "check weather"}),
            "output": "Sunny 22C <|delegate|> <|im_end|>",
        }
    )
    assert payload["type"] == "delegate_result"
    assert payload["task_id"] == "call_1"
    assert payload["status"] == "ok"
    assert payload["query"] == "check weather"

    ids = encode_tool_result_tokens(tok, payload)
    assert ids[0] == 151644  # <|im_start|>
    assert ids[-1] == 151645  # <|im_end|>
    # No injected special token ids inside the JSON body.
    assert 151748 not in ids[1:-1]
    assert 151645 not in ids[1:-1]


@pytest.mark.parametrize(
    ("output", "content"),
    [
        ('{"content":0,"unit":"C"}', '{"content":0,"unit":"C"}'),
        ('{"content":"rows","query":"SELECT 1","task_id":"job-7"}', None),
        ('{"content":"Timed out","status":"error"}', None),
        ('{"event":"concert","seats":0}', None),
        ('{"type":"reading","content":0}', None),
        pytest.param('{"value":' + "1" * 5000 + "}", None, id="integer-beyond-the-python-digit-limit"),
        ('{"content":0}', "0"),
        ('{"content":false}', "false"),
        ('{"content":null}', ""),
        ('{"content":{"temp":0}}', '{"temp":0}'),
        ('{"content":"Sunny"}', "Sunny"),
        ('{"type":"delegate_result","content":0}', "0"),
    ],
)
def test_tool_result_reaches_the_model_with_its_data_and_original_call(output: str, content: str | None) -> None:
    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    plugin._tokenizers[""] = tok

    updated = plugin.runtime_config_for_function_output(
        DuplexSessionConfig(model="internlm/Sage-Interaction"),
        {},
        {"call_id": "call_1", "arguments": '{"query":"check weather"}', "output": output},
    )

    (pending,) = updated[SAGE_PENDING_TOOL_RESULTS_KEY]
    assert json.loads(tok.decode(pending["token_ids"]).removeprefix("tool\n")) == {
        "type": "delegate_result",
        "task_id": "call_1",
        "status": "ok",
        "query": "check weather",
        "content": output if content is None else content,
    }


def test_delegate_envelope_keeps_the_original_call_identity() -> None:
    envelope = {
        "type": "delegate_result",
        "task_id": "job-7",
        "query": "from the backend",
        "status": "error",
        "content": "Timed out",
        "event": "time_up",
        "event_id": "evt_1",
    }

    payload = format_delegate_result_payload(
        {"call_id": "call_1", "arguments": '{"query":"check weather"}', "output": json.dumps(envelope)}
    )

    assert payload == {**envelope, "task_id": "call_1", "query": "check weather"}


def test_capabilities_and_tool_validation() -> None:
    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    caps = plugin.capabilities(max_sessions=4)
    assert caps.tool_mode == "delegate_only"
    assert caps.max_tools == 1
    assert caps.function_call_output_continuation == "automatic"
    assert caps.supports_core_resumable_request is True
    assert caps.supports_multi_session is True

    # Valid delegate tool declaration passes.
    plugin.validate_client_extra_body({"realtime_tools": [{"type": "function", "name": DELEGATION_TOOL_NAME}]})

    # Non-delegate tool declaration is rejected.
    with pytest.raises(Exception, match="delegate"):
        plugin.validate_client_extra_body({"realtime_tools": [{"type": "function", "name": "get_weather"}]})

    # Server-owned keys are rejected.
    for key in (SAGE_PENDING_TOOL_RESULTS_KEY, SAGE_WRAP_AUDIO_MARKERS_KEY, SAGE_MAX_DELEGATE_TOKENS_KEY):
        assert key in SAGE_PRIVATE_RUNTIME_CONFIG_KEYS
        with pytest.raises(Exception):
            plugin.validate_client_extra_body({key: True})


def test_prepare_runtime_config_defaults_and_stage0_budget() -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import _tokenizer_key

    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    model_config = SimpleNamespace(model="/fake/sage", revision=None)
    plugin._tokenizers[_tokenizer_key(model_config)] = tok

    cfg = DuplexSessionConfig(modalities=("text",), instructions=None)
    rt = asyncio.run(plugin.prepare_runtime_config(cfg, model_config=model_config))
    assert rt["instructions"] == SAGE_INTERACTION_DEFAULT_INSTRUCTIONS
    assert rt[SAGE_WRAP_AUDIO_MARKERS_KEY] is True
    assert rt[SAGE_ALLOW_INTERRUPTION_KEY] is True
    assert rt[SAGE_MAX_SPEAK_TOKENS_KEY] == 20
    assert rt[SAGE_MAX_DELEGATE_TOKENS_KEY] == 256
    assert rt["duplex_stage_max_tokens"]["0"] == 256

    defaults = (SamplingParams(max_tokens=20), SamplingParams(max_tokens=4096), SamplingParams(max_tokens=65536))
    configured = plugin.configure_sampling_params(runtime_config=rt, defaults=defaults)
    assert configured[0].max_tokens == 256


def test_token_budget_exactness_with_audio_markers_and_prepended_tool_result() -> None:
    fence = DuplexFence(session_id="s1", epoch=1)
    rt: dict[str, object] = {
        "duplex_first_append_context_tokens": 50,
        "duplex_scheduler_token_id": 151683,
        SAGE_WRAP_AUDIO_MARKERS_KEY: True,
    }
    # First 1s audio unit: context(50) + <unit>(1) + <|audio_start|>(1) + 10 audio + <|audio_end|>(1) = 63
    p1 = build_sage_data_plane_prompt(
        request_id="r1",
        fence=fence,
        session_config={},
        runtime_config=rt,
        seq=1,
        turn_seq=1,
        payload={"audio": _pcm_b64(16000), "format": "pcm_f32le", "sample_rate_hz": 16000},
        final=False,
    )
    assert len(p1["prompt_token_ids"]) == 50 + 13

    # Steady 1s audio unit: prev_term(1) + </unit>(1) + <unit>(1) +
    # <|audio_start|>(1) + 10 audio + <|audio_end|>(1) = 15.
    p2 = build_sage_data_plane_prompt(
        request_id="r1",
        fence=fence,
        session_config={},
        runtime_config=rt,
        seq=2,
        turn_seq=2,
        payload={"audio": _pcm_b64(16000), "format": "pcm_f32le", "sample_rate_hz": 16000},
        final=False,
    )
    assert len(p2["prompt_token_ids"]) == 15

    # Steady 1s audio unit with 9 prepended tool tokens: 15 + 9 = 24
    p3 = build_sage_data_plane_prompt(
        request_id="r1",
        fence=fence,
        session_config={},
        runtime_config=rt,
        seq=3,
        turn_seq=3,
        payload={"audio": _pcm_b64(16000), "format": "pcm_f32le", "sample_rate_hz": 16000},
        final=False,
        prepend_text_token_ids=[151644, 1, 2, 3, 4, 5, 6, 7, 151645],
        submitted_tool_result_generation=1,
    )
    assert len(p3["prompt_token_ids"]) == 24
    assert p3["model_intermediate_buffer"]["duplex"]["payload"]["prepend_text_token_ids"] == [
        151644,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        151645,
    ]


def test_decide_output_and_data_plane_delegate_round_trip() -> None:
    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    plugin._tokenizers["/fake/sage"] = tok

    query_json = '{"query":"current weather in Shanghai"}'
    query_ids = tok.encode(query_json, add_special_tokens=False)
    seg_ids = (151748, *query_ids, 151718)
    specials = {
        "listen_token_id": 151705,
        "chunk_eos_token_id": 151718,
        "chunk_tts_eos_token_id": 151721,
        "unit_end_token_id": 151684,
        "delegate_token_id": 151748,
    }
    completion = SimpleNamespace(token_ids=list(seg_ids), text="", stop_reason=151718)
    output = OmniRequestOutput(
        request_id="req-1",
        stage_id=0,
        final_output_type="text",
        outputs=[completion],
        finished=True,
    )

    decision = plugin.decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=seg_ids,
        segment_output_metadata={"special_token_ids": specials},
        output=output,
    )
    assert decision is not None
    assert decision.action == DuplexOutputAction.DIRECT_RESPONSE
    assert decision.metadata["duplex_native_decision"] == "delegate"
    assert decision.metadata["delegate_text"] == query_json

    attach_duplex_output_decision(output, decision)
    projected = list(plugin.data_plane.project_output(output))
    assert len(projected) == 1
    assert projected[0]["function_call"] is True
    assert projected[0]["name"] == DELEGATION_TOOL_NAME
    assert json.loads(str(projected[0]["arguments"])) == {"query": "current weather in Shanghai"}
    assert plugin.data_plane.backend_ready("req-1") is True

    # Now queue a function_call_output and verify plan_append -> runtime_patch -> reconcile -> retire.
    cfg = DuplexSessionConfig(modalities=("text",))
    rt: dict[str, object] = {
        "duplex_first_append_context_tokens": 20,
        "duplex_scheduler_token_id": 151683,
        SAGE_WRAP_AUDIO_MARKERS_KEY: True,
        SAGE_PENDING_TOOL_RESULTS_KEY: [],
        SAGE_TOOL_RESULT_GENERATION_KEY: 0,
        SAGE_SUBMITTED_TOOL_RESULT_GENERATION_KEY: 0,
        "sage_model_path": "/fake/sage",
    }
    rt2 = plugin.runtime_config_for_function_output(
        cfg,
        rt,
        {"call_id": projected[0]["call_id"], "arguments": projected[0]["arguments"], "output": "22C sunny"},
        history_len=0,
    )
    assert rt2[SAGE_TOOL_RESULT_GENERATION_KEY] == 1
    assert len(rt2[SAGE_PENDING_TOOL_RESULTS_KEY]) == 1

    plan = plugin.plan_append(
        request_id="req-1",
        fence=DuplexFence(session_id="s1", epoch=1),
        session_config={},
        runtime_config=rt2,
        seq=2,
        turn_seq=2,
        payload={"audio": _pcm_b64(16000), "format": "pcm_f32le", "sample_rate_hz": 16000},
        final=False,
        sampling_params=None,
    )
    patch = plugin.runtime_patch_for_submitted_prompt(plan.prompt)
    assert patch == {SAGE_SUBMITTED_TOOL_RESULT_GENERATION_KEY: 1}
    reconciled = plugin.reconcile_submitted_runtime(rt2, {**rt2, **patch})
    assert reconciled is not None
    assert reconciled[SAGE_PENDING_TOOL_RESULTS_KEY] == []

    # Retire drops queued results while keeping generation monotonic.
    rt3 = plugin.runtime_config_for_function_output(
        cfg,
        reconciled,
        {"call_id": "call_2", "output": "stale result"},
        history_len=0,
    )
    retired = plugin.retire_pending_function_output(cfg, rt3)
    assert retired is not None
    assert retired[SAGE_PENDING_TOOL_RESULTS_KEY] == []
    assert retired[SAGE_TOOL_RESULT_GENERATION_KEY] == 2
    assert retired[SAGE_SUBMITTED_TOOL_RESULT_GENERATION_KEY] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("delegate_text", "model_listen"),
    [("", True), ('{"query":" "}', True), ('{"query":"weather in Shanghai"}', False)],
    ids=["empty-listen", "blank-query-listen", "standalone-call"],
)
async def test_committed_delegate_settles_its_own_model_turn(delegate_text: str, model_listen: bool) -> None:
    from tests.engine.duplex.test_session_runner import (
        append_audio,
        close_harness,
        commands,
        find,
        listen_output,
        open_harness,
    )
    from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import _residual_unit_decided

    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    plugin._tokenizers["/fake/sage"] = tok
    h = await open_harness(plugin=plugin, stage_count=3)
    try:
        await h.run(append_audio(samples=16001))
        commit = find(await h.run(commands.Commit()), "input_audio_buffer.committed").to_realtime()
        assert commit["event"]["processing_required"] is True
        output = listen_output(h.stage0_request_id())
        tokens = [151748, *tok.encode(delegate_text), 151718]
        output.outputs[0].token_ids = tokens
        # On a resumable request the completion text can still include an earlier query.
        output.outputs[0].text = '{"query":"previous unit"}'
        output.outputs[0].stop_reason = 151718
        output.multimodal_output = {"special_token_ids": {"delegate_token_id": 151748, "chunk_eos_token_id": 151718}}
        turn = h.session.turn_id + 1
        events = await h.deliver_and_settle(
            output,
            stage_id=0,
            model_turn_id=turn,
            segment_finished=True,
            segment_token_ids=tokens[-1:],
            segment_output_metadata={
                "meta.duplex_input_item_id_utf8": torch.tensor(list(commit["item_id"].encode()), dtype=torch.uint8)
            },
        )
        ack = find(events, "duplex.input.processed").to_realtime()["event"]
        assert ack["model_listen"] is model_listen
        if not model_listen:
            assert ack["model_turn_id"] == turn
            created = find(events, "response.created").to_realtime()["response"]
            assert created["metadata"]["duplex_event"]["model_turn_id"] == turn
            assert created["metadata"]["duplex_event"]["epoch"] == ack["epoch"]
            done = find(events, "response.done").to_realtime()["response"]
            assert done["id"] == created["id"]
            assert done["output"][0]["type"] == "function_call"
            assert json.loads(done["output"][0]["arguments"]) == {"query": "weather in Shanghai"}
        else:
            listen = find(events, "response.listen").to_realtime()
            assert listen["response"]["metadata"]["model_listen"] is True
            assert all(event.type != "response.created" for event in events)
        assert _residual_unit_decided([commit, *(event.to_realtime() for event in events)], 0)
    finally:
        await close_harness(h)


async def _deliver_delegate(h, tok: _FakeSageTokenizer, delegate_text: str):
    from tests.engine.duplex.test_session_runner import listen_output

    output = listen_output(h.stage0_request_id())
    tokens = [151748, *tok.encode(delegate_text), 151718]
    output.outputs[0].token_ids = tokens
    output.outputs[0].stop_reason = 151718
    output.multimodal_output = {"special_token_ids": {"delegate_token_id": 151748, "chunk_eos_token_id": 151718}}
    return await h.deliver_and_settle(
        output, stage_id=0, segment_finished=True, segment_token_ids=tokens[-1:], segment_output_metadata={}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("unit", ["vision", "audio"])
@pytest.mark.parametrize(
    ("delegate_text", "decision"),
    [('{"query":"click the blue button"}', "delegate"), ('{"query":" "}', "listen")],
    ids=["call", "blank-query"],
)
async def test_delegate_unit_sends_its_receipt_after_the_call(unit: str, delegate_text: str, decision: str) -> None:
    from tests.engine.duplex.test_session_runner import (
        append_audio,
        close_harness,
        commands,
        open_harness,
        types,
    )

    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    plugin._tokenizers["/fake/sage"] = tok
    h = await open_harness(plugin=plugin, stage_count=3, extra_body={"unit_receipts": True})
    try:
        if unit == "vision":
            append = commands.AppendAudio(
                event_id="screen-0", format="pcm_f32le", sample_rate_hz=16000, video_frames=("frame-0",)
            )
            expected = {"audio_end_us": 0, "modality": "vision", "request_event_id": "screen-0"}
        else:
            append = append_audio()
            expected = {"audio_end_us": 1_000_000}
        await h.run(append)
        events = await _deliver_delegate(h, tok, delegate_text)

        receipts = [event.to_realtime() for event in events if event.type == "input_audio_buffer.unit_done"]
        assert len(receipts) == 1
        receipts[0].pop("event_id")
        order = types(events)
        if decision == "delegate":
            call = events[order.index("response.output_item.done")].to_realtime()["item"]
            expected["call_id"] = call["call_id"]
            assert order.index("response.function_call_arguments.done") < order.index("response.done")
            assert order.index("response.done") < order.index("input_audio_buffer.unit_done")
        else:
            assert "response.created" not in order
        assert receipts[0] == {"type": "input_audio_buffer.unit_done", "decision": decision, **expected}
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_body", [{"unit_receipts": True}, {"clock": "input"}], ids=["receipts", "input-clock"])
async def test_a_suppressed_repeat_is_still_a_delegate_unit(extra_body: dict[str, object]) -> None:
    from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness

    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    plugin._tokenizers["/fake/sage"] = tok
    h = await open_harness(plugin=plugin, stage_count=3, extra_body=extra_body)
    calls, decisions = [], []
    try:
        for _ in range(2):
            await h.run(append_audio())
            events = await _deliver_delegate(h, tok, '{"query":"click the blue button"}')
            sent = [event.to_realtime() for event in events]
            calls.append(sum(event["type"] == "response.function_call_arguments.done" for event in sent))
            decisions += [event["decision"] for event in sent if event["type"] == "input_audio_buffer.unit_done"]
            decisions += [unit["decision"] for event in sent for unit in event.get("units", ())]
    finally:
        await close_harness(h)
    assert calls == [1, 0]
    assert decisions == ["delegate", "delegate"]


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_flush", [False, True], ids=["silence-then-repeat", "held-speech"])
async def test_delegate_receipts_identify_only_their_own_published_call(hold_flush: bool) -> None:
    from tests.engine.duplex.test_minicpmo_input_clock import _speak_segment_end
    from tests.engine.duplex.test_session_runner import (
        _is_silence_unit,
        append_audio,
        close_harness,
        commands,
        open_harness,
        tts_output,
        types,
    )

    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    plugin._tokenizers["/fake/sage"] = tok
    h = await open_harness(plugin=plugin, stage_count=3, extra_body={"unit_receipts": True})
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        h.deliver(_speak_segment_end(request_id), stage_id=0, segment_finished=True)
        talker = SimpleNamespace(request_id=request_id, finished=False, outputs=[], multimodal_output={})
        h.deliver(talker, stage_id=1, segment_finished=True)
        flush = tts_output(request_id, samples=24000, text="hi", tts_is_last_chunk=True, finished=True)
        if not hold_flush:
            await h.deliver_and_settle(flush, stage_id=2)
            assert _is_silence_unit(h.port.submissions[-1])

        for frame in ("cam1", "cam2") if hold_flush else ("cam1",):
            await h.run(
                commands.AppendAudio(event_id=frame, format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame,))
            )
        events = await _deliver_delegate(h, tok, '{"query":"click(20, 30)"}')
        assert "input_audio_buffer.unit_done" not in types(events)
        query = "click(40, 50)" if hold_flush else "click(20, 30)"
        events += await _deliver_delegate(h, tok, json.dumps({"query": query}))
        if hold_flush:
            assert "input_audio_buffer.unit_done" not in types(events)
            events += await h.deliver_and_settle(flush, stage_id=2)
        else:
            assert "duplex.function_call.suppressed" in types(events)

        sent = [event.to_realtime() for event in events]
        ids = [
            e["item"]["call_id"]
            for e in sent
            if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"
        ]
        receipts = [e for e in sent if e["type"] == "input_audio_buffer.unit_done"]
        if hold_flush:
            assert len(set(ids)) == len(ids) == 2
            assert [e["decision"] for e in receipts] == ["speak", "delegate", "delegate"]
            assert "call_id" not in receipts[0]
            assert [(e["request_event_id"], e["call_id"]) for e in receipts[1:]] == [("cam1", ids[0]), ("cam2", ids[1])]
        else:
            assert len(ids) == len(receipts) == 1
            assert receipts[0]["decision"] == "delegate" and receipts[0]["request_event_id"] == "cam1"
            assert "call_id" not in receipts[0]
    finally:
        await close_harness(h)


def test_stage0_prefill_wraps_audio_markers_and_prepends_tool_tokens() -> None:
    tok = _FakeSageTokenizer()
    embed = torch.nn.Embedding(151750, 8)
    fake_thinker = SimpleNamespace(
        parameters=lambda: iter([embed.weight]),
        get_input_embeddings=lambda: embed,
    )
    fake_processor = SimpleNamespace(
        tokenizer=tok,
        get_streaming_chunk_size=lambda: 16000,
        process_audio_streaming=lambda audio, **kw: {"audio_features": torch.zeros(1, 80, 100)},
    )
    stage_model = SimpleNamespace(
        thinker=fake_thinker,
        processor=fake_processor,
        tokenizer=tok,
        config=SimpleNamespace(),
    )
    runtime = MiniCPMO45Stage0DuplexRuntime(stage_model, device="cpu")
    runtime._stage_audio_embeddings_batch = lambda reqs, *, streams=None: [torch.ones(10, 8) for _ in reqs]

    state = _MiniCPMO45Stage0SessionState(session_id="s1")
    runtime._prepare_session_context(
        state,
        {"instructions": "hi"},
        runtime_config={
            SAGE_WRAP_AUDIO_MARKERS_KEY: True,
            SAGE_ALLOW_INTERRUPTION_KEY: True,
            SAGE_MAX_SPEAK_TOKENS_KEY: 20,
            SAGE_MAX_DELEGATE_TOKENS_KEY: 256,
        },
    )
    assert state.wrap_unit_audio_markers is True
    assert state.allow_speech_interruption is True
    assert state.max_delegate_query_tokens == 256

    res1 = runtime._stage_prefill_embeddings_only(state, np.zeros(16000, dtype=np.float32), epoch=1, seq=1)
    assert res1["success"] is True
    ids1 = res1["input_token_ids"]
    # Tail of first unit must be: <unit>, <|audio_start|>, 10 * <|audio|>, <|audio_end|>
    assert ids1[-13] == 151683
    assert ids1[-12] == 151697
    assert ids1[-1] == 151699
    assert res1["special_token_ids"]["delegate_token_id"] == 151748

    state.pending_terminator_token = 151705
    prepend = [151644, 200, 201, 151645]
    res2 = runtime._stage_prefill_embeddings_only(
        state,
        np.zeros(16000, dtype=np.float32),
        epoch=1,
        seq=2,
        prepend_text_token_ids=prepend,
    )
    assert res2["success"] is True
    ids2 = res2["input_token_ids"]
    # Layout: prev_term(151705), </unit>(151684), prepend(4),
    # <unit>(151683), <|audio_start|>, 10*<|audio|>, <|audio_end|>.
    assert len(ids2) == 15 + len(prepend)
    assert ids2[:6] == [151705, 151684, 151644, 200, 201, 151645]
    assert ids2[6] == 151683
    assert ids2[7] == 151697
    assert ids2[-1] == 151699
    # Tool result injection marks pending_speech_context so silence doesn't force <|listen|>.
    assert state.pending_speech_context is True


@pytest.mark.parametrize("mode", ["basic", "off"])
def test_sage_window_preserves_append_boundaries_without_cross_epoch_replay(mode: str) -> None:
    fence = DuplexFence(session_id="sage", epoch=0)
    request_id = duplex_resource_request_id(fence, "stage0")
    runtime = {
        "duplex_first_append_context_tokens": 50,
        "duplex_scheduler_token_id": 151683,
        "duplex_boundary_token_ids": MiniCPMO45DuplexPolicy.token_ids_from_tokenizer(_FakeSageTokenizer()),
        "duplex_window_config": {
            "sliding_window_mode": mode,
            "basic_window_high_tokens": 75,
            "basic_window_low_tokens": 65,
        },
    }

    def append(request_id: str, fence: DuplexFence, seq: int):
        prompt = build_sage_data_plane_prompt(
            request_id=request_id,
            fence=fence,
            session_config={},
            runtime_config=runtime,
            seq=seq,
            turn_seq=seq,
            payload={"audio": _pcm_b64(16000), "format": "pcm_f32le", "sample_rate_hz": 16000},
            final=False,
        )
        assert prompt["model_intermediate_buffer"]["duplex"]["session_window_replay"] is False
        return SimpleNamespace(request_id=request_id, **prompt)

    request = append(request_id, fence, 1)
    request.num_prompt_tokens = len(request.prompt_token_ids)
    update = append(request_id, fence, 2)
    policy = MiniCPMO45SchedulerWindowPolicy()
    assert policy.prepare_admission(request, max_prompt_len=100) is None
    policy.observe_progress(request)
    terminator = runtime["duplex_boundary_token_ids"]["listen_token_id"]
    replacement = policy.prepare_append(
        SimpleNamespace(), request, update, segment_output_ids=[], completed_terminator=terminator
    )
    duplex = update.model_intermediate_buffer["duplex"]
    assert duplex["stage0_window"]["completed_terminator_token_id"] == terminator
    assert "open_input_start" not in duplex
    if mode == "basic":
        assert replacement == 63
        assert duplex["stage0_window"]["drop_units"] == 1
    else:
        assert replacement is None
        assert not getattr(request, "_minicpmo45_window_units", None)

    next_fence = DuplexFence(session_id=fence.session_id, epoch=1)
    successor = append(duplex_resource_request_id(next_fence, "stage0"), next_fence, 1)
    assert policy.superseded_by(successor, {request_id: request}) == []
    assert policy.prepare_admission(successor, max_prompt_len=100) is None
    assert "stage0_window" not in successor.model_intermediate_buffer["duplex"]
    assert policy.carry is None


def test_stage0_sampler_delegate_budget_and_interruption_isolation() -> None:
    model = object.__new__(MiniCPMO45OmniForConditionalGeneration)
    state_sage = _MiniCPMO45Stage0SessionState(
        session_id="sage",
        current_turn_ended=False,
        allow_speech_interruption=True,
        max_speak_tokens_per_chunk=20,
        max_delegate_query_tokens=64,
    )
    state_stock = _MiniCPMO45Stage0SessionState(
        session_id="stock",
        current_turn_ended=False,
        allow_speech_interruption=False,
    )
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(sessions={"sage": state_sage, "stock": state_stock})
    model._minicpmo45_duplex_row_sessions = {0: "sage", 1: "stock"}
    model._minicpmo45_duplex_row_payloads = {0: {}, 1: {}}
    model._minicpmo45_duplex_row_max_tokens = {0: 256, 1: 20}
    model._minicpmo45_tokenizer_cache = _FakeSageTokenizer()

    token_ids = MiniCPMO45DuplexPolicy.token_ids_from_tokenizer(_FakeSageTokenizer())

    # Sage allows <|listen|> interruption inside an open turn; stock MiniCPM-o rewrites it to <|tts_bos|>.
    assert (
        model._finalize_minicpmo45_native_duplex_sample(0, token_ids["listen_token_id"], token_ids)
        == token_ids["listen_token_id"]
    )
    assert (
        model._finalize_minicpmo45_native_duplex_sample(1, token_ids["listen_token_id"], token_ids)
        == token_ids["tts_bos_token_id"]
    )
    model._record_minicpmo45_duplex_terminator(0, token_ids["listen_token_id"], token_ids)
    assert state_sage.current_turn_ended

    # Recording <|delegate|> keeps turn ended and enters delegate unit mode.
    model._record_minicpmo45_duplex_terminator(0, token_ids["delegate_token_id"], token_ids)
    assert state_sage.in_delegate_unit is True
    assert state_sage.current_turn_ended is True
    model._record_minicpmo45_duplex_terminator(0, 200, token_ids)
    assert state_sage.current_turn_ended is True

    # At 25 tokens: delegate unit is NOT capped (budget 64), whereas speak unit on row 1 IS capped (budget 20).
    recent = {0: [token_ids["delegate_token_id"], *([200] * 24)], 1: [token_ids["speak_token_id"], *([200] * 19)]}
    capped = model._minicpmo45_duplex_capped_rows([0, 1], recent, token_ids)
    assert 0 not in capped
    assert 1 in capped

    # Closing the delegate unit with <|chunk_eos|> clears in_delegate_unit.
    model._record_minicpmo45_duplex_terminator(0, token_ids["chunk_eos_token_id"], token_ids)
    assert state_sage.in_delegate_unit is False
    assert state_sage.pending_terminator_token == token_ids["chunk_eos_token_id"]


def test_default_prompt_wav_discovers_system_ref_audio(tmp_path: Path) -> None:
    # Falls back cleanly when neither exists.
    assert default_prompt_wav(str(tmp_path)) == str(tmp_path / "assets" / "HT_ref_audio.wav")
    # Picks up checkpoint-root system_ref_audio.wav when HT_ref_audio.wav is absent.
    sys_wav = tmp_path / "system_ref_audio.wav"
    sys_wav.write_bytes(b"RIFF")
    assert default_prompt_wav(str(tmp_path)) == str(sys_wav)
    # Prefers assets/HT_ref_audio.wav when present.
    ht_wav = tmp_path / "assets" / "HT_ref_audio.wav"
    ht_wav.parent.mkdir(parents=True)
    ht_wav.write_bytes(b"RIFF")
    assert default_prompt_wav(str(tmp_path)) == str(ht_wav)


def test_llm2tts_skips_short_circuited_delegate_unit_before_speak() -> None:
    from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import llm2tts

    delegate_unit = [151748, 4913, 1631, 151718]
    speak_unit = [151706, 100, 101, 151717, 151718]
    # Ledger carries only the current speak unit (plus prior prompt tokens), NOT the evicted delegate payload.
    ledger_ids = [151683, 151697, 151699, 151706, 100, 101, 151717]
    hidden = torch.randn(len(ledger_ids), 8)
    mm_output = {
        "latent": hidden,
        "duplex_prompt_token_ids": [151683, 151697, 151699],
        "latent_input_ids": torch.tensor(ledger_ids, dtype=torch.long),
        "latent_positions": torch.arange(len(ledger_ids), dtype=torch.long),
        "special_token_ids": {
            "unit_token_id": 151683,
            "unit_end_token_id": 151684,
            "listen_token_id": 151705,
            "speak_token_id": 151706,
            "tts_bos_token_id": 151703,
            "tts_eos_token_id": 151704,
            "chunk_eos_token_id": 151718,
            "chunk_tts_eos_token_id": 151721,
            "turn_eos_token_id": 151717,
            "delegate_token_id": 151748,
        },
    }
    completion = SimpleNamespace(
        token_ids=delegate_unit + speak_unit,
        cumulative_token_ids=delegate_unit + speak_unit,
        text="Let me check.",
        multimodal_output=mm_output,
    )
    llm_output = SimpleNamespace(
        request_id="req-del-speak",
        prompt_token_ids=[151683, 151697, 151699],
        outputs=[completion],
        multimodal_output=mm_output,
    )
    streaming_ctx = SimpleNamespace(bridge_states={"minicpmo45_tts_handoff": {"request_id": "req-del-speak"}})
    tts_inputs = llm2tts([llm_output], prompt=[{"prompt_token_ids": [151683]}], _streaming_context=streaming_ctx)
    assert len(tts_inputs) == 1
    assert list(tts_inputs[0]["model_intermediate_buffer"]["ids"]["tts"]) == [100, 101, 151717]


def test_text_append_budget_and_listen_knobs_forwarded() -> None:
    fence = DuplexFence(session_id="s1", epoch=1)
    rt: dict[str, object] = {
        "duplex_first_append_context_tokens": 50,
        "duplex_scheduler_token_id": 151683,
        "duplex_listen_prob_scale": 0.5,
        "duplex_listen_top_k": 4,
        SAGE_WRAP_AUDIO_MARKERS_KEY: True,
    }
    text_ids = list(range(200, 296))  # 96 tokens (> 64 fallback budget)

    # First unit text append: context(50) + <unit>(1) + 96 = 147.
    p1 = build_sage_data_plane_prompt(
        request_id="r1",
        fence=fence,
        session_config={},
        runtime_config=rt,
        seq=1,
        turn_seq=1,
        payload={"type": "text", "text_token_ids": text_ids},
        final=False,
    )
    assert len(p1["prompt_token_ids"]) == 50 + 1 + 96
    payload1 = p1["model_intermediate_buffer"]["duplex"]["payload"]
    assert payload1["listen_prob_scale"] == 0.5
    assert payload1["listen_top_k"] == 4

    # Subsequent text append with 6 prepended tool tokens: lead(2) + <unit>(1) + 96 + 6 = 105.
    p2 = build_sage_data_plane_prompt(
        request_id="r1",
        fence=fence,
        session_config={},
        runtime_config=rt,
        seq=2,
        turn_seq=2,
        payload={"type": "text", "text_token_ids": text_ids},
        final=False,
        prepend_text_token_ids=[151644, 1, 2, 3, 4, 151645],
        submitted_tool_result_generation=1,
    )
    assert len(p2["prompt_token_ids"]) == 2 + 1 + 96 + 6

    # Neutral listen knobs leave payload untouched.
    p3 = build_sage_data_plane_prompt(
        request_id="r1",
        fence=fence,
        session_config={},
        runtime_config={"duplex_scheduler_token_id": 151683, "duplex_listen_prob_scale": 1.0, "duplex_listen_top_k": 0},
        seq=2,
        turn_seq=2,
        payload={"audio": _pcm_b64(16000), "format": "pcm_f32le", "sample_rate_hz": 16000},
        final=False,
    )
    payload3 = p3["model_intermediate_buffer"]["duplex"]["payload"]
    assert "listen_prob_scale" not in payload3
    assert "listen_top_k" not in payload3


def test_decide_output_does_not_retrigger_delegate_on_following_listen_units() -> None:
    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    plugin._tokenizers["/fake/sage"] = tok

    query_ids = tok.encode('{"query":"weather in Tokyo"}', add_special_tokens=False)
    delegate_unit = [151748, *query_ids, 151718]
    specials = {
        "listen_token_id": 151705,
        "chunk_eos_token_id": 151718,
        "chunk_tts_eos_token_id": 151721,
        "unit_end_token_id": 151684,
        "delegate_token_id": 151748,
    }

    def _make_output(token_ids: list[int], cumulative_ids: list[int], stop_reason: int) -> OmniRequestOutput:
        completion = SimpleNamespace(
            token_ids=token_ids,
            cumulative_token_ids=cumulative_ids,
            text="",
            stop_reason=stop_reason,
        )
        return OmniRequestOutput(
            request_id="req-repeat",
            stage_id=0,
            final_output_type="text",
            outputs=[completion],
            finished=True,
        )

    # Live MRv2 orchestrator passes only the final step's new_token_ids as
    # segment_token_ids (e.g. (151718,) or (151705,)), while completion.token_ids
    # and cumulative_token_ids hold the full cumulative sequence across units.
    # 1. Delegate unit after two prior listens emits delegate DIRECT_RESPONSE.
    prior_listens = [151705, 151705]
    cum_delegate = [*prior_listens, *delegate_unit]
    out_delegate = _make_output(cum_delegate, cum_delegate, 151718)
    dec1 = plugin.decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=(151718,),
        segment_output_metadata={"special_token_ids": specials},
        output=out_delegate,
    )
    assert dec1 is not None
    assert dec1.action == DuplexOutputAction.DIRECT_RESPONSE
    assert dec1.metadata["duplex_native_decision"] == "delegate"
    assert dec1.metadata["delegate_text"] == '{"query":"weather in Tokyo"}'

    # 2. Listen-only unit directly after delegate resolves to listen, never a repeat delegate.
    cum_listen_1 = [*cum_delegate, 151705]
    for seg_ids in ((151705,), tuple(cum_listen_1)):
        out_listen = _make_output(cum_listen_1, cum_listen_1, 151705)
        dec_listen = plugin.decide_output(
            stage_id=0,
            final_stage_id=2,
            segment_finished=True,
            segment_token_ids=seg_ids,
            segment_output_metadata={"special_token_ids": specials},
            output=out_listen,
        )
        assert dec_listen is not None
        assert dec_listen.action == DuplexOutputAction.DIRECT_RESPONSE
        assert dec_listen.metadata["duplex_native_decision"] == "listen"

    # 3. Second consecutive listen-only unit after delegate also stays listen.
    cum_listen_2 = [*cum_delegate, 151705, 151705]
    out_listen_2 = _make_output(cum_listen_2, cum_listen_2, 151705)
    dec_listen_2 = plugin.decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=(151705,),
        segment_output_metadata={"special_token_ids": specials},
        output=out_listen_2,
    )
    assert dec_listen_2 is not None
    assert dec_listen_2.metadata["duplex_native_decision"] == "listen"

    # 4. Speak unit after delegate + listens forwards to Talker (returns None).
    speak_unit = [151706, 200, 201, 151718]
    cum_speak = [*cum_listen_2, *speak_unit]
    out_speak = _make_output(cum_speak, cum_speak, 151718)
    dec_speak = plugin.decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=(151718,),
        segment_output_metadata={"special_token_ids": specials},
        output=out_speak,
    )
    assert dec_speak is None


def test_session_update_syncs_speak_cap_without_clobbering_delegate_cap() -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import _tokenizer_key

    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    tok = _FakeSageTokenizer()
    model_config = SimpleNamespace(model="/fake/sage", revision=None)
    plugin._tokenizers[_tokenizer_key(model_config)] = tok

    cfg = DuplexSessionConfig(modalities=("text",), max_tokens=20)
    rt = asyncio.run(plugin.prepare_runtime_config(cfg, model_config=model_config))
    assert rt[SAGE_MAX_SPEAK_TOKENS_KEY] == 20
    assert rt[SAGE_MAX_DELEGATE_TOKENS_KEY] == 256

    embed = torch.nn.Embedding(151750, 8)
    fake_thinker = SimpleNamespace(parameters=lambda: iter([embed.weight]), get_input_embeddings=lambda: embed)
    fake_processor = SimpleNamespace(
        tokenizer=tok,
        get_streaming_chunk_size=lambda: 16000,
        process_audio_streaming=lambda audio, **kw: {"audio_features": torch.zeros(1, 80, 100)},
    )
    stage_model = SimpleNamespace(
        thinker=fake_thinker,
        processor=fake_processor,
        tokenizer=tok,
        config=SimpleNamespace(),
    )
    helper = MiniCPMO45Stage0DuplexRuntime(stage_model, device="cpu")
    model = object.__new__(MiniCPMO45OmniForConditionalGeneration)
    model._minicpmo45_duplex_data_plane_helper = helper
    model._minicpmo45_tokenizer_cache = tok

    # First lookup creates the Stage 0 session state with cap=20.
    state = model._minicpmo45_duplex_session_state(helper, "s-upd", {"session_config": {}, "runtime_config": rt})
    assert state.max_speak_tokens_per_chunk == 20
    assert state.max_delegate_query_tokens == 256

    # session.update lowers max_tokens to 5 while keeping delegate cap at 256.
    cfg_updated = DuplexSessionConfig(modalities=("text",), max_tokens=5, instructions=cfg.instructions)
    rt_updated = plugin.runtime_config_for_update(cfg_updated, rt)
    assert rt_updated[SAGE_MAX_SPEAK_TOKENS_KEY] == 5
    assert rt_updated[SAGE_MAX_DELEGATE_TOKENS_KEY] == 256

    state2 = model._minicpmo45_duplex_session_state(
        helper,
        "s-upd",
        {"session_config": {}, "runtime_config": rt_updated},
    )
    assert state2 is state
    assert state.max_speak_tokens_per_chunk == 5
    assert state.max_delegate_query_tokens == 256

    # Verify the sampler enforces the updated speak cap (5) while leaving delegate uncapped.
    model._minicpmo45_duplex_row_sessions = {0: "s-upd", 1: "s-upd"}
    model._minicpmo45_duplex_row_payloads = {0: {}, 1: {}}
    model._minicpmo45_duplex_row_max_tokens = {0: 256, 1: 256}
    token_ids = MiniCPMO45DuplexPolicy.token_ids_from_tokenizer(tok)
    recent = {
        0: [token_ids["speak_token_id"], 200, 201, 202],  # 4 tokens >= 5 - 1 -> capped
        1: [token_ids["delegate_token_id"], *([200] * 10)],  # delegate unit -> uncapped
    }
    capped = model._minicpmo45_duplex_capped_rows([0, 1], recent, token_ids)
    assert 0 in capped
    assert 1 not in capped


@pytest.mark.parametrize(
    ("created", "echoed"),
    [(True, True), (True, False), (False, True), (False, False)],
    ids=["true-echo", "true-opposite", "false-opposite", "false-echo"],
)
def test_session_update_accepts_an_echoed_allow_speech_interruption(created: bool, echoed: bool) -> None:
    """Sage consumes the key at creation: an update echoing it beside a real change keeps the creation value."""
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import _tokenizer_key

    plugin = SageInteractionDuplexPlugin(_encode_audio_noop)
    model_config = SimpleNamespace(model="/fake/sage", revision=None)
    plugin._tokenizers[_tokenizer_key(model_config)] = _FakeSageTokenizer()
    cfg = DuplexSessionConfig(modalities=("text",), max_tokens=20, extra_body={"allow_speech_interruption": created})
    rt = asyncio.run(plugin.prepare_runtime_config(cfg, model_config=model_config))
    assert rt[SAGE_ALLOW_INTERRUPTION_KEY] is created

    updated = DuplexSessionConfig(
        modalities=("text",),
        max_tokens=5,
        instructions=cfg.instructions,
        extra_body={"allow_speech_interruption": echoed},
    )
    rt_updated = plugin.runtime_config_for_update(updated, rt)
    assert rt_updated[SAGE_MAX_SPEAK_TOKENS_KEY] == 5
    assert rt_updated[SAGE_ALLOW_INTERRUPTION_KEY] is created
    assert "allow_speech_interruption" not in updated.extra_body


def test_code2wav_resolve_prompt_only_errors_when_default_missing_at_load() -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav

    model = object.__new__(MiniCPMO45Code2Wav)
    model._request_prompt_keys = {}
    model._runtime_prompts = {}
    model._default_prompt_id = "HT_ref_audio"
    model._prompt_wav_override = None
    model.model_path = "/nonexistent/model"
    model._default_prompt_normalized = ("/nonexistent/model/assets/HT_ref_audio.wav", "HT_ref_audio")

    # Stock contract: _default_prompt_missing=False does not stat or fail on stub paths.
    model._default_prompt_missing = False
    cache_id, wav_path, key = model._resolve_prompt("req-stock", {}, {}, None)
    assert cache_id == "HT_ref_audio"
    assert wav_path == "/nonexistent/model/assets/HT_ref_audio.wav"
    assert key is None

    # Sage fallback: _default_prompt_missing=True fails cleanly when request brings no prompt/cache id.
    model._default_prompt_missing = True
    with pytest.raises(RuntimeError, match="missing_ref_audio"):
        model._resolve_prompt("req-sage", {}, {}, None)

    # Request carrying an explicit prompt_cache_id or prompt_wav is still allowed.
    cache_id2, _, _ = model._resolve_prompt("req-cached", {}, {"prompt_cache_id": "cached_voice"}, None)
    assert cache_id2 == "cached_voice"
    _, wav_path2, _ = model._resolve_prompt("req-wav", {}, {"prompt_wav": "/custom/voice.wav"}, None)
    assert wav_path2 == "/custom/voice.wav"
