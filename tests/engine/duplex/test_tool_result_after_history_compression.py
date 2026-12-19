# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise each model’s tool history policy across real history mutation.

The stage ports substitute deterministic model outputs. Compression and the
next model input are built by the real plugins. The summary deliberately omits
all numbers so it cannot leak the expected answer.
"""

import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness, tts_output
from tests.engine.duplex.test_session_runner_venus_tools import answer, delegate, submitted_results
from tests.model_executor.models.joyai_vl_interaction import test_duplex_delegation_session as joy_tools
from tests.model_executor.models.joyai_vl_interaction.test_duplex_memory import start_summary, summary_output
from tests.model_executor.models.joyai_vl_interaction.test_duplex_plugin import observe
from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from tests.model_executor.models.qwen3_omni.test_duplex_plugin import _publish_call, open_qwen
from tests.model_executor.models.qwen3_omni.test_history_camera_progress import camera_item
from tests.model_executor.models.qwen3_omni.test_history_policy import runtime, sync_history
from vllm_omni.engine.duplex.commands import AckPlayback, CreateItem, CreateResponse, DeleteItem
from vllm_omni.engine.duplex.session.tool_calls import ToolCallState
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import _tokenizer_key
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45Stage0SessionState
from vllm_omni.model_executor.models.realtime_venus.duplex import RealtimeVenusDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

FIRST = "First gadget inventory: 73 units, audit code 327061."
SECOND = "Second gadget inventory: 46 units, audit code 495853."
LOOKUPS = ((FIRST, 73), (SECOND, 46))
QUESTION = "What was the audit code on the first gadget inventory lookup?"
SUMMARY = "Two gadget inventory lookups were completed."


@dataclass
class Observation:
    before: str
    after: str


def user_message(question):
    return CreateItem(
        item={"id": question, "type": "message", "role": "user", "content": [{"type": "input_text", "text": question}]}
    )


def append_filler(session):
    for i in range(8):
        for role, content in (("user", f"Filler question {i}."), ("assistant", f"Filler answer {i}.")):
            session.append_history_message({"role": role, "content": content})


async def accept_result(h, call_id, output):
    assert not joy_tools.error_codes(await h.run(joy_tools.result_item(call_id, output)))
    assert h.runner.tool_calls.record(call_id).state is ToolCallState.ACCEPTED


async def finish_answer(h, output, text, *, samples=0, segment_finished=False):
    submitted = h.port.submissions[-1]
    prompt = submitted.prompt["prompt"]
    assert output in prompt
    response_id = h.session.active_response_id
    request_id = submitted.context.request_id
    await h.deliver_and_settle(
        tts_output(request_id, samples=samples, text=text, finished=True), stage_id=0, segment_finished=segment_finished
    )
    await h.deliver_and_settle(
        tts_output(request_id, samples=24000, finished=True), stage_id=2, segment_finished=segment_finished
    )
    await h.run(AckPlayback(response_id=response_id, played_ms=1000))
    return prompt


async def compress_history(h):
    h.port.submissions.clear()
    submission = await start_summary(h)
    assert "Lookup 1: gadget inventory." in submission.prompt["prompt"]
    h.deliver(summary_output(submission.context.request_id, SUMMARY), stage_id=0, segment_finished=True)
    await h.settle()
    return submission


def summary_observation(h, before):
    after = h.port.submissions[-1].prompt["prompt"]
    assert QUESTION in after and SUMMARY in after
    assert "Lookup 1: gadget inventory." not in after
    return Observation("\n".join(before), after)


@pytest.mark.asyncio
async def test_qwen_tools_follow_the_owning_dialogue_through_compression(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni.duplex.history_runtime import QwenHistoryRuntime

    bind = QwenHistoryRuntime.bind

    def bind_test_capacity(owner, processor, model_config):
        bind(owner, processor, SimpleNamespace(max_model_len=8192, multimodal_config=None))

    monkeypatch.setattr(QwenHistoryRuntime, "bind", bind_test_capacity)
    tools = [{"type": "function", "name": "lookup_inventory", "parameters": {"type": "object"}}]
    h = await open_qwen(history_policy="incremental", extra_body={"realtime_tools": tools})
    h.runner.plugin._history_runtime = runtime("incremental", recent_messages=32)
    try:
        before = []
        for i, (output, count) in enumerate(LOOKUPS):
            h.session.append_history_message({"role": "user", "content": f"Lookup {i + 1}: gadget inventory."})
            call_id = f"inventory-{i}"
            await _publish_call(h, call_id, name="lookup_inventory", arguments='{"item":"gadget"}')
            await accept_result(h, call_id, output)
            await h.run(CreateResponse())
            before.append(await finish_answer(h, output, f"Inventory is {count}."))
        append_filler(h.session)
        h.runner.plugin._history_runtime = runtime("incremental", recent_messages=2)
        assert h.runner.plugin.supports_auxiliary_requests
        submission = await compress_history(h)
        assert not submission.resumable
        state = h.runner.model_state.history_policy_state
        assert state.summary == SUMMARY and state.processed >= 4
        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        foreground = h.port.submissions[-1]
        assert foreground.context.request_id != submission.context.request_id
        observation = summary_observation(h, before)
        batch = submission.prompt["prompt"]
        assert batch.index("Lookup 1:") < batch.index(FIRST) < batch.index("Inventory is 73.")
        assert batch.index("Inventory is 73.") < batch.index("Lookup 2:") < batch.index(SECOND)
        assert batch.count("lookup_inventory") == 2
        for result, _ in LOOKUPS:
            assert result in observation.before and batch.count(result) == 1
            assert result not in observation.after
        assert "tool_calls" not in observation.after
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_qwen_multiple_calls_share_one_answer_and_clip_with_it():
    h = await open_qwen(extra_body={"function_call_interrupt_policy": "keep"})
    try:
        owner = h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=32)
        await h.run(user_message("Compare stock."))
        for i in range(9):
            await _publish_call(h, f"stock-{i}", name="stock", arguments=json.dumps({"product": i}))
            await accept_result(h, f"stock-{i}", f"stock-result-{i}")
        await h.run(CreateResponse())
        await finish_answer(h, "stock-result-0", "Nine items.")
        assert [m["role"] for m in h.session.history] == ["user", "assistant"]
        await h.run(user_message("Which item?"))
        await h.run(CreateResponse())
        messages = json.loads(h.port.submissions[-1].prompt["prompt"])
        assert [m["role"] for m in messages] == ["user"] + ["assistant", "tool"] * 9 + ["assistant", "user"]
        for i in range(9):
            call, result = messages[1 + 2 * i : 3 + 2 * i]
            assert call["tool_calls"][0]["id"] == result["tool_call_id"] == f"stock-{i}"
            assert result["content"] == f"stock-result-{i}"

        state = h.runner.model_state.history_policy_state
        owner.max_model_len = 256
        clipped = owner.build_foreground(owner.foreground(state, {}), h.session.runtime_config, 32)
        assert "Which item?" in clipped["prompt"]
        assert "stock-result-" not in clipped["prompt"] and "Nine items." not in clipped["prompt"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", ["camera-7", "Paris?"])
async def test_qwen_tool_source_excludes_frames_after_submission(deleted):
    h = await open_qwen(auto_response=False, extra_body={"function_call_interrupt_policy": "keep"})
    try:
        h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=32)
        await h.run(user_message("Paris?"))
        await h.run(CreateResponse())
        submitted = h.port.submissions[-1]
        assert "Paris?" in submitted.prompt["prompt"] and "image" not in submitted.prompt["prompt"]
        await h.run(camera_item(7, timestamped=False))
        output = '<tool_call>{"name":"lookup","arguments":{"city":"Paris"}}</tool_call>'
        request_id = submitted.context.request_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text=output, finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=0, finished=True), stage_id=2)
        [call] = [e for e in h.events if e.type == "response.function_call_arguments.done"]
        await accept_result(h, call.call_id, "code-739")
        await h.run(CreateResponse())
        prompt = await finish_answer(h, "code-739", "Sunny.")
        assert prompt.index("Paris?") < prompt.index("code-739") < prompt.index("image")
        await h.run(DeleteItem(item_id=deleted))
        await h.run(user_message("What code?"))
        await h.run(CreateResponse())
        assert ("code-739" in h.port.submissions[-1].prompt["prompt"]) == (deleted == "camera-7")
        assert not joy_tools.error_codes(h.events)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "questions, first, second",
    [
        (2, (0, 1), (2,)),
        (2, (1, 0), (2,)),
        (2, (0,), (1,)),
        (2, (1,), (0,)),
        (3, (0, 2), (1,)),
        (3, (2,), (1, 0)),
    ],
)
@pytest.mark.parametrize("answered", [False, True])
async def test_qwen_cross_turn_tools_keep_prompt_order_through_playback_and_compression(
    questions, first, second, answered
):
    h = await open_qwen(auto_response=False, extra_body={"function_call_interrupt_policy": "keep"})
    try:
        owner = h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=1)
        for i in range(questions):
            await h.run(user_message(f"Lookup {i}."))
            await _publish_call(h, f"stock-{i}", name="stock", arguments=json.dumps({"item": i}))
            if i == 1 and questions == 2 and 2 in second:
                await _publish_call(h, "stock-2", name="stock", arguments='{"item": 2}')
            if i < questions - 1 or answered:
                await h.run(CreateResponse())
                await finish_answer(h, f"Lookup {i}.", f"Checking {i}.")

        def tool_ids(prompt):
            return [m["tool_call_id"] for m in json.loads(prompt) if m["role"] == "tool"]

        expected: list[str] = []
        for batch in (first, second):
            for i in batch:
                await accept_result(h, f"stock-{i}", f"stock-result-{i}")
            await h.run(CreateResponse())
            active = await finish_answer(h, f"stock-result-{batch[0]}", "Stock checked.")
            expected.extend(f"stock-{i}" for i in sorted(batch))
            assert tool_ids(active) == expected
        await h.run(user_message("Compare again."))
        await h.run(CreateResponse())
        assert tool_ids(h.port.submissions[-1].prompt["prompt"]) == expected
        state = owner.create_state()
        sync_history(state, h.session.history, session=h.session)
        summary = (await owner.prepare(state)).prompt["prompt"]
        offsets = [summary.index(f"stock-result-{i}") for batch in (first, second) for i in sorted(batch)]
        assert offsets == sorted(offsets)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("intervening_turn", [False, True])
async def test_qwen_split_results_keep_the_same_order_across_playback(intervening_turn):
    h = await open_qwen(extra_body={"function_call_interrupt_policy": "keep"})
    try:
        h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=32)
        await h.run(user_message("Compare stock."))
        for i in range(2):
            await _publish_call(h, f"stock-{i}", name="stock", arguments=json.dumps({"product": i}))
        if intervening_turn:
            await h.run(CreateResponse())
            await finish_answer(h, "Compare stock.", "Checking.")
            await h.run(user_message("What time is it?"))
            await h.run(CreateResponse())
            await finish_answer(h, "What time is it?", "Noon.")
        for i in range(2):
            await accept_result(h, f"stock-{i}", f"stock-result-{i}")
            await h.run(CreateResponse())
            prompt = await finish_answer(h, f"stock-result-{i}", f"Answer {i}.")
        await h.run(user_message("Compare again."))
        await h.run(CreateResponse())
        for rendered in (prompt, h.port.submissions[-1].prompt["prompt"]):
            results = [m["tool_call_id"] for m in json.loads(rendered) if m["role"] == "tool"]
            assert results == ["stock-0", "stock-1"]
    finally:
        await h.manager.shutdown()


async def joyai_observation(monkeypatch):
    h = await joy_tools.delegating_session()
    try:
        monkeypatch.setattr(h.runner.plugin, "_visual_source", lambda state: None)
        before = []
        for i, (output, count) in enumerate(LOOKUPS):
            await h.run(user_message(f"Lookup {i + 1}: gadget inventory."))
            request_id = await observe(h)
            events = await h.deliver_and_settle(
                tts_output(request_id, text="</delegation> Look up gadget inventory.", finished=True),
                stage_id=0,
                segment_finished=True,
            )
            [call] = joy_tools.function_calls(h, events)
            await accept_result(h, call["call_id"], output)
            await observe(h)
            before.append(
                await finish_answer(
                    h, output, f"</response> Inventory is {count}.", samples=24000, segment_finished=True
                )
            )
        append_filler(h.session)
        await compress_history(h)
        memory = h.runner.model_state.memory
        assert memory.text == SUMMARY and memory.covered_messages >= 4
        await h.run(user_message(QUESTION))
        await observe(h)
        return summary_observation(h, before)
    finally:
        await h.manager.shutdown()


async def venus_observation(_monkeypatch):
    plugin = RealtimeVenusDuplexPlugin(lambda *args: "AA==")
    h = await open_harness(plugin=plugin)
    plugin._tokenizers[_tokenizer_key(None)] = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()))
    stage0 = stage0_vision_runtime()
    state = _MiniCPMO45Stage0SessionState(session_id="tool-compression", window_enabled=True)
    before = []
    call_ids = []
    try:
        request_id = h.stage0_request_id()
        for seq, (output, count) in enumerate(LOOKUPS, start=1):
            call_id = await delegate(h, "Look up gadget inventory.")
            call_ids.append(call_id)
            await h.deliver_and_settle(
                tts_output(
                    request_id, text="", samples=0, tts_is_last_chunk=True, turn_end=True, turn_id=h.session.turn_id
                )
            )
            first_append = len(h.port.submissions)
            assert not joy_tools.error_codes(await answer(h, call_id, output))
            assert h.runner.tool_calls.record(call_id).state is ToolCallState.ACCEPTED
            assert not joy_tools.error_codes(await h.run(append_audio(is_speech=False)))
            [token_ids] = [ids for ids in submitted_results(h)[first_append:] if ids]
            assert output in bytes(token_ids).decode()
            prepared = stage0._stage_prefill_embeddings_only(
                state, np.zeros(4, dtype=np.float32), seq=seq, text_token_ids=token_ids
            )
            before.append(bytes(prepared["input_token_ids"]).decode())
            reply = f"Inventory is {count}."
            stage0._finalize_window_unit(state, list(reply.encode()))
            events = await h.deliver_and_settle(
                tts_output(
                    request_id,
                    text=reply,
                    samples=24000,
                    tts_is_last_chunk=True,
                    turn_end=True,
                    turn_id=h.session.turn_id,
                )
            )
            assert not joy_tools.error_codes(events)
            assert "response.done" in [event.type for event in events]
        assert len(set(call_ids)) == 2
    finally:
        await close_harness(h)

    old_unit, recent_unit = state.window_units
    assert FIRST.encode() in bytes(old_unit.token_ids)
    assert SECOND.encode() in bytes(recent_unit.token_ids)
    stage0._stage_prefill_embeddings_only(
        state, np.zeros(4, dtype=np.float32), seq=3, text_token_ids=list(QUESTION.encode())
    )
    replacement = stage0._window_replacement_parts(state, {"replace": True, "mode": "basic", "drop_units": 1})
    assert replacement is not None and state.window_units == [recent_unit]
    _, tokens = replacement
    after = bytes(tokens).decode()
    assert QUESTION in after and SECOND in after
    return Observation("\n".join(before), after)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "observe_compression",
    [joyai_observation, venus_observation],
    ids=["joyai", "realtime-venus"],
)
async def test_completed_tool_result_is_visible_after_history_compression(observe_compression, monkeypatch):
    observation = await observe_compression(monkeypatch)
    assert FIRST in observation.before and SECOND in observation.before
    for result in (FIRST, SECOND):
        assert observation.after.count(result) == 1, f"missing or duplicated result after compression: {result}"
    assert observation.after.index(FIRST) < observation.after.index(SECOND), "tool result chronology changed"


@pytest.mark.parametrize(
    "sizes, expected",
    [([100] * 9, [100] * 8), ([600, 500, 200], [500, 200]), ([1024], [1024]), ([1025], [])],
)
def test_archive_evicts_whole_frames(sizes, expected):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import retained_tool_lengths

    assert retained_tool_lengths(sizes) == expected


def test_venus_archive_is_session_local_and_not_duplicated():
    stage = stage0_vision_runtime()
    first = _MiniCPMO45Stage0SessionState(session_id="one", window_enabled=True)
    other = _MiniCPMO45Stage0SessionState(session_id="two", window_enabled=True)
    for state in (first, other):
        for seq in range(1, 4):
            ids = list(FIRST.encode()) if state is first and seq == 1 else None
            stage._stage_prefill_embeddings_only(state, np.zeros(4, dtype=np.float32), seq=seq, text_token_ids=ids)
            stage._finalize_window_unit(state, [11])
        for _ in range(2):
            _, tokens = stage._window_replacement_parts(state, {"replace": True, "mode": "basic", "drop_units": 1})
            assert bytes(tokens).count(FIRST.encode()) == int(state is first)


def test_joyai_historical_evidence_excludes_pending_and_current_delivery():
    from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.plugin import _with_answered_tools

    records = [
        {"call_id": "old", "question": "gadget", "output": FIRST, "answered": 1, "expired": True},
        {"call_id": "active", "question": "gadget", "output": SECOND, "answered": 1},
        {"call_id": "cancelled", "question": "gadget", "output": "cancelled", "expired": True},
        {"call_id": "new", "question": "gadget", "output": "pending"},
    ]
    runtime = {"joyai_delegation_results": records}
    text = _with_answered_tools(SUMMARY, runtime, ["active"])
    assert text.count(FIRST) == 1 and SECOND not in text
    assert "cancelled" not in text and "pending" not in text
    assert not _with_answered_tools("", runtime, [])
