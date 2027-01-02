# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tool steps participate in the same dialogue selection and compression as text."""

import ast
import json

import pytest

from tests.model_executor.models.qwen3_omni.test_duplex_plugin import _publish_call, open_qwen, tts_output
from tests.model_executor.models.qwen3_omni.test_history_policy import completion, runtime, sync_history
from vllm_omni.engine.duplex.commands import AckPlayback, CancelFunctionCall, CancelResponse, CreateItem, CreateResponse
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_prompt import (
    PromptGroup,
    splice_tool_turns,
    tool_messages,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import _tool_turn
from vllm_omni.protocol.realtime.items import normalize_conversation_item

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def dialogue(result="first-result"):
    return [
        {"role": "user", "content": "Compare these cities."},
        *tool_messages([_tool_turn(1, "call-a", "weather", '{"city":"Paris"}', result)["exchange"]]),
        {"role": "system", "content": "Use metric units."},
        *tool_messages([_tool_turn(4, "call-b", "weather", '{"city":"Tokyo"}', "second-result")["exchange"]]),
    ]


def test_tool_steps_do_not_finish_a_user_turn():
    messages = dialogue()
    state = runtime().create_state()
    messages.append({"role": "assistant", "content": "Both are sunny."})
    for end in range(1, len(messages) + 1):
        sync_history(state, messages[:end])
        assert state.turns == ((0, end),)
        assert state.completed_end == state.foreground_start == (end if end == len(messages) else 0)


def test_tool_fields_survive_foreground_and_compression_selection():
    owner = runtime()
    state = owner.create_state()
    history = [*dialogue(), {"role": "assistant", "content": "Both are sunny."}]
    owner.validate_history(history)
    sync_history(state, history)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 32)
    messages = json.loads(prompt["prompt"])
    assert messages[1]["tool_calls"] == history[1]["tool_calls"]
    assert messages[2] == history[2]
    batch = PromptGroup.from_history(state, 0, len(history)).compression_sources(visual_notes=False)
    assert batch[1].tool_calls[0].call_id == batch[2].tool_call_id == "call-a"
    assert batch[1].tool_calls[0].name == "weather"
    assert batch[1].tool_calls[0].arguments == '{"city":"Paris"}'
    assert batch[2].content == ("first-result",)
    assert "tool results" in owner.policy.build_compression(batch, "", owner.limits).instructions
    assert "tool results" not in owner.policy.build_compression(batch[:1], "", owner.limits).instructions


@pytest.mark.parametrize(
    "message",
    [
        {"role": "tool", "content": "unbound"},
        {"role": "assistant", "tool_calls": [{"id": "a", "function": {}}]},
        {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "weather", "arguments": []}}]},
    ],
)
def test_invalid_tool_history_is_rejected_before_compression(message):
    with pytest.raises(DuplexRuntimeConfigError, match="tool"):
        runtime().validate_history([message])


def test_late_result_fits_without_unrelated_completed_turn():
    owner = runtime(max_model_len=1024, max_dialogue_summary_tokens=128)
    state = owner.create_state()
    sync_history(
        state,
        [
            {"role": "user", "content": "Lookup."},
            {"role": "assistant", "content": "Waiting."},
            {"role": "user", "content": "Tell a story."},
            {"role": "assistant", "content": "story" * 1024},
        ],
    )
    result = _tool_turn(1, "lookup-a", "lookup", "{}", "code-739", state.snapshot.source_ids[0])
    context = owner.foreground(state, {}, tool_followup=True)
    assert context.current is None and len(context.history) == 2
    assert all(group.messages for group in context.groups)
    prompt = owner.build_foreground(context, {"qwen_tool_turns": [result]}, 32)
    assert prompt["prompt"].count("code-739") == 1
    assert "story" not in prompt["prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["Source role: tool", "Source role: tool\nTool result for call-a:"])
async def test_tool_labels_alone_do_not_replace_memory_or_consume_the_turn(label):
    owner = runtime(recent_messages=1)
    state = owner.create_state()
    first = [{"role": "user", "content": "Use Celsius."}, {"role": "assistant", "content": "OK."}]
    sync_history(state, first)
    assert owner.apply(state, await owner.prepare(state), completion("Use Celsius."))
    sync_history(state, [*first, *dialogue(), {"role": "assistant", "content": "Both are sunny."}])
    request = await owner.prepare(state)
    assert not owner.apply(state, request, completion(f"{label}\nEND_SOURCE_MESSAGE"))
    assert state.summary == "Use Celsius." and state.processed == len(first)
    retry = await owner.prepare(state)
    assert "first-result" in retry.prompt["prompt"] and "second-result" in retry.prompt["prompt"]
    memory = f"{label}\nParis and Tokyo are sunny. Use Celsius."
    assert owner.apply(state, retry, completion(memory))
    assert state.summary == memory and state.processed == len(state.history)


async def fold_turn(owner, state):
    prompts = []
    for _ in range(20):
        request = await owner.prepare(state)
        assert request.model_source.end == len(state.history)
        prompts.append(request.prompt["prompt"])
        assert owner.apply(state, request, completion("Both sunny."))
        if state.processed == len(state.history):
            return prompts
    pytest.fail("Tool turn never finished folding")


@pytest.mark.asyncio
async def test_tool_output_triggers_compression_and_survives_folding():
    owner = runtime(compression_trigger_tokens=256, dialogue_input_tokens_per_summary=160)
    state = owner.create_state()
    answer = {"role": "assistant", "content": "Both are sunny."}
    sync_history(state, [*dialogue(), answer])
    assert await owner.prepare(state) is None
    sync_history(state, [*dialogue("first-result " + "A" * 1800 + " RESULT_TAIL"), answer])
    prompts = await fold_turn(owner, state)
    assert len(prompts) > 1
    transcript = "\n".join(prompts)
    for expected in ["weather", "Paris", "call-a", "RESULT_TAIL", "call-b", "Tokyo", "second-result"]:
        assert expected in transcript


@pytest.mark.asyncio
@pytest.mark.parametrize("progress", ["inflight", "partial", "retry"])
async def test_late_tool_answer_replans_only_the_extended_turn(progress):
    owner = runtime(compression_trigger_tokens=256, dialogue_input_tokens_per_summary=160)
    state = owner.create_state()
    history = [{"role": "user", "content": "Earlier."}, {"role": "assistant", "content": "Done."}]
    sync_history(state, history)
    state.advance(owner.work(state), summary="Earlier memory.")
    history.extend([*dialogue("first-result " + "A" * 1800), {"role": "assistant", "content": "Checking."}])
    sync_history(state, history)
    first = await owner.prepare(state)
    assert not first.model_source.complete
    if progress == "partial":
        assert owner.apply(state, first, completion("Partial memory."))
        assert state.partial is not None
    elif progress == "retry":
        assert not owner.apply(state, first, completion("Truncated.", "length"))
        assert state.compression_retry is not None
    history.append({"role": "assistant", "content": "Late answer."})
    sync_history(state, history)
    assert state.processed == 2 and state.summary == "Earlier memory."
    assert state.partial is None and state.compression_retry is None
    assert not owner.apply(state, first, completion("Stale memory."))
    prompts = await fold_turn(owner, state)
    assert "Conversation excerpt 0:" in prompts[0] and "Earlier memory." in prompts[0]
    assert "Late answer." in prompts[-1]


@pytest.mark.asyncio
async def test_each_tool_only_response_passes_its_results_to_the_final_answer():
    h = await open_qwen(
        modalities=["text"],
        playback_commit_policy="commit_all_on_done",
        extra_body={"function_call_interrupt_policy": "keep"},
    )
    try:
        owner = h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=1)
        question = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Compare."}]}
        await h.run(CreateItem(item=normalize_conversation_item(question)))
        await h.run(CreateResponse())

        async def reply(text):
            rid = h.port.submissions[-1].context.request_id
            await h.deliver_and_settle(tts_output(rid, samples=0, text=text, finished=True), stage_id=0)
            await h.deliver_and_settle(tts_output(rid, samples=0, text="", finished=True), stage_id=2)

        ids = []
        for city in ("Paris", "Tokyo"):
            call = {"name": "lookup", "arguments": {"city": city}}
            await reply(f"<tool_call>{json.dumps(call)}</tool_call>")
            event = [e for e in h.events if e.type == "response.function_call_arguments.done"][-1]
            ids.append(event.call_id)
            result = {"type": "function_call_output", "call_id": event.call_id, "output": f"code-{city}"}
            await h.run(CreateItem(item=normalize_conversation_item(result)))
            await h.run(CreateResponse())
        await reply("Both sunny.")
        assert not h.session.runtime_config.get("qwen_tool_turns_inflight")
        assert not h.session.runtime_config.get("qwen_tool_turns")
        assert [s.call.call_id for s in h.session.history_snapshot().tool_exchanges[-1]] == ids
        state = owner.create_state()
        sync_history(state, h.session.history, session=h.session)
        request = await owner.prepare(state)
        prompt = request.prompt["prompt"]
        assert prompt.index("code-Paris") < prompt.index("code-Tokyo") < prompt.index("Both sunny.")
        assert not any(e.type == "error" for e in h.events)
    finally:
        await h.manager.shutdown()


def _calls(messages):
    """The call IDs of each assistant message, and each tool result in between."""
    return [
        [call["id"] for call in message.get("tool_calls", ())] or message["tool_call_id"]
        for message in messages
        if message.get("tool_calls") or message["role"] == "tool"
    ]


def test_interleaved_results_stay_together_only_at_the_same_history_position():
    def turn(position, call_id, response_id):
        return _tool_turn(position, call_id, "lookup", "{}", call_id, response_id=response_id)

    waiting = [turn(1, "a1", "a"), turn(1, "b1", "b"), turn(1, "a2", "a"), turn(2, "a3", "a")]
    expected = [["a1", "a2"], "a1", "a2", ["b1"], "b1"]
    question = {"role": "user", "content": "Next question"}
    messages = splice_tool_turns([{**question, "_src": 1}], waiting)
    assert _calls(messages[:5]) == expected
    assert messages[5] == question
    assert _calls(messages[6:]) == [["a3"], "a3"]
    assert _calls(splice_tool_turns([], waiting)) == [*expected, ["a3"], "a3"]


@pytest.mark.asyncio
@pytest.mark.parametrize("history_policy", ["full_history", "recent", "incremental"])
@pytest.mark.parametrize("delivery", ["completed", "interrupted", "split_answers"])
async def test_keep_groups_interleaved_results_by_response(history_policy, delivery):
    h = await open_qwen(
        modalities=["text"],
        history_policy=None if history_policy == "incremental" else history_policy,
        playback_commit_policy="commit_all_on_done",
        extra_body={"function_call_interrupt_policy": "keep"},
    )

    def prompt():
        text = h.port.submissions[-1].prompt["prompt"]
        return json.loads(text) if history_policy == "incremental" else ast.literal_eval(text)

    async def answer(text):
        await h.run(CreateResponse())
        rid = h.port.submissions[-1].context.request_id
        await h.deliver_and_settle(tts_output(rid, samples=0, text=text, finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(rid, samples=0, text="", finished=True), stage_id=2)

    async def publish(*cities, finish=True):
        await h.run(CreateResponse())
        rid = h.port.submissions[-1].context.request_id
        start = len(h.events)
        for i, city in enumerate(cities, 1):
            call = json.dumps({"name": "get_weather", "arguments": {"city": city}})
            text = f"<tool_call>{call}</tool_call>"
            output = tts_output(rid, samples=0, text=text, finished=finish and i == len(cities))
            await h.deliver_and_settle(output, stage_id=0)
        if finish:
            await h.deliver_and_settle(tts_output(rid, samples=0, text="", finished=True), stage_id=2)
        return [e.call_id for e in h.events[start:] if e.type == "response.function_call_arguments.done"]

    async def result(call_id):
        item = {"type": "function_call_output", "call_id": call_id, "output": call_id}
        await h.run(CreateItem(item=normalize_conversation_item(item)))

    try:
        if history_policy == "incremental":
            h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=1)
        content = [{"type": "input_text", "text": "Compare the weather in Paris, Tokyo and Oslo."}]
        question = {"type": "message", "role": "user", "content": content}
        await h.run(CreateItem(item=normalize_conversation_item(question)))
        a1, a2 = await publish("Paris", "Tokyo")
        await result(a1)
        # A1 opens a follow-up at the same history position while A2 is still pending.
        (b1,) = await publish("Oslo", finish=delivery != "interrupted")
        assert _calls(prompt()) == [[a1], a1]
        if delivery == "interrupted":
            epoch = h.session.epoch
            await h.run(CancelResponse())
            assert h.session.epoch > epoch

        await result(b1)
        if delivery == "split_answers":
            await answer("Paris and Oslo are sunny.")
            await result(a2)
            await answer("Tokyo is cloudy.")
            followup = {"role": "user", "type": "message", "content": [{"type": "input_text", "text": "Thanks."}]}
            await h.run(CreateItem(item=normalize_conversation_item(followup)))
            await h.run(CreateResponse())
            messages = prompt()
            first = next(i for i, m in enumerate(messages) if "Paris and Oslo are sunny." in str(m.get("content")))
            second = next(i for i, m in enumerate(messages) if "Tokyo is cloudy." in str(m.get("content")))
            assert _calls(messages[:first]) == [[a1], a1, [b1], b1]
            assert _calls(messages[first + 1 : second]) == [[a2], a2]
            assert not _calls(messages[second + 1 :])
        else:
            await result(a2)
            await h.run(CreateResponse())
            assert _calls(prompt()) == [[a1, a2], a1, a2, [b1], b1]
        assert not any(event.type == "error" for event in h.events)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["full_history", "recent", "incremental"])
async def test_calls_of_one_response_stay_in_one_assistant_message(policy):
    h = await open_qwen(
        modalities=["text"],
        history_policy=None if policy == "incremental" else policy,
        playback_commit_policy="commit_all_on_done",
        extra_body={"function_call_interrupt_policy": "keep"},
    )
    try:
        if policy == "incremental":
            h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=1)

        async def user(text):
            item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
            await h.run(CreateItem(item=normalize_conversation_item(item)))

        async def result(call_id):
            item = {"type": "function_call_output", "call_id": call_id, "output": call_id}
            forged = {"response_id": call_id}
            await h.run(CreateItem(item={**normalize_conversation_item(item), **forged}))

        async def answer(*cities):
            """One response with a call for each city. The first result arrives early, the second call is cancelled."""
            await h.run(CreateResponse())
            rid = h.port.submissions[-1].context.request_id
            start = len(h.events)
            for i, city in enumerate(cities, 1):
                call = json.dumps({"name": "lookup", "arguments": {"city": city}})
                text = f"<tool_call>{call}</tool_call>"
                await h.deliver_and_settle(tts_output(rid, samples=0, text=text, finished=i == len(cities)), stage_id=0)
                done = [e for e in h.events[start:] if e.type == "response.function_call_arguments.done"]
                assert len(done) == i
                if i == 1:
                    await result(done[0].call_id)
            await h.deliver_and_settle(tts_output(rid, samples=0, text="", finished=True), stage_id=2)
            for event in done[1:2]:
                await h.run(CancelFunctionCall(call_id=event.call_id))
            for event in done[2:]:
                await result(event.call_id)
            return [event.call_id for event in done]

        def prompt():
            text = h.port.submissions[-1].prompt["prompt"]
            return json.loads(text) if policy == "incremental" else ast.literal_eval(text)

        await user("Paris and Tokyo?")
        first = await answer("Paris", "Tokyo", "Oslo")
        second = await answer("Rome")
        assert _calls(prompt()) == [first, *first]
        await user("And Cairo and Lima?")
        third = await answer("Cairo", "Lima")
        assert _calls(prompt()) == [first, *first, second, *second]
        await h.run(CreateResponse())
        assert _calls(prompt()) == [first, *first, second, *second, third, *third]
        rid = h.port.submissions[-1].context.request_id
        await h.deliver_and_settle(tts_output(rid, samples=0, text="All sunny.", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(rid, samples=0, text="", finished=True), stage_id=2)
        await user("Thanks.")
        await h.run(CreateResponse())
        first, third = first[::2], third[:1]
        assert _calls(prompt()) == [first, *first, second, *second, third, *third]
        assert not any(event.type == "error" for event in h.events)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", ["question", "answer"])
async def test_cancel_retry_ack_and_delete_invalidate_only_the_owning_tool_history(deleted):
    h = await open_qwen(extra_body={"function_call_interrupt_policy": "keep"})
    try:
        owner = h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=1)
        h.session.register_history_item("question", {"role": "user", "content": "Paris?"})
        await _publish_call(h, "call-paris")
        h.session.register_history_item("followup", {"role": "user", "content": "Use metric units."})
        output = {"type": "function_call_output", "call_id": "call-paris", "output": "code-739"}
        await h.run(CreateItem(item=normalize_conversation_item(output)))
        await h.run(CreateResponse())
        await h.run(CancelResponse())
        assert not any(h.session.history_snapshot().tool_exchanges)
        await h.run(CreateResponse())
        assert h.port.submissions[-1].prompt["prompt"].count("code-739") == 1
        rid = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(rid, samples=0, text="Sunny.", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(rid, samples=24000, finished=True), stage_id=2)
        assert not any(h.session.history_snapshot().tool_exchanges)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        snapshot = h.session.history_snapshot()
        (exchange,) = snapshot.tool_exchanges[-1]
        assert exchange.output == "code-739"
        assert exchange.source_id == snapshot.source_ids[0]
        state = owner.create_state()
        sync_history(state, h.session.history, session=h.session)
        rendered = owner.build_foreground(owner.foreground(state, {}), h.session.runtime_config, 32)["prompt"]
        assert rendered.index("Paris?") < rendered.index("code-739") < rendered.index("Use metric units.")
        request = await owner.prepare(state)
        assert request.prompt["prompt"].count("code-739") == 1
        assert request.prompt["prompt"].index("code-739") < request.prompt["prompt"].index("Use metric units.")
        item = "question" if deleted == "question" else f"item_{response_id}"
        assert h.session.delete_history_item(item)
        h.session.register_history_item(item, {"role": "user", "content": "Tokyo?"})
        sync_history(state, h.session.history, session=h.session)
        assert not owner.apply(state, request, completion("obsolete result"))
        assert not any(state.snapshot.tool_exchanges)
        assert snapshot.tool_exchanges[-1] == (exchange,)
        prompt = owner.build_foreground(owner.foreground(state, {}), h.session.runtime_config, 32)
        assert "Tokyo?" in prompt["prompt"] and "code-739" not in prompt["prompt"]
    finally:
        await h.manager.shutdown()
