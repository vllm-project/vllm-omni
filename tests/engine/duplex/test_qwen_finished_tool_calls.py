# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""What a Qwen prompt shows of a tool call once its answer is stored.

Every built-in history policy keeps a finished call beside its answer.
full_history and recent cut long results and limit how much room these calls take.
test_tool_result_after_history_compression.py covers the order of late results
and the summary boundary of ``incremental``.
"""

import re

import pytest

from tests.engine.duplex.test_tool_result_after_history_compression import accept_result, finish_answer
from tests.model_executor.models.qwen3_omni.test_duplex_plugin import _publish_call, open_qwen
from tests.model_executor.models.qwen3_omni.test_history_camera_progress import user_message
from tests.model_executor.models.qwen3_omni.test_history_policy import runtime
from vllm_omni.engine.duplex.commands import CancelResponse, CreateResponse, DeleteItem
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_prompt import (
    CUT_RESULT_CHARS,
    MAX_FINISHED_TOOL_CHARS,
    MAX_WHOLE_RESULT_CHARS,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

POLICIES = ["full_history", "recent", "incremental"]
QUESTION = "What did I buy?"
HALF_THE_ROOM = '{"note": "%s"}' % ("天" * (MAX_FINISHED_TOOL_CHARS // 2 - 300))


async def open_session(policy):
    h = await open_qwen()
    h.runner.plugin._history_runtime = runtime(policy, max_model_len=8192, recent_messages=32)
    return h


async def ask_and_return_result(h, item, *, arguments="{}", details=""):
    """Run one request until its result has been submitted to the model."""
    await h.run(user_message(f"Buy {item}."))
    await _publish_call(h, f"call-{item}", name=f"buy_{item}", arguments=arguments)
    await accept_result(h, f"call-{item}", f"result-{item}{details}")
    await h.run(CreateResponse())


async def buy(h, item, **call):
    """Run one request to its stored answer and return the answer's item ID."""
    await ask_and_return_result(h, item, **call)
    response_id = h.session.active_response_id
    await finish_answer(h, f"result-{item}", f"Bought {item}.")
    return f"item_{response_id}"


def finished(item):
    return [f"Buy {item}.", f"buy_{item}", f"result-{item}", f"Bought {item}."]


def last_prompt(h):
    """List questions, calls, results and answers in prompt order."""
    prompt = h.port.submissions[-1].prompt["prompt"]
    return re.findall(r"(?:Buy|Bought) \w+\.|buy_\w+|result-\w+|What did I buy\?", prompt)


def last_details(h, item):
    """Return what follows the item's name in its result, as the last prompt shows it."""
    found = re.search(rf"result-{item}([^'\"]*)", h.port.submissions[-1].prompt["prompt"])
    assert found
    return found[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", POLICIES)
async def test_later_question_sees_finished_calls_in_place(policy):
    h = await open_session(policy)
    try:
        await buy(h, "milk")
        await buy(h, "eggs")
        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        assert last_prompt(h) == [*finished("milk"), *finished("eggs"), QUESTION]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", POLICIES)
async def test_finished_call_is_not_answered_or_sent_again(policy):
    h = await open_session(policy)
    try:
        await buy(h, "milk")
        submitted = len(h.port.submissions)
        refused = await h.run(CreateResponse())
        assert [e.code for e in refused if e.type == "error"] == ["response_create_without_input"]
        assert len(h.port.submissions) == submitted

        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        await h.run(CancelResponse())
        await h.run(CreateResponse())
        assert last_prompt(h) == [*finished("milk"), QUESTION]
        calls = [e.call_id for e in h.events if e.type == "response.function_call_arguments.done"]
        assert calls == ["call-milk"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", POLICIES)
async def test_only_the_new_result_waits_for_an_answer(policy):
    h = await open_session(policy)
    try:
        await buy(h, "milk")
        await ask_and_return_result(h, "eggs")
        # The finished result has its answer behind it. Only the new one ends the prompt.
        assert last_prompt(h) == [*finished("milk"), "Buy eggs.", "buy_eggs", "result-eggs"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_recent_clips_a_finished_call_with_its_turn():
    h = await open_session("recent")
    try:
        items = [f"item{i}" for i in range(9)]
        for item in items:
            await buy(h, item)
        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        # The 16-message window starts at the second answer and rounds out to its question.
        kept = [part for item in items[1:] for part in finished(item)]
        assert last_prompt(h) == [*kept, QUESTION]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("extra", [0, 1, 9000])
async def test_long_result_is_shown_whole_once_and_then_cut(policy, extra):
    h = await open_session(policy)
    try:
        await buy(h, "milk")
        kept = "." * (CUT_RESULT_CHARS - len("result-eggs"))
        left_out = MAX_WHOLE_RESULT_CHARS - CUT_RESULT_CHARS + extra
        whole = kept + "z" * left_out
        await ask_and_return_result(h, "eggs", details=whole)
        assert last_details(h, "eggs") == whole

        await finish_answer(h, "result-eggs", "Bought eggs.")
        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        cut = f"{kept} [{left_out} more characters left out]"
        assert last_details(h, "eggs") == (cut if extra and policy != "incremental" else whole)
        assert last_prompt(h) == [*finished("milk"), *finished("eggs"), QUESTION]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["full_history", "recent"])
async def test_oldest_calls_leave_when_the_room_is_used_up(policy):
    h = await open_session(policy)
    try:
        # Two of these fit, counted in characters of any language.
        for item in ("milk", "eggs", "rice"):
            await buy(h, item, arguments=HALF_THE_ROOM)
        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        assert last_prompt(h) == ["Buy milk.", "Bought milk.", *finished("eggs"), *finished("rice"), QUESTION]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["full_history", "recent"])
async def test_calls_behind_one_answer_leave_together(policy):
    h = await open_session(policy)
    try:
        await h.run(user_message("Buy eggs."))
        for item in ("eggs", "rice"):
            await _publish_call(h, f"call-{item}", name=f"buy_{item}", arguments=HALF_THE_ROOM)
        for item in ("eggs", "rice"):
            await accept_result(h, f"call-{item}", f"result-{item}")
        await h.run(CreateResponse())
        await finish_answer(h, "result-rice", "Bought eggs.")
        await buy(h, "milk", arguments=HALF_THE_ROOM)
        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        assert last_prompt(h) == ["Buy eggs.", "Bought eggs.", *finished("milk"), QUESTION]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["full_history", "recent"])
async def test_newest_calls_stay_even_beyond_the_limit(policy):
    h = await open_session(policy)
    try:
        await buy(h, "milk")
        await buy(h, "eggs", arguments='{"note": "%s"}' % ("." * MAX_FINISHED_TOOL_CHARS))
        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        assert last_prompt(h) == ["Buy milk.", "Bought milk.", *finished("eggs"), QUESTION]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["full_history", "recent"])
@pytest.mark.parametrize("in_between", [[], [QUESTION]])
async def test_late_result_ends_the_prompt(policy, in_between):
    h = await open_session(policy)
    try:
        await h.run(user_message("Buy milk."))
        await _publish_call(h, "call-milk", name="buy_milk")
        await h.run(user_message("Buy eggs."))
        await _publish_call(h, "call-eggs", name="buy_eggs")
        for text in in_between:
            await h.run(user_message(text))
        await accept_result(h, "call-eggs", "result-eggs")
        await h.run(CreateResponse())
        await finish_answer(h, "result-eggs", "Bought eggs.")
        await accept_result(h, "call-milk", "result-milk")
        await h.run(CreateResponse())
        eggs = ["Buy eggs.", "buy_eggs", "result-eggs", *in_between, "Bought eggs."]
        assert last_prompt(h) == ["Buy milk.", *eggs, "buy_milk", "result-milk"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("deleted", ["question", "answer"])
async def test_deleted_turn_does_not_leave_its_call_behind(policy, deleted):
    h = await open_session(policy)
    try:
        answer_id = await buy(h, "milk")
        await h.run(DeleteItem(item_id="Buy milk." if deleted == "question" else answer_id))
        await h.run(user_message(QUESTION))
        await h.run(CreateResponse())
        shown = last_prompt(h)
        assert QUESTION in shown and "buy_milk" not in shown and "result-milk" not in shown
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", POLICIES)
async def test_waiting_result_of_a_deleted_question_starts_no_answer(policy):
    h = await open_session(policy)
    try:
        await buy(h, "milk")
        await h.run(user_message("Buy eggs."))
        await _publish_call(h, "call-eggs", name="buy_eggs")
        await accept_result(h, "call-eggs", "result-eggs")
        await h.run(DeleteItem(item_id="Buy eggs."))
        refused = await h.run(CreateResponse())
        assert [e.code for e in refused if e.type == "error"] == ["response_create_without_input"]
    finally:
        await h.manager.shutdown()
