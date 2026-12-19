# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio

import pytest

from examples.online_serving.cascaded_voice import draft

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


async def collect(turn, text="same"):
    return [phrase async for phrase in turn.commit(text)]


@pytest.fixture
def chat_inputs():
    return []


@pytest.fixture
async def turn(chat_inputs):
    async def echo(request):
        chat_inputs.append(request["input"])
        yield request["input"]

    controller = draft.Drafts(lambda text: {"input": text}, echo, 64, 0)
    try:
        yield controller
    finally:
        await asyncio.wait_for(controller.close(), 3)


def start(turn, text="same"):
    turn.partial(text)
    turn.frame(64)


async def test_wait_for_endpoint(turn, chat_inputs):
    turn.after_ms = 0
    start(turn, "old")
    await asyncio.sleep(0)
    assert not chat_inputs
    assert await collect(turn, "final") == ["final"]
    assert (turn.started, turn.discarded, turn.reused) == (0, 0, False)
    with pytest.raises(RuntimeError):
        await collect(turn, "again")


async def test_stable_text_and_pause_threshold(turn, monkeypatch, chat_inputs):
    now = 5.0
    monkeypatch.setattr(draft, "monotonic", lambda: now)
    turn.stable_ms = 100
    turn.partial("a")
    now = 5.12
    turn.frame(32)
    assert turn.started == 0
    turn.partial("ab")
    now = 5.18
    turn.partial("ab")
    turn.frame(96)
    assert turn.started == 0
    now = 5.24
    turn.frame(160)
    turn.frame(192)
    assert await collect(turn, "ab") == ["ab"]
    assert chat_inputs == ["ab"] and turn.started == 1 and turn.reused


async def test_resume_cancels_and_ignores_late_phrase(turn):
    entered, late = asyncio.Event(), asyncio.Event()

    async def phrases(request):
        if request["input"] == "old":
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                late.set()
                yield "stale after cancel"
        else:
            yield "correct"

    turn.phrases = phrases
    start(turn, "old")
    await asyncio.wait_for(entered.wait(), 3)
    turn.frame(0)
    turn.frame(64)
    assert turn.started == 1
    await asyncio.wait_for(late.wait(), 3)
    start(turn, "new")
    assert await collect(turn, "new") == ["correct"]
    assert (turn.started, turn.discarded, turn.reused) == (2, 1, True)


async def test_revision_is_immediate_and_two_attempts_per_turn(turn, chat_inputs):
    for text in ("one", "two", "three"):
        start(turn, text)
        await asyncio.sleep(0)
    assert turn.started == turn.discarded == 2
    assert await collect(turn, "three") == ["three"]
    assert chat_inputs == ["one", "two", "three"]
    assert not turn.reused


async def test_mutated_history_changes_full_effective_request(turn):
    history: list[dict[str, str]] = []
    calls = []

    async def phrases(request):
        calls.append(request["messages"])
        yield request["input"]

    turn.make_request = lambda text: {"input": text, "messages": history}
    turn.phrases = phrases
    start(turn)
    history.append({"role": "user", "content": "extra context"})
    await asyncio.sleep(0)
    assert await collect(turn) == ["same"]
    assert calls == [[], history]
    assert turn.discarded == 1 and not turn.reused


async def test_inflight_zero_output_candidate(turn):
    finish = asyncio.Event()

    async def phrases(_):
        await finish.wait()
        yield "one"
        yield "two"

    turn.phrases = phrases
    start(turn)
    reply = asyncio.create_task(collect(turn))
    await asyncio.sleep(0)
    assert not reply.done()
    finish.set()
    assert await reply == ["one", "two"]
    assert turn.reused


@pytest.mark.parametrize("failure", ["buffered", "disconnect", "timeout"])
async def test_retry_before_release_uses_sealed_request(turn, monkeypatch, failure):
    history: list[dict[str, str]] = []
    calls = []
    finish, cancelled = asyncio.Event(), asyncio.Event()

    async def phrases(request):
        calls.append(request)
        if len(calls) == 1:
            if failure == "buffered":
                yield "private only"
            elif failure == "disconnect":
                await finish.wait()
            else:
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            raise OSError("truncated")
        yield "fresh"

    turn.make_request = lambda text: {"input": text, "messages": history}
    turn.phrases = phrases
    if failure == "timeout":
        monkeypatch.setattr(draft, "DRAFT_FIRST_PHRASE_TIMEOUT_S", 0.05)
    start(turn)
    await asyncio.sleep(0)
    reply = asyncio.create_task(collect(turn))
    await asyncio.sleep(0)
    history.append({"role": "user", "content": "later turn"})
    finish.set()
    assert await asyncio.wait_for(reply, 1) == ["fresh"]
    assert calls == [{"input": "same", "messages": []}] * 2
    assert cancelled.is_set() == (failure == "timeout")
    assert (turn.started, turn.discarded, turn.reused) == (1, 1, False)


@pytest.mark.parametrize("drafted", [True, False])
async def test_empty_or_failed_fresh_reply_reports_error(turn, drafted):
    calls = []

    async def phrases(request):
        calls.append(request)
        if len(calls) == 2:
            raise OSError("unavailable")
        yield " "

    turn.phrases = phrases
    if drafted:
        start(turn)
    error, message = (OSError, "unavailable") if drafted else (RuntimeError, "speakable phrase")
    with pytest.raises(error, match=message):
        await collect(turn)
    assert len(calls) == 1 + int(drafted) and not turn.reused


@pytest.mark.parametrize("buffered", [False, True])
async def test_failure_after_release_never_replays(turn, buffered):
    finish, failed = asyncio.Event(), asyncio.Event()
    calls = []

    async def phrases(request):
        calls.append(request)
        yield "heard"
        await finish.wait()
        if buffered:
            yield "buffered"
        failed.set()
        raise OSError("truncated")

    turn.phrases = phrases
    start(turn)
    public = turn.commit("same")
    assert await anext(public) == "heard"
    finish.set()
    if buffered:
        await asyncio.wait_for(failed.wait(), 3)
    with pytest.raises(OSError, match="truncated"):
        await anext(public)
    assert len(calls) == 1 and turn.reused


@pytest.mark.parametrize("revised", [False, True])
async def test_close_waits_for_producer_cleanup(turn, revised):
    entered, cleaning, finish, cleaned = (asyncio.Event() for _ in range(4))

    async def phrases(_):
        try:
            entered.set()
            await asyncio.Future()
            yield "unreachable"
        finally:
            cleaning.set()
            await finish.wait()
            cleaned.set()

    turn.phrases = phrases
    start(turn)
    try:
        await asyncio.wait_for(entered.wait(), 3)
        if revised:
            turn.partial("new")
            await asyncio.wait_for(cleaning.wait(), 3)
        closers = [asyncio.create_task(turn.close()) for _ in range(2)]
        await asyncio.wait_for(cleaning.wait(), 3)
        await asyncio.sleep(0)
        assert all(not task.done() for task in closers)
    finally:
        finish.set()
    await asyncio.wait_for(asyncio.gather(*closers), 3)
    assert cleaned.is_set() and turn.discarded == 1


async def test_empty_final_discards_private_output(turn):
    start(turn)
    assert await collect(turn, " ") == []
    assert turn.discarded == 1 and not turn.reused
