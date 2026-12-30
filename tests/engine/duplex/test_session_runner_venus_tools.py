# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Venus delegation through the real mailbox, ledger, and recording stage port."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from tests.engine.duplex.test_session_runner import (
    append_audio,
    close_harness,
    listen_output,
    open_harness,
    tts_output,
    types,
)
from tests.engine.duplex.test_session_runner_nemotron_voicechat import answer, error_codes
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.session.tool_calls import ToolCallState
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import _tokenizer_key
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import TEXT_WITHOUT_AUDIO_KEY
from vllm_omni.model_executor.models.realtime_venus.duplex import _MAX_QUEUED_TOKENS, RealtimeVenusDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@asynccontextmanager
async def venus_session(*, encode_audio=None, **kwargs):
    plugin = RealtimeVenusDuplexPlugin(encode_audio or (lambda *args: ""))
    h = await open_harness(plugin=plugin, **kwargs)
    plugin._tokenizers[_tokenizer_key(None)] = SimpleNamespace(encode=lambda text, **kw: list(text.encode()))
    try:
        yield h
    finally:
        await close_harness(h)


async def delegate_events(h, question):
    assert error_codes(await h.run(append_audio(samples=32000))) == []
    output = tts_output(
        h.stage0_request_id(),
        text=f"<delegate>{question}</delegate>",
        samples=0,
        tts_is_last_chunk=True,
        epoch=h.session.epoch,
        turn_id=h.session.turn_id,
    )
    output.multimodal_output[TEXT_WITHOUT_AUDIO_KEY] = True
    return await h.deliver_and_settle(output)


async def delegate(h, question="12 + 30"):
    events = await delegate_events(h, question)
    calls = [event for event in events if event.type == "response.function_call_arguments.done"]
    assert len(calls) == 1, types(events)
    return calls[0].call_id


def submitted_results(h):
    return [
        submission.prompt["model_intermediate_buffer"]["duplex"]["runtime_config"].get(
            "duplex_append_text_token_ids", []
        )
        for submission in h.port.submissions
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["listen", "turn_end", "repeat"])
async def test_result_reaches_one_append_and_duplicate_cannot_replay_it(boundary):
    async with venus_session() as h:
        call_id = await delegate(h)
        count = len(h.port.submissions)
        await h.run(append_audio())
        assert len(h.port.submissions) > count  # Input continues during the call.
        assert h.runner.tool_calls.record(call_id).state is ToolCallState.PENDING
        assert error_codes(await answer(h, call_id, "42")) == []
        await h.run(append_audio())
        assert not any(submitted_results(h))  # The delegate turn is still speaking.
        queued = h.session.runtime_config["venus_function_results"]
        synthetic = tts_output(h.stage0_request_id(), text="", samples=0, finished=True)
        # Exercise the inherited projector: a finished nonterminal segment
        # synthesizes a listen event, but the foreground response stays open.
        events = await h.deliver_and_settle(synthetic, segment_finished=True)
        assert error_codes(events) == []
        await h.run(append_audio())
        assert not any(submitted_results(h))
        assert h.session.runtime_config["venus_function_results"] == queued
        if boundary == "repeat":
            repeated = tts_output(
                h.stage0_request_id(), text="<delegate>12 + 30</delegate>", samples=0, tts_is_last_chunk=True
            )
            repeated.multimodal_output.update(
                {TEXT_WITHOUT_AUDIO_KEY: True, "meta.duplex_audio_cache_epoch": 0, "meta.duplex_audio_chunk_seq": 1}
            )
            events = await h.deliver_and_settle(repeated)
            assert error_codes(events) == []
            assert "response.function_call_arguments.done" not in types(events)
        elif boundary == "turn_end":
            await h.deliver_and_settle(tts_output(h.stage0_request_id(), text="", samples=0, turn_end=True))
        else:
            await h.deliver_and_settle(listen_output(h.stage0_request_id()), stage_id=0, segment_finished=True)
        await h.run(append_audio())
        assert submitted_results(h).count(list(b"<backend>42</backend>")) == 1
        assert h.session.runtime_config["venus_function_results"] == []
        assert error_codes(await answer(h, call_id, "WRONG")) == ["invalid_function_call_output"]
        assert h.runner.tool_calls.record(call_id).state is ToolCallState.ACCEPTED
        assert not any(ord("W") in ids for ids in submitted_results(h))


@pytest.mark.asyncio
async def test_second_delegate_is_published_and_continues_on_the_same_request():
    async with venus_session(encode_audio=lambda *args: "AA==") as h:
        call_ids = []
        request_id = h.stage0_request_id()
        for question, result in [("Look up the widget inventory", "73"), ("Look up the gadget inventory", "46")]:
            turn_id = h.session.turn_id
            call_ids.append(await delegate(h, question))
            assert h.stage0_request_id() == request_id
            events = await h.deliver_and_settle(
                tts_output(request_id, text="", samples=0, tts_is_last_chunk=True, turn_end=True, turn_id=turn_id)
            )
            assert error_codes(events) == []
            assert error_codes(await answer(h, call_ids[-1], result)) == []
            assert error_codes(await h.run(append_audio(is_speech=False))) == []
            assert submitted_results(h).count(list(f"<backend>{result}</backend>".encode())) == 1
            events = await h.deliver_and_settle(
                tts_output(
                    request_id,
                    text=f"Inventory is {result}.",
                    samples=24000,
                    tts_is_last_chunk=True,
                    turn_end=True,
                    turn_id=h.session.turn_id,
                )
            )
            assert error_codes(events) == []
            assert "response.done" in types(events)
            assert h.session.turn_id > turn_id
            assert h.stage0_request_id() == request_id
        assert len(set(call_ids)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("keep", [False, True])
async def test_interrupted_call_obeys_session_policy(keep):
    async with venus_session(extra_body={"function_call_interrupt_policy": "keep" if keep else "cancel"}) as h:
        call_id = await delegate(h)
        await h.run(commands.CancelInput())
        events = await answer(h, call_id, "42")
        assert error_codes(events) == ([] if keep else ["invalid_function_call_output"])
        await h.run(append_audio(samples=32000))
        assert submitted_results(h).count(list(b"<backend>42</backend>")) == int(keep)


@pytest.mark.asyncio
async def test_rejected_result_can_be_corrected():
    async with venus_session() as h:
        call_id = await delegate(h)
        assert error_codes(await answer(h, call_id, "x" * 4001)) == ["invalid_function_call_output"]
        assert h.runner.tool_calls.record(call_id).state is ToolCallState.PENDING
        assert error_codes(await answer(h, call_id, "42")) == []
        await h.deliver_and_settle(listen_output(h.stage0_request_id()), stage_id=0, segment_finished=True)
        await h.run(append_audio())
        assert submitted_results(h).count(list(b"<backend>42</backend>")) == 1


async def delegate_turn(h, question):
    turn_id = h.session.turn_id
    call_id = await delegate(h, question)
    events = await h.deliver_and_settle(
        tts_output(
            h.stage0_request_id(),
            text="",
            samples=0,
            tts_is_last_chunk=True,
            turn_end=True,
            turn_id=turn_id,
            epoch=h.session.epoch,
        )
    )
    assert not error_codes(events)
    return call_id


@pytest.mark.asyncio
async def test_overlapping_delegations_keep_their_questions_across_turns():
    async with venus_session(encode_audio=lambda *args: "AA==") as h:
        paris = await delegate_turn(h, "Paris temperature?")
        tokyo = await delegate_turn(h, "Tokyo temperature?")
        assert not error_codes(await answer(h, tokyo, "29"))
        await h.run(append_audio(is_speech=False))
        assert (
            b"".join(map(bytes, submitted_results(h)))
            == b'<backend>{"question":"Tokyo temperature?","answer":"29"}</backend>'
        )
        assert not error_codes(await answer(h, paris, "18"))
        await h.run(append_audio(is_speech=False))
        await h.run(append_audio(is_speech=False))
        frames = [bytes(tokens).decode() for tokens in submitted_results(h) if tokens]
        assert "".join(frames) == (
            '<backend>{"question":"Tokyo temperature?","answer":"29"}</backend>'
            '<backend>{"question":"Paris temperature?","answer":"18"}</backend>'
        )
        assert error_codes(await answer(h, tokyo, "again")) == ["invalid_function_call_output"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_oversized_overlapping_question_can_still_settle(cancel):
    async with venus_session(encode_audio=lambda *args: "AA==") as h:
        question = "explain " + '"' * (_MAX_QUEUED_TOKENS // 2) + " in Paris"
        first = await delegate_turn(h, question)
        second = await delegate_turn(h, "Tokyo temperature?")
        if cancel:
            events = await h.run(commands.CancelFunctionCall(call_id=first, reason="cancelled"))
        else:
            events = await answer(h, first, "0")
        assert not error_codes(events)
        assert not h.runner.tool_calls.record(first).is_pending
        assert h.runner.tool_calls.record(second).is_pending
        await h.run(append_audio(is_speech=False))
        (ids,) = [ids for ids in submitted_results(h) if ids]
        assert len(ids) <= _MAX_QUEUED_TOKENS
        frame = bytes(ids).decode()
        prefix = f"<backend>Question: {question}\nAnswer: "
        assert frame.startswith(prefix) and frame.endswith("</backend>")
        value = json.loads(frame.removeprefix(prefix).removesuffix("</backend>"))
        if cancel:
            assert json.loads(value)["reason"] == "client_cancelled"
        else:
            assert value == "0"


@pytest.mark.asyncio
@pytest.mark.parametrize(("interrupt", "city"), [(False, "Paris"), (True, "Paris"), (True, "Osaka")])
async def test_overlapping_frames_retain_the_entire_question_without_prior_context(interrupt, city):
    async with venus_session(
        encode_audio=lambda *args: "AA==", extra_body={"function_call_interrupt_policy": "keep"}
    ) as h:
        padding = "\\" * 1300
        original_question = f"explain {padding}{city}{padding} today"
        tokyo_question = f"explain {padding}Tokyo{padding} today"
        first = await delegate_turn(h, original_question)
        original = h.stage0_request_id()
        if interrupt:
            await h.run(commands.CancelInput())
        tokyo = await delegate_turn(h, tokyo_question)
        assert (h.stage0_request_id() != original) == interrupt
        for call_id, value in ((tokyo, "29"), (first, "18")):
            assert not error_codes(await answer(h, call_id, value))
            await h.run(append_audio(is_speech=False))
        assert not h.session.runtime_config["venus_function_results"]
        frames = [bytes(ids).decode() for ids in submitted_results(h) if ids]
        assert frames == [
            f'<backend>Question: {tokyo_question}\nAnswer: "29"</backend>',
            f'<backend>Question: {original_question}\nAnswer: "18"</backend>',
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("long_first", [True, False])
@pytest.mark.parametrize("retry", [True, False])
async def test_unrepresentable_overlap_closes_before_an_ambiguous_result(long_first, retry):
    async with venus_session(encode_audio=lambda *args: "AA==") as h:
        long_question = "㐀" * (_MAX_QUEUED_TOKENS // 2)
        pending, other = (long_question, "Tokyo?") if long_first else ("Paris?", long_question)
        if retry:
            original = await delegate_turn(h, other)
            assert not error_codes(await h.run(commands.CancelFunctionCall(call_id=original, reason="cancelled")))
        first = await delegate_turn(h, pending)
        sent = list(submitted_results(h))
        events = await delegate_events(h, other)
        assert error_codes(events) == ([] if retry else ["invalid_delegate"])
        assert types(events).count("duplex.function_call.suppressed") == int(retry)
        assert "response.function_call_arguments.done" not in types(events)
        assert [event.reason for event in events if event.type == "session.closed"] == ["tool_call_lifecycle"]
        assert len(h.runner.tool_calls) == 0
        assert error_codes(await answer(h, first, "0")) == ["unknown_session"]
        assert [ids for ids in submitted_results(h) if ids] == [ids for ids in sent if ids]


@pytest.mark.asyncio
async def test_refused_delegation_keeps_the_pending_answer_identifiable():
    limits = DuplexSessionRuntimeConfig(max_tool_calls_per_session=1)
    async with venus_session(runtime_config=limits, encode_audio=lambda *args: "AA==") as h:
        first = await delegate_turn(h, "Paris?")
        events = await delegate_events(h, "Tokyo?")
        assert error_codes(events) == ["resource_exhausted"]
        assert "response.function_call_arguments.done" not in types(events)
        assert "session.closed" not in types(events)
        assert not error_codes(await answer(h, first, "18"))
        await h.deliver_and_settle(listen_output(h.stage0_request_id()), stage_id=0, segment_finished=True)
        await h.run(append_audio(is_speech=False))
        assert [bytes(ids) for ids in submitted_results(h) if ids] == [
            b'<backend>{"question":"Paris?","answer":"18"}</backend>'
        ]
