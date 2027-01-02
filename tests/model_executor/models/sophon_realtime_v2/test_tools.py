# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Client tools and per-session engine options of a Sophon-Realtime v2 session."""

import asyncio

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.brain import Conversation, Piece
from vllm_omni.model_executor.models.sophon_realtime_v2.options import engine_options
from vllm_omni.model_executor.models.sophon_realtime_v2.reply import Reply, ReplyOptions, Voice
from vllm_omni.model_executor.models.sophon_realtime_v2.tools import (
    chat_tools,
    fit_arguments,
    parse_calls,
    tool_mark,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

WEATHER = {
    "type": "function",
    "name": "get_weather",
    "description": "Live weather",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
    },
}


def test_calls_are_read_in_the_thinker_format_and_as_json() -> None:
    text = (
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nMelbourne\n</parameter>\n"
        "<parameter=zip>\n3000\n</parameter>\n</function>\n</tool_call>"
        '<tool_call>{"name": "delegate", "arguments": {"request": "x"}}</tool_call>'
    )
    calls = parse_calls(text)
    assert calls == [
        {"name": "get_weather", "arguments": {"city": "Melbourne", "zip": 3000}},
        {"name": "delegate", "arguments": {"request": "x"}},
    ]
    # A zip code declared as a string stays a string.
    assert fit_arguments(calls[0]["arguments"], [WEATHER], "get_weather")["zip"] == "3000"


def test_the_speaker_never_says_a_tool_call() -> None:
    tools = chat_tools([WEATHER, {"type": "function", "name": "answer_confirmation"}])
    assert tool_mark("Sure. <tool_call>", tools) == 6
    assert tool_mark("I'll call get_weather(city='x')", tools) == 10
    assert tool_mark("answer_confirmation", tools) == 0
    assert tool_mark("[called get_weather", tools) == 0
    assert tool_mark("The weather is nice.", tools) is None
    assert tool_mark("<tool_call>", []) is None


def test_engine_options_are_clamped_and_bad_values_ignored() -> None:
    options = engine_options(
        {
            "fallback": 9,
            "vad_k": float("nan"),
            "twait": True,
            "long_hold": 0.5,
            "fill_hist": False,
            "direct_tools": ["stop_task", " ", 3],
            "unknown": 1,
        }
    )
    assert options == {
        "fallback": 4.0,
        "long_hold": 0.5,
        "fill_hist": False,
        "direct_tools": frozenset({"stop_task"}),
    }
    assert engine_options("bad", {"fallback": 1.0}) == {"fallback": 1.0}


class ToolBrain:
    """The thinker calls get_weather once, then concludes; the speaker answers from the result."""

    def __init__(self) -> None:
        self.rounds_seen: list[list[dict]] = []

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        self.rounds_seen.append(list(rounds))
        if not rounds:
            yield Piece(text="Need live data.</think>")
            yield Piece(
                text="<tool_call>\n<function=get_weather>\n<parameter=city>\nMelbourne\n</parameter>\n</function>\n</tool_call>"  # noqa: E501
            )
        else:
            yield Piece(text="It is sunny.</think>It is sunny, 24 degrees.")

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        if "called get_weather" in reasoning and not said:
            yield Piece(text="It's sunny and 24 degrees in Melbourne.")
            yield Piece(is_end=True)
        elif not said:
            yield Piece(text="I can't check live weather right now.")
            yield Piece(is_end=True)
        else:
            yield Piece(is_end=True)

    async def say(self, text, voice, language):
        yield np.zeros(240, np.float32)


def test_a_call_goes_to_the_client_and_the_answer_waits_for_its_result() -> None:
    brain = ToolBrain()
    calls = []
    texts = []

    async def call(name, arguments):
        calls.append((name, arguments))
        await asyncio.sleep(0.2)
        return "sunny, 24 degrees"

    async def run():
        released = asyncio.Event()
        released.set()

        async def nothing(*args):
            pass

        async def text(delta):
            texts.append(delta)

        reply = Reply(
            brain=brain,
            conversation=Conversation(instructions="", thinker_instructions="", tools=chat_tools([WEATHER])),
            voice=Voice(brain, "chelsie", "en", nothing),
            options=ReplyOptions(lead=0.0, quiet=0.0),
            start=nothing,
            released=released,
            text=text,
            call=call,
            split=nothing,
        )
        return await asyncio.wait_for(reply.run(), 10), reply

    result, reply = asyncio.run(run())
    assert calls == [("get_weather", {"city": "Melbourne"})]
    # The claim that it cannot look the weather up was held, and the answer came from the result.
    assert texts == ["It's sunny and 24 degrees in Melbourne."]
    assert brain.rounds_seen[1][1] == {"role": "tool", "content": "sunny, 24 degrees"}
    assert "[called get_weather" in reply.thought.text


class ConfirmBrain(ToolBrain):
    """The thinker calls answer_confirmation; the speaker would otherwise talk on about it."""

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        self.rounds_seen.append(list(rounds))
        yield Piece(text="The user agreed.</think>")
        yield Piece(
            text="<tool_call>\n<function=answer_confirmation>\n<parameter=approve>\ntrue\n</parameter>\n</function>\n</tool_call>"  # noqa: E501
        )

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        yield Piece(text="" if said else "Okay.")
        yield Piece(is_end=True)


CONFIRM = {
    "type": "function",
    "name": "answer_confirmation",
    "parameters": {
        "type": "object",
        "properties": {"approve": {"type": "boolean"}},
        "required": ["approve"],
    },
}


def run_confirmation(answer: str, silent_tools: frozenset[str] = frozenset()) -> tuple[list[str], list[str]]:
    brain = ConfirmBrain()
    texts: list[str] = []
    spoken: list[str] = []

    async def say(text, voice, language):
        spoken.append(text)
        yield np.zeros(240, np.float32)

    # The talker records what it is given to say.
    setattr(brain, "say", say)

    async def call(name, arguments):
        await asyncio.sleep(0.2)
        return answer

    async def run():
        released = asyncio.Event()
        released.set()

        async def nothing(*args):
            pass

        async def text(delta):
            texts.append(delta)

        reply = Reply(
            brain=brain,
            conversation=Conversation(instructions="", thinker_instructions="", tools=chat_tools([CONFIRM])),
            voice=Voice(brain, "chelsie", "en", nothing),
            options=ReplyOptions(
                lead=0.0,
                quiet=0.0,
                direct_tools=frozenset({"answer_confirmation"}),
                silent_tools=silent_tools,
            ),
            start=nothing,
            released=released,
            text=text,
            call=call,
            split=nothing,
        )
        await asyncio.wait_for(reply.run(), 10)

    asyncio.run(run())
    return texts, spoken


def test_nothing_more_is_said_after_a_silent_tool() -> None:
    texts, spoken = run_confirmation("the step runs", silent_tools=frozenset({"answer_confirmation"}))
    # Only the opening said while the call was out.
    assert "".join(texts) == "Okay."
    assert spoken == ["Okay."]


def test_any_tool_can_be_silent() -> None:
    brain = ToolBrain()
    texts = []

    async def call(name, arguments):
        await asyncio.sleep(0.2)
        return "handed off"

    async def run():
        released = asyncio.Event()
        released.set()

        async def nothing(*args):
            pass

        async def text(delta):
            texts.append(delta)

        reply = Reply(
            brain=brain,
            conversation=Conversation(instructions="", thinker_instructions="", tools=chat_tools([WEATHER])),
            voice=Voice(brain, "chelsie", "en", nothing),
            options=ReplyOptions(lead=0.0, quiet=0.0, silent_tools=frozenset({"get_weather"})),
            start=nothing,
            released=released,
            text=text,
            call=call,
            split=nothing,
        )
        await asyncio.wait_for(reply.run(), 10)
        return reply

    reply = asyncio.run(run())
    # get_weather is a silent tool, not a direct one: nothing is said after the call and the thinker does not go on.
    assert texts == []
    assert len(brain.rounds_seen) == 1 and reply.thought.is_silent
