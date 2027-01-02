# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""What makes a Sophon-Realtime v2 reply act sooner: a call sent once its parameters are written, a decided call taking the turn, and a speaker that does not read out calls."""

import asyncio

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.brain import Conversation, Piece
from vllm_omni.model_executor.models.sophon_realtime_v2.reply import Reply, ReplyOptions, Voice
from vllm_omni.model_executor.models.sophon_realtime_v2.tools import (
    chat_tools,
    finished_call,
    spoken_instructions,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CONFIRM = {
    "type": "function",
    "name": "answer_confirmation",
    "parameters": {
        "type": "object",
        "properties": {"approve": {"type": "boolean"}},
    },
}
TASK = {
    "type": "function",
    "name": "computer_task",
    "parameters": {
        "type": "object",
        "properties": {"instruction": {"type": "string"}},
    },
}


def test_a_call_is_finished_once_every_declared_parameter_is_written() -> None:
    tools = chat_tools([CONFIRM])
    opened = "<tool_call>\n<function=answer_confirmation>\n<parameter=approve>\ntrue"
    assert finished_call(opened, tools) is None
    written = opened + "\n</parameter>"
    finished = finished_call(written, tools)
    assert finished == written + "\n</function>\n</tool_call>"
    assert finished_call(written + "\n</function>", tools).endswith("</tool_call>")
    # A closed call, an undeclared tool or no call at all is left to the full text.
    assert finished_call(finished, tools) is None
    assert finished_call(written.replace("answer_confirmation", "other"), tools) is None
    assert finished_call("The user agreed.", tools) is None


def test_the_speaker_does_not_read_the_sentences_that_name_a_tool() -> None:
    instructions = (
        "你是语音助手。用户要你做事时，调用 computer_task，把要做的事写进 instruction；"
        "开口只用两三个词回应。用户同意就调用 answer_confirmation 并设 approve=true。"
        "Be brief. Call stop_task when asked to stop. Give clear instructions."
    )
    tools = chat_tools([CONFIRM, TASK, {"type": "function", "name": "stop_task"}])
    assert spoken_instructions(instructions, tools) == (
        "你是语音助手。开口只用两三个词回应。Be brief. Give clear instructions."
    )
    assert spoken_instructions(instructions, []) == instructions


class FastBrain:
    """The thinker writes a call it never closes; the speaker would read the call out first."""

    def __init__(self) -> None:
        self.speaker_instructions: list[str] = []
        self.thinking: list[bool] = []

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        self.thinking.append(thinking)
        if not rounds:
            yield Piece(text="<tool_call>\n<function=answer_confirmation>\n")
            yield Piece(text="<parameter=approve>\ntrue\n</parameter>")
            # The closing tags would come only after this.
            await asyncio.sleep(30)
            yield Piece(text="\n</function>\n</tool_call>")
        else:
            yield Piece(text="</think>")

    async def write(self, conversation, reasoning, said, max_tokens):
        self.speaker_instructions.append(conversation.instructions)
        await asyncio.sleep(0.01)
        if not said:
            yield Piece(text="answer_confirmation(approve=true)")
        elif said.strip() in ("Let me", ""):
            yield Piece(text=" submit it.")
        yield Piece(is_end=True)

    async def say(self, text, voice, language):
        yield np.zeros(240, np.float32)


def test_a_decided_call_takes_the_turn_and_goes_out_before_its_closing_tags() -> None:
    brain = FastBrain()
    calls = []
    texts = []
    turns = []

    async def run():
        released = asyncio.Event()

        async def take_turn(is_command):
            turns.append("call")
            released.set()

        async def call(name, arguments):
            calls.append((name, arguments))
            return "submitted"

        async def nothing(*args):
            pass

        async def text(delta):
            texts.append(delta)

        reply = Reply(
            brain=brain,
            conversation=Conversation(
                instructions="Speak briefly. Call answer_confirmation when the user agrees.",
                thinker_instructions="",
                tools=chat_tools([CONFIRM]),
            ),
            voice=Voice(brain, "chelsie", "en", nothing),
            options=ReplyOptions(lead=0.0, quiet=0.0, silent_tools=frozenset({"answer_confirmation"})),
            start=nothing,
            released=released,
            text=text,
            call=call,
            split=nothing,
            take_turn=take_turn,
        )
        return await asyncio.wait_for(reply.run(), 5)

    asyncio.run(run())
    assert turns == ["call"]
    assert calls == [("answer_confirmation", {"approve": True})]
    # Tool rounds do not think first, and the speaker never saw the tool's name.
    assert brain.thinking == [False]
    assert all("answer_confirmation" not in seen for seen in brain.speaker_instructions)
    # The call the speaker wrote was not said.
    assert not any("approve" in delta for delta in texts)


class TalkativeBrain(FastBrain):
    """Without a thought the thinker only answers in words; with one it calls."""

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        self.thinking.append(thinking)
        if rounds:
            yield Piece(text="</think>")
        elif thinking:
            yield Piece(text="The user wants it stopped.</think>")
            yield Piece(text="<tool_call>\n<function=stop_task>\n</function>\n")
            yield Piece(text="</tool_call>")
        else:
            yield Piece(text="Stopped.")


def test_a_tool_round_that_only_answers_in_words_is_asked_again_with_a_thought() -> None:
    brain = TalkativeBrain()
    calls = []

    async def run():
        released = asyncio.Event()
        released.set()

        async def call(name, arguments):
            calls.append((name, arguments))
            return "stopped"

        async def nothing(*args):
            pass

        reply = Reply(
            brain=brain,
            conversation=Conversation(
                instructions="Call stop_task when the user asks to stop.",
                thinker_instructions="",
                tools=chat_tools([{"type": "function", "name": "stop_task"}]),
            ),
            voice=Voice(brain, "chelsie", "en", nothing),
            options=ReplyOptions(lead=0.0, quiet=0.0, silent_tools=frozenset({"stop_task"})),
            start=nothing,
            released=released,
            text=nothing,
            call=call,
            split=nothing,
        )
        return await asyncio.wait_for(reply.run(), 5)

    asyncio.run(run())
    # The round without a thought called nothing, so it was asked again with one, once.
    assert brain.thinking == [False, True]
    assert calls == [("stop_task", {})]


class TwoCallBrain(FastBrain):
    """The thinker writes two calls in one round: it stops the task, then starts another."""

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        self.thinking.append(thinking)
        if not rounds:
            yield Piece(text="<tool_call>\n<function=stop_task>\n</function>\n")
            yield Piece(text="</tool_call>\n<tool_call>\n<function=computer_task>\n")
            yield Piece(text="<parameter=instruction>\nSearch for vLLM\n</parameter>")
            yield Piece(text="\n</function>\n</tool_call>")
        else:
            yield Piece(text="</think>")


def test_both_calls_of_one_round_go_out_in_order() -> None:
    brain = TwoCallBrain()
    order: list[tuple] = []

    async def run():
        released = asyncio.Event()
        released.set()

        async def call(name, arguments):
            order.append(("call", name, arguments))
            await asyncio.sleep(0.05)
            return "ok"

        async def hold_call():
            order.append(("hold",))

        async def nothing(*args):
            pass

        reply = Reply(
            brain=brain,
            conversation=Conversation(
                instructions="Use the tools.",
                thinker_instructions="",
                tools=chat_tools([TASK, {"type": "function", "name": "stop_task"}]),
            ),
            voice=Voice(brain, "chelsie", "en", nothing),
            options=ReplyOptions(
                lead=0.0,
                quiet=0.0,
                silent_tools=frozenset({"stop_task", "computer_task"}),
            ),
            start=nothing,
            released=released,
            text=nothing,
            call=call,
            split=nothing,
            hold_call=hold_call,
        )
        return await asyncio.wait_for(reply.run(), 5)

    asyncio.run(run())
    # A silent tool no longer ends the round at its first call, and each call waits for a possible barge-in first.
    assert order == [
        ("hold",),
        ("call", "stop_task", {}),
        ("hold",),
        ("call", "computer_task", {"instruction": "Search for vLLM"}),
    ]
    assert brain.thinking == [False]


class ConsideringBrain(FastBrain):
    """The thought writes out a whole call while it weighs it, then decides against it."""

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        self.thinking.append(thinking)
        yield Piece(text="They may want me to stop. That would be ")
        yield Piece(text="<tool_call>\n<function=stop_task>\n</function>\n</tool_call>")
        await asyncio.sleep(0.2)
        yield Piece(text=" but they only asked how it is going.</think>")
        yield Piece(text="No call is needed.")

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.01)
        if not said:
            yield Piece(text="It is going well.")
        yield Piece(is_end=True)


def test_a_call_the_thought_only_considers_is_not_made() -> None:
    brain = ConsideringBrain()
    calls = []

    async def run():
        released = asyncio.Event()
        released.set()

        async def call(name, arguments):
            calls.append((name, arguments))
            return "ok"

        async def nothing(*args):
            pass

        reply = Reply(
            brain=brain,
            conversation=Conversation(
                instructions="Use the tools.",
                thinker_instructions="",
                tools=chat_tools([TASK, {"type": "function", "name": "stop_task"}]),
            ),
            voice=Voice(brain, "chelsie", "en", nothing),
            options=ReplyOptions(lead=0.0, quiet=0.0, tool_thinking=True),
            start=nothing,
            released=released,
            text=nothing,
            call=call,
            split=nothing,
        )
        return await asyncio.wait_for(reply.run(), 5)

    asyncio.run(run())
    assert brain.thinking == [True]
    assert calls == []
