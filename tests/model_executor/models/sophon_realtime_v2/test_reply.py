# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A Sophon-Realtime v2 reply thinks while it speaks: clauses, held conclusions, fillers, the thought budget, and what
the talker is given."""

import asyncio

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.brain import Conversation, Piece
from vllm_omni.model_executor.models.sophon_realtime_v2.reply import (
    BUDGET_CLOSE,
    Reply,
    ReplyOptions,
    Thought,
    Voice,
    clause_end,
    filler_key,
    is_conclusion,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class FakeBrain:
    """The thought comes in pieces with a delay; the speaker's next words depend on what was said and whether the
    thought is complete."""

    def __init__(
        self,
        thought: list[str],
        script,
        think_delay: float = 0.01,
        write_delay: float = 0.1,
    ) -> None:
        self.thought = thought
        self.write_delay = write_delay
        self.script = script
        self.think_delay = think_delay
        self.said_texts: list[str] = []
        self.closed_with: str | None = None

    async def think(self, conversation, max_tokens):
        for piece in self.thought:
            await asyncio.sleep(self.think_delay)
            yield Piece(text=piece)

    async def close_thought(self, conversation, thought):
        self.closed_with = thought
        return "42"

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(self.write_delay)
        text, is_end = self.script(reasoning, said)
        for character in text:
            yield Piece(text=character)
        yield Piece(is_end=is_end)

    async def say(self, text, voice, language):
        self.said_texts.append(text)
        yield np.zeros(240, np.float32)


def options() -> ReplyOptions:
    return ReplyOptions(lead=0.0, hold_max=1.0, end_max=1.0, quiet=0.0)


async def run_reply(brain: FakeBrain, said: str = ""):
    sent: list[np.ndarray] = []
    texts: list[str] = []

    async def audio(samples: np.ndarray) -> None:
        sent.append(samples)

    async def start() -> None:
        pass

    async def text(delta: str) -> None:
        texts.append(delta)

    released = asyncio.Event()
    released.set()
    voice = Voice(brain, "chelsie", "en", audio)
    reply = Reply(
        brain=brain,
        conversation=Conversation(instructions="", thinker_instructions=""),
        voice=voice,
        options=options(),
        start=start,
        released=released,
        text=text,
        said=said,
    )
    result = await asyncio.wait_for(reply.run(), 10)
    return result, texts, sent, reply


def test_a_clause_ends_at_a_mark_after_enough_words() -> None:
    assert clause_end("Hi, there", 6) is None
    assert clause_end("Well, this is a fine day, isn't it", 6).end() == 25
    assert clause_end("Well, this", 0).end() == 5
    # A decimal point is not a clause end.
    assert clause_end("It is 81.8 percent of all of it. Yes", 6).end() == 32
    assert clause_end("今天天气很好，我们出去走走吧。", 3).end() == 7


@pytest.mark.parametrize(
    "text, held",
    [
        ("So the answer is B.", True),
        ("Yes, it does.", True),
        ("There are 3 apples.", True),
        ("Let me think about the apples.", False),
        ("答案是乙。", True),
    ],
)
def test_conclusions_are_recognized(text: str, held: bool) -> None:
    assert is_conclusion(text) == held


def test_the_speaker_sees_the_thought_marked_unfinished_until_it_is_complete() -> None:
    thought = Thought(text="Compare the two.")
    assert thought.block() == "[think-level: 1]\nCompare the two. …"
    thought.is_done = True
    assert thought.block() == "[think-level: 1]\nCompare the two."
    assert Thought().block() == "[think-level: 1]"


def test_a_reply_is_written_clause_by_clause_and_said_in_order() -> None:
    clauses = ["Canberra is the capital of Australia,", " chosen as a compromise.", ""]

    def script(reasoning, said):
        index = sum(said.count(c) for c in clauses[:2] if c and c in said)
        return clauses[index], index == 1

    brain = FakeBrain(["The capital ", "is Canberra.", "</think>"], script)
    result, texts, sent, _ = asyncio.run(run_reply(brain))
    assert texts == clauses[:2]
    assert result.said == "".join(clauses[:2])
    # The first clause is said at once, the rest by the sentence.
    assert brain.said_texts == [clauses[0], clauses[1].strip()]
    assert len(sent) == 2 and result.is_started


def test_a_conclusion_waits_for_the_thought_behind_a_filler() -> None:
    seen: list[str] = []

    def script(reasoning, said):
        seen.append(reasoning)
        if not said:
            return "So the answer is 391.", True
        elif said == " Let me":
            return " work it out first.", False
        else:
            return "", True

    brain = FakeBrain(["23 times 17 ", "is 391.", "</think>"], script, think_delay=0.3)
    result, texts, _, _ = asyncio.run(run_reply(brain))
    # The conclusion came before the thought was complete: a filler is said in its place.
    assert texts[0] == " Let me work it out first."
    assert result.fillers == [" Let me work it out first."]
    # It was written before the thought had arrived.
    assert seen[0] == "[think-level: 1]"


def test_the_thought_out_of_budget_commits_to_an_answer() -> None:
    def script(reasoning, said):
        return ("Done.", True) if not said else ("", True)

    brain = FakeBrain(["thinking ", "and thinking"], script)
    result, _, _, reply = asyncio.run(run_reply(brain))
    assert brain.closed_with == "thinking and thinking" + BUDGET_CLOSE
    assert reply.thought.is_cut and reply.thought.text.endswith(BUDGET_CLOSE + " 42")


def test_a_resumed_reply_goes_on_from_what_was_said() -> None:
    def script(reasoning, said):
        assert said.startswith("The weather today is")
        return " sunny and warm.", True

    brain = FakeBrain(["</think>"], script)
    result, texts, _, _ = asyncio.run(run_reply(brain, said="The weather today is"))
    assert texts == [" sunny and warm."]
    assert result.said == "The weather today is sunny and warm."


def test_fill_once_holds_quietly_instead_of_a_lead_in_already_heard() -> None:
    def script(reasoning, said):
        if not said:
            return "So the answer is 391.", True
        elif said == " Let me":
            return " work it out first.", False
        else:
            return "", True

    async def run():
        brain = FakeBrain(["23 times 17 ", "is 391.", "</think>"], script, think_delay=0.3)
        texts: list[str] = []

        async def nothing(*args) -> None:
            pass

        async def text(delta: str) -> None:
            texts.append(delta)

        released = asyncio.Event()
        released.set()
        heard = {filler_key(" Let me work it out first.")}
        reply = Reply(
            brain=brain,
            conversation=Conversation(instructions="", thinker_instructions=""),
            voice=Voice(brain, "chelsie", "en", nothing),
            options=ReplyOptions(lead=0.0, hold_max=2.0, end_max=1.0, quiet=0.0, fill_once=True),
            start=nothing,
            released=released,
            text=text,
            fillers_heard=heard,
        )
        result = await asyncio.wait_for(reply.run(), 10)
        return result, texts

    result, texts = asyncio.run(run())
    # The session has heard that lead-in: the reply waits for the thought and says the answer.
    assert result.fillers == []
    assert texts == ["So the answer is 391."]
