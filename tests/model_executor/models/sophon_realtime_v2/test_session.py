# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A Sophon-Realtime v2 session: the model takes the turn and the reply's events go out in order; speech over a
reply stops it; the history keeps what was said."""

import asyncio
from typing import Any

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.brain import Piece
from vllm_omni.model_executor.models.sophon_realtime_v2.options import SophonV2Options
from vllm_omni.model_executor.models.sophon_realtime_v2.prompts import SophonV2Prompts
from vllm_omni.model_executor.models.sophon_realtime_v2.session import (
    SophonV2Session,
    question_language,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

FRAME_SAMPLES = 320


class FakeBrain:
    def __init__(self, reply: str, said_seconds: float = 0.0) -> None:
        self.reply = reply
        self.said_seconds = said_seconds
        self.questions: list[tuple[str, str, int]] = []
        self.conversations: list[Any] = []

    async def turn_probabilities(self, samples, language, assistant_said, version):
        self.questions.append((language, assistant_said, version))
        return [0.95, 0.03, 0.01, 0.01]

    async def think(self, conversation, max_tokens):
        self.conversations.append(conversation)
        yield Piece(text="Easy.</think>")

    async def close_thought(self, conversation, thought):
        return ""

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        yield Piece(text=self.reply[len(said) :])
        yield Piece(is_end=True)

    async def say(self, text, voice, language):
        for _ in range(max(1, int(self.said_seconds / 0.1))):
            await asyncio.sleep(0.1 if self.said_seconds else 0)
            yield np.full(2400, 0.1, np.float32)


def voice(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.1 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def quiet(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * 16000), np.float32)


async def stream(session: SophonV2Session, samples: np.ndarray) -> None:
    """20 ms frames in real time, as a client sends them."""
    for index in range(0, len(samples), FRAME_SAMPLES):
        await session.hear(samples[index : index + FRAME_SAMPLES])
        await asyncio.sleep(0.02)


def of(events: list[dict], kind: str) -> list[dict]:
    return [event for event in events if event["type"] == kind]


def make_session(brain, events: list | None = None, instructions: str | None = None) -> SophonV2Session:
    async def send(event) -> None:
        if events is not None:
            events.append(event)

    session = SophonV2Session(brain, SophonV2Options(), SophonV2Prompts(), send)
    session.configure(instructions=instructions)
    return session


async def converse(brain: FakeBrain, audio: list[np.ndarray]) -> tuple[list, SophonV2Session]:
    events: list[dict] = []
    session = make_session(brain, events, "You are Ada.")
    for samples in audio:
        await stream(session, samples)
    await asyncio.sleep(0.3)
    await session.close()
    return events, session


def test_the_model_takes_the_turn_and_the_reply_goes_out_in_order() -> None:
    brain = FakeBrain("Hello there, nice to meet you.")
    events, session = asyncio.run(converse(brain, [quiet(0.3), voice(1.0), quiet(0.8)]))
    kinds = [event["type"] for event in events]
    assert kinds[0] == "input_audio_buffer.speech_started"
    started = kinds.index("response.created")
    assert kinds.index("response.output_text.delta") > started
    assert kinds.index("response.output_audio.delta") > started
    finished = of(events, "response.done")
    assert len(finished) == 1 and finished[0]["response"]["status"] == "completed"
    text = of(events, "response.output_text.done")[0]["text"]
    assert text == "Hello there, nice to meet you."
    assert [exchange.assistant for exchange in session.history] == [text]
    # The session's instructions are the speaker's.
    assert brain.conversations[0].instructions.startswith("You are Ada.")
    # The turn question is asked in Chinese by default, whatever the conversation's language.
    assert brain.questions[0] == ("zh", "", 1)


def test_speech_over_a_playing_reply_stops_it() -> None:
    brain = FakeBrain("Let me tell you a long story about the sea.", said_seconds=6.0)
    events, session = asyncio.run(converse(brain, [quiet(0.3), voice(1.0), quiet(3.0), voice(0.8), quiet(0.2)]))
    finished = of(events, "response.done")[0]["response"]
    assert finished["status"] == "cancelled" and finished["status_details"]["reason"] == "barge_in"
    assert len(of(events, "input_audio_buffer.speech_started")) == 2
    # What was said before the stop stays in the history.
    assert session.history[0].assistant == "Let me tell you a long story about the sea."


def test_the_turn_question_follows_the_conversation_language() -> None:
    assert question_language("en", "") == "en"
    assert question_language("en", "今天天气不错。") == "zh"
    assert question_language("zh", "Sure, here it is.") == "en"
    assert question_language("ja", "") == "en"
    assert question_language("en", "Sure, here it is.", "zh") == "zh"
    assert question_language("zh", "今天天气不错。", "en") == "en"


def test_prompts_give_the_thinker_the_character_and_the_reference_facts() -> None:
    prompts = SophonV2Prompts(speaker="Default.", speaker_extra="Rules.", about="Facts.")
    assert prompts.speaker_with("") == "Default.\n\nRules."
    assert prompts.speaker_with("You are Ada.") == "You are Ada.\n\nRules."
    assert prompts.thinker_with("") == "Facts."
    thinker = prompts.thinker_with("You are Ada.")
    assert thinker.startswith("You are Ada.\n\nReference facts") and thinker.endswith("Facts.")


def test_an_instructions_update_reaches_the_next_reply() -> None:
    brain = FakeBrain("Done.")

    async def run():
        session = make_session(brain, instructions="You are Ada.")
        session.configure(instructions="You are Ada.\nThe executor clicked Submit.")
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        await asyncio.sleep(0.3)
        await session.close()

    asyncio.run(run())
    assert "The executor clicked Submit." in brain.conversations[0].instructions


def test_a_given_text_is_said_verbatim_and_the_user_stops_it() -> None:
    brain = FakeBrain("Hello.", said_seconds=3.0)

    async def run():
        events: list[dict] = []
        session = make_session(brain, events)
        await session.say("Submit the form now? Please confirm or cancel.")
        await stream(session, quiet(0.5))
        await stream(session, voice(0.8))
        await asyncio.sleep(0.2)
        await session.close()
        return events

    events = asyncio.run(run())
    deltas = [event["delta"] for event in of(events, "response.output_text.delta")]
    assert deltas[0] == "Submit the form now? Please confirm or cancel."
    # The user's voice stopped it.
    assert of(events, "response.done")[0]["response"]["status"] == "cancelled"


def test_a_short_sound_does_not_stop_a_say_and_its_reply_waits_for_it() -> None:
    brain = FakeBrain("Hello.", said_seconds=0.6)
    text = "Submit the form now? Please confirm or cancel."

    async def run():
        events: list[dict] = []
        session = make_session(brain, events)
        await session.say(text)
        await stream(session, np.concatenate([quiet(0.3), voice(0.15), quiet(2.5)]))
        await session.close()
        return events

    events = asyncio.run(run())
    ends = [event["response"] for event in of(events, "response.done")]
    # A cough is shorter than barge_ms: the say goes on to its end.
    assert ends[0]["status"] == "completed"
    assert of(events, "response.output_text.done")[0]["text"] == text
    # The turn the cough took is answered only after it: two responses are never open at once.
    open_now = 0
    for event in events:
        if event["type"] == "response.created":
            open_now += 1
            assert open_now == 1
        elif event["type"] == "response.done":
            open_now -= 1
    assert len(ends) == 2 and of(events, "response.output_text.done")[1]["text"] == "Hello."


def test_a_cleared_input_buffer_drops_the_audio_whose_turn_was_not_taken() -> None:
    brain = FakeBrain("Hello there.")

    async def run():
        events: list[dict] = []
        session = make_session(brain, events, "You are Ada.")
        # Append, clear, append: the first utterance and a partial frame are dropped before the turn is taken.
        # The cleared audio is louder, so the reply's audio shows whether any of it got through.
        await stream(session, np.concatenate([quiet(0.3), 3 * voice(0.4)]))
        await session.hear(3 * voice(0.005))
        await session.clear()
        assert len(session.pending) == 0
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        await asyncio.sleep(0.3)
        await session.close()
        return events

    events = asyncio.run(run())
    assert len(of(events, "response.done")) == 1
    # The reply heard only the audio sent after the clear.
    heard = brain.conversations[0].user
    assert 1.0 <= len(heard) / 16000 < 1.7
    assert np.abs(heard).max() < 0.2


def test_a_clear_after_the_last_append_leaves_no_turn() -> None:
    brain = FakeBrain("Hello there.")

    async def run():
        events: list[dict] = []
        session = make_session(brain, events)
        await stream(session, np.concatenate([quiet(0.3), voice(1.0)]))
        await session.clear()
        await stream(session, quiet(2.5))
        await session.close()
        return events

    events = asyncio.run(run())
    assert of(events, "response.created") == []
    assert brain.conversations == []


WEATHER = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


class ToolBrain(FakeBrain):
    """The thinker calls get_weather before anything is said, and answers from its result."""

    def __init__(self) -> None:
        super().__init__("It's sunny in Melbourne.")

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        if not rounds:
            yield Piece(text="Need live data.</think>")
            yield Piece(
                text="<tool_call>\n<function=get_weather>\n<parameter=city>\nMelbourne\n</parameter>\n</function>\n</tool_call>"
            )
        else:
            yield Piece(text="It is sunny.</think>It is sunny.")

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        if "called get_weather" in reasoning and "sunny" not in said:
            yield Piece(text="It's sunny in Melbourne.")
        yield Piece(is_end=True)


async def until(events: list[dict], kind: str, count: int = 1, seconds: float = 5.0) -> list[dict]:
    async def wait() -> None:
        while len(of(events, kind)) < count:
            await asyncio.sleep(0.02)

    await asyncio.wait_for(wait(), seconds)
    return of(events, kind)


def test_a_call_closes_its_response_before_the_client_answers_it() -> None:
    async def run():
        events: list[dict] = []
        session = make_session(ToolBrain(), events)
        session.configure(tools=[WEATHER])
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        # A client that waits for response.done before it submits the result.
        call = (await until(events, "response.function_call_arguments.done"))[0]
        first = (await until(events, "response.done"))[0]["response"]
        await session.answer_call(call["call_id"], "sunny, 24 degrees")
        done = await until(events, "response.done", 2)
        await session.close()
        return events, call, first, done[1]["response"]

    events, call, first, answer = asyncio.run(run())
    assert first["id"] == call["response_id"] and first["status_details"]["reason"] == "function_call"
    # The answer is a new response.
    assert answer["id"] != first["id"] and answer["status"] == "completed"
    assert [event["response"]["id"] for event in of(events, "response.created")] == [first["id"], answer["id"]]


class BrokenTalker(FakeBrain):
    """The talker fails before the first audio of the reply's first clause, which is long enough to be waited for."""

    def __init__(self) -> None:
        super().__init__("Certainly I can tell you that story. It is about the sea and the ships that sail on it.")
        self.said = 0

    async def say(self, text, voice, language):
        self.said += 1
        raise RuntimeError("the talker failed")
        yield np.zeros(0, np.float32)


def test_a_failing_talker_ends_the_reply_as_failed() -> None:
    async def run():
        events: list[dict] = []
        session = make_session(BrokenTalker(), events)
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        done = await until(events, "response.done")
        await session.close()
        return done

    done = asyncio.run(run())
    # No external cancel was needed: the reply ended by itself, once.
    assert len(done) == 1 and done[0]["response"]["status"] == "failed"


def test_response_cancel_stops_only_the_response_it_names() -> None:
    async def run():
        events: list[dict] = []
        brain = FakeBrain("Let me tell you a long story about the sea.", said_seconds=6.0)
        session = make_session(brain, events)
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(1.0)]))
        reply_id = (await until(events, "response.created"))[0]["response"]["id"]
        # A late cancel for a response that is no longer active is refused, and the reply goes on.
        with pytest.raises(ValueError):
            await session.cancel("resp-of-an-earlier-reply")
        assert not of(events, "response.done")
        await session.cancel(reply_id)
        reply = (await until(events, "response.done"))[0]["response"]
        # A verbatim text is a response too: its id cancels it.
        await session.say("Submit the form now? Please confirm or cancel.")
        say_id = (await until(events, "response.created", 2))[1]["response"]["id"]
        await asyncio.sleep(0.2)
        await session.cancel(say_id)
        say = (await until(events, "response.done", 2))[1]["response"]
        await session.close()
        return reply_id, reply, say_id, say

    reply_id, reply, say_id, say = asyncio.run(run())
    assert reply["id"] == reply_id and reply["status"] == "cancelled"
    assert reply["status_details"]["reason"] == "client_cancelled"
    assert say["id"] == say_id and say["status"] == "cancelled"
    assert say["status_details"]["reason"] == "client_cancelled"


class CountingBrain(FakeBrain):
    def __init__(self, reply: str) -> None:
        super().__init__(reply)
        self.said = 0

    async def say(self, text, voice, language):
        self.said += 1
        yield np.full(2400, 0.1, np.float32)


def test_a_text_only_session_says_nothing() -> None:
    async def run():
        events: list[dict] = []
        brain = CountingBrain("Hello there, nice to meet you.")
        session = make_session(brain, events)
        session.configure(output_modalities=["text"])
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        await until(events, "response.done")
        await session.say("One more thing.")
        done = await until(events, "response.done", 2)
        await session.close()
        return events, brain, done

    events, brain, done = asyncio.run(run())
    assert brain.said == 0
    assert not of(events, "response.output_audio.delta") and not of(events, "response.output_audio.done")
    assert of(events, "response.output_text.done")[0]["text"] == "Hello there, nice to meet you."
    assert [event["response"]["status"] for event in done] == ["completed", "completed"]


TASK = {
    "type": "function",
    "name": "computer_task",
    "parameters": {"type": "object", "properties": {"instruction": {"type": "string"}}, "required": ["instruction"]},
}
STOP = {"type": "function", "name": "stop_task"}
TASK_CALL = "<function=computer_task>\n<parameter=instruction>\nFill in the form\n</parameter>\n</function>"
STOP_CALL = "<function=stop_task>\n</function>"


class TaskBrain(FakeBrain):
    """The turn question never finds the user finished; the thinker has its call ready at once."""

    def __init__(self, call: str) -> None:
        super().__init__("")
        self.call = call

    async def turn_probabilities(self, samples, language, assistant_said, version):
        return [0.01, 0.01, 0.01, 0.97]

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        if not rounds:
            yield Piece(text=f"<tool_call>\n{self.call}\n</tool_call>")
        else:
            yield Piece(text="</think>")

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        yield Piece(is_end=True)


def calls_while_the_user_pauses(call: str) -> tuple[int, int]:
    """The user pauses 0.4 s twice inside a sentence the turn question calls unfinished: the calls sent before the
    sentence ends, and after it."""

    async def run():
        events: list[dict] = []
        session = make_session(TaskBrain(call), events)
        session.configure(tools=[TASK, STOP])
        for _ in range(2):
            await stream(session, np.concatenate([voice(0.8), quiet(0.4)]))
        await stream(session, voice(0.8))
        before = len(of(events, "response.function_call_arguments.done"))
        await stream(session, quiet(3.0))
        after = len(of(events, "response.function_call_arguments.done"))
        await session.close()
        return before, after

    return asyncio.run(run())


def test_a_pause_inside_a_sentence_does_not_send_half_a_task() -> None:
    before, after = calls_while_the_user_pauses(TASK_CALL)
    assert before == 0
    # The whole sentence gets its call once the turn is taken.
    assert after == 1


def test_a_command_without_arguments_takes_the_turn_at_a_pause() -> None:
    before, _ = calls_while_the_user_pauses(STOP_CALL)
    assert before >= 1


def test_a_task_after_a_command_still_waits_for_the_end_of_the_turn() -> None:
    """The user pauses inside a sentence the turn question calls unfinished, and the thinker has written stop_task and
    then computer_task: the command goes out at the pause, the task only once silence has ended the turn."""

    async def run():
        events: list[dict] = []
        session = make_session(TaskBrain(f"{STOP_CALL}\n</tool_call>\n<tool_call>\n{TASK_CALL}"), events)
        session.configure(tools=[TASK, STOP])
        answered: set[str] = set()

        async def answer() -> None:
            while True:
                for event in of(events, "response.function_call_arguments.done"):
                    if event["call_id"] not in answered:
                        answered.add(event["call_id"])
                        await session.answer_call(event["call_id"], "ok")
                await asyncio.sleep(0.02)

        answering = asyncio.create_task(answer())
        await stream(session, np.concatenate([voice(0.8), quiet(0.6)]))
        at_the_pause = [event["name"] for event in of(events, "response.function_call_arguments.done")]
        await stream(session, quiet(2.0))
        at_the_end = [event["name"] for event in of(events, "response.function_call_arguments.done")]
        answering.cancel()
        await session.close()
        return at_the_pause, at_the_end

    at_the_pause, at_the_end = asyncio.run(run())
    assert at_the_pause == ["stop_task"]
    assert at_the_end == ["stop_task", "computer_task"]


class SpeakingToolBrain(FakeBrain):
    """The speaker has begun a two-clause answer when the thinker calls get_weather."""

    def __init__(self, fails: bool) -> None:
        super().__init__("")
        self.fails = fails

    async def think_with_tools(self, conversation, instructions, rounds, max_tokens, thinking=True):
        if not rounds:
            await asyncio.sleep(0.3)
            yield Piece(
                text="<tool_call>\n<function=get_weather>\n<parameter=city>\nMelbourne\n</parameter>\n</function>\n</tool_call>"
            )
        else:
            yield Piece(text="</think>")

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        if not said:
            yield Piece(text="Let me look that up for you right now. It will only take a moment.")
        yield Piece(is_end=True)

    async def say(self, text, voice, language):
        if self.fails:
            # Some audio goes out, and the talker fails while the call's response is playing out.
            yield np.full(2400, 0.1, np.float32)
            await asyncio.sleep(0.6)
            raise RuntimeError("the talker failed")
        else:
            # Three seconds of speech, sent at once: the response takes that long to play out.
            yield np.full(72000, 0.1, np.float32)


def test_a_talker_that_fails_while_a_call_is_out_ends_the_response_at_once() -> None:
    async def run():
        events: list[dict] = []
        session = make_session(SpeakingToolBrain(fails=True), events)
        session.configure(tools=[WEATHER])
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        await until(events, "response.function_call_arguments.done")
        # The client waits for response.done before it answers the call: it comes long before the tool's timeout.
        done = await until(events, "response.done", seconds=4.0)
        await asyncio.sleep(0.3)
        calls = dict(session.calls)
        done = of(events, "response.done")
        await session.close()
        return done, calls

    done, calls = asyncio.run(run())
    assert len(done) == 1 and done[0]["response"]["status"] == "failed"
    assert calls == {}


def test_a_cancel_while_a_call_closes_its_response_leaves_no_call_waiting() -> None:
    async def run():
        events: list[dict] = []
        session = make_session(SpeakingToolBrain(fails=False), events)
        session.configure(tools=[WEATHER])
        await stream(session, np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        await until(events, "response.function_call_arguments.done")
        await asyncio.sleep(0.2)
        # The response is still playing out its three seconds.
        assert not of(events, "response.done")
        await session.cancel()
        done = await until(events, "response.done", seconds=2.0)
        await asyncio.sleep(0.2)
        calls = dict(session.calls)
        await session.close()
        return done, calls

    done, calls = asyncio.run(run())
    assert len(done) == 1 and done[0]["response"]["status"] == "cancelled"
    assert calls == {}
