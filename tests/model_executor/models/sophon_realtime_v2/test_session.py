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
    assert brain.questions[0] == ("en", "", 1)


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


def test_a_short_sound_does_not_stop_a_say() -> None:
    brain = FakeBrain("Hello.", said_seconds=2.0)

    async def run():
        events: list[dict] = []
        session = make_session(brain, events)
        await session.say("Submit the form now? Please confirm or cancel.")
        await stream(session, np.concatenate([quiet(0.5), voice(0.15), quiet(2.5)]))
        await session.close()
        return events

    events = asyncio.run(run())
    # A cough is shorter than barge_ms: the say goes on.
    assert of(events, "response.done")[0]["response"]["status"] == "completed"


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
