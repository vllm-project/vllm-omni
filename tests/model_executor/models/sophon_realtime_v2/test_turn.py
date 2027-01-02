# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Turn-taking of Sophon-Realtime v2: release, fallback, barge-in and merge, and the side gate for backchannels and side
talk."""

import numpy as np
import pytest

from vllm_omni.model_executor.models.sophon_realtime_v2.turn import (
    SAMPLE_RATE_HZ,
    TurnConfig,
    TurnPolicy,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

FRAME = 320


class Clock:
    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def voice(seconds: float, amplitude: float = 0.1) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE_HZ)
    t = np.arange(n) / SAMPLE_RATE_HZ
    return (amplitude * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def quiet(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE_HZ), np.float32)


def run(policy: TurnPolicy, clock: Clock, x: np.ndarray) -> list[tuple]:
    actions = []
    for i in range(0, len(x), FRAME):
        clock.now += 0.02
        actions += policy.feed(x[i : i + FRAME])
    return actions


def kinds(actions: list[tuple]) -> list[str]:
    return [action[0] for action in actions]


def first(actions: list[tuple], kind: str) -> tuple:
    return next(action for action in actions if action[0] == kind)


def playing_reply(config: TurnConfig) -> tuple[TurnPolicy, Clock, dict]:
    """A session where the assistant answered once and its reply is playing, having said something."""
    clock = Clock(100.0)
    policy = TurnPolicy(config, clock=clock)
    actions = run(policy, clock, np.concatenate([quiet(0.3), voice(1.0), quiet(0.25)]))
    record = first(actions, "start")[1]
    actions = policy.answer(0.95, 0.0, 0.8, policy.gen)
    assert ("release", record, "model") in actions
    record["said"] = "The weather in Melbourne today is sunny and"
    # Well past merge_t: a barge-in is not a premature reply.
    clock.now += 3.0
    return policy, clock, record


def test_a_pause_prepares_a_reply_and_the_turn_question_releases_it() -> None:
    clock = Clock(10.0)
    policy = TurnPolicy(TurnConfig(), clock=clock)
    actions = run(policy, clock, np.concatenate([quiet(0.3), voice(1.0), quiet(0.25)]))
    assert kinds(actions)[:1] == ["speech_started"]
    record = first(actions, "start")[1]
    assert not record["released"]
    ask = first(actions, "ask")
    assert ask[1] == 0.8 and ask[2] == policy.gen
    # Not sure enough at this checkpoint: nothing happens.
    assert policy.answer(0.5, 0.0, ask[1], ask[2]) == []
    actions = run(policy, clock, quiet(0.15))
    ask = first(actions, "ask")
    actions = policy.answer(0.75, 0.0, ask[1], ask[2])
    assert actions == [("release", record, "model")]
    assert record["released"] and record["why_rel"] == "model" and record["frames"]


def test_silence_releases_the_reply_whatever_the_model_says() -> None:
    clock = Clock(10.0)
    policy = TurnPolicy(TurnConfig(), clock=clock)
    actions = run(policy, clock, np.concatenate([quiet(0.3), voice(1.0), quiet(1.5)]))
    for action in [a for a in actions if a[0] == "ask"]:
        actions += policy.answer(0.01, 0.0, action[1], action[2])
    actions += run(policy, clock, quiet(0.1))
    released = [a for a in actions if a[0] == "release"]
    assert len(released) == 1 and released[0][2] == "fallback"


def test_voice_after_a_pause_withdraws_the_unreleased_reply() -> None:
    clock = Clock(10.0)
    policy = TurnPolicy(TurnConfig(), clock=clock)
    actions = run(policy, clock, np.concatenate([quiet(0.3), voice(1.0), quiet(0.1)]))
    record = first(actions, "start")[1]
    actions = run(policy, clock, voice(0.2))
    assert ("stop", record, "resumed") in actions


def test_a_short_sound_over_a_reply_does_not_stop_it() -> None:
    policy, clock, record = playing_reply(TurnConfig())
    actions = run(policy, clock, np.concatenate([voice(0.3), quiet(2.0)]))
    assert ("stop", record, "barge_in") not in actions
    assert first(actions, "drop_short")[1] == "fallback"
    assert policy.reply is record


def test_speech_over_a_reply_stops_it_once_it_lasts_barge_ms() -> None:
    policy, clock, record = playing_reply(TurnConfig())
    actions = run(policy, clock, voice(0.6))
    assert kinds(actions).index("speech_started") < actions.index(("stop", record, "barge_in"))
    assert not record.get("merged")


def test_speech_right_after_the_turn_was_taken_merges_into_the_utterance() -> None:
    clock = Clock(10.0)
    policy = TurnPolicy(TurnConfig(), clock=clock)
    actions = run(policy, clock, np.concatenate([quiet(0.3), voice(1.0), quiet(0.25)]))
    record = first(actions, "start")[1]
    policy.answer(0.95, 0.0, 0.8, policy.gen)
    heard = len(record["frames"])
    actions = run(policy, clock, voice(0.6))
    assert ("stop", record, "barge_in") in actions and record["merged"]
    assert len(policy.frames()) > heard


def test_off_by_default_a_backchannel_stops_the_reply() -> None:
    policy, clock, record = playing_reply(TurnConfig())
    actions = run(policy, clock, voice(0.6))
    assert "ask_side" not in kinds(actions) and ("stop", record, "barge_in") in actions


def test_a_backchannel_over_a_reply_resumes_it() -> None:
    policy, clock, record = playing_reply(TurnConfig(side_gate=True))
    actions = run(policy, clock, voice(0.6))
    ask = first(actions, "ask_side")
    assert ask[3] == record["said"]
    # The barge-in waits for the side question.
    assert ("stop", record, "barge_in") not in actions
    # Not side talk: the barge-in goes ahead.
    actions = policy.answer_side(0.1, 0.05, ask[1])
    assert ("stop", record, "barge_in") in actions and policy.cut is not None
    ask = first(run(policy, clock, quiet(0.25)), "ask")
    # The check says: a backchannel.
    actions = policy.answer(0.1, 0.8, ask[1], ask[2], ps=0.05)
    resumed = first(actions, "resume")
    assert resumed[1]["resume_said"] == record["said"] and resumed[2]["r"] is record
    assert policy.reply is resumed[1] and not policy.in_utt


def test_side_talk_over_a_reply_does_not_stop_it() -> None:
    policy, clock, record = playing_reply(TurnConfig(side_gate=True))
    ask = first(run(policy, clock, voice(0.6)), "ask_side")
    actions = policy.answer_side(0.05, 0.9, ask[1])
    assert actions == [] and policy.reply is record and policy.side_why == "side_early"
    # It goes on, then silence: the fallback drops it, and the reply never stopped.
    actions = run(policy, clock, np.concatenate([voice(0.8), quiet(2.0)]))
    assert ("stop", record, "barge_in") not in actions
    assert "release" not in kinds(actions) and policy.reply is record


@pytest.mark.parametrize(
    "ps, answered_before, is_dropped",
    [(0.95, True, True), (0.7, True, False), (0.95, False, False)],
)
def test_idle_side_talk_needs_high_confidence_and_an_earlier_turn(
    ps: float, answered_before: bool, is_dropped: bool
) -> None:
    clock = Clock(50.0)
    policy = TurnPolicy(TurnConfig(side_gate=True), clock=clock)
    ask = first(
        run(policy, clock, np.concatenate([quiet(0.3), voice(1.0), quiet(0.25)])),
        "ask",
    )
    actions = policy.answer(0.02, 0.0, ask[1], ask[2], ps=ps, answered_before=answered_before)
    assert ("drop_short" in kinds(actions)) == is_dropped
    assert "release" not in kinds(actions)


def test_the_fallback_drops_side_talk_without_resuming_when_resume_is_off() -> None:
    policy, clock, record = playing_reply(TurnConfig(side_gate=True, side_resume=False))
    ask = first(run(policy, clock, voice(0.6)), "ask_side")
    # Side talk: marked, and the reply keeps playing.
    assert policy.answer_side(0.05, 0.9, ask[1]) == [] and policy.side_utt
    actions = run(policy, clock, quiet(2.0))
    assert first(actions, "drop_short")[1] == "side_gate"
    assert not {"resume", "release", "stop"} & set(kinds(actions))


def test_without_side_idle_nothing_is_dropped_when_no_reply_plays() -> None:
    clock = Clock(50.0)
    policy = TurnPolicy(TurnConfig(side_gate=True, side_idle=False), clock=clock)
    ask = first(
        run(policy, clock, np.concatenate([quiet(0.3), voice(1.0), quiet(0.25)])),
        "ask",
    )
    actions = policy.answer(0.02, 0.0, ask[1], ask[2], ps=0.99, answered_before=True)
    assert "drop_short" not in kinds(actions) and not policy.side_utt
