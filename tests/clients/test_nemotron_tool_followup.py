# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from tests.e2e.online_serving.nemotron_voicechat_realtime_duplex import _completed_tool_followup
from vllm_omni.clients.duplex import EventCollector

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _ack(call_id="call-1", output="20"):
    return {
        "type": "conversation.item.created",
        "item": {"type": "function_call_output", "call_id": call_id, "output": output},
    }


def _answer(response_id="answer", *, status="completed", text="Your random number is twenty."):
    return [
        {"type": "response.output_audio_transcript.delta", "response_id": response_id, "delta": text},
        {"type": "response.output_audio.delta", "response_id": response_id, "delta": "ABAAEA=="},
        {"type": "response.done", "response": {"id": response_id, "status": status}},
    ]


def _check(events, after_event=0):
    collector = EventCollector()
    for event in events:
        collector.add(event)
    return _completed_tool_followup(
        collector, after_event=after_event, call_id="call-1", output="20", expected_text="random number is twenty"
    )


def test_completed_answer_requires_matching_acceptance():
    assert _check([_ack(), *_answer()]) == "answer"
    assert _check(_answer()) is None
    assert _check([_ack("another-call"), *_answer()]) is None
    assert _check([_ack(output="30"), *_answer()]) is None
    assert _check([_ack(), *_answer()], after_event=1) is None


def test_pre_acceptance_answer_cannot_satisfy_followup():
    assert _check([*_answer(), _ack()]) is None


def test_first_completed_answer_owns_the_followup_when_later_answers_repeat_its_value():
    assert _check([_ack(), *_answer("tool-answer"), *_answer("later-question")]) == "tool-answer"


@pytest.mark.parametrize("status", ["incomplete", "cancelled", "failed", None])
def test_incomplete_value_response_cannot_pass_via_another_completed_response(status):
    assert _check([_ack(), *_answer(status=status), *_answer("other", text="I can generate a random number.")]) is None
    assert _check([_ack(), *_answer(status=status), *_answer("repeat")]) is None


def test_temperature_aliases_match_whole_values_in_response_order():
    collector = EventCollector()
    for event in [
        _ack(output="8"),
        *_answer("wrong", text="28 degrees."),
        *_answer("negative", text="-8 degrees."),
        *_answer("fraction", text="2.8 degrees."),
        *_answer("tens", text="Twenty eight degrees."),
        *_answer("below-zero", text="Minus eight degrees."),
        *_answer("spoken-fraction", text="Two point eight degrees."),
        *_answer("weather", text="8 degrees."),
        *_answer("clothing", text="At eight degrees, wear a coat."),
    ]:
        collector.add(event)
    response_id = _completed_tool_followup(
        collector, after_event=0, call_id="call-1", output="8", expected_text=("eight degrees", "8 degrees")
    )
    assert response_id == "weather"


@pytest.mark.parametrize("value", ["31", "thirty one", "thirty-one", "31.5", "31,000", "thirty one point five"])
def test_random_number_must_match_the_entire_value(value):
    collector = EventCollector()
    for event in [_ack(output="31"), *_answer(text=f"Your random number is {value}.")]:
        collector.add(event)
    response_id = _completed_tool_followup(
        collector,
        after_event=0,
        call_id="call-1",
        output="31",
        expected_text=("random number is 31", "random number is thirty one", "random number is thirty-one"),
    )
    assert response_id == ("answer" if value in {"31", "thirty one", "thirty-one"} else None)


def test_audio_text_and_completion_must_belong_to_one_response():
    text, audio, done = _answer()
    assert _check([_ack(), dict(text, response_id="other"), audio, done]) is None
    assert _check([_ack(), text, dict(audio, response_id="other"), done]) is None
    assert _check([_ack(), text, dict(audio, delta=""), done]) is None
    assert _check([_ack(), *_answer(text="I can generate a random number.")]) is None
    assert _check([_ack(), *_answer(text="For a random number like twenty, wear a light jacket.")]) is None


def test_silent_tool_answer_cannot_borrow_speech_from_other_responses_or_before_acceptance():
    text, audio, done = _answer()
    silent = dict(audio, delta="AAA=")
    assert _check([_ack(), text, silent, done]) is None
    assert _check([audio, _ack(), text, silent, done]) is None
    assert _check([_ack(), *_answer("other", text="Hi."), text, silent, done]) is None
    assert _check([_ack(), text, silent, done, audio]) is None


@pytest.mark.parametrize("value", ["twenty-one", "twenty one"])
def test_twenty_does_not_match_compound_number(value):
    assert _check([_ack(), *_answer(text=f"Your random number is {value}.")]) is None


@pytest.mark.parametrize("value", ["8", "eight", "-8", "2.8", "twenty-eight"])
def test_clothing_requires_whole_temperature(value):
    from tests.e2e.online_serving.nemotron_voicechat_realtime_duplex import _whole_value_pattern

    assert bool(_whole_value_pattern(("eight", "8")).search(f"At {value} degrees, wear a coat.")) == (
        value in {"8", "eight"}
    )
