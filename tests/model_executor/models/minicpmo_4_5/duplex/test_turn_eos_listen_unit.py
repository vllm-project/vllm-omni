# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A unit that closes its speech with ``<|turn_eos|>`` and then LISTEN is speech, not a LISTEN decision.

On silent input the policy forces the unit terminator after ``<|turn_eos|>`` to
be LISTEN. Treating that unit as a model LISTEN keeps its final speech and
``<|turn_eos|>`` from the Talker, so the response never ends.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.data_plane import MiniCPMO45DataPlaneSession
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import INTERRUPTION_KEY, MiniCPMO45DuplexPolicy

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SPEAK, CHUNK_EOS, CHUNK_TTS_EOS, LISTEN, TURN_EOS = 4, 5, 6, 7, 9
SPECIAL_TOKEN_IDS = {
    "speak_token_id": SPEAK,
    "chunk_eos_token_id": CHUNK_EOS,
    "chunk_tts_eos_token_id": CHUNK_TTS_EOS,
    "listen_token_id": LISTEN,
    "turn_eos_token_id": TURN_EOS,
}
TEXT = 100


@pytest.mark.parametrize(
    ("token_ids", "closes_speech"),
    [
        ([TEXT, TEXT, TURN_EOS, LISTEN], True),
        ([TURN_EOS, LISTEN], True),
        ([LISTEN, LISTEN, TEXT, TURN_EOS, LISTEN], True),
        ([LISTEN], False),
        ([TEXT, TEXT, LISTEN], False),
        # A <|turn_eos|> from an earlier unit does not count.
        ([TEXT, TURN_EOS, CHUNK_EOS, LISTEN], False),
        ([TEXT, TURN_EOS, LISTEN, LISTEN], False),
        ([TEXT, TURN_EOS, CHUNK_EOS], False),
        ([], False),
    ],
)
def test_speech_unit_closed_by_listen(token_ids: list[int], closes_speech: bool) -> None:
    assert MiniCPMO45DuplexPolicy.speech_unit_closed_by_listen(token_ids, SPECIAL_TOKEN_IDS) is closes_speech


@pytest.mark.parametrize(
    ("token_ids", "carries_speech"),
    [
        ([SPEAK, TEXT, LISTEN], True),
        ([TEXT, TEXT, LISTEN], True),
        ([SPEAK, TEXT, TURN_EOS, LISTEN], True),
        ([SPEAK, LISTEN], False),
        ([TEXT, LISTEN], False),
        ([TURN_EOS, LISTEN], False),
        ([SPEAK, TEXT, CHUNK_EOS, LISTEN], False),
        ([LISTEN], False),
        ([SPEAK, TEXT, CHUNK_EOS], False),
        ([], False),
    ],
)
def test_listen_unit_carries_speech(token_ids: list[int], carries_speech: bool) -> None:
    assert MiniCPMO45DuplexPolicy.listen_unit_carries_speech(token_ids, SPECIAL_TOKEN_IDS) is carries_speech


@pytest.mark.parametrize(
    ("token_ids", "unit_size", "carries_speech"),
    [
        ([SPEAK, TEXT, CHUNK_EOS], 3, True),
        ([SPEAK, TEXT], 2, True),
        ([LISTEN, SPEAK, TEXT, CHUNK_TTS_EOS], 3, True),
        ([SPEAK, TEXT, TURN_EOS, LISTEN], 4, True),
        ([CHUNK_EOS], 1, False),
        ([SPEAK, CHUNK_EOS], 2, False),
        ([SPEAK, TEXT, CHUNK_EOS, CHUNK_EOS], 1, False),
        # The unit before was length-capped, so no terminator separates it from this one.
        ([SPEAK, TEXT, TEXT, CHUNK_EOS], 1, False),
    ],
)
def test_output_carries_speech(token_ids: list[int], unit_size: int, carries_speech: bool) -> None:
    carried = MiniCPMO45DuplexPlugin(lambda *args: None).output_carries_speech(
        segment_token_ids=tuple(token_ids[-1:]),
        segment_output_metadata={"segment_output_token_count": unit_size},
        output=_stage0_output(token_ids),
    )
    assert carried is carries_speech


def _stage0_output(
    token_ids: list[int], *, finished: bool = True, text_input: bool = False, speech_yield: bool = False
) -> SimpleNamespace:
    completion = SimpleNamespace(token_ids=token_ids, stop_reason=token_ids[-1], text="", multimodal_output={})
    return SimpleNamespace(
        request_id="duplex-s.c2Vzc2lvbg==.e.0.r.stage0",
        outputs=[completion],
        finished=finished,
        multimodal_output={
            "special_token_ids": dict(SPECIAL_TOKEN_IDS),
            "duplex_text_input": text_input,
            "duplex_speech_yield": speech_yield,
        },
    )


def _decide(token_ids: list[int], *, text_input: bool = False, speech_yield: bool = False):
    return MiniCPMO45DuplexPlugin(lambda *args: None).decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=tuple(token_ids),
        segment_output_metadata={},
        output=_stage0_output(token_ids, text_input=text_input, speech_yield=speech_yield),
    )


def test_plugin_forwards_speech_closed_by_listen_to_the_talker() -> None:
    assert _decide([TEXT, TEXT, TURN_EOS, LISTEN]) is None


def test_plugin_forwards_a_flagged_speech_yield_unit_to_the_talker() -> None:
    output = _stage0_output([TEXT, TEXT, TURN_EOS, LISTEN])
    output.multimodal_output["duplex_speech_yield"] = True
    assert (
        MiniCPMO45DuplexPlugin(lambda *args: None).decide_output(
            stage_id=0,
            final_stage_id=2,
            segment_finished=True,
            segment_token_ids=(TEXT, TEXT, TURN_EOS, LISTEN),
            segment_output_metadata={},
            output=output,
        )
        is None
    )


@pytest.mark.parametrize("speech_yield", [True, False], ids=["flagged", "unflagged"])
@pytest.mark.parametrize(
    ("token_ids", "carries_speech"),
    [
        ([SPEAK, TEXT, LISTEN], True),
        ([TEXT, TEXT, LISTEN], True),
        ([SPEAK, LISTEN], False),
        ([SPEAK, TEXT, CHUNK_EOS, LISTEN], False),
        ([LISTEN], False),
    ],
    ids=["speak_and_text", "text_only", "bare_speak", "speech_in_earlier_unit", "bare_listen"],
)
def test_plugin_forwards_a_flagged_yield_only_when_its_unit_carries_speech(
    token_ids: list[int], carries_speech: bool, speech_yield: bool
) -> None:
    decision = _decide(token_ids, speech_yield=speech_yield)

    assert (decision is None) is (speech_yield and carries_speech)
    if decision is not None:
        assert decision.metadata["duplex_native_decision"] == "listen"


@pytest.mark.parametrize("final_stage", [0, 2])
@pytest.mark.parametrize("token_ids", [[TEXT, TURN_EOS, LISTEN], [LISTEN, CHUNK_EOS]])
def test_only_a_confirmed_interruption_listen_advances_the_bridge(final_stage: int, token_ids: list[int]) -> None:
    tail = token_ids[-1]
    output = _stage0_output([tail], text_input=True)
    output.multimodal_output[INTERRUPTION_KEY] = True
    output.outputs[0].cumulative_token_ids = token_ids
    state = SimpleNamespace(bridge_states={"duplex": {"model_turn_id": 3}})
    decision = MiniCPMO45DuplexPlugin(lambda *args: None).decide_output(
        stage_id=0,
        final_stage_id=final_stage,
        segment_finished=True,
        segment_token_ids=(tail,),
        segment_output_metadata={},
        output=output,
        streaming_context=state,
    )
    assert (decision is not None) is (tail == LISTEN)
    assert state.bridge_states["duplex"]["model_turn_id"] == (4 if tail == LISTEN else 3)


def test_plugin_keeps_a_plain_listen_unit_a_listen_decision() -> None:
    decision = _decide([LISTEN])

    assert decision is not None
    assert decision.metadata["duplex_native_decision"] == "listen"


def test_empty_text_chunk_returns_to_the_session_without_hiding_speech() -> None:
    decision = _decide([CHUNK_EOS], text_input=True)
    assert decision is not None
    assert decision.metadata["model_listen"] is False
    assert decision.metadata["listen_source"] == "empty_input_unit"
    assert _decide([TEXT, CHUNK_EOS], text_input=True) is None


def test_empty_audio_chunk_keeps_its_talker_boundary_for_the_input_clock() -> None:
    assert _decide([CHUNK_EOS]) is None


@pytest.mark.parametrize(
    ("history", "empty"),
    [
        ([LISTEN, LISTEN], True),
        ([TEXT, CHUNK_EOS], True),
        ([LISTEN, TEXT], False),
    ],
)
@pytest.mark.parametrize("text_input", [False, True])
def test_empty_chunk_uses_unit_boundaries_in_a_resumed_request(
    history: list[int], empty: bool, text_input: bool
) -> None:
    output = _stage0_output([CHUNK_EOS], text_input=text_input)
    output.outputs[0].cumulative_token_ids = [*history, CHUNK_EOS]
    decision = MiniCPMO45DuplexPlugin(lambda *args: None).decide_output(
        stage_id=0,
        final_stage_id=2,
        segment_finished=True,
        segment_token_ids=(CHUNK_EOS,),
        segment_output_metadata={},
        output=output,
    )
    assert (decision is not None) is (empty and text_input)
    if decision is not None:
        assert decision.metadata["listen_source"] == "empty_input_unit"


def _projected_model_listens(token_ids: list[int]) -> list[dict[str, object]]:
    session = MiniCPMO45DataPlaneSession(lambda *args, **kwargs: "")
    return [result for result in session.project_output(_stage0_output(token_ids)) if result.get("model_listen")]


def test_data_plane_does_not_project_speech_closed_by_listen_as_model_listen() -> None:
    assert _projected_model_listens([TEXT, TEXT, TURN_EOS, LISTEN]) == []


@pytest.mark.parametrize("text_input", [False, True])
@pytest.mark.parametrize("ending", [None, "duplex_explicit_reply", "duplex_speech_yield"])
def test_data_plane_projects_listen_with_the_append_boundary(text_input, ending) -> None:
    session = MiniCPMO45DataPlaneSession(lambda *args, **kwargs: "")
    output = _stage0_output([LISTEN], text_input=text_input)
    if ending is not None:
        output.multimodal_output[ending] = True
    (result,) = session.project_output(output)
    assert result["model_listen"] is True
    assert result["end_of_turn"] is (ending is not None)
    assert bool(result.get("continue_with_partial_input")) is (text_input and ending is None)
