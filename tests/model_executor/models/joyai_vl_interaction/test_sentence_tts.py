# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass, field
from typing import Any

import pytest

from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.duplex.plugin import PartialStageForward
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator, _native_duplex_control
from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.sentence_tts import (
    JOYAI_TTS_CLOSE_ONLY_KEY,
    JOYAI_TTS_FINISH_ON_NEXT_STOP_KEY,
    JOYAI_TTS_PARTIAL_KEY,
    incomplete_delegation_hold,
    incomplete_marker_prefix,
    next_spoken_sentence_chunk,
    plan_partial_stage_output,
    spoken_payload,
    spoken_text_ready,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_consume_growing_text_takes_the_unseen_suffix() -> None:
    from vllm_omni.engine.duplex.sentence_tts import consume_growing_text

    delta = consume_growing_text("水开了。", "水开了。关火。")
    assert delta.seen == "水开了。关火。"
    assert delta.tail == "关火。"
    assert delta.restarted is False


def test_consume_growing_text_resets_when_the_prefix_diverges() -> None:
    from vllm_omni.engine.duplex.sentence_tts import consume_growing_text

    delta = consume_growing_text("水开了。", "关火。")
    assert delta.seen == "关火。"
    assert delta.tail == "关火。"
    assert delta.restarted is True


def test_consume_growing_text_empty_prefix_is_the_whole_text() -> None:
    from vllm_omni.engine.duplex.sentence_tts import consume_growing_text

    delta = consume_growing_text("", "水开了。")
    assert delta.tail == "水开了。"
    assert delta.restarted is False
    same = consume_growing_text("水开了。", "水开了。")
    assert same.tail == ""
    assert same.restarted is False


def test_sentence_tts_output_is_shared_with_aura():
    from vllm_omni.engine.duplex.sentence_tts import SentenceTtsOutput as Shared
    from vllm_omni.model_executor.models.aura_omni.duplex.sentence_tts import (
        SentenceTtsOutput as Aura,
    )
    from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.sentence_tts import (
        SentenceTtsOutput as JoyAI,
    )

    assert Shared is Aura is JoyAI


@pytest.mark.parametrize("raw", ["", "</res", "</respon", "</sile", "</sil"])
def test_marker_prefix_is_held(raw):
    """A marker still arriving must not be rendered as speech."""
    assert incomplete_marker_prefix(raw)
    assert not spoken_text_ready(raw, finished=False)


@pytest.mark.parametrize("raw", ["The pot is smoking.", "先帝创业未半"])
def test_plain_text_without_marker_streams(raw):
    """Markers are optional: JoyAI may answer with bare text."""
    assert not incomplete_marker_prefix(raw)
    assert spoken_text_ready(raw, finished=False)


def test_response_marker_opens_the_answer():
    assert spoken_text_ready("</response> The pot is smoking.", finished=False)
    assert spoken_text_ready("</response>", finished=False)
    assert spoken_text_ready("The pot is smoking.", finished=True)


def test_silence_action_never_streams_text():
    assert not spoken_text_ready("</silence>", finished=True)
    assert not spoken_text_ready("</silence>", finished=False)


def test_delegation_prefix_holds_then_releases():
    assert incomplete_delegation_hold("Checking.</delega", finished=False)
    assert not incomplete_delegation_hold("Checking. </delegation> Why?", finished=False)
    assert not incomplete_delegation_hold("Checking.</delega", finished=True)
    assert not spoken_text_ready("</response> Checking.</deleg", finished=False)
    assert spoken_text_ready("</response> Checking. </delegation> Why?", finished=False)
    assert not spoken_text_ready("Checking. </delega", finished=False)
    assert not spoken_text_ready("Checking. <delegatio", finished=False)
    assert spoken_text_ready("Checking. </delegation> Why?", finished=False)
    assert spoken_text_ready("Checking. </delega", finished=True)


def test_spoken_payload_drops_markers_and_silence():
    assert spoken_payload("</response> The pot is smoking.", finished=False) == "The pot is smoking."
    assert spoken_payload("</silence>", finished=True) is None
    assert spoken_payload("</response> Checking.</deleg", finished=False) is None
    assert spoken_payload("Checking. </delega", finished=False) is None
    assert spoken_payload("Checking. </delegation> Why?", finished=False) == "Checking."


def test_spoken_payload_strips_user_query_header_and_silence_tail():
    raw = (
        "</response> [User Query (IMPORTANT — follow this instruction)] "
        "The two men hurried back and found the cylinder still lying in the same position."
        "<0.0 seconds></silence>"
    )
    assert (
        spoken_payload(raw, finished=True)
        == "The two men hurried back and found the cylinder still lying in the same position."
    )
    assert spoken_payload("</response> [User Query (IMP", finished=False) is None


def test_next_sentence_emits_before_the_action_finishes():
    state: dict[str, object] = {}
    text = "水开了。关火再离开。"
    emitted = None
    for index in range(1, len(text) + 1):
        chunk = next_spoken_sentence_chunk(state, text[:index], finished=False)
        if chunk:
            emitted = index
            break
    assert emitted is not None
    assert emitted < len(text)
    assert "水开了" in chunk
    assert "关火" not in chunk


def test_next_sentence_emits_the_second_sentence():
    state: dict[str, object] = {}
    # The splitter holds the terminator until it sees the following character:
    # "。" alone may still grow into "。。" or "..." so it is not a unit yet.
    first = next_spoken_sentence_chunk(state, "水开了。关", finished=False)
    assert first is not None
    assert "水开了" in first
    second = next_spoken_sentence_chunk(state, "水开了。关火。", finished=True)
    assert second is not None
    assert "关火" in second


def test_next_sentence_flushes_a_terminator_free_tail_on_finish():
    state: dict[str, object] = {}
    assert next_spoken_sentence_chunk(state, "还在烧", finished=False) is None
    assert next_spoken_sentence_chunk(state, "还在烧", finished=True) == "还在烧"


def joyai_action_to_tts() -> None:
    return None


@dataclass
class _FakeStageClient:
    custom_process_input_func: object = joyai_action_to_tts


@dataclass
class _FakePool:
    stage_client: _FakeStageClient = field(default_factory=_FakeStageClient)


@dataclass
class _FakeOrchestrator:
    # Match production: Orchestrator.stage_pools is a list indexed by stage id.
    stage_pools: list[_FakePool] | dict[int, _FakePool] = field(default_factory=lambda: [_FakePool(), _FakePool()])
    chunk_fed: bool = False

    def _stage_receives_async_chunks(self, stage_id: int) -> bool:
        del stage_id
        return self.chunk_fed


@dataclass
class _FakeSegment:
    finished: bool = False


@dataclass
class _FakeStreaming:
    bridge_states: dict[str, dict[str, Any]] = field(default_factory=dict)
    enabled: bool = False
    segments: dict[int, _FakeSegment] = field(default_factory=dict)

    def segment(self, stage_id: int | None) -> _FakeSegment:
        if stage_id is None:
            return _FakeSegment()
        return self.segments.get(stage_id, _FakeSegment())


@dataclass
class _FakeReqState:
    session_owned: bool = True
    final_stage_id: int = 2
    request_id: str = "req-1"
    prompt: dict[str, dict[str, Any]] = field(default_factory=lambda: {"additional_information": {}})
    streaming: _FakeStreaming = field(default_factory=_FakeStreaming)


@dataclass
class _RepeatObservation:
    previous_response: str = ""


@dataclass
class _FakeCompletion:
    text: str
    cumulative_text: str | None = None
    token_ids: list[int] = field(default_factory=list)


@dataclass
class _FakeOutput:
    request_id: str
    outputs: list[_FakeCompletion]
    finished: bool = False
    # None falls back to streaming.segments[].finished. MRv2 Talker parks set
    # this on the poll so a leftover True from the previous 2150 cannot hide it.
    is_segment_finished: bool | None = None
    segment_generation: int | None = None


def _stamp_owner() -> DuplexOrchestrator:
    owner = DuplexOrchestrator.__new__(DuplexOrchestrator)
    owner.request_states = {}
    owner._duplex_policy = _native_duplex_control() or owner._duplex_policy
    return owner


@dataclass
class _FreshTalkerRequest:
    _omni_segment_generation: int = field(init=False, repr=False)
    request_id: str = "req-1"
    resumable: bool = True
    trace_headers: object | None = None

    def take_events(self) -> list[object]:
        return []


def _stage0_output(text: str, *, finished: bool = False) -> _FakeOutput:
    return _FakeOutput(
        finished=finished,
        request_id="req-1",
        outputs=[_FakeCompletion(text=text, cumulative_text=text if finished else None)],
    )


def _stamp_talker_park(processed: _FakeOutput, *, generation: int) -> None:
    """Copy generation through the production eco → processed stamp."""
    raw = OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id=processed.request_id,
                new_token_ids=[2150],
                is_segment_finished=True,
                segment_generation=generation,
            )
        ]
    )
    _stamp_owner()._stamp_poll_segment_finished(1, raw, [processed])


def test_plan_partial_holds_a_prefix_of_the_previous_response():
    """Sentence TTS must not speak a reply the repeat policy may still suppress."""
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    observation = _RepeatObservation(previous_response="水开了。关火。")
    held = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 水开了。关"),
        req_state,
        joyai_stage_id=0,
        observation=observation,
    )
    assert held is None
    assert req_state.streaming.bridge_states.get("joyai_sentence_tts", {}).get("fed_text") in (None, "")


def test_plan_partial_skips_talker_on_an_exact_repeat():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    observation = _RepeatObservation(previous_response="水开了。关火。")
    skipped = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 水开了。关火。", finished=True),
        req_state,
        joyai_stage_id=0,
        observation=observation,
    )
    assert skipped is None


def test_plan_partial_speaks_a_shorter_prefix_that_is_not_a_repeat():
    """Finish of a proper prefix is a new answer, not ``is_repeat``."""
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    observation = _RepeatObservation(previous_response="水开了。关火。")
    spoken = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 水开了。", finished=True),
        req_state,
        joyai_stage_id=0,
        observation=observation,
    )
    assert spoken is not None
    assert "水开了" in spoken.output.text


def test_plan_partial_releases_buffered_text_when_the_reply_diverges():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    observation = _RepeatObservation(previous_response="水开了。关火。")
    assert (
        plan_partial_stage_output(
            orchestrator,
            0,
            0,
            _stage0_output("</response> 水开了。关"),
            req_state,
            joyai_stage_id=0,
            observation=observation,
        )
        is None
    )
    released = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 水开了。再等等。", finished=True),
        req_state,
        joyai_stage_id=0,
        observation=observation,
    )
    assert released is not None
    assert "水开了" in released.output.text
    assert "再等等" in released.output.text


def test_plan_partial_does_not_hold_a_delegation_note():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    observation = _RepeatObservation(previous_response="Checking the pot.")
    opened = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> Checking the pot. </delegation> Why is it smoking?", finished=True),
        req_state,
        joyai_stage_id=0,
        observation=observation,
    )
    assert opened is not None
    assert "Checking the pot." in opened.output.text


def test_plan_partial_hands_the_first_sentence_resumable():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    assert opened.is_final_update is False
    assert opened.close_only is False
    assert opened.queue_close_after is False
    assert "水开了" in opened.output.text
    assert req_state.streaming.enabled is True
    info = req_state.prompt["additional_information"]
    assert info[JOYAI_TTS_PARTIAL_KEY] is True
    assert info[JOYAI_TTS_CLOSE_ONLY_KEY] is False


def test_plan_partial_holds_later_sentences_while_talker_is_busy():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    first = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert first is not None
    assert "水开了" in first.output.text
    later = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 水开了。关火。", finished=True),
        req_state,
        joyai_stage_id=0,
    )
    assert later is not None
    assert later.output.text == ""
    assert later.is_final_update is False
    assert later.close_only is False
    assert later.queue_close_after is False
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    queued = bridge["queued"]
    assert isinstance(queued, list)
    assert any(isinstance(item, str) and "关火" in item for item in queued)
    info = req_state.prompt["additional_information"]
    assert info[JOYAI_TTS_CLOSE_ONLY_KEY] is False


def test_plan_partial_does_not_close_while_talker_is_in_flight():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    done = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 水开了。关", finished=True),
        req_state,
        joyai_stage_id=0,
    )
    assert done is not None
    assert done.output.text == ""
    assert done.close_only is False
    assert done.is_final_update is False
    assert done.queue_close_after is False
    info = req_state.prompt["additional_information"]
    assert info[JOYAI_TTS_CLOSE_ONLY_KEY] is False


def test_plan_partial_does_not_submit_a_second_sentence_mid_generation():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    first = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert first is not None
    held = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关火。还"), req_state, joyai_stage_id=0
    )
    assert held is None
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    queued = bridge["queued"]
    assert isinstance(queued, list)
    assert any(isinstance(item, str) and "关火" in item for item in queued)


def test_talker_park_releases_the_next_queued_sentence():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 水开了。关火。", finished=True),
        req_state,
        joyai_stage_id=0,
    )
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    parked = _stage0_output("codec")
    parked.outputs[0].token_ids = [100, 101, 2150]
    park = plan_partial_stage_output(orchestrator, 1, 0, parked, req_state, joyai_stage_id=0)
    assert park is not None
    # Last queued sentence stays resumable; its 2150 is the request terminal.
    # The orchestrator forwards this from JoyAI, not from Talker→Code2Wav.
    assert park.source_stage_id == 0
    assert park.is_final_update is False
    assert "关火" in park.output.text
    assert not park.output.text.startswith("。")
    leftover = _stage0_output("codec-again")
    leftover.outputs[0].token_ids = [100, 101, 2150]
    assert plan_partial_stage_output(orchestrator, 1, 0, leftover, req_state, joyai_stage_id=0) is None
    info = req_state.prompt["additional_information"]
    assert info[JOYAI_TTS_PARTIAL_KEY] is True
    assert info[JOYAI_TTS_CLOSE_ONLY_KEY] is False
    assert info[JOYAI_TTS_FINISH_ON_NEXT_STOP_KEY] is True
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    assert bridge.get("close_sent") is True

    req_state.streaming.segments[1] = _FakeSegment(finished=False)
    generating = _stage0_output("last-sentence")
    generating.outputs[0].token_ids = [7]
    assert plan_partial_stage_output(orchestrator, 1, 0, generating, req_state, joyai_stage_id=0) is None
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    assert (
        plan_partial_stage_output(orchestrator, 1, 0, _stage0_output("park-close"), req_state, joyai_stage_id=0) is None
    )
    assert info[JOYAI_TTS_CLOSE_ONLY_KEY] is False


def test_talker_park_closes_after_the_queue_drains():
    """A talker that is still busy at Stage0 finish is closed by the park poll."""
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    # The action ends without another spoken unit, while sentence 1 is in flight:
    # the finish is a skip-legacy marker, not the close.
    skip = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</silence>", finished=True),
        req_state,
        joyai_stage_id=0,
    )
    assert skip is not None
    assert skip.output.text == ""
    assert skip.is_final_update is False
    assert skip.close_only is False
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    park = plan_partial_stage_output(orchestrator, 1, 0, _stage0_output("codec"), req_state, joyai_stage_id=0)
    assert park is not None
    assert park.source_stage_id == 0
    assert park.is_final_update is True
    assert park.close_only is True
    assert park.output.text == ""
    info = req_state.prompt["additional_information"]
    assert info[JOYAI_TTS_CLOSE_ONLY_KEY] is True


def test_talker_park_releases_without_generating_heartbeat():
    """MRv2 async_chunk Talker only emits EngineCoreOutputs at 2150.

    Two parks with no generating delta between them must still drain the
    queue. Leftover ``segments[1].finished=True`` from the first 2150 must
    not hide the second park when this poll sets ``is_segment_finished``.
    """
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    bridge["queued"] = ["关火。", "还在烧。"]
    bridge["talker_busy"] = True
    req_state.streaming.enabled = True
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    park_one = _stage0_output("park-1")
    park_one.is_segment_finished = True
    park_one.outputs[0].token_ids = [100, 101, 2150]
    first = plan_partial_stage_output(orchestrator, 1, 0, park_one, req_state, joyai_stage_id=0)
    assert first is not None
    assert first.source_stage_id == 0
    assert "关火" in first.output.text
    # Stage0 finished while sentence 2 was in flight (skip-legacy). The last
    # queued sentence's 2150 must still be Code2Wav's request terminal.
    bridge["closed"] = True

    park_two = _stage0_output("park-2")
    park_two.is_segment_finished = True
    park_two.outputs[0].token_ids = [200, 201, 2150]
    second = plan_partial_stage_output(orchestrator, 1, 0, park_two, req_state, joyai_stage_id=0)
    assert second is not None
    assert second.source_stage_id == 0
    assert "还在烧" in second.output.text
    info = req_state.prompt["additional_information"]
    assert info[JOYAI_TTS_FINISH_ON_NEXT_STOP_KEY] is True


def test_talker_park_releases_repeated_stop_token_after_rebroadcast_window(monkeypatch):
    """MRv2 DELTA parks often report token_ids=[2150] for every sentence.

    Without a generation stamp, a leftover 2150 in the next poll must not dump
    the queue; the same stop token after the rebroadcast window is the next
    utterance and must drain.
    """
    from vllm_omni.model_executor.models.joyai_vl_interaction.duplex import sentence_tts as sentence_tts_mod

    clock = {"now": 1000.0}
    monkeypatch.setattr(sentence_tts_mod.time, "monotonic", lambda: clock["now"])
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    bridge["queued"] = ["关火。", "还在烧。"]
    bridge["talker_busy"] = True
    req_state.streaming.enabled = True
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    park_one = _stage0_output("park-1")
    park_one.is_segment_finished = True
    park_one.outputs[0].token_ids = [2150]
    first = plan_partial_stage_output(orchestrator, 1, 0, park_one, req_state, joyai_stage_id=0)
    assert first is not None
    assert first.source_stage_id == 0
    assert "关火" in first.output.text

    leftover = _stage0_output("leftover")
    leftover.is_segment_finished = True
    leftover.outputs[0].token_ids = [2150]
    assert plan_partial_stage_output(orchestrator, 1, 0, leftover, req_state, joyai_stage_id=0) is None

    clock["now"] += 1.0
    bridge["closed"] = True
    park_two = _stage0_output("park-2")
    park_two.is_segment_finished = True
    park_two.outputs[0].token_ids = [2150]
    second = plan_partial_stage_output(orchestrator, 1, 0, park_two, req_state, joyai_stage_id=0)
    assert second is not None
    assert "还在烧" in second.output.text


def test_talker_park_releases_same_stop_token_when_generation_advances():
    """A short sentence can park again within the leftover window.

    Both polls report ``[2150]``. Generation must arrive through
    ``OmniEngineCoreOutput`` and ``_stamp_poll_segment_finished``, not a
    hand-set fake field: without it the 200 ms leftover window would hold
    the next sentence.
    """
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    bridge["queued"] = ["关火。", "还在烧。"]
    bridge["talker_busy"] = True
    req_state.streaming.enabled = True
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    park_one = _stage0_output("park-1")
    park_one.outputs[0].token_ids = [2150]
    _stamp_talker_park(park_one, generation=0)
    assert park_one.is_segment_finished is True
    assert park_one.segment_generation == 0
    first = plan_partial_stage_output(orchestrator, 1, 0, park_one, req_state, joyai_stage_id=0)
    assert first is not None
    assert first.source_stage_id == 0
    assert "关火" in first.output.text

    leftover = _stage0_output("leftover")
    leftover.outputs[0].token_ids = [2150]
    _stamp_talker_park(leftover, generation=0)
    assert plan_partial_stage_output(orchestrator, 1, 0, leftover, req_state, joyai_stage_id=0) is None

    bridge["closed"] = True
    park_two = _stage0_output("park-2")
    park_two.outputs[0].token_ids = [2150]
    _stamp_talker_park(park_two, generation=1)
    second = plan_partial_stage_output(orchestrator, 1, 0, park_two, req_state, joyai_stage_id=0)
    assert second is not None
    assert "还在烧" in second.output.text


def test_fresh_request_first_park_releases_next_sentence_inside_leftover_window():
    """None→1 used the 200 ms fallback and could swallow sentence three.

    Producer helpers start from a request with no generation attribute, publish
    0 on the first park envelope, then bump to 1. The consumer must release the
    queued sentence on that 1 even when the token ids still match [2150].
    """
    from vllm_omni.core.sched.omni_ar_scheduler import _segment_generation_of
    from vllm_omni.core.sched.omni_scheduler_mixin import (
        OmniSchedulerMixin,
        _initialize_resumable_segment_generation,
    )

    request = _FreshTalkerRequest()
    assert not hasattr(request, "_omni_segment_generation")
    _initialize_resumable_segment_generation(request)
    first_park_generation = _segment_generation_of(request)
    assert first_park_generation == 0
    request._omni_segment_generation = int(getattr(request, "_omni_segment_generation", 0) or 0) + 1
    envelope = OmniSchedulerMixin._make_omni_engine_output(
        object.__new__(OmniSchedulerMixin),
        request,
        new_token_ids=[2150],
        is_segment_finished=True,
        segment_generation=first_park_generation,
    )
    assert envelope.segment_generation == 0
    assert _segment_generation_of(request) == 1

    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    bridge["queued"] = ["关火。", "还在烧。"]
    bridge["talker_busy"] = True
    req_state.streaming.enabled = True
    req_state.streaming.segments[1] = _FakeSegment(finished=True)

    park_one = _stage0_output("park-1")
    park_one.outputs[0].token_ids = [2150]
    _stamp_owner()._stamp_poll_segment_finished(1, OmniEngineCoreOutputs(outputs=[envelope]), [park_one])
    assert park_one.segment_generation == 0
    first = plan_partial_stage_output(orchestrator, 1, 0, park_one, req_state, joyai_stage_id=0)
    assert first is not None
    assert "关火" in first.output.text

    leftover = _stage0_output("leftover")
    leftover.outputs[0].token_ids = [2150]
    _stamp_talker_park(leftover, generation=0)
    assert plan_partial_stage_output(orchestrator, 1, 0, leftover, req_state, joyai_stage_id=0) is None

    park_two = _stage0_output("park-2")
    park_two.outputs[0].token_ids = [2150]
    _stamp_talker_park(park_two, generation=int(request._omni_segment_generation))
    second = plan_partial_stage_output(orchestrator, 1, 0, park_two, req_state, joyai_stage_id=0)
    assert second is not None
    assert "还在烧" in second.output.text


def test_talker_empty_unpark_does_not_dump_the_queued_sentence():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    # Seed the Talker queue directly: incremental SpeechTextSplitter tails are
    # not under test here, only that an empty unpark cannot drain it.
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    bridge["queued"] = ["关火。", "还在烧。"]
    bridge["talker_busy"] = True
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    park_tokens = [100, 101, 2150]
    parked = _stage0_output("park-1")
    parked.outputs[0].token_ids = list(park_tokens)
    first = plan_partial_stage_output(orchestrator, 1, 0, parked, req_state, joyai_stage_id=0)
    assert first is not None
    assert first.source_stage_id == 0
    assert "关火" in first.output.text
    req_state.streaming.segments[1] = _FakeSegment(finished=False)
    leftover = _stage0_output("leftover")
    leftover.outputs[0].token_ids = list(park_tokens)
    assert plan_partial_stage_output(orchestrator, 1, 0, leftover, req_state, joyai_stage_id=0) is None
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    park_again = _stage0_output("park-2")
    park_again.outputs[0].token_ids = list(park_tokens)
    assert plan_partial_stage_output(orchestrator, 1, 0, park_again, req_state, joyai_stage_id=0) is None
    req_state.streaming.segments[1] = _FakeSegment(finished=False)
    generating = _stage0_output("codec")
    generating.outputs[0].token_ids = [7]
    assert plan_partial_stage_output(orchestrator, 1, 0, generating, req_state, joyai_stage_id=0) is None
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    third = plan_partial_stage_output(orchestrator, 1, 0, _stage0_output("park-3"), req_state, joyai_stage_id=0)
    assert third is not None
    assert "还在烧" in third.output.text


def test_talker_park_is_ignored_until_the_segment_stops():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。 "), req_state, joyai_stage_id=0
    )
    assert opened is None  # a bare terminator is not a unit yet
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    req_state.streaming.segments[1] = _FakeSegment(finished=False)
    assert plan_partial_stage_output(orchestrator, 1, 0, _stage0_output("codec"), req_state, joyai_stage_id=0) is None


def test_plan_partial_still_indexes_a_dict_of_pools():
    orchestrator = _FakeOrchestrator(stage_pools={1: _FakePool()})
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    assert "水开了" in opened.output.text


def test_plan_partial_skips_when_talker_is_chunk_fed():
    orchestrator = _FakeOrchestrator(chunk_fed=True)
    req_state = _FakeReqState()
    assert (
        plan_partial_stage_output(
            orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
        )
        is None
    )
    assert req_state.streaming.enabled is False


def test_single_sentence_finish_is_a_final_talker_submit():
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    plan = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 还在烧", finished=True),
        req_state,
        joyai_stage_id=0,
    )
    assert plan is not None
    assert plan.output.text == "还在烧"
    assert plan.is_final_update is True
    assert plan.close_only is False
    assert plan.queue_close_after is False
    assert plan.source_stage_id == 0
    assert isinstance(plan, PartialStageForward)


def test_last_sentence_after_a_parked_talker_stays_resumable():
    """The second sentence arrives after 2150 left the Talker idle.

    Submitting it non-resumable would make it an end sentinel: the scheduler
    aborts the parked session and the sentence is never spoken. It must be a
    resumable update; 2150 of this sentence is the request terminal.
    """
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    first = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert first is not None
    assert "水开了" in first.output.text
    # Talker parked on 2150 with nothing left to release: this is what
    # _plan_after_talker_park leaves behind when the queue is empty.
    req_state.streaming.bridge_states["joyai_sentence_tts"]["talker_busy"] = False

    last = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</response> 水开了。关火再离开。", finished=True),
        req_state,
        joyai_stage_id=0,
    )
    assert last is not None
    assert "关火" in last.output.text
    assert last.is_final_update is False
    assert last.close_only is False
    assert last.queue_close_after is True
    assert last.source_stage_id == 0
    info = req_state.prompt["additional_information"]
    assert info[JOYAI_TTS_CLOSE_ONLY_KEY] is False
    assert info[JOYAI_TTS_FINISH_ON_NEXT_STOP_KEY] is True
    assert req_state.streaming.bridge_states["joyai_sentence_tts"].get("close_sent") is True


def test_close_sentinel_is_sent_at_most_once():
    """The idle-at-finish close and the 2150 park poll must not both close.

    Two terminals for one turn would finish a session that is already closing,
    so the second path has to see the flag the first one set.
    """
    orchestrator = _FakeOrchestrator()
    req_state = _FakeReqState()
    opened = plan_partial_stage_output(
        orchestrator, 0, 0, _stage0_output("</response> 水开了。关"), req_state, joyai_stage_id=0
    )
    assert opened is not None
    # Talker went idle again, and the action finishes with nothing new to speak.
    bridge = req_state.streaming.bridge_states["joyai_sentence_tts"]
    bridge["talker_busy"] = False
    close = plan_partial_stage_output(
        orchestrator,
        0,
        0,
        _stage0_output("</silence>", finished=True),
        req_state,
        joyai_stage_id=0,
    )
    assert close is not None
    assert close.close_only is True
    assert close.is_final_update is True
    assert bridge["close_sent"] is True

    # The park poll that follows must not schedule a second terminal.
    req_state.streaming.segments[1] = _FakeSegment(finished=True)
    assert plan_partial_stage_output(orchestrator, 1, 0, _stage0_output("codec"), req_state, joyai_stage_id=0) is None
