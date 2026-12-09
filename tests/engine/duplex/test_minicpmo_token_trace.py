# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM-o 4.5 ids in the per-unit token trace (``extra_body.trace_tokens``)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.engine.duplex.test_minicpmo_input_clock import _speak_segment_end as _minicpmo_speak_segment_end
from tests.engine.duplex.test_resident_interruption import _control
from tests.engine.duplex.test_resident_interruption import _plugin as _resident_plugin
from tests.engine.duplex.test_session_runner import (
    _fake_encode_audio,
    append_audio,
    close_harness,
    open_harness,
    tts_output,
)
from tests.engine.duplex.test_session_runner_minicpmo_thinker_only import LISTEN as THINKER_ONLY_LISTEN
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import token_trace
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_prompt_snapshot import pack_duplex_prompt_ids
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

UNIT, UNIT_END, AUDIO, LISTEN, SPEAK, CHUNK_EOS = 151683, 151684, 151698, 151705, 151706, 151718


def _plugin() -> MiniCPMO45DuplexPlugin:
    return MiniCPMO45DuplexPlugin(_fake_encode_audio)


def _thinker_output(
    prompt_len: int, generated: list[int], real_rows: list[int] | bytes, request_id: str = "r"
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=[UNIT] * prompt_len,
        outputs=[SimpleNamespace(token_ids=generated, multimodal_output={"duplex_prompt_token_ids": real_rows})],
    )


def test_the_thinker_trace_reads_the_worker_ids_and_splits_off_the_session_context() -> None:
    plugin = _plugin()
    cursor: dict[str, object] = {}
    runtime_config = {"duplex_first_append_context_tokens": 3}
    first_rows = [1, 2, 3, UNIT, AUDIO, AUDIO]
    first = plugin.unit_token_trace(
        stage_id=0,
        output=_thinker_output(6, [LISTEN], first_rows),
        context=None,
        cursor=cursor,
        runtime_config=runtime_config,
        steps=[],
    )
    assert first == {"stage": "thinker", "input": [UNIT, AUDIO, AUDIO], "output": [LISTEN], "prompt_input": [1, 2, 3]}

    # The second segment's row is prompt-length (pads in front of the new ids), accumulated after the first.
    second_rows = first_rows + [0] * 6 + [LISTEN, UNIT_END, UNIT, AUDIO]
    second = plugin.unit_token_trace(
        stage_id=0,
        output=_thinker_output(10, [LISTEN, SPEAK, 9, CHUNK_EOS], second_rows),
        context=None,
        cursor=cursor,
        runtime_config=runtime_config,
        steps=[],
    )
    assert second == {"stage": "thinker", "input": [LISTEN, UNIT_END, UNIT, AUDIO], "output": [SPEAK, 9, CHUNK_EOS]}


def test_the_thinker_trace_decodes_a_packed_prompt_snapshot() -> None:
    """The colocated NPU deploy ships ``duplex_prompt_token_ids`` as one packed value (#11743)."""
    plugin = _plugin()
    rows = [1, 2, 3, UNIT, AUDIO, AUDIO]
    packed = plugin.unit_token_trace(
        stage_id=0,
        output=_thinker_output(6, [LISTEN], pack_duplex_prompt_ids(rows)),
        context=None,
        cursor={},
        runtime_config={"duplex_first_append_context_tokens": 3},
        steps=[],
    )
    assert packed == {"stage": "thinker", "input": [UNIT, AUDIO, AUDIO], "output": [LISTEN], "prompt_input": [1, 2, 3]}


@pytest.mark.parametrize("real_rows", [[1], []], ids=["one id for a two-token delta", "no worker ids"])
def test_thinker_placeholders_are_labelled_when_the_workers_ids_are_missing_or_short(real_rows: list[int]) -> None:
    """A prompt delta the worker did not report must not be rendered as tokens the model consumed."""
    plugin = _plugin()
    cursor: dict[str, object] = {}
    trace = plugin.unit_token_trace(
        stage_id=0,
        output=_thinker_output(2, [LISTEN], real_rows),
        context=None,
        cursor=cursor,
        runtime_config={},
        steps=[],
    )
    assert trace == {
        "stage": "thinker",
        "input": [[UNIT, f"placeholder:{UNIT}"], [UNIT, f"placeholder:{UNIT}"]],
        "output": [LISTEN],
    }
    # The next segment reports its own ids again.
    following = plugin.unit_token_trace(
        stage_id=0,
        output=_thinker_output(4, [LISTEN, SPEAK, 9, CHUNK_EOS], real_rows + [0] * 2 + [UNIT, AUDIO]),
        context=None,
        cursor=cursor,
        runtime_config={},
        steps=[],
    )
    assert following == {"stage": "thinker", "input": [UNIT, AUDIO], "output": [SPEAK, 9, CHUNK_EOS]}


def test_a_window_rebuild_and_a_new_epoch_are_reported_whole_without_a_second_prompt() -> None:
    plugin = _plugin()
    cursor: dict[str, object] = {}
    runtime_config = {"duplex_first_append_context_tokens": 3}
    rows = [1, 2, 3, UNIT, AUDIO, AUDIO]
    plugin.unit_token_trace(
        stage_id=0,
        output=_thinker_output(6, [LISTEN], rows),
        context=None,
        cursor=cursor,
        runtime_config=runtime_config,
        steps=[],
    )
    # The sliding window rebuilt a shorter prompt within the same request.
    rebuilt = plugin.unit_token_trace(
        stage_id=0,
        output=_thinker_output(4, [LISTEN, LISTEN], rows + [9, 9, UNIT, AUDIO]),
        context=None,
        cursor=cursor,
        runtime_config=runtime_config,
        steps=[],
    )
    assert rebuilt == {"stage": "thinker", "input": [9, 9, UNIT, AUDIO], "output": [LISTEN]}
    # A new epoch opens a new request whose prompt is longer than the old cursor.
    epoch = plugin.unit_token_trace(
        stage_id=0,
        output=_thinker_output(8, [SPEAK], [7] * 8, request_id="r-epoch-1"),
        context=None,
        cursor=cursor,
        runtime_config=runtime_config,
        steps=[],
    )
    assert epoch == {"stage": "thinker", "input": [7] * 8, "output": [SPEAK]}


def _request_id(session_id: str, epoch: int = 0) -> str:
    return duplex_resource_request_id(DuplexFence(session_id, epoch=epoch), "stage0")


AUDIO_BOS, TEXT_EOS = [151687, "<audio_bos>"], [151692, "<text_eos>"]


def _talker_output(generated: list[int], request_id: str, codes: dict | None = None) -> SimpleNamespace:
    """A Talker output as the engine sees it: ``token_ids`` are the K-step stop head's control ids."""
    mm: dict[str, object] = {"meta": {"finished": torch.tensor(False)}}
    if codes is not None:
        mm.update(codes)
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=[0, 0, 0],
        outputs=[SimpleNamespace(token_ids=generated, multimodal_output=mm)],
        multimodal_output=None,
    )


def _codec_step(frames: list[int], valid: list[bool] | None = None) -> dict[str, object]:
    """``codes.audio`` with the device-side validity mask, as the Talker publishes it."""
    step: dict[str, object] = {"codes": {"audio": torch.tensor(frames, dtype=torch.long).reshape(-1, 1)}}
    if valid is not None:
        step["meta"] = {"codec_frame_valid": torch.tensor(valid)}
    return step


def test_the_talker_trace_uses_the_recorded_handoff_only_for_traced_sessions() -> None:
    plugin = _plugin()
    traced, other = _request_id("s-trace"), _request_id("s-other")
    talker = _talker_output([0, 0, 1], traced)

    token_trace.record_handoff(traced, [9625, 374], closes_text=False)  # not traced yet: dropped
    plugin.token_trace_started(session_id="s-trace")
    try:
        token_trace.record_handoff(other, [1], closes_text=False)  # another, untraced session: never recorded
        token_trace.record_handoff(traced, [9625, 374], closes_text=False)
        trace = plugin.unit_token_trace(
            stage_id=1, output=talker, context=None, cursor={}, runtime_config={}, steps=[[41, 42], [6560]]
        )
        assert trace == {
            "stage": "talker",
            "input": [9625, 374, AUDIO_BOS],
            "output": [[41, "s3:41"], [42, "s3:42"], [6560, "s3:6560"]],
        }
        fallback = plugin.unit_token_trace(
            stage_id=1, output=talker, context=None, cursor={}, runtime_config={}, steps=[]
        )
        assert fallback is not None and fallback["input"] == [[0, "placeholder:0"]] * 3
        assert fallback["output"] == [], "the completion's control ids are never reported as codec frames"
        assert token_trace.pop_handoff(other) is None
    finally:
        plugin.token_trace_stopped(session_id="s-trace")
    assert token_trace.pop_handoff(traced) is None


@pytest.mark.parametrize(
    ("handoff", "closes_text", "expected"),
    [
        ([9625, 374], False, [9625, 374, AUDIO_BOS]),  # a streaming condition
        ([9625, 374, 151717], True, [9625, 374, 151717, TEXT_EOS, AUDIO_BOS]),  # a turn end whose text ends a sentence
        ([9625, 151717], False, [9625, 151717, AUDIO_BOS]),  # a turn end cut off mid-sentence
        ([], True, [TEXT_EOS, AUDIO_BOS]),  # an empty condition
    ],
    ids=["streaming", "turn-end-sentence", "turn-end-mid-sentence", "empty"],
)
def test_the_talker_input_ends_with_the_boundary_the_talker_appends(
    handoff: list[int], closes_text: bool, expected: list[object]
) -> None:
    request_id = _request_id("s-boundary")
    token_trace.start("s-boundary")
    try:
        token_trace.record_handoff(request_id, handoff, closes_text=closes_text)
        assert token_trace.pop_handoff(request_id) == expected
    finally:
        token_trace.stop("s-boundary")


def test_the_talker_boundary_ids_are_the_checkpoints_when_its_tts_config_names_them() -> None:
    """A checkpoint whose Talker uses other boundary ids (a model built on the MiniCPM-o pipeline)
    is traced with those: the plugin reads them as the Talker does and passes them to the trace."""
    assert token_trace.talker_boundary_ids(None) == (151692, 151687)
    assert token_trace.talker_boundary_ids(SimpleNamespace(audio_bos_token_id=8)) == (151692, 8)
    named = SimpleNamespace(text_eos_token_id=7, audio_bos_token_id=8)
    assert token_trace.talker_boundary_ids(named) == (7, 8)
    request_id = _request_id("s-other-checkpoint")
    token_trace.start("s-other-checkpoint", boundary_ids=(7, 8))
    try:
        token_trace.record_handoff(request_id, [9625], closes_text=True)
        assert token_trace.pop_handoff(request_id) == [9625, [7, "<text_eos>"], [8, "<audio_bos>"]]
    finally:
        token_trace.stop("s-other-checkpoint")
    plugin = _plugin()
    assert plugin._talker_boundary_ids == (151692, 151687), "the released checkpoint's until a session is prepared"
    plugin._talker_boundary_ids = (7, 8)
    plugin.token_trace_started(session_id="s-other-checkpoint")
    try:
        token_trace.record_handoff(request_id, [], closes_text=False)
        assert token_trace.pop_handoff(request_id) == [[8, "<audio_bos>"]]
    finally:
        plugin.token_trace_stopped(session_id="s-other-checkpoint")


def test_the_talker_output_is_the_codec_frames_each_output_handed_to_code2wav() -> None:
    """K-step shape: the completion's ids are the stop head's 0/1, the frames travel in ``codes.audio``."""
    plugin = _plugin()
    request_id = _request_id("s-kstep")
    prefill = _talker_output([], request_id)
    decode = _talker_output([0], request_id, _codec_step([5838, 12], valid=[True, False]))  # MRv2 rows: one valid
    kstep = _talker_output([0, 0], request_id, _codec_step([77, 78, 79], valid=[True, True, True]))
    unmasked = _talker_output([0, 0, 1], request_id, _codec_step([80]))  # a path without the mask
    no_frames = _talker_output([0, 0, 1], request_id, _codec_step([], valid=[]))  # a control-only step

    assert plugin.unit_token_trace_step(stage_id=0, output=decode) is None, "the Thinker's ids are its completion's"
    assert plugin.unit_token_trace_step(stage_id=1, output=prefill) is None
    assert plugin.unit_token_trace_step(stage_id=1, output=decode) == [5838]
    assert plugin.unit_token_trace_step(stage_id=1, output=kstep) == [77, 78, 79]
    assert plugin.unit_token_trace_step(stage_id=1, output=unmasked) == [80]
    assert plugin.unit_token_trace_step(stage_id=1, output=no_frames) is None

    token_trace.start("s-kstep")
    try:
        token_trace.record_handoff(request_id, [9625], closes_text=False)
        trace = plugin.unit_token_trace(
            stage_id=1, output=unmasked, context=None, cursor={}, runtime_config={}, steps=[[5838], [77, 78, 79], [80]]
        )
    finally:
        token_trace.stop("s-kstep")
    assert trace == {
        "stage": "talker",
        "input": [9625, AUDIO_BOS],
        "output": [[c, f"s3:{c}"] for c in (5838, 77, 78, 79, 80)],
    }


def _code2wav_output(request_id: str, codec_ids: list[int], *, last: bool, turn_id: int = 0) -> SimpleNamespace:
    """A Code2Wav chunk as the orchestrator hands it to the runner, echoing the frames it decoded."""
    output = tts_output(request_id, samples=24000, text="hi", tts_is_last_chunk=last, turn_id=turn_id)
    output.multimodal_output["meta.codec_ids"] = np.array(codec_ids, dtype=np.int64)
    return output


def test_the_code2wav_trace_is_the_frames_each_chunk_decoded() -> None:
    """Default deploy: the Talker's codec stream is visible only as what Code2Wav received and decoded."""
    plugin = _plugin()
    request_id = _request_id("s-c2w")
    flat = _code2wav_output(request_id, [5838, 412], last=False)
    nested = SimpleNamespace(
        request_id=request_id,
        outputs=[SimpleNamespace(multimodal_output={"audio": np.zeros(4), "meta": {"codec_ids": torch.tensor([77])}})],
        multimodal_output=None,
    )
    wire_rows = SimpleNamespace(  # the generation runner's per-request rows, before the runner splits them
        request_id=request_id,
        outputs=[SimpleNamespace(multimodal_output={"meta.codec_ids": [torch.tensor([1]), torch.tensor([78, 79])]})],
        multimodal_output=None,
    )
    silent = _code2wav_output(request_id, [], last=True)

    assert token_trace.code2wav_codec_ids(flat) == [5838, 412]
    assert token_trace.code2wav_codec_ids(nested) == [77]
    assert token_trace.code2wav_codec_ids(wire_rows) == [78, 79]
    assert token_trace.code2wav_codec_ids(silent) == []
    assert plugin.unit_token_trace_step(stage_id=2, output=flat) is None, "final-stage outputs are traced directly"
    assert plugin.unit_token_trace(stage_id=2, output=flat, context=None, cursor={}, runtime_config={}, steps=[]) == {
        "stage": "code2wav",
        "input": [[5838, "s3:5838"], [412, "s3:412"]],
    }
    assert (
        plugin.unit_token_trace(stage_id=2, output=silent, context=None, cursor={}, runtime_config={}, steps=[]) is None
    )


def _speak_segment_end(request_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        finished=False,
        outputs=[SimpleNamespace(text="hi", token_ids=[151706, 9625, 151718], multimodal_output={})],
        multimodal_output={},
    )


async def test_a_traced_speaking_unit_reports_the_frames_of_every_talker_output_and_code2wav_chunk() -> None:
    """Through the session runner: Talker outputs arrive one per step (only the last ends the segment) and
    Code2Wav chunks one per window (none ends a segment); each is credited to the unit it belongs to."""
    h = await open_harness(
        extra_body={"clock": "input", "trace_tokens": True},
        runtime_config=DuplexSessionRuntimeConfig(enable_debug_events=True),
        stage_count=3,
    )
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        token_trace.record_handoff(request_id, [9625], closes_text=False)  # what the bridge does for a traced session
        h.deliver(_speak_segment_end(request_id), stage_id=0, segment_finished=True)
        h.deliver(_talker_output([], request_id), stage_id=1)
        h.deliver(_talker_output([0], request_id, _codec_step([5838, 12], valid=[True, False])), stage_id=1)
        h.deliver(_talker_output([0, 0], request_id, _codec_step([77, 78], valid=[True, True])), stage_id=1)
        h.deliver(
            _talker_output([0, 0, 1], request_id, _codec_step([79], valid=[True])), stage_id=1, segment_finished=True
        )
        # The next unit's Talker output must not be credited to this segment.
        h.deliver(_talker_output([0, 0, 1, 0], request_id, _codec_step([90], valid=[True])), stage_id=1)
        h.deliver(_code2wav_output(request_id, [5838, 77], last=False), stage_id=2)  # a full window
        events = await h.deliver_and_settle(_code2wav_output(request_id, [78, 79], last=True), stage_id=2)  # the flush

        (trace,) = [e.to_realtime() for e in events if e.type == "debug.unit_tokens"]
        assert trace["decision"] == "speak"
        assert [s["stage"] for s in trace["stages"]] == ["thinker", "talker", "code2wav"]
        talker, code2wav = trace["stages"][1], trace["stages"][2]
        assert [pair[0] for pair in talker["input"]] == [9625, 151687]
        assert talker["output"] == [[5838, "s3:5838"], [77, "s3:77"], [78, "s3:78"], [79, "s3:79"]], (
            "codes carried by the Talker's own outputs (an orchestrator-fed deployment)"
        )
        assert code2wav["input"] == [[5838, "s3:5838"], [77, "s3:77"], [78, "s3:78"], [79, "s3:79"]], (
            "the frames of every chunk credited to the unit, in one entry"
        )
        assert "output" not in code2wav
        assert events[-1].type == "input_audio_buffer.processed"
    finally:
        await close_harness(h)


async def test_a_resident_interruption_keeps_the_traced_units_and_their_ids_aligned() -> None:
    """MiniCPM-o cancels a reply with a control submission that keeps the request and its epoch
    (no abort, no new epoch; the sequence of ``test_resident_interruption``): the interrupted speaking
    unit still completes on the old turn's late Code2Wav output and is credited those frames, the
    control unit is traced as a listen unit of its own, and the next turn's Talker input is that
    turn's hand-off, not a shifted one."""
    h = await open_harness(
        plugin=_resident_plugin(False),
        extra_body={"clock": "input", "trace_tokens": True, "silence_continuation": False},
        runtime_config=DuplexSessionRuntimeConfig(enable_debug_events=True),
        stage_count=3,
    )
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        token_trace.record_handoff(request_id, [9], closes_text=False)
        h.deliver(_minicpmo_speak_segment_end(request_id), stage_id=0, segment_finished=True)
        h.deliver(
            _talker_output([0, 1], request_id, _codec_step([77], valid=[True])), stage_id=1, segment_finished=True
        )
        await h.deliver_and_settle(_code2wav_output(request_id, [77], last=False), stage_id=2)
        assert "debug.unit_tokens" not in [e.type for e in h.events], "the unit is still speaking"

        await h.run(commands.CancelResponse())
        assert h.session.epoch == 0 and not h.port.aborts, "a resident interruption, not a new epoch"
        await h.run(append_audio())
        await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        assert h.runner.run.pending_interruptions == 0 and h.session.turn_id == 1
        # The old turn's flush completes the interrupted unit, and is credited to it.
        await h.deliver_and_settle(_code2wav_output(request_id, [78], last=True), stage_id=2)
        token_trace.record_handoff(request_id, [10], closes_text=False)
        h.deliver(_minicpmo_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
        h.deliver(
            _talker_output([0, 1], request_id, _codec_step([90], valid=[True])), stage_id=1, segment_finished=True
        )
        await h.deliver_and_settle(_code2wav_output(request_id, [90], last=True, turn_id=1), stage_id=2)

        traces = [e.to_realtime() for e in h.events if e.type == "debug.unit_tokens"]
        assert [t["unit_index"] for t in traces] == [0, 1, 2]
        assert [t["decision"] for t in traces] == ["speak", "listen", "speak"]
        interrupted, control_unit, resumed = traces
        assert [s["stage"] for s in interrupted["stages"]] == ["thinker", "talker", "code2wav"]
        assert [pair[0] for pair in interrupted["stages"][1]["input"]] == [9, 151687]
        assert interrupted["stages"][2]["input"] == [[77, "s3:77"], [78, "s3:78"]], "the late flush is the unit's"
        assert [s["stage"] for s in control_unit["stages"]] == ["thinker"]
        assert [pair[0] for pair in control_unit["stages"][0]["output"]] == [THINKER_ONLY_LISTEN]
        assert [pair[0] for pair in resumed["stages"][1]["input"]] == [10, 151687], "the new turn's own hand-off"
        assert resumed["stages"][2]["input"] == [[90, "s3:90"]]
        acks = [e for e in h.events if e.type == "input_audio_buffer.processed"]
        assert [tuple(u["decision"] for u in ack.units) for ack in acks] == [("speak",), ("listen", "speak")]
        for trace, ack in zip(traces, [acks[0], acks[1], acks[1]], strict=True):
            assert h.events.index(next(e for e in h.events if e.to_realtime() == trace)) < h.events.index(ack)
        assert h.session.epoch == 0 and not h.port.aborts
    finally:
        await close_harness(h)


def test_a_new_epoch_drops_the_cancelled_epochs_handoffs_and_stop_drops_everything() -> None:
    old, new = _request_id("s-epoch", 0), _request_id("s-epoch", 1)
    token_trace.start("s-epoch")
    try:
        token_trace.record_handoff(old, [1, 2], closes_text=False)  # a barge-in aborts the Talker before it takes this
        token_trace.record_handoff(new, [3], closes_text=False)
        assert token_trace.pop_handoff(old) is None
        assert token_trace.pop_handoff(new) == [3, AUDIO_BOS]
        token_trace.record_handoff(new, [4], closes_text=False)
    finally:
        token_trace.stop("s-epoch")
    assert token_trace.pop_handoff(new) is None
