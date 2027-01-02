# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Server-side traces that join unit receipts to clock units."""

import pytest

from tests.engine.duplex import test_session_runner as runner_harness
from tests.engine.duplex.test_input_clock import _append, _clock, _plugin, _progress
from vllm_omni.engine.duplex.session.input_clock import InputClock, ReceiptTrace
from vllm_omni.protocol.duplex.events import DuplexEvent, InputUnitDone

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _receipt_clock():
    events: list[DuplexEvent] = []
    clock = InputClock(
        session_id="s", emit=events.extend, plugin=_plugin(), runtime_config=dict, clock=lambda: 0.0, receipts_only=True
    )
    return clock, events


def _complete_two_in_one_call(clock, events, *, zero_duration_between):
    """The last unit listens while unit 1 still speaks; unit 1's audio end then releases every receipt."""
    durations = [1_000_000, 0, 1_000_000] if zero_duration_between else [1_000_000, 1_000_000]
    for input_us in durations:
        clock.unit_submitted(clock.new_unit(input_us=input_us, epoch=0))
    _progress(clock, stage_id=0)
    for _ in durations[1:]:
        _progress(clock, stage_id=0, decision="listen")
    assert events == []
    _progress(clock, stage_id=1)


RECEIPTS = [(InputUnitDone, 1_000_000, "speak"), (InputUnitDone, 2_000_000, "listen")]


def _wire(events):
    return [(type(e), e.audio_end_us, e.decision) for e in events]


@pytest.mark.parametrize("zero_duration_between, last_seq", [(False, 2), (True, 3)])
def test_each_receipt_of_one_completion_names_its_own_unit(zero_duration_between, last_seq):
    clock, events = _receipt_clock()
    rows = []
    receipts_when_observed = []

    def observe(row):
        rows.append(row)
        receipts_when_observed.append(len(events))

    clock.on_receipt_trace = observe
    _complete_two_in_one_call(clock, events, zero_duration_between=zero_duration_between)
    assert rows == [ReceiptTrace("s", 1, 1_000_000), ReceiptTrace("s", last_seq, 2_000_000)]
    assert receipts_when_observed == [1, 2], "each receipt goes out before its trace"
    assert _wire(events) == RECEIPTS
    assert clock.dropped_receipt_traces == 0


@pytest.mark.parametrize("zero_duration_between, last_seq", [(False, 2), (True, 3)])
def test_an_observer_error_is_counted_and_never_reaches_the_receipts(zero_duration_between, last_seq):
    clock, events = _receipt_clock()
    rows = []

    def fail_first(row):
        if row.unit_seq == 1:
            raise RuntimeError("sink full")
        rows.append(row)

    clock.on_receipt_trace = fail_first
    _complete_two_in_one_call(clock, events, zero_duration_between=zero_duration_between)
    assert _wire(events) == RECEIPTS
    assert rows == [ReceiptTrace("s", last_seq, 2_000_000)]
    assert clock.dropped_receipt_traces == 1
    assert not clock.has_open_units()


@pytest.mark.parametrize("zero_duration_between", [False, True])
def test_receipts_are_unchanged_without_an_observer(zero_duration_between):
    clock, events = _receipt_clock()
    assert clock.on_receipt_trace is None
    _complete_two_in_one_call(clock, events, zero_duration_between=zero_duration_between)
    assert _wire(events) == RECEIPTS
    assert clock.dropped_receipt_traces == 0


def test_an_input_clocked_session_produces_no_trace():
    clock, sent = _clock()
    rows: list[ReceiptTrace] = []
    clock.on_receipt_trace = rows.append
    _append(clock)
    _progress(clock, stage_id=0, decision="listen")
    assert len(sent) == 1
    assert rows == []


@pytest.mark.asyncio
async def test_the_runner_binds_each_sessions_own_id(monkeypatch):
    harnesses = {}
    rows: dict[str, list[ReceiptTrace]] = {"a": [], "b": []}
    try:
        for session_id in rows:
            monkeypatch.setattr(runner_harness, "SESSION_ID", session_id)
            h = harnesses[session_id] = await runner_harness.open_harness(extra_body={"unit_receipts": True})
            h.runner._unit_tracker.on_receipt_trace = rows[session_id].append
        for session_id, h in harnesses.items():
            monkeypatch.setattr(runner_harness, "SESSION_ID", session_id)
            await h.run(runner_harness.append_audio())
        for session_id, h in harnesses.items():
            monkeypatch.setattr(runner_harness, "SESSION_ID", session_id)
            events = await h.deliver_and_settle(
                runner_harness.listen_output(h.stage0_request_id()), stage_id=0, segment_finished=True
            )
            assert events[-1].audio_end_us == 1_000_000
    finally:
        for h in harnesses.values():
            await runner_harness.close_harness(h)
    assert rows == {"a": [ReceiptTrace("a", 1, 1_000_000)], "b": [ReceiptTrace("b", 1, 1_000_000)]}


@pytest.mark.parametrize("receipt_first", [False, True])
def test_traces_join_append_mappings_by_unit_seq_in_either_order(receipt_first):
    """The seq of the trace is the one ``new_unit`` handed to the append, so a lost mapping shifts nothing."""
    clock, _ = _receipt_clock()
    traces: list[ReceiptTrace] = []
    clock.on_receipt_trace = traces.append
    mappings = {}
    for chunk in ("chunk-1", None, "chunk-3"):
        unit = clock.new_unit(input_us=1_000_000, epoch=0)
        if receipt_first:
            _progress(clock, stage_id=0, decision="listen")
            assert traces[-1].unit_seq == unit.seq
        clock.unit_submitted(unit)
        if chunk is not None:
            mappings["s", unit.seq] = chunk
        if not receipt_first:
            _progress(clock, stage_id=0, decision="listen")
    joined = [(row.audio_end_us, mappings.get((row.session_id, row.unit_seq))) for row in traces]
    assert joined == [(1_000_000, "chunk-1"), (2_000_000, None), (3_000_000, "chunk-3")]


def test_a_standalone_vision_receipt_is_traced_like_an_audio_receipt():
    clock, events = _receipt_clock()
    rows: list[ReceiptTrace] = []
    clock.on_receipt_trace = rows.append
    for input_us, frame_id in [(1_000_000, None), (0, "frame-1"), (1_000_000, None)]:
        unit = clock.new_unit(input_us=input_us, epoch=0)
        if frame_id is not None:
            unit.modality, unit.request_event_id = "vision", frame_id
        clock.unit_submitted(unit)
    _progress(clock, stage_id=0)
    _progress(clock, stage_id=0, decision="listen")
    _progress(clock, stage_id=0, decision="listen")
    _progress(clock, stage_id=1)
    assert [(e.audio_end_us, e.modality, e.request_event_id) for e in events] == [
        (1_000_000, None, None),
        (1_000_000, "vision", "frame-1"),
        (2_000_000, None, None),
    ]
    assert rows == [ReceiptTrace("s", 1, 1_000_000), ReceiptTrace("s", 2, 1_000_000), ReceiptTrace("s", 3, 2_000_000)]
    assert clock.dropped_receipt_traces == 0
