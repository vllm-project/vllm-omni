# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duplex session stats: per-step spans recorded in a stage process (RFC #8325)."""

from types import SimpleNamespace

import pytest
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_omni.core.sched import duplex_stage_work
from vllm_omni.core.sched.duplex_stage_work import (
    DuplexStageWorkRecorder,
    duplex_input_work,
    parse_perf_chunk,
    perf_chunk_from_buffer,
    request_perf_chunk,
    set_request_perf_chunk,
    stage_work_rows,
)
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _no_chunk_seen_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    # The flag is per process; reset it so each test starts like a fresh stage.
    monkeypatch.setattr(duplex_stage_work, "_perf_chunk_seen", False)


class _Clock:
    def __init__(self) -> None:
        self.now = 0

    def __call__(self) -> int:
        return self.now


def _request(request_id: str, chunk: list[int] | None) -> SimpleNamespace:
    duplex: dict[str, object] = {"epoch": 0, "seq": 9} if chunk is None else {"perf_chunk": chunk}
    return SimpleNamespace(request_id=request_id, model_intermediate_buffer={"duplex": duplex})


def _scheduled(*request_ids: str, new: tuple[str, ...] = ()) -> SimpleNamespace:
    return SimpleNamespace(
        num_scheduled_tokens={request_id: 1 for request_id in request_ids},
        scheduled_new_reqs=[SimpleNamespace(req_id=request_id) for request_id in new],
    )


def _step(recorder, clock, requests, *, begin: int, end: int, emit: tuple[str, ...]):
    scheduler_output = _scheduled(*requests, new=tuple(requests))
    clock.now = begin
    recorder.step_begin(scheduler_output, requests)
    clock.now = end
    outputs = {
        0: OmniEngineCoreOutputs(outputs=[OmniEngineCoreOutput(request_id=rid, new_token_ids=[]) for rid in emit])
    }
    recorder.step_end(scheduler_output, outputs, scheduler_output.num_scheduled_tokens)
    return {output.request_id: output for output in outputs[0].outputs}


def test_perf_chunk_is_read_from_the_duplex_envelope_and_validated() -> None:
    assert parse_perf_chunk([3, 7]) == (3, 7)
    assert parse_perf_chunk((3, 7)) == (3, 7)
    for invalid in (None, [1], [1, 2, 3], [True, 1], ["a", 1], "37"):
        assert parse_perf_chunk(invalid) is None
    assert perf_chunk_from_buffer({"duplex": {"perf_chunk": [0, 4]}}) == (0, 4)
    assert perf_chunk_from_buffer({"meta": {"duplex_perf_chunk": [1, 5]}}) == (1, 5)
    assert perf_chunk_from_buffer({"duplex": {"perf_chunk": [0, 4]}, "meta": {"duplex_perf_chunk": [1, 5]}}) == (0, 4)
    # The stage-0 envelope always has epoch/seq; without perf_chunk the request is not measured.
    assert perf_chunk_from_buffer({"duplex": {"epoch": 0, "seq": 4}}) is None
    assert perf_chunk_from_buffer({"meta": {"duplex_perf_chunk": [1]}}) is None
    assert perf_chunk_from_buffer(None) is None


def test_an_update_or_payload_retags_the_request_and_none_keeps_the_previous_chunk() -> None:
    request = _request("r", [0, 1])
    assert request_perf_chunk(request) == (0, 1)
    set_request_perf_chunk(request, (0, 2))
    assert request_perf_chunk(request) == (0, 2)
    set_request_perf_chunk(request, None)
    assert request_perf_chunk(request) == (0, 2)


def test_each_step_span_is_attached_to_that_steps_output_with_its_chunk() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    measured = _request("measured", [0, 1])
    other = _request("other", None)
    requests = {"measured": measured, "other": other}

    outputs = _step(recorder, clock, requests, begin=100, end=130, emit=("measured", "other"))

    assert outputs["measured"].stage_work == [[0, 1, 100, 30]]
    assert outputs["measured"].stage_work_tokens == (1, [(0, 1, 1)])
    assert outputs["other"].stage_work is None
    assert outputs["other"].stage_work_tokens is None
    # Shipped spans are not sent twice.
    assert _step(recorder, clock, requests, begin=200, end=210, emit=("measured",))["measured"].stage_work == [
        [0, 1, 200, 10]
    ]


def test_steps_without_an_output_are_held_and_coalesced_until_the_next_output() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    request = _request("r", [0, 1])
    requests = {"r": request}

    # Chunked prefill: no output for two touching steps.
    _step(recorder, clock, requests, begin=0, end=10, emit=())
    _step(recorder, clock, requests, begin=10, end=25, emit=())
    set_request_perf_chunk(request, (0, 2))
    outputs = _step(recorder, clock, requests, begin=40, end=50, emit=("r",))

    # The producing step's chunk comes last.
    assert outputs["r"].stage_work == [[0, 1, 0, 25], [0, 2, 40, 10]]
    assert outputs["r"].stage_work_tokens == (3, [(0, 1, 2), (0, 2, 1)])
    assert stage_work_rows(outputs["r"].stage_work) == [(0, 1, 0, 25), (0, 2, 40, 10)]


def test_async_scheduling_attributes_each_update_to_the_step_it_scheduled() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    request = _request("r", [0, 1])
    requests = {"r": request}
    first = _scheduled("r", new=("r",))
    second = _scheduled("r")
    first.num_scheduled_tokens["r"] = 17

    clock.now = 0
    recorder.step_begin(first, requests)
    first.num_scheduled_tokens["r"] = 1  # do not reread a changed schedule at completion
    set_request_perf_chunk(request, (0, 2))
    clock.now = 5
    recorder.step_begin(second, requests)
    clock.now = 20
    out_first = {0: OmniEngineCoreOutputs(outputs=[OmniEngineCoreOutput(request_id="r", new_token_ids=[])])}
    recorder.step_end(first, out_first, {"r"})
    clock.now = 30
    out_second = {0: OmniEngineCoreOutputs(outputs=[OmniEngineCoreOutput(request_id="r", new_token_ids=[])])}
    recorder.step_end(second, out_second, {"r"})

    assert out_first[0].outputs[0].stage_work == [[0, 1, 0, 20]]
    assert out_second[0].outputs[0].stage_work == [[0, 2, 5, 25]]
    assert out_first[0].outputs[0].stage_work_tokens == (1, [(0, 1, 17)])
    assert out_second[0].outputs[0].stage_work_tokens == (2, [(0, 2, 1)])


def test_completed_rows_are_request_local_and_flushed_once_over_msgpack() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    requests = {rid: _request(rid, [2, 3]) for rid in ("a", "b")}
    prefill = _scheduled("a", "b", new=("a", "b"))
    prefill.num_scheduled_tokens = {"a": 120, "b": 30}
    recorder.step_begin(prefill, requests)
    recorder.step_end(prefill, {}, {"b": 0, "a": 1})
    recorder.step_end(prefill, {}, {"a", "b"})  # already settled

    step = _scheduled("a", "b")
    step.num_scheduled_tokens["a"] = 4
    recorder.step_begin(step, requests)
    # Only one sample survives speculative rejection, but all four slots were scheduled.
    outputs = OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(request_id="a", new_token_ids=[9]),
            OmniEngineCoreOutput(request_id="b", new_token_ids=[]),
            OmniEngineCoreOutput(request_id="a", new_token_ids=[]),
        ]
    )
    recorder.step_end(step, {0: outputs}, {"b": 0, "a": 1})
    decoded = MsgpackDecoder(OmniEngineCoreOutputs).decode(MsgpackEncoder().encode(outputs))
    a, b, duplicate = decoded.outputs
    assert a.stage_work_tokens == (2, [(2, 3, 124)])
    assert b.stage_work_tokens == (2, [(2, 3, 31)])
    assert duplicate.stage_work_tokens is None
    next_step = _step(recorder, clock, requests, begin=10, end=12, emit=("a",))
    assert next_step["a"].stage_work_tokens == (3, [(2, 3, 1)])


def test_failed_kv_load_missing_row_and_abort_do_not_charge_a_retry() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    requests = {rid: _request(rid, [0, 1]) for rid in ("failed", "missing", "aborted")}
    step = _scheduled(*requests, new=tuple(requests))
    recorder.step_begin(step, requests)
    recorder.step_end(step, {}, {"failed", "aborted"}, {"failed"})
    # No carrier before abort. A replacement Request must not inherit pending work.
    requests["aborted"] = _request("aborted", [1, 1])
    outputs = _step(recorder, clock, requests, begin=1, end=2, emit=tuple(requests))
    assert outputs["failed"].stage_work_tokens == (2, [(0, 1, 1)])
    assert outputs["missing"].stage_work_tokens == (2, [(0, 1, 1)])
    assert outputs["aborted"].stage_work_tokens == (2, [(1, 1, 1)])


def test_input_work_is_claimed_once_even_when_the_next_update_arrives_before_step_end() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    request = _request("r", [0, 1])
    first = duplex_input_work(request.model_intermediate_buffer)
    assert first is not None and duplex_input_work(request.model_intermediate_buffer) is first
    step = _scheduled("r", new=("r",))
    clock.now = 30
    recorder.step_begin(step, {"r": request})
    first.spans.update([(10, 18), (16, 22), (25, 35), (35, 38)])
    request.model_intermediate_buffer = {"duplex": {"perf_chunk": [0, 2]}}
    second = duplex_input_work(request.model_intermediate_buffer)
    assert second is not None
    second.spans.add((40, 45))
    clock.now = 40
    recorder.step_end(step, {}, {"r"})
    output = _step(recorder, clock, {"r": request}, begin=50, end=55, emit=("r",))
    assert output["r"].stage_work == [[0, 1, 10, 12], [0, 1, 25, 15], [0, 2, 40, 5], [0, 2, 50, 5]]
    assert output["r"].stage_work_tokens == (2, [(0, 1, 1), (0, 2, 1)])
    assert _step(recorder, clock, {"r": request}, begin=60, end=65, emit=("r",))["r"].stage_work == [[0, 2, 60, 5]]
    off = {"duplex": {"epoch": 0, "seq": 1}}
    assert duplex_input_work(off) is None and list(off) == ["duplex"]


def test_a_stage_that_never_saw_a_chunk_id_only_checks_new_requests() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    unmeasured = {"a": _request("a", None)}

    # Collection off: the running request is not even looked up.
    recorder.step_begin(_scheduled("a", "missing"), unmeasured)
    assert recorder._in_flight == {}
    off = _step(recorder, clock, unmeasured, begin=1, end=2, emit=("a",))
    assert off["a"].stage_work_tokens is None
    assert vars(unmeasured["a"]) == vars(_request("a", None))

    # A measured request admitted later switches the stage on for good.
    requests = {**unmeasured, "m": _request("m", [0, 1])}
    recorder.step_begin(_scheduled("a", "m", new=("m",)), requests)
    assert len(recorder._in_flight) == 1


def test_an_update_carrying_a_chunk_id_also_switches_the_stage_on() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    request = _request("r", None)
    set_request_perf_chunk(request, (0, 3))
    outputs = _step(recorder, clock, {"r": request}, begin=0, end=4, emit=("r",))
    assert outputs["r"].stage_work == [[0, 3, 0, 4]]


def test_step_chunk_is_the_chunk_scheduled_even_after_a_queued_update_lands() -> None:
    clock = _Clock()
    recorder = DuplexStageWorkRecorder(clock=clock)
    talker = _request("talker", [0, 1])
    scheduler_output = _scheduled("talker", new=("talker",))
    recorder.step_begin(scheduler_output, {"talker": talker})
    # A resumable stop applies the queued chunk-2 update inside update_from_output,
    # before the chunk-1 output is saved for the connector.
    set_request_perf_chunk(talker, (0, 2))
    assert request_perf_chunk(talker) == (0, 2)
    assert recorder.step_chunk(scheduler_output, "talker") == (0, 1)
    assert recorder.step_chunk(scheduler_output, "unknown") is None
    assert recorder.step_chunk(_scheduled(), "talker") is None


def test_stage_work_rows_drop_malformed_rows() -> None:
    assert stage_work_rows([[0, 1, 2, 3], [0, 1], "x", [0, "a", 2, 3]]) == [(0, 1, 2, 3)]
    assert stage_work_rows(None) == []
