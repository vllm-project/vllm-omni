# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Raw stage outputs keep each step's tokens next to the time that produced them."""

from contextlib import asynccontextmanager
from queue import Queue
from types import SimpleNamespace

import pytest

from tests.engine.duplex.test_session_runner import SESSION_ID, append_audio, close_harness, open_harness
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.core.sched.duplex_stage_work import DuplexStageWorkRecorder, set_request_perf_chunk
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.session import runner as runner_module
from vllm_omni.engine.duplex.session.perf_ledger import StageStepTrace
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator, DuplexOrchestratorRequestState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


@asynccontextmanager
async def _open_session():
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        await h.run(append_audio())
        yield h
    finally:
        await close_harness(h)


@pytest.fixture
async def session():
    async with _open_session() as h:
        yield h


def _output(tokens, stage_work=None):
    return OmniEngineCoreOutput(request_id="r", new_token_ids=tokens, stage_work=stage_work)


def _recorded_outputs(steps):
    """Real recorder output for ``(begin, end, tokens)`` steps of chunk (0, 1); None emits nothing."""
    times = iter([t for begin, end, _ in steps for t in (begin, end)])
    recorder = DuplexStageWorkRecorder(clock=lambda: next(times))
    request = SimpleNamespace(request_id="r", model_intermediate_buffer=None)
    set_request_perf_chunk(request, (0, 1))
    outputs = []
    for _, _, tokens in steps:
        scheduled = SimpleNamespace(scheduled_new_reqs=(), num_scheduled_tokens={"r": 1})
        recorder.step_begin(scheduled, {"r": request})
        emitted = [_output(tokens)] if tokens else []
        recorder.step_end(scheduled, {0: OmniEngineCoreOutputs(outputs=emitted)})
        outputs += emitted
    return outputs


def _collect(h, outputs, stage_id=0):
    orchestrator = SimpleNamespace(session_manager=SimpleNamespace(runners={SESSION_ID: h.runner}))
    state = DuplexOrchestratorRequestState.__new__(DuplexOrchestratorRequestState)
    state.session_id, state.pending_perf_chunks, state.stage_output_chunks = SESSION_ID, {}, {}
    for output in outputs:
        DuplexOrchestrator._collect_duplex_stage_work(orchestrator, stage_id, output, state)


async def test_steps_stay_apart_although_the_ledger_joins_them(session):
    traces: list[StageStepTrace] = []
    session.runner.on_stage_step = traces.append
    origin = session.session.perf.opened_at_ns
    steps = [(origin, origin + 5, None), (origin + 5, origin + 20, [7]), (origin + 20, origin + 23, [8])]
    _collect(session, _recorded_outputs(steps))
    assert traces == [
        StageStepTrace(SESSION_ID, 0, 0, (7,), ((0, 1, origin, 20),)),
        StageStepTrace(SESSION_ID, 0, 1, (8,), ((0, 1, origin + 20, 3),)),
    ]
    (turn,) = session.session.perf.snapshot()["turns"]
    assert turn["chunks"][0]["stage_work"] == [{"stage_id": 0, "spans": [[0, 23]]}]


async def test_an_observer_error_is_logged_once_and_the_ledger_still_records(session, monkeypatch):
    def fail(step):
        raise RuntimeError("sink full")

    logged: list[tuple] = []
    monkeypatch.setattr(runner_module.logger, "exception", lambda *args: logged.append(args))
    session.runner.on_stage_step = fail
    origin = session.session.perf.opened_at_ns
    _collect(session, _recorded_outputs([(origin, origin + 4, [7]), (origin + 4, origin + 9, [8])]))
    assert (session.runner.dropped_stage_steps, len(logged)) == (2, 1)
    (turn,) = session.session.perf.snapshot()["turns"]
    assert turn["chunks"][0]["stage_work"] == [{"stage_id": 0, "spans": [[0, 9]]}]


async def test_work_from_an_earlier_chunk_keeps_its_own_row_in_order(session):
    traces: list[StageStepTrace] = []
    session.runner.on_stage_step = traces.append
    rows = [(0, 1, 100, 5), (0, 2, 105, 7)]
    _collect(session, [_output([7], rows)], stage_id=1)
    assert traces == [StageStepTrace(SESSION_ID, 1, 0, (7,), tuple(rows))]


async def test_numbering_continues_after_a_barge_in(session):
    traces: list[StageStepTrace] = []
    session.runner.on_stage_step = traces.append
    _collect(session, [_output([7], [(0, 1, 100, 5)])])
    await session.run(commands.BargeIn())
    assert session.session.fence.epoch == 1
    _collect(session, [_output([8], [(1, 1, 110, 5)])])
    assert [(record.record_seq, record.spans[0][0]) for record in traces] == [(0, 0), (1, 1)]


async def test_a_report_without_spans_is_not_a_record(session):
    traces: list[StageStepTrace] = []
    session.runner.on_stage_step = traces.append
    session.runner.on_stage_work((), token_ids=[7])
    _collect(session, [_output([8], [(0, 1, 100, 5)])])
    assert [(record.record_seq, record.token_ids) for record in traces] == [(0, (8,))]


async def test_a_full_queue_leaves_a_gap_only_where_it_dropped_a_record(session):
    """One bounded queue for two sessions, as in a collector that serves a whole benchmark process."""
    records: Queue[StageStepTrace] = Queue(maxsize=3)

    def step(h, token, stage_id=0):
        _collect(h, [_output([token], [(0, 1, token, 1)])], stage_id)

    async with _open_session() as other:
        session.runner.on_stage_step = other.runner.on_stage_step = records.put_nowait
        step(session, 10)
        step(session, 11, stage_id=1)
        step(other, 20)
        step(session, 12)
        kept = [records.get_nowait() for _ in range(3)]
        step(session, 13)
        step(session, 14, stage_id=1)
        step(other, 21)
        kept += [records.get_nowait() for _ in range(3)]

        assert (session.runner.dropped_stage_steps, other.runner.dropped_stage_steps) == (1, 0)
    assert {record.token_ids[0]: (record.stage_id, record.record_seq) for record in kept} == {
        10: (0, 0),
        13: (0, 2),
        11: (1, 0),
        14: (1, 1),
        20: (0, 0),
        21: (0, 1),
    }
