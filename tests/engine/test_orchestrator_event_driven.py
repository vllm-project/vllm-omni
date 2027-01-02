# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Event-driven orchestration loop tests (the default loop).

The scenario matrix in ``test_orchestrator.py`` and
``test_orchestrator_error_handling.py`` runs on both loops through their
parametrized ``orchestrator_factory``. This module holds the coverage specific
to the event-driven loop: reader reconcile on client swap and replica attach,
final-output delivery, and flag parsing.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import janus
import pytest
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.engine import orchestrator as orchestrator_module
from vllm_omni.engine.async_engine_utils import OutputQueueSink
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.messages import ShutdownRequestMessage
from vllm_omni.engine.orchestrator import (
    _event_driven_orch_enabled,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

from .test_orchestrator import (
    FakeOutputProcessor,
    FakeStageClient,
    OrchestratorFixture,
    RecordingOutputProcessor,
    _build_harness,
    _build_request_output,
    _build_stage_pools,
    _engine_core_outputs,
    _enqueue_add_request,
    _get_output_message,
    _sampling_params,
    _shutdown_orchestrator,
    _wait_for,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def orchestrator_factory(monkeypatch):
    """Harness factory pinned to the event-driven loop."""
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", "1")
    fixtures: list[OrchestratorFixture] = []

    def _factory(*args, **kwargs) -> OrchestratorFixture:
        fixture = _build_harness(*args, **kwargs)
        assert fixture.orchestrator._event_driven_orch is True
        fixtures.append(fixture)
        return fixture

    yield _factory

    for fixture in fixtures:
        if fixture.thread.is_alive():
            fixture.request_sync_q.put_nowait(ShutdownRequestMessage())
            fixture.thread.join(timeout=5)
        for q in fixture.queues:
            q.close()


# ---------------------------------------------------------------------------
# Event-driven-specific behavior
# ---------------------------------------------------------------------------


def test_flag_parsing(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", raising=False)
    assert _event_driven_orch_enabled() is True
    for value in ("1", "true", "True", "YES", "on"):
        monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", value)
        assert _event_driven_orch_enabled() is True
    for value in ("0", "false", "off", ""):
        monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", value)
        assert _event_driven_orch_enabled() is False


@pytest.mark.parametrize("value, expected", [(None, True), ("0", False)], ids=["unset", "opt-out"])
def test_default_is_event_driven_loop(monkeypatch, value, expected) -> None:
    """Without the env flag the harness runs the event-driven loop; ``0`` selects the legacy poll loop."""
    if value is None:
        monkeypatch.delenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", value)
    fixture = _build_harness([FakeStageClient(stage_type="llm", final_output=True)])
    try:
        assert fixture.orchestrator._event_driven_orch is expected
    finally:
        fixture.request_sync_q.put_nowait(ShutdownRequestMessage())
        fixture.thread.join(timeout=5)
        for q in fixture.queues:
            q.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", [True, False])
@pytest.mark.parametrize("types", [("add_request",), ("streaming_update",), ("add_request", "streaming_update")])
async def test_backlogged_admission_yields_to_output_reader(event_driven, types):
    queue: asyncio.Queue[SimpleNamespace | ShutdownRequestMessage] = asyncio.Queue()
    queue.put_nowait(SimpleNamespace(type=types[0], index=-1))

    def enqueue_burst():
        for i in range(16):
            queue.put_nowait(SimpleNamespace(type=types[i % len(types)], index=i))
        queue.put_nowait(ShutdownRequestMessage())

    admitted = []
    progress = []

    async def dispatch(msg):
        if isinstance(msg, ShutdownRequestMessage):
            return False
        if msg.index == -1:
            # Let the handler block on an empty queue before the next burst.
            asyncio.get_running_loop().call_soon(enqueue_burst)
            return True
        admitted.append(msg.index)
        if len(admitted) == 1:
            asyncio.get_running_loop().call_soon(lambda: progress.append(len(admitted)))
        return True

    orch = object.__new__(orchestrator_module.Orchestrator)
    orch.request_async_queue = queue
    orch._dispatch_message = dispatch
    orch._event_driven_orch = event_driven
    orch._shutdown_event = asyncio.Event()
    orch._shared_requests = orch.weight_sharing = None
    orch.stage_pools = []
    await orch._request_handler()
    await asyncio.sleep(0)
    assert admitted == list(range(16))
    assert progress == ([2] if event_driven else [16])


@pytest.mark.asyncio
async def test_backlogged_reader_preserves_output_order(orchestrator_factory):
    stage = FakeStageClient(stage_type="llm", final_output=True)
    processor = RecordingOutputProcessor()
    expected = [f"burst-{i}" for i in range(16)]
    for tag in expected:
        stage.push_engine_core_outputs(_engine_core_outputs(tag, 1.0))
    fixture = orchestrator_factory([stage], output_processors=[processor])
    try:
        await _wait_for(lambda: len(processor.process_calls) >= len(expected))
        assert [output.request_id for args, _ in processor.process_calls for output in args[0]] == expected
    finally:
        await _shutdown_orchestrator(fixture)


@pytest.mark.asyncio
async def test_diffusion_backlog_preserves_order_across_reconcile(orchestrator_factory, monkeypatch):
    stage = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    fixture = orchestrator_factory([stage])
    orch = fixture.orchestrator
    pool = orch.stage_pools[0]
    expected = [f"diff-{i}" for i in range(8)]
    received: list[str] = []

    async def collect(stage_id, replica_id, outputs):
        if not received:
            # Hold the pending-get delivery until the poller has queued the rest.
            await _wait_for(stage._diffusion_outputs.empty)
            pool.membership_listener()
        received.extend(output.request_id for output in outputs)

    try:
        monkeypatch.setattr(orch, "_handle_processed_outputs", collect)
        await _wait_for(lambda: pool.membership_listener is not None)
        pool.membership_listener()
        for tag in expected:
            stage.push_diffusion_output(OmniRequestOutput.from_diffusion(request_id=tag, images=[]))
        await _wait_for(lambda: len(received) >= len(expected))
    finally:
        await _shutdown_orchestrator(fixture)
    assert received == expected


@pytest.mark.asyncio
async def test_reader_reconcile_picks_up_swapped_client(orchestrator_factory) -> None:
    """Outputs from a replica whose client object was replaced still flow.

    The event-driven loop binds one reader task per client object; the
    periodic reconcile must respawn the reader when ``pool.clients[replica]``
    is swapped (replica replacement), otherwise the new client's outputs
    would never be drained.
    """
    stage0 = FakeStageClient(stage_type="llm", final_output=True)
    processor = FakeOutputProcessor(request_outputs=[_build_request_output("req-swap", token_ids=[3], finished=True)])
    orchestrator_fixture = orchestrator_factory([stage0], output_processors=[processor])
    request = SimpleNamespace(request_id="req-swap", prompt_token_ids=[1, 2])

    try:
        await _enqueue_add_request(
            orchestrator_fixture,
            request_id="req-swap",
            prompt=request,
            original_prompt={"prompt": "swap"},
            sampling_params_list=[_sampling_params()],
            final_stage_id=0,
        )
        await _wait_for(lambda: len(stage0.add_request_calls) == 1)

        # Swap in a fresh client for the same replica slot; keep the pool's
        # other wiring intact. The reconcile tick (0.5 s) must respawn the
        # reader bound to the new client object.
        pool = orchestrator_fixture.orchestrator.stage_pools[0]
        replacement = FakeStageClient(stage_type="llm", final_output=True)
        replacement.stage_id = stage0.stage_id
        replacement.replica_id = stage0.replica_id
        pool.clients[0] = replacement

        replacement.push_engine_core_outputs(_engine_core_outputs("swapped-raw", 1.0))

        output_msg = await _get_output_message(orchestrator_fixture, timeout=5.0)
        assert output_msg.request_id == "req-swap"
        assert output_msg.finished is True
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_type", ["llm", "diffusion"])
async def test_replacement_serves_after_old_client_queues_death(stage_type, orchestrator_factory, monkeypatch) -> None:
    request_id = "after-replacement"
    output_type = "text" if stage_type == "llm" else "image"
    old = FakeStageClient(stage_type=stage_type, final_output=True, final_output_type=output_type)
    new = FakeStageClient(stage_type=stage_type, final_output=True, final_output_type=output_type)
    processor = FakeOutputProcessor(request_outputs=[_build_request_output(request_id, token_ids=[3], finished=True)])
    pools = _build_stage_pools([[old]], output_processors=[processor])
    pool = pools[0]

    def fail_read():
        asyncio.get_running_loop().call_soon(lambda: pool.add_client("new", new, replica_id=0))
        raise EngineDeadError("old replica died")

    async def fail_llm_read():
        fail_read()

    monkeypatch.setattr(old, "get_output_async", fail_llm_read)
    monkeypatch.setattr(old, "get_diffusion_output_nowait", fail_read)
    fixture = orchestrator_factory([old], stage_pools=pools)
    try:
        await _wait_for(lambda: pool.clients[0] is not old)
        assert pool.clients[0] is new
        prompt = (
            SimpleNamespace(request_id=request_id, prompt_token_ids=[1]) if stage_type == "llm" else {"prompt": "draw"}
        )
        params = _sampling_params() if stage_type == "llm" else OmniDiffusionSamplingParams()
        await _enqueue_add_request(
            fixture,
            request_id=request_id,
            prompt=prompt,
            original_prompt={"prompt": "draw"},
            sampling_params_list=[params],
            final_stage_id=0,
        )
        await _wait_for(lambda: len(new.add_request_calls) == 1)
        if stage_type == "llm":
            new.push_engine_core_outputs(_engine_core_outputs(request_id, 1.0))
        else:
            new.push_diffusion_output(
                OmniRequestOutput.from_diffusion(request_id=request_id, images=[], final_output_type="image")
            )
        msg = await _get_output_message(fixture)
        assert msg.request_id == request_id
        assert msg.finished
        assert new.shutdown_calls == 0
    finally:
        await _shutdown_orchestrator(fixture)


@pytest.mark.asyncio
async def test_queued_metrics_belong_to_the_polling_client(orchestrator_factory, monkeypatch) -> None:
    old = FakeStageClient(stage_type="diffusion", final_output=True)
    new = FakeStageClient(stage_type="diffusion", final_output=True)
    pools = _build_stage_pools([[old]])
    key = orchestrator_module.metric_defs.DIFFUSION_SCHEDULER_WAITING_KEY
    metrics_id = orchestrator_module.DIFFUSION_METRICS_ONLY_REQUEST_ID
    stale = SimpleNamespace(request_id=metrics_id, metrics={key: 17})
    current = SimpleNamespace(request_id=metrics_id, metrics={key: 3})
    new.push_diffusion_output(current)

    def last_poll():
        asyncio.get_running_loop().call_soon(lambda: pools[0].add_client("new", new, replica_id=0))
        return stale

    monkeypatch.setattr(old, "get_diffusion_output_nowait", last_poll)
    fixture = orchestrator_factory([old], stage_pools=pools)
    try:
        await _wait_for(lambda: key not in current.metrics)
        assert stale.metrics == {key: 17}
        assert fixture.orchestrator._stage_replica_waiting[0, 0] == 3
    finally:
        await _shutdown_orchestrator(fixture)


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("abort_fails", [False, True])
async def test_abort_completion_respects_client_ownership(
    replace, abort_fails, orchestrator_factory, monkeypatch, mocker
) -> None:
    old = FakeStageClient(final_output=True)
    new = FakeStageClient(final_output=True)
    processor = FakeOutputProcessor()
    pools = _build_stage_pools([[old]], output_processors=[processor])
    pool = pools[0]
    dispatched = threading.Event()

    async def abort(request_ids):
        assert request_ids == ["abort-me"]
        await asyncio.sleep(0)
        if replace:
            pool.add_client("new", new, replica_id=0)
        asyncio.get_running_loop().call_soon(dispatched.set)
        if abort_fails:
            raise EngineDeadError("abort failed")

    monkeypatch.setattr(old, "abort_requests_async", abort)
    monkeypatch.setattr(
        processor,
        "process_outputs",
        lambda *args, **kwargs: SimpleNamespace(request_outputs=[], reqs_to_abort=["abort-me"]),
    )
    update_stats = mocker.spy(processor, "update_scheduler_stats")
    fixture = orchestrator_factory([old], stage_pools=pools)
    monkeypatch.setattr(fixture.orchestrator, "_prom_metrics", mocker.Mock())
    try:
        raw = _engine_core_outputs("abort-me", 1.0)
        raw.scheduler_stats = SimpleNamespace(num_waiting_reqs=7)
        old.push_engine_core_outputs(raw)
        await _wait_for(dispatched.is_set)
        assert pool.clients[0] is (new if replace else None if abort_fails else old)
        assert new.shutdown_calls == 0
        assert old.shutdown_calls == int(abort_fails and not replace)
        if replace or abort_fails:
            assert (0, 0) not in fixture.orchestrator._stage_replica_waiting
            update_stats.assert_not_called()
        else:
            assert fixture.orchestrator._stage_replica_waiting[0, 0] == 7
            update_stats.assert_called_once_with(raw.scheduler_stats)
    finally:
        await _shutdown_orchestrator(fixture)


@pytest.mark.asyncio
async def test_replica_attached_at_runtime_is_read_without_waiting_for_reconcile_tick(
    orchestrator_factory, monkeypatch
) -> None:
    """Attaching a replica wakes the dispatcher; its outputs must not wait for the periodic reconcile."""
    monkeypatch.setattr(orchestrator_module, "_ORCH_READER_RECONCILE_INTERVAL_S", 3600.0)
    stage0 = FakeStageClient(stage_type="llm", final_output=True)
    processor = RecordingOutputProcessor()
    orchestrator_fixture = orchestrator_factory([stage0], output_processors=[processor])

    try:
        pool = orchestrator_fixture.orchestrator.stage_pools[0]
        await _wait_for(lambda: pool.membership_listener is not None)
        attached = FakeStageClient(stage_type="llm", final_output=True)
        attached.replica_id = pool.add_client("tcp://replica-1", attached)
        assert attached.replica_id == 1

        attached.push_engine_core_outputs(_engine_core_outputs("attached-raw", 1.0))

        await _wait_for(lambda: len(processor.process_calls) == 1)
        assert [output.request_id for output in processor.process_calls[0][0][0]] == ["attached-raw"]
    finally:
        await _shutdown_orchestrator(orchestrator_fixture)
    assert pool.membership_listener is None


# ---------------------------------------------------------------------------
# Final-output delivery (OutputQueueSink -> AsyncOmniEngine.get_outputs_async)
# ---------------------------------------------------------------------------


def _drain_engine(alive: bool = True) -> AsyncOmniEngine:
    engine = object.__new__(AsyncOmniEngine)
    engine.output_queue = janus.Queue()
    engine._output_sink = OutputQueueSink(engine.output_queue.sync_q)
    engine.orchestrator_thread = SimpleNamespace(is_alive=lambda: alive)
    return engine


@pytest.mark.asyncio
async def test_output_drain_caps_the_batch() -> None:
    engine = _drain_engine()
    try:
        assert await engine.get_outputs_async(timeout=0.01) == []
        for i in range(5):
            engine._output_sink.put_nowait(i)
        assert await engine.get_outputs_async(timeout=1.0, max_messages=3) == [0, 1, 2]
        assert await engine.get_outputs_async(timeout=1.0, max_messages=3) == [3, 4]
    finally:
        engine.output_queue.close()


@pytest.mark.asyncio
async def test_output_drain_wakes_on_put_from_another_thread() -> None:
    """The orchestrator thread's put wakes the waiting serving loop, no polling."""
    engine = _drain_engine()
    try:
        timer = threading.Timer(0.05, engine._output_sink.put_nowait, args=("late-msg",))
        timer.start()
        loop = asyncio.get_running_loop()
        started = loop.time()
        msgs = await engine.get_outputs_async(timeout=5.0)
        timer.join()
        assert msgs == ["late-msg"]
        assert loop.time() - started < 1.0
    finally:
        engine.output_queue.close()


@pytest.mark.asyncio
async def test_output_drain_cancel_leaves_queued_messages() -> None:
    engine = _drain_engine(alive=True)
    try:
        reader = asyncio.ensure_future(engine.get_outputs_async(timeout=5.0))
        await asyncio.sleep(0.02)
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
        engine._output_sink.put_nowait("kept")
        assert await engine.get_outputs_async(timeout=1.0) == ["kept"]
    finally:
        engine.output_queue.close()


@pytest.mark.asyncio
async def test_output_drain_delivers_unannounced_message_before_dead_check() -> None:
    """A message queued without a wakeup is returned at timeout, not lost to the dead check."""
    engine = _drain_engine(alive=False)
    try:
        reader = asyncio.ensure_future(engine.get_outputs_async(timeout=0.1))
        await asyncio.sleep(0.02)  # reader is now waiting for a wakeup
        engine.output_queue.sync_q.put_nowait("fatal-error")  # bypasses the sink
        assert await reader == ["fatal-error"]
    finally:
        engine.output_queue.close()


@pytest.mark.asyncio
async def test_output_drain_raises_when_orchestrator_dead() -> None:
    engine = _drain_engine(alive=False)
    try:
        with pytest.raises(RuntimeError, match="Orchestrator died"):
            await engine.get_outputs_async(timeout=0.05)
    finally:
        engine.output_queue.close()


@pytest.mark.asyncio
async def test_output_drain_sink_shutdown_wakes_waiting_reader() -> None:
    """An exiting orchestrator thread shuts the sink down; a reader parked on an
    empty queue is woken and raises at once instead of waiting out ``timeout``
    (``is_alive`` is still True here, so only the shutdown can end the wait)."""
    engine = _drain_engine(alive=True)
    try:
        reader = asyncio.ensure_future(engine.get_outputs_async(timeout=5.0))
        await asyncio.sleep(0.02)
        assert not reader.done()
        loop = asyncio.get_running_loop()
        started = loop.time()
        timer = threading.Timer(0.05, engine._output_sink.shutdown)
        timer.start()
        with pytest.raises(RuntimeError, match="Orchestrator died"):
            await reader
        timer.join()
        assert loop.time() - started < 1.0
    finally:
        engine.output_queue.close()


@pytest.mark.asyncio
async def test_output_drain_delivers_fatal_before_shutdown_raises() -> None:
    """Mirrors a crash: the thread enqueues a fatal error, then shuts the sink
    down. The waiting reader gets the message first; the next read raises."""
    engine = _drain_engine(alive=True)
    try:
        reader = asyncio.ensure_future(engine.get_outputs_async(timeout=5.0))
        await asyncio.sleep(0.02)

        def _crash() -> None:
            engine._output_sink.put_nowait("fatal-error")
            engine._output_sink.shutdown()

        thread = threading.Thread(target=_crash)
        thread.start()
        assert await reader == ["fatal-error"]
        thread.join()
        with pytest.raises(RuntimeError, match="Orchestrator died"):
            await engine.get_outputs_async(timeout=1.0)
    finally:
        engine.output_queue.close()
