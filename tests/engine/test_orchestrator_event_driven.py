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
    Orchestrator,
    _event_driven_orch_enabled,
)
from vllm_omni.engine.stage_pool import StagePool

from .test_orchestrator import (
    FakeOutputProcessor,
    FakeStageClient,
    OrchestratorFixture,
    RecordingOutputProcessor,
    _build_harness,
    _build_request_output,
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
# Event-driven replica failover / stale EngineDeadError isolation
# ---------------------------------------------------------------------------


class _FailoverLLMPool:
    """Minimal LLM StagePool stand-in for deterministic event-driven failover tests."""

    is_current_client = StagePool.is_current_client

    def __init__(self, clients: list) -> None:
        self.stage_type = "llm"
        self.clients: list = list(clients)
        self.collect_stage_metrics = False
        self.membership_listener = None
        self._reader_done_events: dict[int, asyncio.Event] = {}
        self._hooked_tasks: set[int] = set()

    @property
    def num_replicas(self) -> int:
        return len(self.clients)

    def live_replica_ids(self) -> list[int]:
        return [i for i, c in enumerate(self.clients) if c is not None]

    def available_replica_ids(self) -> list[int]:
        return self.live_replica_ids()

    def _done_event_for(self, client) -> asyncio.Event:
        key = id(client)
        event = self._reader_done_events.get(key)
        if event is None:
            event = asyncio.Event()
            self._reader_done_events[key] = event
        return event

    async def wait_reader_done(self, client, *, timeout: float = 2.0) -> None:
        await asyncio.wait_for(self._done_event_for(client).wait(), timeout=timeout)

    async def read_llm_raw_output(self, client):
        task = asyncio.current_task()
        if task is not None:
            task_id = id(task)
            if task_id not in self._hooked_tasks:
                self._hooked_tasks.add(task_id)
                done_event = self._done_event_for(client)
                task.add_done_callback(lambda _t, ev=done_event: ev.set())
        return await client.get_output_async()

    def notify_membership_changed(self) -> None:
        if self.membership_listener is not None:
            self.membership_listener()

    def swap_client(self, replica_id: int, new_client, *, notify: bool = True) -> None:
        self.clients[replica_id] = new_client
        if notify:
            self.notify_membership_changed()


class _FailoverClient:
    def __init__(self, name: str, actions: list) -> None:
        self.name = name
        self._actions = list(actions)
        self.read_calls = 0

    async def get_output_async(self):
        self.read_calls += 1
        if not self._actions:
            await asyncio.Event().wait()
            return None
        action = self._actions.pop(0)
        return await action() if callable(action) else action


def _build_failover_orchestrator(pool: _FailoverLLMPool, monkeypatch: pytest.MonkeyPatch):
    """Construct a real Orchestrator with only dead-replica and output-processing seams hooked."""
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[],
        collect_stage_metrics=False,
    )
    evicted: list[tuple[int, int, str | None]] = []
    routed: list[tuple[int, int, object]] = []

    async def _handle_dead(stage_id: int, replica_id: int, exc: BaseException) -> None:
        evicted.append((stage_id, replica_id, getattr(pool.clients[replica_id], "name", None)))
        pool.clients[replica_id] = None

    async def _proc(stage_id: int, replica_id: int, raw_outputs, raw_terminal_request_ids):
        routed.append((stage_id, replica_id, raw_outputs))
        return []

    monkeypatch.setattr(orch, "_handle_dead_replica", _handle_dead)
    monkeypatch.setattr(orch, "_process_llm_stage_outputs", _proc)
    return orch, evicted, routed


def test_stage_pool_is_current_client() -> None:
    """StagePool.is_current_client verifies bounds, liveness, and client identity."""
    c1 = object()
    c2 = object()
    pool = StagePool.__new__(StagePool)
    pool.clients = [c1, None]

    assert pool.is_current_client(0, c1) is True
    assert pool.is_current_client(0, c2) is False
    assert pool.is_current_client(0, None) is True
    assert pool.is_current_client(1, None) is False
    assert pool.is_current_client(1, c1) is False
    assert pool.is_current_client(-1, c1) is False
    assert pool.is_current_client(2, c1) is False

    pool.clients[0] = c2
    assert pool.is_current_client(0, c1) is False
    assert pool.is_current_client(0, c2) is True


@pytest.mark.asyncio
async def test_stale_engine_dead_error_does_not_evict_replacement_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale EngineDeadError dequeued after client swap must not evict the replacement."""
    dispatcher_paused = asyncio.Event()
    resume_dispatcher = asyncio.Event()
    c1_fail_gate = asyncio.Event()
    c2_routed = asyncio.Event()

    async def c1_fail():
        await c1_fail_gate.wait()
        raise EngineDeadError("stale-client-1")

    c1 = _FailoverClient("client_1", ["INIT_FROM_C1", c1_fail])
    c2 = _FailoverClient("client_2", ["OUT_FROM_CLIENT2"])
    pool = _FailoverLLMPool([c1])
    orch, evicted, routed = _build_failover_orchestrator(pool, monkeypatch)

    orig_proc = orch._process_llm_stage_outputs

    async def _proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids):
        res = await orig_proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)
        if raw_outputs == "INIT_FROM_C1":
            dispatcher_paused.set()
            await asyncio.wait_for(resume_dispatcher.wait(), timeout=2.0)
        elif raw_outputs == "OUT_FROM_CLIENT2":
            c2_routed.set()
        return res

    monkeypatch.setattr(orch, "_process_llm_stage_outputs", _proc)

    task = asyncio.create_task(orch._orchestration_loop_event_driven())
    try:
        await asyncio.wait_for(dispatcher_paused.wait(), timeout=2.0)
        c1_fail_gate.set()
        await pool.wait_reader_done(c1)
        # Swap without waking reconcile first so the dispatcher dequeues the
        # stale EngineDeadError while client_2 already occupies slot 0.
        pool.swap_client(0, c2, notify=False)
        resume_dispatcher.set()
        await asyncio.wait_for(c2_routed.wait(), timeout=2.0)
    finally:
        resume_dispatcher.set()
        orch._shutdown_event.set()
        await asyncio.wait_for(task, timeout=2.0)

    assert evicted == []
    assert pool.clients[0] is c2
    assert routed == [(0, 0, "INIT_FROM_C1"), (0, 0, "OUT_FROM_CLIENT2")]


@pytest.mark.asyncio
async def test_dead_reader_before_swap_does_not_strand_replacement_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reconcile waking after an old reader exited must still spawn a reader for the new client."""
    dispatcher_paused = asyncio.Event()
    resume_dispatcher = asyncio.Event()
    c1_fail_gate = asyncio.Event()
    c2_routed = asyncio.Event()

    async def c1_die():
        await c1_fail_gate.wait()
        raise EngineDeadError("dead-before-swap")

    c1 = _FailoverClient("client_1", ["FIRST_FROM_C1", c1_die])
    c2 = _FailoverClient("client_2", ["OUT_FROM_CLIENT2"])
    pool = _FailoverLLMPool([c1])
    orch, evicted, routed = _build_failover_orchestrator(pool, monkeypatch)

    orig_proc = orch._process_llm_stage_outputs

    async def _proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids):
        res = await orig_proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)
        if raw_outputs == "FIRST_FROM_C1":
            dispatcher_paused.set()
            await asyncio.wait_for(resume_dispatcher.wait(), timeout=2.0)
        elif raw_outputs == "OUT_FROM_CLIENT2":
            c2_routed.set()
        return res

    monkeypatch.setattr(orch, "_process_llm_stage_outputs", _proc)

    task = asyncio.create_task(orch._orchestration_loop_event_driven())
    try:
        await asyncio.wait_for(dispatcher_paused.wait(), timeout=2.0)
        c1_fail_gate.set()
        await pool.wait_reader_done(c1)
        # Swap and fire membership_listener while reader_1 is already done().
        pool.swap_client(0, c2, notify=True)
        resume_dispatcher.set()
        await asyncio.wait_for(c2_routed.wait(), timeout=2.0)
    finally:
        resume_dispatcher.set()
        orch._shutdown_event.set()
        await asyncio.wait_for(task, timeout=2.0)

    assert evicted == []
    assert pool.clients[0] is c2
    assert routed == [(0, 0, "FIRST_FROM_C1"), (0, 0, "OUT_FROM_CLIENT2")]


@pytest.mark.asyncio
async def test_unreplaced_dead_client_is_evicted_once_without_respawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """A genuine EngineDeadError on an unreplaced client evicts it once without respawn."""
    evicted_event = asyncio.Event()
    probe_gate = asyncio.Event()
    probe_routed = asyncio.Event()

    async def c1_die():
        raise EngineDeadError("real-death")

    async def probe_out():
        await probe_gate.wait()
        return "PROBE_OK"

    c1 = _FailoverClient("client_1", [c1_die])
    c_probe = _FailoverClient("client_probe", [probe_out])
    pool = _FailoverLLMPool([c1, c_probe])
    orch, evicted, routed = _build_failover_orchestrator(pool, monkeypatch)

    orig_handle_dead = orch._handle_dead_replica
    orig_proc = orch._process_llm_stage_outputs

    async def _handle_dead(stage_id, replica_id, exc):
        await orig_handle_dead(stage_id, replica_id, exc)
        evicted_event.set()

    async def _proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids):
        res = await orig_proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)
        if raw_outputs == "PROBE_OK":
            probe_routed.set()
        return res

    monkeypatch.setattr(orch, "_handle_dead_replica", _handle_dead)
    monkeypatch.setattr(orch, "_process_llm_stage_outputs", _proc)

    task = asyncio.create_task(orch._orchestration_loop_event_driven())
    try:
        await asyncio.wait_for(evicted_event.wait(), timeout=2.0)
        # Force another reconcile + dispatch turn via a healthy sibling replica.
        pool.notify_membership_changed()
        probe_gate.set()
        await asyncio.wait_for(probe_routed.wait(), timeout=2.0)
    finally:
        orch._shutdown_event.set()
        await asyncio.wait_for(task, timeout=2.0)

    assert evicted == [(0, 0, "client_1")]
    assert pool.clients[0] is None
    assert c1.read_calls == 1
    assert routed == [(0, 1, "PROBE_OK")]


@pytest.mark.asyncio
async def test_stale_processing_engine_dead_error_does_not_evict_replacement_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EngineDeadError raised while processing a stale client's output must not evict its replacement."""
    c2_routed = asyncio.Event()
    c1 = _FailoverClient("client_1", ["STALE_OUTPUT"])
    c2 = _FailoverClient("client_2", ["GOOD_OUTPUT"])
    pool = _FailoverLLMPool([c1])
    orch, evicted, routed = _build_failover_orchestrator(pool, monkeypatch)

    async def _proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids):
        if raw_outputs == "STALE_OUTPUT":
            pool.swap_client(0, c2)
            raise EngineDeadError("stale-processing-error")
        routed.append((stage_id, replica_id, raw_outputs))
        if raw_outputs == "GOOD_OUTPUT":
            c2_routed.set()
        return []

    monkeypatch.setattr(orch, "_process_llm_stage_outputs", _proc)

    task = asyncio.create_task(orch._orchestration_loop_event_driven())
    try:
        await asyncio.wait_for(c2_routed.wait(), timeout=2.0)
    finally:
        orch._shutdown_event.set()
        await asyncio.wait_for(task, timeout=2.0)

    assert evicted == []
    assert pool.clients[0] is c2
    assert routed == [(0, 0, "GOOD_OUTPUT")]


class _FailoverDiffusionPool:
    """Minimal diffusion StagePool stand-in for stale queued-metrics failover tests."""

    is_current_client = StagePool.is_current_client

    def __init__(self, clients: list) -> None:
        self.stage_type = "diffusion"
        self.clients: list = list(clients)
        self.collect_stage_metrics = False
        self.membership_listener = None

    @property
    def num_replicas(self) -> int:
        return len(self.clients)

    def live_replica_ids(self) -> list[int]:
        return [i for i, c in enumerate(self.clients) if c is not None]

    def available_replica_ids(self) -> list[int]:
        return self.live_replica_ids()

    def poll_diffusion_output(self, replica_id: int):
        client = self.clients[replica_id]
        return None if client is None else client.poll_output()

    async def process_diffusion_output(self, output):
        return output

    def record_output_timestamps(self, outputs) -> None:
        return None

    def swap_client(self, replica_id: int, new_client) -> None:
        self.clients[replica_id] = new_client
        if self.membership_listener is not None:
            self.membership_listener()


class _FailoverDiffusionClient:
    def __init__(self, name: str, outputs: list, *, on_drained: asyncio.Event | None = None) -> None:
        self.name = name
        self._outputs = list(outputs)
        self._on_drained = on_drained

    def poll_output(self):
        if self._outputs:
            return self._outputs.pop(0)
        if self._on_drained is not None:
            self._on_drained.set()
        return None


@pytest.mark.asyncio
async def test_stale_queued_diffusion_metrics_do_not_overwrite_replacement_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale metrics-only diffusion event queued before swap must not restore waiting counts on the replacement."""
    waiting_key = orchestrator_module.metric_defs.DIFFUSION_SCHEDULER_WAITING_KEY
    metrics_only_id = orchestrator_module.DIFFUSION_METRICS_ONLY_REQUEST_ID

    dispatcher_paused = asyncio.Event()
    resume_dispatcher = asyncio.Event()
    stale_metrics_queued = asyncio.Event()
    c2_routed = asyncio.Event()

    c1 = _FailoverDiffusionClient(
        "diff_1",
        [
            SimpleNamespace(request_id="req-1", metrics={waiting_key: 2}),
            SimpleNamespace(request_id=metrics_only_id, metrics={waiting_key: 9}),
        ],
        on_drained=stale_metrics_queued,
    )
    c2 = _FailoverDiffusionClient(
        "diff_2",
        [SimpleNamespace(request_id="req-2", metrics={})],
    )
    pool = _FailoverDiffusionPool([c1])
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[],
        collect_stage_metrics=False,
    )
    routed: list[tuple[int, int, str]] = []

    async def _process_diffusion(output):
        if output.request_id == "req-1":
            dispatcher_paused.set()
            await asyncio.wait_for(resume_dispatcher.wait(), timeout=2.0)
        return output

    async def _handle_processed(stage_id: int, replica_id: int, outputs: list) -> None:
        for out in outputs:
            routed.append((stage_id, replica_id, out.request_id))
            if out.request_id == "req-2":
                c2_routed.set()

    monkeypatch.setattr(pool, "process_diffusion_output", _process_diffusion)
    monkeypatch.setattr(orch, "_handle_processed_outputs", _handle_processed)

    task = asyncio.create_task(orch._orchestration_loop_event_driven())
    try:
        await asyncio.wait_for(dispatcher_paused.wait(), timeout=2.0)
        assert orch._stage_replica_waiting.get((0, 0)) == 2
        await asyncio.wait_for(stale_metrics_queued.wait(), timeout=2.0)
        # Detach clears waiting stats and installs replacement diff_2 in slot 0
        # while diff_1's metrics-only event is still queued in ready_q.
        orch._remove_stage_replica_waiting(0, 0)
        pool.swap_client(0, c2)
        resume_dispatcher.set()
        await asyncio.wait_for(c2_routed.wait(), timeout=2.0)
    finally:
        resume_dispatcher.set()
        orch._shutdown_event.set()
        await asyncio.wait_for(task, timeout=2.0)

    assert (0, 0) not in orch._stage_replica_waiting
    assert pool.clients[0] is c2
    assert routed == [(0, 0, "req-1"), (0, 0, "req-2")]


@pytest.mark.asyncio
async def test_stale_queued_llm_output_is_dropped_after_client_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An LLM output queued by an old client before swap must not be processed under the replacement slot."""
    dispatcher_paused = asyncio.Event()
    resume_dispatcher = asyncio.Event()
    stale_queued = asyncio.Event()
    c2_routed = asyncio.Event()

    async def mark_stale_queued():
        stale_queued.set()
        await asyncio.Event().wait()

    c1 = _FailoverClient("client_1", ["INIT_FROM_C1", "STALE_FROM_C1", mark_stale_queued])
    c2 = _FailoverClient("client_2", ["OUT_FROM_CLIENT2"])
    pool = _FailoverLLMPool([c1])
    orch, evicted, routed = _build_failover_orchestrator(pool, monkeypatch)

    orig_proc = orch._process_llm_stage_outputs

    async def _proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids):
        res = await orig_proc(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)
        if raw_outputs == "INIT_FROM_C1":
            dispatcher_paused.set()
            await asyncio.wait_for(resume_dispatcher.wait(), timeout=2.0)
        elif raw_outputs == "OUT_FROM_CLIENT2":
            c2_routed.set()
        return res

    monkeypatch.setattr(orch, "_process_llm_stage_outputs", _proc)

    task = asyncio.create_task(orch._orchestration_loop_event_driven())
    try:
        await asyncio.wait_for(dispatcher_paused.wait(), timeout=2.0)
        await asyncio.wait_for(stale_queued.wait(), timeout=2.0)
        pool.swap_client(0, c2, notify=True)
        resume_dispatcher.set()
        await asyncio.wait_for(c2_routed.wait(), timeout=2.0)
    finally:
        resume_dispatcher.set()
        orch._shutdown_event.set()
        await asyncio.wait_for(task, timeout=2.0)

    assert evicted == []
    assert pool.clients[0] is c2
    assert routed == [(0, 0, "INIT_FROM_C1"), (0, 0, "OUT_FROM_CLIENT2")]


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
