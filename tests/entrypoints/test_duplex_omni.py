# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""``DuplexOmni`` / ``DuplexSessionHandle``: the thin Python API over a fake engine."""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest
from vllm.lora.request import LoRARequest

from tests.engine.duplex.test_process_engine import fake_factory
from tests.entrypoints.test_omni_entrypoints import FakeAsyncOmniEngine
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import (
    AudioDelta,
    DuplexEvent,
    SessionClosed,
    SessionCreated,
    SessionExpired,
)
from vllm_omni.engine.duplex.messages import (
    DuplexControlResultMessage,
    DuplexSessionError,
    DuplexSessionEventMessage,
)
from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
from vllm_omni.engine.duplex.session.weight_sync_fence import DuplexWeightSyncFence, DuplexWeightSyncInProgressError
from vllm_omni.engine.messages import ErrorMessage
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.duplex_omni import DuplexOmni, DuplexSessionHandle
from vllm_omni.entrypoints.omni_base import OmniEngineDeadError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class FakeDuplexEngine(FakeAsyncOmniEngine):
    """The engine surface ``DuplexOmni`` uses; every call is recorded."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.duplex_session_config = DuplexSessionRuntimeConfig(max_sessions=2)
        self.duplex_capabilities = DuplexCapabilities(supports_session_resume=True)
        self.opened: list[tuple[str, DuplexSessionConfig]] = []
        self.outputs: dict[str, DuplexOutputBuffer] = {}
        self.closed: list[tuple[str, str]] = []
        self.resumed: list[tuple[str, int]] = []
        #: The control id of every resume RPC, in order (a replay repeats one).
        self.resume_control_ids: list[str | None] = []
        #: Per session: the control id that produced the current lease generation, and that generation.
        self.lease: dict[str, tuple[str | None, int]] = {}
        #: How many resume RPCs, after applying the resume, answer with a
        #: timeout: the engine landed it but the waiter never saw the result.
        self.resume_timeouts_remaining = 0
        self.touched: list[tuple[str, str]] = []
        #: The lease-generation fence of every detach, in order (``None`` = unfenced).
        self.detach_generations: list[int | None] = []
        #: When set, ``resume_session_async`` parks on it after signalling ``resume_started``:
        #: the engine has applied the resume, its result has not reached the caller.
        self.resume_gate: asyncio.Event | None = None
        self.resume_started = asyncio.Event()
        self.commands: list[tuple[str, commands.DuplexCommand]] = []
        self.open_error: DuplexSessionError | None = None
        self.close_error: DuplexSessionError | None = None
        #: The real fence: the overrides under test are the engine's frontend.
        self.duplex_weight_sync_fence = DuplexWeightSyncFence()
        self.stage_pools[0].stage_vllm_config = SimpleNamespace(weight_transfer_config={"backend": "ipc"})

    def _result(self, operation: str, session_id: str, **fields: Any) -> DuplexControlResultMessage:
        return DuplexControlResultMessage(control_id="c", operation=operation, session_id=session_id, ok=True, **fields)

    async def open_session_async(
        self, session_id, session_config, *, output_buffer, timeout=None, wait_for_closing_slot=True
    ):
        self.opened.append((session_id, session_config))
        if self.open_error is not None:
            raise self.open_error
        self.outputs[session_id] = output_buffer
        return self._result(
            "open",
            session_id,
            capabilities=self.duplex_capabilities,
            public_session={"id": session_id, "idle_timeout_s": 7},
            lease_generation=0,
        )

    async def close_session_async(self, session_id, *, reason="client_close", timeout=None):
        self.closed.append((session_id, reason))
        if self.close_error is not None:
            raise self.close_error
        # The runner emits session.closed before answering the RPC.
        self.emit(session_id, SessionClosed(reason=reason))
        return self._result("close", session_id)

    async def resume_session_async(self, session_id, *, expected_lease_generation, control_id=None, timeout=None):
        self.resumed.append((session_id, expected_lease_generation))
        self.resume_control_ids.append(control_id)
        resumed_by, generation = self.lease.get(session_id, (None, 0))
        if control_id is not None and control_id == resumed_by:
            # The engine's replay answer: the generation this resume produced.
            # Its answer can be lost to a timeout exactly like the first one.
            if self.resume_timeouts_remaining > 0:
                self.resume_timeouts_remaining -= 1
                raise DuplexSessionError("duplex resume timed out", code="timeout", retryable=True)
            return self._result("resume", session_id, lease_generation=generation)
        if expected_lease_generation != generation:
            raise DuplexSessionError("duplex lease generation mismatch", code="session_resume_conflict")
        generation += 1
        self.lease[session_id] = (control_id, generation)
        if self.resume_gate is not None:
            self.resume_started.set()
            await self.resume_gate.wait()
        if self.resume_timeouts_remaining > 0:
            self.resume_timeouts_remaining -= 1
            raise DuplexSessionError("duplex resume timed out", code="timeout", retryable=True)
        return self._result("resume", session_id, lease_generation=generation)

    async def touch_session_async(self, session_id, *, activity, expected_lease_generation=None, timeout=None):
        self.touched.append((session_id, activity))
        if activity == "detach":
            self.detach_generations.append(expected_lease_generation)
        return self._result("touch", session_id)

    async def submit_command_async(self, session_id, command):
        self.commands.append((session_id, command))

    def emit(self, session_id: str, event: DuplexEvent) -> None:
        # The session manager binds the session identity to every event it emits.
        event = replace(event, session_id=session_id)
        if isinstance(event, SessionClosed):
            self.outputs.pop(session_id, None)
            self.output_q.put(DuplexSessionEventMessage(session_id=session_id, event=event))
        elif session_id in self.outputs:
            self.outputs[session_id].put(event)


def _make_omni(monkeypatch: pytest.MonkeyPatch) -> tuple[DuplexOmni, FakeDuplexEngine]:
    engine = FakeDuplexEngine()
    monkeypatch.setattr("vllm_omni.entrypoints.duplex_omni.DuplexOmniEngine", lambda *args, **kwargs: engine)
    monkeypatch.setattr("vllm_omni.entrypoints.omni_base.omni_snapshot_download", lambda model, *, revision=None: model)
    return DuplexOmni("dummy-model"), engine


async def _collect(handle: DuplexSessionHandle, count: int, *, timeout_s: float = 2.0) -> list[DuplexEvent]:
    events: list[DuplexEvent] = []

    async def consume() -> None:
        async for event in handle.events():
            events.append(event)
            if len(events) >= count:
                break

    await asyncio.wait_for(consume(), timeout=timeout_s)
    return events


@pytest.mark.asyncio
async def test_open_session_allocates_the_id_and_ignores_client_ids(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session({"session_id": "mine", "id": "mine-too", "instructions": "hi"})

        assert handle.session_id.startswith("duplex-") and len(handle.session_id) == len("duplex-") + 32
        assert handle.session_id != "mine"
        ((session_id, config),) = engine.opened
        assert session_id == handle.session_id
        assert engine.outputs[session_id] is handle._outbox
        assert isinstance(config, DuplexSessionConfig)
        assert config.model == "dummy-model" and config.instructions == "hi"
        assert handle.capabilities is engine.duplex_capabilities
        assert handle.public_session["id"] == handle.session_id
        assert omni.sessions == {handle.session_id: handle}
        assert omni.get_session(handle.session_id) is handle
        assert omni.active_session_count() == 1

        second = await omni.open_session(DuplexSessionConfig(instructions="typed"))
        assert second.session_id != handle.session_id
        assert engine.opened[1][1].model == "dummy-model"
        assert omni.duplex_session_config.max_sessions == 2
        assert omni.duplex_capabilities.supports_session_resume is True
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_events_skips_audio_invalidated_after_dequeue(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        output = engine.outputs[handle.session_id]
        original_get = output.get

        async def get_then_invalidate() -> DuplexEvent | None:
            event = await original_get()
            if isinstance(event, AudioDelta) and event.response_id == "cancelled":
                output.invalidate("cancelled", through_epoch=0)
            return event

        monkeypatch.setattr(output, "get", get_then_invalidate)
        engine.emit(handle.session_id, AudioDelta(response_id="cancelled", epoch=0, delta="old"))
        engine.emit(handle.session_id, AudioDelta(response_id="current", epoch=1, delta="new"))

        events = await _collect(handle, 1)

        assert isinstance(events[0], AudioDelta)
        assert events[0].response_id == "current" and events[0].delta == "new"
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_open_failure_drops_the_pending_handle_and_raises_the_engine_code(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    engine.open_error = DuplexSessionError("full", code="resource_exhausted", retryable=True)
    try:
        with pytest.raises(DuplexSessionError) as excinfo:
            await omni.open_session()
        assert excinfo.value.code == "resource_exhausted"
        assert omni.sessions == {}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_events_are_routed_to_their_handle_and_end_on_session_closed(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        engine.emit("duplex-unknown", AudioDelta(delta="zzz"))  # dropped
        engine.emit(handle.session_id, SessionCreated(session={"id": handle.session_id}))
        engine.emit(handle.session_id, AudioDelta(response_id="r1", delta="abc"))
        engine.emit(handle.session_id, SessionClosed(reason="client_close"))

        events = await _collect(handle, 10)

        assert [event.type for event in events] == ["session.created", "response.output_audio.delta", "session.closed"]
        assert events[0].session_id == handle.session_id
        assert handle.closed and handle.close_reason == "client_close"
        assert await handle.wait_closed() == "client_close"
        assert handle.session_id not in omni.sessions
        with pytest.raises(DuplexSessionError) as excinfo:
            await handle.submit(commands.Heartbeat())
        assert excinfo.value.code == "session_closed"
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_events_is_single_consumer_but_may_be_reentered(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        engine.emit(handle.session_id, AudioDelta(delta="one"))
        first = handle.events()
        assert (await first.__anext__()).type == "response.output_audio.delta"
        with pytest.raises(RuntimeError, match="active events"):
            await handle.events().__anext__()
        await first.aclose()

        engine.emit(handle.session_id, SessionExpired(reason="idle_ttl_expired"))
        events = await _collect(handle, 1)
        assert events[0].type == "session.expired" and events[0].is_terminal
        assert handle.closed and handle.close_reason == "idle_ttl_expired"
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_close_session_waits_for_the_typed_session_closed_event(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        consumer = asyncio.create_task(_collect(handle, 1))
        await handle.close(reason="done")

        assert engine.closed == [(handle.session_id, "done")]
        assert handle.closed and handle.close_reason == "done"
        assert (await consumer)[0].type == "session.closed"
        # Idempotent: a second close is a no-op.
        await omni.close_session(handle.session_id)
        assert len(engine.closed) == 1
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_close_failure_marks_the_handle_closed_and_propagates(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    engine.close_error = DuplexSessionError("boom", code="engine_error")
    try:
        handle = await omni.open_session()
        with pytest.raises(DuplexSessionError, match="boom"):
            await omni.close_session(handle.session_id)
        assert handle.closed
        # A failed close must not leave a dead handle shadowing the id.
        assert omni.sessions == {}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_engine_death_ends_every_session_handle(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        engine.output_q.put(ErrorMessage(error="orchestrator died", fatal=True))

        await asyncio.wait_for(handle.wait_closed(), timeout=2.0)
        assert handle.closed
        assert "engine_dead" in (handle.close_reason or "")
        assert omni.sessions == {}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_resume_detach_and_touch_forward_to_the_engine(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        resumed = await omni.resume_session(handle.session_id, expected_lease_generation=0)
        assert resumed is handle and handle.lease_generation == 1
        assert engine.resumed == [(handle.session_id, 0)]

        await omni.detach_session(handle.session_id)
        await omni.touch_session(handle.session_id, activity="heartbeat")
        assert engine.touched == [(handle.session_id, "detach"), (handle.session_id, "heartbeat")]

        for call in (
            omni.resume_session("duplex-nope", expected_lease_generation=0),
            omni.detach_session("duplex-nope"),
        ):
            with pytest.raises(DuplexSessionError) as excinfo:
                await call
            assert excinfo.value.code == "unknown_session"
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_handle_wrappers_build_typed_commands_in_caller_order(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        await handle.append_audio(b"\x00\x01", sample_rate_hz=16000, is_speech=True)
        await handle.commit(create_response=True)
        await handle.create_response({"instructions": "x"})
        await handle.cancel_response("resp-1")
        await handle.barge_in()
        await handle.ack_playback(120.7, response_id="resp-1", committed_ms=100)
        await handle.update({"temperature": 0.2})
        await handle.create_item({"id": "item_1", "type": "message"}, previous_item_id="root")
        await handle.delete_item("item_1")
        await handle.truncate_item("item_1", audio_end_ms=50)
        await handle.signal_turn("user_started", {"x": 1})
        await handle.heartbeat()

        submitted = [command for session_id, command in engine.commands if session_id == handle.session_id]
        assert [type(command) for command in submitted] == [
            commands.AppendAudio,
            commands.Commit,
            commands.CreateResponse,
            commands.CancelResponse,
            commands.BargeIn,
            commands.AckPlayback,
            commands.UpdateSession,
            commands.CreateItem,
            commands.DeleteItem,
            commands.TruncateItem,
            commands.SignalTurn,
            commands.Heartbeat,
        ]
        append, commit, create, cancel, _, ack, update, item, delete, truncate, signal, _ = submitted
        assert append.audio == b"\x00\x01" and append.sample_rate_hz == 16000 and append.is_speech is True
        assert commit.create_response is True and commit.final is True
        assert create.options == {"instructions": "x"}
        assert cancel.response_id == "resp-1"
        assert ack.played_ms == 120 and ack.committed_ms == 100 and ack.response_id == "resp-1"
        assert update.patch == {"temperature": 0.2}
        assert item.previous_item_id == "root" and item.item["id"] == "item_1"
        assert delete.item_id == "item_1"
        assert truncate.audio_end_ms == 50
        assert signal.event == "user_started" and signal.signal_payload == {"x": 1}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_shutdown_closes_every_handle(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    first = await omni.open_session()
    second = await omni.open_session()

    omni.shutdown()

    assert first.closed and second.closed
    assert first.close_reason == "shutdown"
    assert omni.sessions == {}
    assert engine.shutdown_called


@pytest.mark.asyncio
async def test_executor_shutdown_closes_session_opened_before_admission_closes(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    first = await omni.open_session()
    loop = asyncio.get_running_loop()
    at_handoff = asyncio.Event()
    proceed = threading.Event()
    shutdown_frontend = omni._shutdown_frontend_from_executor

    def hold_handoff(serving_loop):
        loop.call_soon_threadsafe(at_handoff.set)
        assert proceed.wait(timeout=5)
        shutdown_frontend(serving_loop)

    monkeypatch.setattr(omni, "_shutdown_frontend_from_executor", hold_handoff)
    shutdown = asyncio.create_task(asyncio.to_thread(omni.shutdown))
    try:
        await asyncio.wait_for(at_handoff.wait(), timeout=5)
        late = await omni.open_session()
        proceed.set()
        await asyncio.wait_for(shutdown, timeout=5)
        for handle in (first, late):
            assert await asyncio.wait_for(handle.wait_closed(), timeout=1) == "shutdown"
        assert not omni.sessions
        with pytest.raises(OmniEngineDeadError, match="shutting down"):
            await omni.open_session()
        assert len(engine.opened) == 2
    finally:
        proceed.set()
        await shutdown
        omni.shutdown()


@pytest.mark.asyncio
async def test_detach_session_forwards_the_lease_generation_fence(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        await omni.detach_session(handle.session_id, expected_lease_generation=3)
        await omni.detach_session(handle.session_id)
        assert engine.detach_generations == [3, None]
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_a_resume_cancelled_mid_rpc_is_adopted_and_detached_once_it_lands(monkeypatch) -> None:
    """The resume RPC runs in an executor: cancelling its waiter does not stop the engine.

    Without compensation the engine ends up with the lease resumed (no
    disconnect grace) for a connection that is gone, and the handle keeps the
    old generation, so a later reconnect resumes against a stale lease. The
    outcome has to be observed off the cancelled task: adopt the generation
    the resume produced and detach exactly that lease.
    """
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        engine.resume_gate = asyncio.Event()
        resume = asyncio.create_task(omni.resume_session(handle.session_id, expected_lease_generation=0))
        await asyncio.wait_for(engine.resume_started.wait(), timeout=10.0)

        resume.cancel()
        with pytest.raises(asyncio.CancelledError):
            await resume
        # Nothing to give back yet: the engine has not answered.
        assert handle.lease_generation == 0
        assert engine.detach_generations == []

        engine.resume_gate.set()
        await asyncio.gather(*list(omni._resume_compensations))
        assert handle.lease_generation == 1, "the generation the resume produced is adopted"
        assert engine.touched == [(handle.session_id, "detach")]
        assert engine.detach_generations == [1], "the detach is fenced on that generation"
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_a_resume_cancelled_then_timed_out_is_settled_by_replaying_it(monkeypatch) -> None:
    """A timeout after the cancel leaves the outcome unknown: the resume is replayed under its id.

    The engine may have applied the resume after the waiter gave up, and the
    RPC router drops the late answer. Replaying the same control id makes the
    engine report the generation that resume produced (or land it now), so
    the handle adopts the real generation and the lease is detached again.
    """
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        engine.resume_gate = asyncio.Event()
        engine.resume_timeouts_remaining = 1
        resume = asyncio.create_task(omni.resume_session(handle.session_id, expected_lease_generation=0))
        await asyncio.wait_for(engine.resume_started.wait(), timeout=10.0)

        resume.cancel()
        with pytest.raises(asyncio.CancelledError):
            await resume
        engine.resume_gate.set()
        await asyncio.gather(*list(omni._resume_compensations))

        assert len(engine.resume_control_ids) == 2, "the resume was replayed once"
        assert engine.resume_control_ids[0] == engine.resume_control_ids[1] is not None
        assert engine.lease[handle.session_id][1] == 1, "the replay did not resume a second time"
        assert handle.lease_generation == 1
        assert engine.detach_generations == [1]
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_an_abandoned_resume_is_settled_through_the_callers_callback(monkeypatch) -> None:
    """A caller that owns attachments decides what the landed generation means; DuplexOmni does not detach."""
    omni, engine = _make_omni(monkeypatch)
    try:
        handle = await omni.open_session()
        settled: list[int] = []

        async def on_abandoned(lease_generation: int) -> None:
            settled.append(lease_generation)

        engine.resume_gate = asyncio.Event()
        resume = asyncio.create_task(
            omni.resume_session(handle.session_id, expected_lease_generation=0, on_abandoned=on_abandoned)
        )
        await asyncio.wait_for(engine.resume_started.wait(), timeout=10.0)
        resume.cancel()
        with pytest.raises(asyncio.CancelledError):
            await resume
        engine.resume_gate.set()
        await asyncio.gather(*list(omni._resume_compensations))

        assert settled == [1]
        assert handle.lease_generation == 1
        assert engine.detach_generations == [], "the callback owns the decision"
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_an_abandoned_resume_keeps_replaying_across_repeated_timeouts(monkeypatch) -> None:
    """A replay can time out too; giving up then would reopen the lost-answer window.

    The engine applied the resume, the abandoned RPC and the first replay both
    lose their answers to timeouts, the second replay is answered: the handle
    adopts the generation and the lease is settled, with the lease bumped once.
    """
    omni, engine = _make_omni(monkeypatch)
    try:
        omni._resume_replay_backoff_s = (0.01, 0.02)
        handle = await omni.open_session()
        engine.resume_gate = asyncio.Event()
        engine.resume_timeouts_remaining = 2
        resume = asyncio.create_task(omni.resume_session(handle.session_id, expected_lease_generation=0))
        await asyncio.wait_for(engine.resume_started.wait(), timeout=10.0)

        resume.cancel()
        with pytest.raises(asyncio.CancelledError):
            await resume
        engine.resume_gate.set()
        await asyncio.wait_for(asyncio.gather(*list(omni._resume_compensations)), timeout=5.0)

        assert len(engine.resume_control_ids) == 3, "the abandoned RPC, a replay that timed out, the replay answered"
        assert len(set(engine.resume_control_ids)) == 1
        assert engine.lease[handle.session_id][1] == 1, "the lease was bumped once"
        assert handle.lease_generation == 1
        assert engine.detach_generations == [1]
    finally:
        omni.shutdown()


# --------------------------------------------------------------------------- #
# Weight-sync fence                                                           #
# --------------------------------------------------------------------------- #

_LORA = LoRARequest("adapter", 7, "/nonexistent")
_WEIGHT_SYNC_CALLS: dict[str, tuple[Any, ...]] = {
    "start_weight_update": ("update-1",),
    "update_weights": ({"chunk": 0},),
    "finish_weight_update": ("weights-1",),
    "add_lora": (_LORA,),
    "remove_lora": (7,),
}


def _patch_weight_sync_base(
    monkeypatch: pytest.MonkeyPatch,
    omni: DuplexOmni,
    *,
    fail: frozenset[str] = frozenset(),
    fail_once: frozenset[str] = frozenset(),
    probe: Callable[[], bool | None] | None = None,
) -> dict[str, list[tuple[tuple[Any, ...], bool | None]]]:
    """Stand in for ``AsyncOmni``'s weight-sync methods: record ``(args, fence armed during the call)``."""

    def armed() -> bool:
        return omni.duplex_weight_sync_state()["armed"]

    observe = armed if probe is None else probe
    remaining_once = set(fail_once)
    calls: dict[str, list[tuple[tuple[Any, ...], bool | None]]] = {}
    for name in _WEIGHT_SYNC_CALLS:

        async def method(self: AsyncOmni, *args: Any, name: str = name) -> bool | dict[str, str]:
            calls[name].append((args, observe()))
            if name in fail:
                raise RuntimeError("boom")
            if name in remaining_once:
                remaining_once.remove(name)
                raise RuntimeError("boom")
            if name == "start_weight_update":
                return {"outcome": "IN_PROGRESS"}
            return True

        calls[name] = []
        monkeypatch.setattr(AsyncOmni, name, method)
    return calls


def _appending(engine: FakeDuplexEngine, session_id: str) -> None:
    """One completed stage submit for ``session_id``: the model channel's own sequence."""
    engine.duplex_weight_sync_fence.begin_submit(session_id)
    engine.duplex_weight_sync_fence.end_submit(session_id, submitted=True)


@pytest.mark.asyncio
async def test_weight_sync_entry_points_refuse_while_a_session_has_appended_data(monkeypatch) -> None:
    """Each fenced entry point raises ``weight_sync_sessions_open``, reaches no base method, and disarms."""
    omni, engine = _make_omni(monkeypatch)
    calls = _patch_weight_sync_base(monkeypatch, omni)
    try:
        handle = await omni.open_session()
        _appending(engine, handle.session_id)
        for name, args in _WEIGHT_SYNC_CALLS.items():
            with pytest.raises(DuplexSessionError) as excinfo:
                await getattr(omni, name)(*args)
            error = excinfo.value
            assert (error.code, error.retryable, error.session_id) == ("weight_sync_sessions_open", True, None)
            assert name in str(error)
            assert handle.session_id in str(error)
        with pytest.raises(DuplexSessionError) as excinfo:
            await omni.update_weights(request=WeightTransferUpdateRequest(update_info={"chunk": 0}))
        assert excinfo.value.code == "weight_sync_sessions_open"
        assert calls == {name: [] for name in _WEIGHT_SYNC_CALLS}
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": [handle.session_id]}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("untouched", [True, False])
async def test_abort_only_reopens_duplex_input_for_untouched_weights(monkeypatch, untouched: bool) -> None:
    omni, engine = _make_omni(monkeypatch)

    async def rpc(method, args=()):
        if method == "abort_weight_update":
            assert args == ("first",)
            return untouched
        return True

    monkeypatch.setattr(omni, "_weight_transfer_rpc", rpc)
    try:
        await omni.start_weight_update("first")
        receipt = await omni.abort_weight_update("first")
        assert receipt["inference_ready"] is untouched
        fence = engine.duplex_weight_sync_fence
        assert (fence.refusal() is None) is untouched
        assert fence.failed is not untouched
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_duplex_committed_receipt_does_not_rearm_fence(monkeypatch) -> None:
    from vllm_omni.errors import WeightUpdateConflictError

    omni, engine = _make_omni(monkeypatch)

    async def rpc(method, args=()):
        if method == "finish_weight_update_with_id":
            assert args == ("first",)
        return True

    monkeypatch.setattr(omni, "_weight_transfer_rpc", rpc)
    try:
        await omni.start_weight_update("first")
        await omni.update_weights({"update_id": "first", "chunk": 0})
        receipt = await omni.finish_weight_update("7", update_id="first")
        assert receipt == await omni.start_weight_update("first")
        with pytest.raises(WeightUpdateConflictError):
            await omni.finish_weight_update("8", update_id="first")
        assert omni.weight_transfer_status()["inference_ready"]
        assert engine.duplex_weight_sync_fence.refusal() is None
    finally:
        omni.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("untouched", [True, False])
async def test_duplex_chunk_failure_tracks_automatic_abort(monkeypatch, untouched: bool) -> None:
    from vllm_omni.errors import WeightUpdateUnavailableError

    omni, engine = _make_omni(monkeypatch)

    async def rpc(method, args=()):
        if method == "update_weights":
            raise RuntimeError("chunk failed")
        return untouched

    monkeypatch.setattr(omni, "_weight_transfer_rpc", rpc)
    try:
        await omni.start_weight_update("first")
        with pytest.raises(RuntimeError, match="chunk failed"):
            await omni.update_weights({"update_id": "first", "names": ["weight"]})
        assert omni.weight_transfer_status()["inference_ready"] is untouched
        refusal = engine.duplex_weight_sync_fence.refusal()
        if untouched:
            assert refusal is None
        else:
            assert omni.weight_transfer_status()["requires_recovery"]
            assert "recreate the rollout engine" in str(refusal)
            with pytest.raises(DuplexSessionError, match="recreate the rollout engine"):
                await omni.add_lora(*_WEIGHT_SYNC_CALLS["add_lora"])
            with pytest.raises(WeightUpdateUnavailableError):
                await omni.start_weight_update("retry")
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_allowed_weight_sync_calls_forward_to_the_base_with_the_fence_armed(monkeypatch) -> None:
    """No session appended data: each call reaches ``AsyncOmni`` with its arguments, the fence armed across it."""
    omni, engine = _make_omni(monkeypatch)
    calls = _patch_weight_sync_base(monkeypatch, omni)
    try:
        await omni.start_weight_update("update-1")
        await omni.start_weight_update()
        await omni.update_weights({"chunk": 0})
        await omni.update_weights({"chunk": 1})
        await omni.finish_weight_update("weights-1")
        assert await omni.add_lora(_LORA) is True
        assert await omni.remove_lora(7) is True
        assert calls == {
            "start_weight_update": [(("update-1",), True), ((None,), True)],
            "update_weights": [(({"chunk": 0},), True), (({"chunk": 1},), True)],
            "finish_weight_update": [(("weights-1", None), True)],
            "add_lora": [((_LORA,), True)],
            "remove_lora": [((7,), True)],
        }
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": []}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "marks_dirty"),
    [
        ("start_weight_update", False),
        ("update_weights", True),
        ("finish_weight_update", True),
        ("add_lora", False),
        ("remove_lora", False),
    ],
)
async def test_only_a_failed_weight_write_leaves_the_fence_dirty(
    monkeypatch: pytest.MonkeyPatch, operation: str, marks_dirty: bool
) -> None:
    omni, engine = _make_omni(monkeypatch)
    _patch_weight_sync_base(monkeypatch, omni, fail=frozenset({operation}))
    try:
        if marks_dirty:
            await omni.start_weight_update("update-1")
        with pytest.raises(RuntimeError, match="boom"):
            await getattr(omni, operation)(*_WEIGHT_SYNC_CALLS[operation])
        assert omni.duplex_weight_sync_state() == {"armed": marks_dirty, "dirty": marks_dirty, "sessions": []}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["update_weights", "finish_weight_update"])
async def test_failed_weight_write_without_open_start_reports_armed_and_refuses_input(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """A failed weight write or finish outside an open start session still refuses input, so ``armed`` is True."""
    omni, engine = _make_omni(monkeypatch)
    _patch_weight_sync_base(monkeypatch, omni, fail=frozenset({operation}))
    try:
        fence = engine.duplex_weight_sync_fence
        with pytest.raises(RuntimeError, match="boom"):
            await getattr(omni, operation)(*_WEIGHT_SYNC_CALLS[operation])
        assert fence.updating is False
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": True, "sessions": []}
        refusal = fence.refusal()
        assert isinstance(refusal, DuplexWeightSyncInProgressError)
        assert refusal.code == "weight_sync_in_progress"
        with pytest.raises(DuplexWeightSyncInProgressError) as excinfo:
            fence.begin_submit("duplex-append")
        assert excinfo.value.code == "weight_sync_in_progress"
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_open_update_session_refuses_input_and_lora_until_finish_weight_update(monkeypatch) -> None:
    """After ``start_weight_update`` succeeds, input and LoRA stay refused until ``finish_weight_update`` succeeds."""
    omni, engine = _make_omni(monkeypatch)
    calls = _patch_weight_sync_base(monkeypatch, omni)
    try:
        fence = engine.duplex_weight_sync_fence
        await omni.start_weight_update("update-1")
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": False, "sessions": []}

        for phase in ("before_chunk", "between_chunks"):
            if phase == "between_chunks":
                await omni.update_weights({"chunk": 0})
                assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": False, "sessions": []}
            refusal = fence.refusal()
            assert isinstance(refusal, DuplexWeightSyncInProgressError)
            assert refusal.code == "weight_sync_in_progress"
            assert "finish_weight_update" in str(refusal)
            with pytest.raises(DuplexWeightSyncInProgressError) as excinfo:
                fence.begin_submit("duplex-append")
            assert excinfo.value.code == "weight_sync_in_progress"
            assert omni.duplex_weight_sync_state()["sessions"] == []
            for name in ("add_lora", "remove_lora"):
                with pytest.raises(DuplexSessionError) as lora_exc:
                    await getattr(omni, name)(*_WEIGHT_SYNC_CALLS[name])
                assert (lora_exc.value.code, lora_exc.value.retryable) == ("weight_sync_in_progress", True)
                assert "finish_weight_update" in str(lora_exc.value)

        assert calls["add_lora"] == []
        assert calls["remove_lora"] == []

        await omni.finish_weight_update("weights-1")
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": []}
        assert fence.refusal() is None
        fence.begin_submit("duplex-append")
        fence.end_submit("duplex-append", submitted=False)
        assert await omni.add_lora(_LORA) is True
        assert await omni.remove_lora(7) is True
        assert calls["add_lora"] == [((_LORA,), True)]
        assert calls["remove_lora"] == [((7,), True)]
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_failed_chunk_keeps_input_refused_through_retried_start_and_recovery_chunks_until_finish(
    monkeypatch,
) -> None:
    """A failed chunk leaves input refused through retry start and recovery chunks until finish succeeds."""
    omni, engine = _make_omni(monkeypatch)
    calls = _patch_weight_sync_base(monkeypatch, omni, fail_once=frozenset({"update_weights"}))
    try:
        fence = engine.duplex_weight_sync_fence
        await omni.start_weight_update("update-1")
        with pytest.raises(RuntimeError, match="boom"):
            await omni.update_weights({"chunk": 0})
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": True, "sessions": []}

        def assert_input_refused() -> None:
            refusal = fence.refusal()
            assert isinstance(refusal, DuplexWeightSyncInProgressError)
            assert refusal.code == "weight_sync_in_progress"
            with pytest.raises(DuplexWeightSyncInProgressError) as excinfo:
                fence.begin_submit("duplex-append")
            assert isinstance(excinfo.value, DuplexInputCapacityError), "the append owner's recoverable class"
            assert excinfo.value.code == "weight_sync_in_progress"
            assert omni.duplex_weight_sync_state()["sessions"] == []

        assert_input_refused()

        await omni.start_weight_update("retry")
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": True, "sessions": []}
        assert_input_refused()

        await omni.update_weights({"chunk": 0})
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": True, "sessions": []}
        assert_input_refused()

        await omni.update_weights({"chunk": 1})
        assert_input_refused()

        await omni.finish_weight_update("weights-2")
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": []}
        assert fence.refusal() is None
        fence.begin_submit("duplex-append")
        fence.end_submit("duplex-append", submitted=True)
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": ["duplex-append"]}
        fence.forget("duplex-append")
        assert len(calls["start_weight_update"]) == 2
        assert len(calls["update_weights"]) == 3
        assert len(calls["finish_weight_update"]) == 1
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_a_failed_finish_keeps_input_and_lora_refused_through_retried_start_until_finish_succeeds(
    monkeypatch,
) -> None:
    """A failed ``finish_weight_update`` keeps input and LoRA refused across a retried start until finish succeeds."""
    omni, engine = _make_omni(monkeypatch)
    calls = _patch_weight_sync_base(monkeypatch, omni, fail_once=frozenset({"finish_weight_update"}))
    try:
        fence = engine.duplex_weight_sync_fence
        await omni.start_weight_update("update-1")
        await omni.update_weights({"chunk": 0})
        with pytest.raises(RuntimeError, match="boom"):
            await omni.finish_weight_update("weights-1")
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": True, "sessions": []}

        for name in ("add_lora", "remove_lora"):
            with pytest.raises(DuplexSessionError) as excinfo:
                await getattr(omni, name)(*_WEIGHT_SYNC_CALLS[name])
            assert (excinfo.value.code, excinfo.value.retryable) == ("weight_sync_dirty", True)
            assert "finish_weight_update" in str(excinfo.value)
        with pytest.raises(DuplexWeightSyncInProgressError) as excinfo:
            fence.begin_submit("duplex-append")
        assert isinstance(excinfo.value, DuplexInputCapacityError), "the append owner's recoverable class"
        assert "finish_weight_update" in str(excinfo.value)
        assert calls["add_lora"] == []
        assert calls["remove_lora"] == []

        await omni.start_weight_update("retry")
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": True, "sessions": []}
        with pytest.raises(DuplexWeightSyncInProgressError) as excinfo:
            fence.begin_submit("duplex-append")
        assert excinfo.value.code == "weight_sync_in_progress"
        for name in ("add_lora", "remove_lora"):
            with pytest.raises(DuplexSessionError) as lora_exc:
                await getattr(omni, name)(*_WEIGHT_SYNC_CALLS[name])
            assert (lora_exc.value.code, lora_exc.value.retryable) == ("weight_sync_dirty", True)

        await omni.update_weights({"chunk": 0})
        await omni.finish_weight_update("weights-2")
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": []}
        fence.begin_submit("duplex-append")
        fence.end_submit("duplex-append", submitted=False)
        assert await omni.add_lora(_LORA) is True
        assert await omni.remove_lora(7) is True
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_duplex_weight_sync_state_reads_the_fence(monkeypatch) -> None:
    omni, engine = _make_omni(monkeypatch)
    try:
        fence = engine.duplex_weight_sync_fence
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": []}
        _appending(engine, "duplex-b")
        fence.begin_submit("duplex-a")
        fence.arm()
        fence.begin_update()
        fence.mark_failed()
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": True, "sessions": ["duplex-a", "duplex-b"]}
        fence.disarm()
        assert omni.duplex_weight_sync_state() == {"armed": True, "dirty": True, "sessions": ["duplex-a", "duplex-b"]}
        fence.end_update()
        fence.end_submit("duplex-a", submitted=False)
        fence.forget("duplex-b")
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": []}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_the_process_backend_syncs_unfenced_with_one_warning_per_process(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No in-process manager: the fenced calls proceed and are logged once; the read is refused."""
    monkeypatch.setattr("vllm_omni.entrypoints.duplex_omni._ProcessWorkerRuntime", fake_factory)
    omni = DuplexOmni("fake", duplex_engine_backend_as_process=True, init_timeout=30)
    calls = _patch_weight_sync_base(monkeypatch, omni, probe=lambda: None)
    try:
        with caplog.at_level(logging.WARNING, logger="vllm_omni.entrypoints.duplex_omni"):
            await omni.start_weight_update()
            await omni.update_weights({"chunk": 0})
            await omni.add_lora(_LORA)
        warnings = [record.getMessage() for record in caplog.records if "weight-sync fence" in record.getMessage()]
        assert len(warnings) == 1
        assert "ProcessDuplexEngineClient" in warnings[0]
        assert [name for name, entries in calls.items() if entries] == [
            "start_weight_update",
            "update_weights",
            "add_lora",
        ]
        with pytest.raises(DuplexSessionError) as excinfo:
            omni.duplex_weight_sync_state()
        assert excinfo.value.code == "unsupported_operation"
    finally:
        await omni.aclose()


@pytest.mark.asyncio
async def test_duplex_update_weights_matches_async_omni_contract(monkeypatch) -> None:
    assert inspect.signature(DuplexOmni.update_weights) == inspect.signature(AsyncOmni.update_weights)
    omni, _ = _make_omni(monkeypatch)
    update_calls: list[tuple[object, ...]] = []

    async def rpc(method: str, args: tuple[object, ...] = ()) -> bool:
        if method == "update_weights":
            update_calls.append(args)
        return True

    monkeypatch.setattr(omni, "_weight_transfer_rpc", rpc)
    payload = {"update_id": "update-1", "names": ["w0"]}
    typed_request = WeightTransferUpdateRequest(update_info=payload)
    try:
        await omni.start_weight_update("update-1")
        await omni.update_weights(payload)
        await omni.update_weights(request=payload)
        await omni.update_weights(update_info=payload)
        await omni.update_weights(typed_request)
        await omni.update_weights(request=typed_request)
        await omni.finish_weight_update("weights-1", update_id="update-1")

        assert update_calls == [({"names": ["w0"]},)] * 5
        assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": []}
    finally:
        omni.shutdown()


@pytest.mark.asyncio
async def test_duplex_update_weights_invalid_payloads_leave_fence_clean(monkeypatch) -> None:
    omni, _ = _make_omni(monkeypatch)
    calls = _patch_weight_sync_base(monkeypatch, omni)
    per_rank = [{"names": ["w0"]}]
    invalid_calls = (
        (TypeError, lambda: omni.update_weights()),
        (TypeError, lambda: omni.update_weights(None)),
        (TypeError, lambda: omni.update_weights(request=None)),
        (TypeError, lambda: omni.update_weights(update_info=None)),
        (TypeError, lambda: omni.update_weights(request={}, update_info={})),
        (ValueError, lambda: omni.update_weights(per_rank)),
        (ValueError, lambda: omni.update_weights(update_info=per_rank)),
        (
            ValueError,
            lambda: omni.update_weights(request=WeightTransferUpdateRequest(update_info=per_rank)),
        ),
    )
    try:
        for active in (False, True):
            if active:
                await omni.start_weight_update("update-1")
            for error_type, call in invalid_calls:
                with pytest.raises(error_type):
                    await call()
                assert calls["update_weights"] == []
                assert omni.duplex_weight_sync_state() == {"armed": active, "dirty": False, "sessions": []}
            if active:
                await omni.update_weights({"chunk": 0})
                assert calls["update_weights"] == [(({"chunk": 0},), True)]
                await omni.finish_weight_update("weights-1")
                assert omni.duplex_weight_sync_state() == {"armed": False, "dirty": False, "sessions": []}
    finally:
        omni.shutdown()
