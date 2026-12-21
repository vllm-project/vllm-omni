# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Differential tests for ``_omni_control.RequestDriver`` and ``NativeRequestPort``.

``ReferenceHost`` transcribes ``OrchestratorBase._request_handler``,
``Orchestrator._dispatch_message`` and ``DuplexOrchestrator._dispatch_message``
from ``vllm_omni/engine/orchestrator.py`` and
``vllm_omni/engine/duplex_orchestrator.py`` at aa738ef03, with the append-text
and interaction branches calling the host effects ``_handle_append_text`` and
``_enqueue_interaction``. ``NativeHost`` runs the same fakes through
``vllm_omni/engine/_native_requests.py``, which is loaded with stand-in
message classes so that neither vLLM nor msgspec is required.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import random
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from tests.rust._extension import native as _omni_control

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]


ROOT = Path(__file__).resolve().parents[3]
LOGGER = logging.getLogger("vllm_omni.engine.orchestrator")
SINK: list[tuple] = []


class EngineQueueMessage:
    def __init__(self, ident, kind="add_request", **flags):
        self.ident = ident
        if kind is not None:
            self.type = kind
        self.parent_id = f"parent-{ident}"
        self.stage_id = ident % 3
        self.replica_id = ident % 2
        self.input_addr = f"tcp://replica-{ident}"
        self.flags = flags

    def flag(self, name):
        return self.flags.get(name, False)

    def __repr__(self):
        return f"{type(self).__name__}({self.ident})"


class NextStageInputMessage(EngineQueueMessage):
    pass


class AddCompanionRequestMessage(EngineQueueMessage):
    pass


class RegisterRemoteReplicaMessage(EngineQueueMessage):
    pass


class UnregisterRemoteReplicaMessage(EngineQueueMessage):
    pass


class ShutdownRequestMessage(EngineQueueMessage):
    pass


def _load_port() -> ModuleType:
    messages = ModuleType("vllm_omni.engine.messages")
    for cls in (
        EngineQueueMessage,
        NextStageInputMessage,
        AddCompanionRequestMessage,
        RegisterRemoteReplicaMessage,
        UnregisterRemoteReplicaMessage,
        ShutdownRequestMessage,
    ):
        setattr(messages, cls.__name__, cls)
    package = ModuleType("vllm_omni")
    package.__path__ = []
    engine = ModuleType("vllm_omni.engine")
    engine.__path__ = []
    path = ROOT / "vllm_omni" / "engine" / "_native_requests.py"
    spec = importlib.util.spec_from_file_location("native_requests_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    stubs = {
        "vllm_omni": package,
        "vllm_omni.engine": engine,
        "vllm_omni.engine.messages": messages,
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


port = _load_port()
if TYPE_CHECKING:
    from vllm_omni.engine._native_requests import NativeRequestPort
else:
    # Loaded from source with stand-in messages; mypy sees the engine class.
    NativeRequestPort = port.NativeRequestPort


class Sink(logging.Handler):
    def emit(self, record):
        SINK.append(("log", record.levelname, record.getMessage()))


@pytest.fixture(autouse=True)
def capture_logs():
    handler = Sink()
    level = LOGGER.level
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        LOGGER.removeHandler(handler)
        LOGGER.setLevel(level)


class HandlerError(Exception):
    pass


class Event:
    def __init__(self, log):
        self.log = log
        self.flag = False

    def set(self):
        self.log.append(("shutdown_event.set",))
        self.flag = True


class Client:
    log: list[tuple]
    name: str

    def __init__(self, log, name):
        object.__setattr__(self, "log", log)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "_shutting_down", False)

    def __setattr__(self, key, value):
        self.log.append(("client", self.name, key, value))
        object.__setattr__(self, key, value)


class BareClient:
    pass


class Pool:
    def __init__(self, clients):
        self.clients = clients


class Sharing:
    def __init__(self, state):
        self.state = state


class SharedQueue:
    def __init__(self, log):
        self.log = log

    def enqueue(self, msg):
        self.log.append(("enqueue", msg.ident))
        if msg.flag("duplicate"):
            raise ValueError(f"duplicate shared request ID: {msg.ident}")
        return msg.flag("queued")

    @asynccontextmanager
    async def submission(self, request_id):
        self.log.append(("submission", request_id))
        await asyncio.sleep(0)
        try:
            yield not request_id.endswith("0")
        finally:
            self.log.append(("submission_exit", request_id))


class SessionManager:
    def __init__(self, log):
        self.log = log

    def accepts(self, msg):
        self.log.append(("accepts", msg.ident))
        return msg.flag("session")

    def dispatch(self, msg):
        self.log.append(("session_dispatch", msg.ident))
        if msg.flag("fail"):
            raise TypeError(f"Unsupported duplex control message: {msg!r}")


class Membership:
    def __init__(self, log):
        self.log = log

    async def handle_register(self, stage_id, replica_id):
        self.log.append(("handle_register", stage_id, replica_id))
        await asyncio.sleep(0)

    async def handle_unregister(self, stage_id, input_addr):
        self.log.append(("handle_unregister", stage_id, input_addr))
        await asyncio.sleep(0)


class Monitor:
    def __init__(self, log):
        self.log = log

    def register_replica(self, stage_id, replica_id):
        self.log.append(("monitor_register", stage_id, replica_id))


def _effect(name):
    async def handler(self, msg):
        self.log.append((name, msg.ident))
        await asyncio.sleep(0)
        if msg.flag("fail"):
            raise HandlerError(f"{name} {msg.ident}")

    handler.__name__ = name
    return handler


class Host:
    def __init__(self, messages, *, duplex, sharing, shared, membership):
        self.log = SINK
        SINK.clear()
        self.request_async_queue: asyncio.Queue[EngineQueueMessage] = asyncio.Queue()
        for msg in messages:
            self.request_async_queue.put_nowait(msg)
        self.weight_sharing = None if sharing is None else Sharing(sharing)
        self._shared_requests = SharedQueue(self.log) if shared else None
        self._membership = Membership(self.log) if membership else None
        self._orch_monitor = Monitor(self.log)
        self._shutdown_event = Event(self.log)
        self.stage_pools = [
            Pool([None, Client(self.log, "a"), BareClient()]),
            Pool([Client(self.log, "b")]),
        ]
        self.duplex = duplex
        if duplex:
            self.session_manager = SessionManager(self.log)
            self._native_duplex = object()

    _handle_next_stage_input = _effect("next_stage_input")
    _handle_add_request = _effect("add_request")
    _handle_streaming_update = _effect("streaming_update")
    _handle_append_text = _effect("append_text")
    _handle_add_companion = _effect("add_companion")
    _enqueue_interaction = _effect("interaction")
    _handle_abort = _effect("abort")
    _handle_collective_rpc = _effect("collective_rpc")

    async def run(self):
        raise AssertionError("run must not be called")

    async def _orchestration_output_handler(self):
        raise AssertionError("_orchestration_output_handler must not be called")

    async def _orchestration_loop(self):
        raise AssertionError("_orchestration_loop must not be called")

    async def _orchestration_loop_event_driven(self):
        raise AssertionError("_orchestration_loop_event_driven must not be called")

    async def _request_handler(self):
        raise AssertionError("_request_handler must not be called")

    async def _dispatch_message(self, msg):
        raise AssertionError("_dispatch_message must come from the port")


class ReferenceHost(Host):
    async def _request_handler(self) -> None:
        while True:
            msg = await self.request_async_queue.get()
            msg_type = msg.type

            if self.weight_sharing is not None and self.weight_sharing.state != "READY":
                raise RuntimeError("sharing group is unavailable; stopping request admission")
            if self._shared_requests is not None and self._shared_requests.enqueue(msg):
                continue
            if self._shared_requests is not None and isinstance(msg, AddCompanionRequestMessage):
                async with self._shared_requests.submission(msg.parent_id) as allowed:
                    if allowed:
                        await self._dispatch_message(msg)
                continue
            if await self._dispatch_message(msg):
                continue
            if msg_type == "abort":
                await self._handle_abort(msg)
            elif msg_type == "collective_rpc":
                await self._handle_collective_rpc(msg)
            elif isinstance(msg, RegisterRemoteReplicaMessage):
                if self._membership is not None:
                    await self._membership.handle_register(msg.stage_id, msg.replica_id)
                    self._orch_monitor.register_replica(msg.stage_id, msg.replica_id)
            elif isinstance(msg, UnregisterRemoteReplicaMessage):
                if self._membership is not None:
                    await self._membership.handle_unregister(msg.stage_id, msg.input_addr)
            elif isinstance(msg, ShutdownRequestMessage):
                LOGGER.info("[Orchestrator] Received shutdown signal")
                self._shutdown_event.set()
                for pool in self.stage_pools:
                    for client in pool.clients:
                        if client is not None and hasattr(client, "_shutting_down"):
                            client._shutting_down = True
                break
            else:
                LOGGER.warning("[Orchestrator] Unknown message type: %s", msg_type)

    async def _dispatch_message(self, msg) -> bool:
        if self.duplex:
            if self.session_manager.accepts(msg):
                self.session_manager.dispatch(msg)
                return True
        if isinstance(msg, NextStageInputMessage):
            await self._handle_next_stage_input(msg)
            return True
        msg_type = getattr(msg, "type")
        if msg_type == "add_request":
            await self._handle_add_request(msg)
        elif msg_type == "streaming_update":
            await self._handle_streaming_update(msg)
        elif msg_type == "append_text":
            await self._handle_append_text(msg)
        elif msg_type == "add_companion_request":
            await self._handle_add_companion(msg)
        elif msg_type == "interaction":
            await self._enqueue_interaction(msg)
        else:
            return False
        return True


class NativeHost(NativeRequestPort, Host):
    _native_control = _omni_control


CLASSES = [
    EngineQueueMessage,
    NextStageInputMessage,
    AddCompanionRequestMessage,
    RegisterRemoteReplicaMessage,
    UnregisterRemoteReplicaMessage,
    ShutdownRequestMessage,
]
TYPES = [
    "add_request",
    "streaming_update",
    "append_text",
    "add_companion_request",
    "interaction",
    "abort",
    "collective_rpc",
    "next_stage_input",
    "shutdown",
    "register_remote_replica",
    "bogus",
    7,
    None,
]


def _random_message(rng, ident):
    kind = rng.choice(TYPES)
    if kind is None and rng.random() < 0.7:
        kind = "add_request"
    return rng.choice(CLASSES)(
        ident,
        kind,
        session=rng.random() < 0.25,
        queued=rng.random() < 0.15,
        duplicate=rng.random() < 0.02,
        fail=rng.random() < 0.04,
    )


def _random_case(rng):
    messages = [_random_message(rng, ident) for ident in range(rng.randrange(1, 14))]
    messages.append(ShutdownRequestMessage(len(messages), "shutdown"))
    config = {
        "duplex": rng.random() < 0.5,
        "sharing": rng.choice([None, None, "READY", "READY", "READY", "FAILED"]),
        "shared": rng.random() < 0.4,
        "membership": rng.random() < 0.5,
    }
    return messages, config


def _observe(host_cls, messages, config, entry):
    async def main():
        host = host_cls(messages, **config)
        try:
            await entry(host)
            error = None
        except Exception as exc:
            error = (type(exc).__name__, str(exc))
        return list(host.log), error, host.request_async_queue.qsize(), host._shutdown_event.flag

    return asyncio.run(main())


def _handle_reference(host):
    return host._request_handler()


def _handle_native(host):
    return host._request_handler()


@pytest.mark.parametrize("seed", range(1500))
def test_request_handler_matches_reference(seed):
    rng = random.Random(seed)
    messages, config = _random_case(rng)
    expected = _observe(ReferenceHost, messages, config, _handle_reference)
    actual = _observe(NativeHost, messages, config, _handle_native)
    assert actual == expected


@pytest.mark.parametrize("seed", range(400))
@pytest.mark.parametrize("duplex", [False, True])
def test_dispatch_message_matches_reference(seed, duplex):
    rng = random.Random(seed)
    messages = [_random_message(rng, ident) for ident in range(6)]
    config = {"duplex": duplex, "sharing": "READY", "shared": True, "membership": True}

    async def dispatch_all(host):
        for msg in messages:
            host.log.append(("consumed", await host._dispatch_message(msg)))

    expected = _observe(ReferenceHost, [], config, dispatch_all)
    actual = _observe(NativeHost, [], config, dispatch_all)
    assert actual == expected


def test_shutdown_marks_clients_and_leaves_later_messages_queued():
    messages = [
        EngineQueueMessage(0, "add_request"),
        ShutdownRequestMessage(1, "shutdown"),
        EngineQueueMessage(2, "add_request"),
    ]
    config = {"duplex": False, "sharing": None, "shared": False, "membership": False}
    log, error, remaining, stopped = _observe(NativeHost, messages, config, _handle_native)
    assert error is None and remaining == 1 and stopped
    assert log == [
        ("add_request", 0),
        ("log", "INFO", "[Orchestrator] Received shutdown signal"),
        ("shutdown_event.set",),
        ("client", "a", "_shutting_down", True),
        ("client", "b", "_shutting_down", True),
    ]


def test_duplex_session_messages_are_dispatched_without_awaiting_turn_routes():
    messages = [
        EngineQueueMessage(0, "add_request", session=True),
        NextStageInputMessage(1, "abort"),
        ShutdownRequestMessage(2, "shutdown", session=True),
        ShutdownRequestMessage(3, "shutdown"),
    ]
    config = {"duplex": True, "sharing": None, "shared": False, "membership": False}
    log, error, remaining, stopped = _observe(NativeHost, messages, config, _handle_native)
    assert error is None and remaining == 0 and stopped
    assert log[:8] == [
        ("accepts", 0),
        ("session_dispatch", 0),
        ("accepts", 1),
        ("next_stage_input", 1),
        ("accepts", 2),
        ("session_dispatch", 2),
        ("accepts", 3),
        ("log", "INFO", "[Orchestrator] Received shutdown signal"),
    ]


def test_shared_companion_dispatches_inside_its_admission_slot():
    messages = [
        AddCompanionRequestMessage(1, "add_companion_request"),
        AddCompanionRequestMessage(10, "add_companion_request"),
        ShutdownRequestMessage(2, "shutdown"),
    ]
    config = {"duplex": False, "sharing": "READY", "shared": True, "membership": False}
    log, error, _, _ = _observe(NativeHost, messages, config, _handle_native)
    assert error is None
    assert log[:9] == [
        ("enqueue", 1),
        ("submission", "parent-1"),
        ("add_companion", 1),
        ("submission_exit", "parent-1"),
        ("enqueue", 10),
        ("submission", "parent-10"),
        ("submission_exit", "parent-10"),
        ("enqueue", 2),
        ("log", "INFO", "[Orchestrator] Received shutdown signal"),
    ]


def test_handler_failure_propagates_and_stops_receiving():
    messages = [
        EngineQueueMessage(0, "abort", fail=True),
        ShutdownRequestMessage(1, "shutdown"),
    ]
    config = {"duplex": False, "sharing": None, "shared": False, "membership": False}
    log, error, remaining, stopped = _observe(NativeHost, messages, config, _handle_native)
    assert error == ("HandlerError", "abort 0")
    assert log == [("abort", 0)]
    assert remaining == 1 and not stopped


class CountingDriver:
    def __init__(self, driver):
        self.driver = driver
        self.calls = 0

    def advance(self, host, result):
        self.calls += 1
        return self.driver.advance(host, result)


def test_cancellation_propagates_without_advancing_again():
    async def main():
        started = asyncio.Event()
        release = asyncio.Event()

        class Blocking(NativeHost):
            async def _handle_add_request(self, msg):
                self.log.append(("add_request", msg.ident))
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    self.log.append(("cancelled", msg.ident))
                    raise

        host = Blocking(
            [EngineQueueMessage(0, "add_request"), ShutdownRequestMessage(1, "shutdown")],
            duplex=False,
            sharing=None,
            shared=False,
            membership=False,
        )
        driver = CountingDriver(_omni_control.RequestDriver())
        task = asyncio.create_task(host._drive_native(driver))
        await started.wait()
        calls = driver.calls
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        return calls, driver.calls, list(host.log), host.request_async_queue.qsize()

    calls, after, log, remaining = asyncio.run(main())
    assert calls == after == 2
    assert log == [("add_request", 0), ("cancelled", 0)]
    assert remaining == 1


def test_driver_refuses_to_advance_after_failure_or_finish():
    async def main():
        host = NativeHost(
            [EngineQueueMessage(0, "abort")],
            duplex=False,
            sharing="DEGRADED",
            shared=False,
            membership=False,
        )
        driver = _omni_control.RequestDriver()
        assert driver.duplex is None and not driver.finished
        receive = driver.advance(host, None)
        assert driver.duplex is False
        msg = await receive
        with pytest.raises(RuntimeError, match="sharing group is unavailable"):
            driver.advance(host, msg)
        with pytest.raises(RuntimeError, match="finished or failed"):
            driver.advance(host, None)

        single = _omni_control.RequestDriver.for_message(EngineQueueMessage(1, "abort"))
        with pytest.raises(RuntimeError, match="consumed"):
            single.consumed
        assert single.advance(host, None) is None
        assert single.finished and single.consumed is False
        with pytest.raises(RuntimeError, match="finished or failed"):
            single.advance(host, None)

    asyncio.run(main())


def test_unknown_type_is_logged_as_python_formats_it():
    messages = [EngineQueueMessage(0, 7), EngineQueueMessage(1, "Abort"), ShutdownRequestMessage(2, "shutdown")]
    config = {"duplex": True, "sharing": None, "shared": False, "membership": True}
    log, error, _, _ = _observe(NativeHost, messages, config, _handle_native)
    assert error is None
    assert [entry for entry in log if entry[0] == "log"] == [
        ("log", "WARNING", "[Orchestrator] Unknown message type: 7"),
        ("log", "WARNING", "[Orchestrator] Unknown message type: Abort"),
        ("log", "INFO", "[Orchestrator] Received shutdown signal"),
    ]


def test_message_classes_must_be_complete():
    class Broken(NativeHost):
        _native_request_classes = (NextStageInputMessage,)

    config = {"duplex": False, "sharing": None, "shared": False, "membership": False}
    _, error, _, _ = _observe(Broken, [EngineQueueMessage(0, "abort")], config, _handle_native)
    assert error == ("RuntimeError", "_native_request_classes must list five message classes")


def _tagged(cls, ident, kind, **ids):
    msg = cls(ident, kind)
    for name, value in ids.items():
        setattr(msg, name, value)
    return msg


class LatchedHost(NativeHost):
    def __init__(self, messages, held, **config):
        config = {"duplex": False, "sharing": None, "shared": False, "membership": False} | config
        super().__init__(messages, **config)
        loop = asyncio.get_running_loop()
        self.latch = loop.create_future()
        self._native_abort_latches = {request_id: [self.latch] for request_id in held}
        self.discarded = []

    def release(self):
        self.latch.set_result(None)
        self._native_abort_latches.clear()

    def _native_discard_deferred(self, messages):
        self.discarded.extend(msg.ident for msg in messages)


def _other_tasks():
    current = asyncio.current_task()
    return [task for task in asyncio.all_tasks() if task is not current and not task.done()]


def test_latched_retry_waits_while_unrelated_requests_and_shutdown_progress():
    async def main():
        host = LatchedHost(
            [
                _tagged(EngineQueueMessage, 0, "add_request", request_id="r1"),
                _tagged(EngineQueueMessage, 1, "streaming_update", request_id="r1"),
                _tagged(EngineQueueMessage, 2, "abort", request_ids=["r1"]),
                _tagged(EngineQueueMessage, 3, "add_request", request_id="r2"),
                _tagged(EngineQueueMessage, 4, "abort", request_ids=["r9"]),
                ShutdownRequestMessage(5, "shutdown"),
            ],
            held=["r1"],
        )
        await asyncio.wait_for(host._request_handler(), 5)
        await asyncio.sleep(0)
        return host, _other_tasks()

    host, pending = asyncio.run(main())
    assert [entry for entry in host.log if entry[0] != "log"][:3] == [
        ("add_request", 3),
        ("abort", 4),
        ("shutdown_event.set",),
    ]
    assert not [entry for entry in host.log if entry[0] in ("add_request", "streaming_update") and entry[1] < 3]
    assert ("log", "WARNING", "[Orchestrator] Dropping 3 request messages deferred behind abort cleanup") in host.log
    assert host.discarded == [0, 1, 2]
    assert host.request_async_queue.qsize() == 0
    assert pending == []


def test_released_retry_and_its_followers_run_in_arrival_order():
    async def main():
        host = LatchedHost(
            [
                _tagged(NextStageInputMessage, 0, "next_stage_input", request_id="r1"),
                _tagged(EngineQueueMessage, 1, "abort", request_ids=["r1"]),
                _tagged(AddCompanionRequestMessage, 2, "add_companion_request", companion_id="c1"),
                _tagged(EngineQueueMessage, 3, "add_request", request_id="r2"),
            ],
            held=["r1", "c1"],
        )
        handler = asyncio.create_task(host._request_handler())
        while ("add_request", 3) not in host.log:
            await asyncio.sleep(0)
        host.release()
        while ("abort", 1) not in host.log or ("add_companion", 2) not in host.log:
            await asyncio.sleep(0)
        host.request_async_queue.put_nowait(ShutdownRequestMessage(4, "shutdown"))
        await asyncio.wait_for(handler, 5)
        await asyncio.sleep(0)
        return host, _other_tasks()

    host, pending = asyncio.run(main())
    effects = [entry for entry in host.log if entry[0] != "log"]
    assert effects[:4] == [
        ("add_request", 3),
        ("next_stage_input", 0),
        ("abort", 1),
        ("add_companion", 2),
    ]
    assert ("shutdown_event.set",) in effects
    assert host.discarded == []
    assert pending == []


@pytest.mark.parametrize(
    ("first", "second"),
    [("streaming_update", "add_request"), ("add_request", "streaming_update")],
    ids=["update-first", "retry-first"],
)
def test_latched_streaming_update_keeps_its_place_around_a_retry(first, second):
    async def main():
        host = LatchedHost(
            [
                _tagged(EngineQueueMessage, 0, first, request_id="r1"),
                _tagged(EngineQueueMessage, 1, second, request_id="r1"),
                _tagged(EngineQueueMessage, 2, "streaming_update", request_id="r1"),
                _tagged(EngineQueueMessage, 3, "add_request", request_id="r2"),
                _tagged(EngineQueueMessage, 4, "streaming_update", request_id="r2"),
            ],
            held=["r1"],
        )
        handler = asyncio.create_task(host._request_handler())
        while ("streaming_update", 4) not in host.log:
            await asyncio.sleep(0)
        for _ in range(5):
            await asyncio.sleep(0)
        held = [entry for entry in host.log if entry[0] != "log"]
        deferred = host.request_async_queue.qsize()
        host.release()
        while ("streaming_update", 2) not in host.log:
            await asyncio.sleep(0)
        host.request_async_queue.put_nowait(ShutdownRequestMessage(5, "shutdown"))
        await asyncio.wait_for(handler, 5)
        await asyncio.sleep(0)
        return host, held, deferred, _other_tasks()

    host, held, deferred, pending = asyncio.run(main())
    assert held == [("add_request", 3), ("streaming_update", 4)]
    assert deferred == 0
    assert [entry for entry in host.log if entry[0] != "log"][:6] == [
        ("add_request", 3),
        ("streaming_update", 4),
        (first, 0),
        (second, 1),
        ("streaming_update", 2),
        ("shutdown_event.set",),
    ]
    assert host.discarded == []
    assert pending == []


def test_cancelled_wait_for_release_leaves_the_queue_intact():
    async def main():
        host = LatchedHost([_tagged(EngineQueueMessage, 0, "add_request", request_id="r1")], held=["r1"])
        handler = asyncio.create_task(host._request_handler())
        while not host.request_async_queue.empty():
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        handler.cancel()
        with pytest.raises(asyncio.CancelledError):
            await handler
        await asyncio.sleep(0)
        pending = _other_tasks()
        host.request_async_queue.put_nowait(ShutdownRequestMessage(1, "shutdown"))
        return host, pending, host.request_async_queue.get_nowait().ident, host.latch.done()

    host, pending, queued, released = asyncio.run(main())
    assert pending == []
    assert queued == 1
    assert host.discarded == [0]
    assert not released
    assert not [entry for entry in host.log if entry[0] == "add_request"]


def test_receive_released_returns_immediately_without_held_latches():
    async def main():
        host = LatchedHost([EngineQueueMessage(0, "add_request")], held=["r1"])
        idle = await host._native_receive_released(["r2"])
        message = await host._native_receive_released(["r1"])
        host.release()
        return idle, message.ident, host.request_async_queue.qsize()

    assert asyncio.run(main()) == (None, 0, 0)


def test_single_dispatch_never_defers_a_latched_request():
    async def main():
        host = LatchedHost([], held=["r1"])
        consumed = await host._dispatch_message(_tagged(EngineQueueMessage, 0, "add_request", request_id="r1"))
        return consumed, list(host.log)

    assert asyncio.run(main()) == (True, [("add_request", 0)])
