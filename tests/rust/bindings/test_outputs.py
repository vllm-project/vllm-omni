# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import __future__

import ast
import asyncio
import importlib.util
import logging
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from tests.rust._extension import native as _omni_control

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[3]
SOURCE_METHODS = {
    "_superseded",
    "_stamp_delivery",
    "_orchestration_loop_event_driven",
    "_output_events",
    "_output_open",
    "_output_survey",
    "_plan_output_readers",
    "_output_reconcile",
    "_output_wait",
    "_output_close",
    "_output_llm_reader",
    "_output_diffusion_poller",
}


class EngineDeadError(Exception):
    pass


def _started(output):
    return str(output).startswith("started")


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _package(name, **attrs):
    module = ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    return module


def _shared_source():
    """The orchestrator's own event source and Python dispatcher, lifted from ``OrchestratorBase``."""
    tree = ast.parse((ROOT / "vllm_omni/engine/orchestrator.py").read_text())
    base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OrchestratorBase")
    body = [
        node
        for node in base.body
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in SOURCE_METHODS)
        or (isinstance(node, ast.AnnAssign) and cast(ast.Name, node.target).id == "_events_queue")
    ]
    assert {node.name for node in body if not isinstance(node, ast.AnnAssign)} == SOURCE_METHODS
    module = ast.parse("class SharedSource:\n    pass\n")
    cast(ast.ClassDef, module.body[0]).body = [*body]
    namespace = {
        "asyncio": asyncio,
        "_time": time,
        "Any": Any,
        "logger": logging.getLogger("orchestrator"),
        "EngineDeadError": EngineDeadError,
        "is_diffusion_request_started_output": _started,
        "_ORCH_READER_RECONCILE_INTERVAL_S": 0.5,
        "_EVENT_DRIVEN_ORCH_ENV": "VLLM_OMNI_EVENT_DRIVEN_ORCH",
    }
    code = compile(module, "orchestrator.py", "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, namespace)
    return namespace["SharedSource"]


if TYPE_CHECKING:
    from vllm_omni.engine.orchestrator import OrchestratorBase as SharedSource
else:
    SharedSource = _shared_source()


@pytest.fixture
def port(monkeypatch):
    return load_output_port(monkeypatch)


def load_output_port(monkeypatch):
    stubs = {
        "vllm": _package("vllm"),
        "vllm.logger": _package("vllm.logger", init_logger=logging.getLogger),
        "vllm.v1": _package("vllm.v1"),
        "vllm.v1.engine": _package("vllm.v1.engine"),
        "vllm.v1.engine.exceptions": _package("vllm.v1.engine.exceptions", EngineDeadError=EngineDeadError),
        "vllm_omni": _package("vllm_omni"),
        "vllm_omni.diffusion": _package("vllm_omni.diffusion"),
        "vllm_omni.diffusion.data": _package("vllm_omni.diffusion.data", is_diffusion_request_started_output=_started),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    return _load("vllm_omni.engine._native_outputs", "vllm_omni/engine/_native_outputs.py")


class Client:
    def __init__(self, *items):
        self.items = deque(items)


class Pool:
    def __init__(self, log, stage_type, replicas):
        self.log = log
        self.stage_type = stage_type
        self.live = list(replicas)
        self.items: dict[int, deque[Any]] = {replica: deque() for replica in replicas}
        self.clients = [Client() for _ in range(max(replicas, default=-1) + 1)]
        self.timestamps = []
        self.membership_listener: Callable[[], None] | None = None

    def available_replica_ids(self):
        return list(self.live)

    def live_replica_ids(self):
        return list(self.live)

    def attach(self, client):
        self.clients.append(client)
        self.live.append(len(self.clients) - 1)
        assert self.membership_listener is not None
        self.membership_listener()

    def _take(self, replica_id):
        item = self.items[replica_id].popleft() if self.items[replica_id] else None
        if isinstance(item, BaseException):
            raise item
        return item

    def poll_diffusion_output(self, replica_id):
        return self._take(replica_id)

    async def poll_llm_raw_output(self, replica_id, *, timeout_s):
        assert timeout_s == 0.001
        await asyncio.sleep(0)
        return self._take(replica_id)

    async def read_llm_raw_output(self, client):
        await asyncio.sleep(0)
        item = client.items.popleft() if client.items else None
        if isinstance(item, BaseException):
            raise item
        return item

    async def process_diffusion_output(self, output):
        return None if output == "retired" else f"p:{output}"

    def record_output_timestamps(self, outputs):
        self.timestamps.extend(outputs)


class Monitor:
    def __init__(self, host, stop_after):
        self.host = host
        self.stop_after = stop_after
        self.notes = []
        self.queue_sizes = []

    def note_loop(self, *, idle):
        self.notes.append(idle)
        if len(self.notes) >= self.stop_after:
            self.host._shutdown_event.set()

    def set_dispatch_queue_size(self, size):
        self.queue_sizes.append(size)


def make_host(port, stages, *, event_driven=False, stop_after=2, python=False, on_route=None):
    if TYPE_CHECKING:
        from vllm_omni.engine._native_outputs import NativeOutputPort
    else:
        # Each fixture loads a fresh port module, so the base is resolved per call.
        NativeOutputPort = port.NativeOutputPort

    class Host(NativeOutputPort, SharedSource):
        def __init__(self):
            self.log: list[tuple[Any, ...]] = []
            self.sleeps = []
            self.advances = []
            self.readers_seen = []
            self.num_stages = len(stages)
            self.stage_pools = [Pool(self.log, kind, replicas) for kind, replicas in stages]
            self._shutdown_event = asyncio.Event()
            self._orch_monitor = Monitor(self, stop_after)
            self._event_driven_orch = event_driven
            self._native_control = _omni_control
            self._native_registry = None if python else _omni_control.RequestRegistry()

        async def _drive_native(self, driver):
            result = None
            while True:
                self.advances.append(result)
                awaitable = driver.advance(self, result)
                if awaitable is None:
                    return
                result = await awaitable

        def _output_sleep(self, seconds):
            self.sleeps.append(seconds)
            return super()._output_sleep(seconds)

        def _absorb_diffusion_metrics(self, stage_id, replica_id, output):
            return output == "metrics"

        async def _process_llm_stage_outputs(self, stage_id, replica_id, raw_outputs, raw_terminal_request_ids):
            await asyncio.sleep(0)
            if isinstance(raw_outputs, BaseException):
                raise raw_outputs
            raw_terminal_request_ids.add(f"t:{raw_outputs}")
            return [f"p:{raw_outputs}"]

        def _record_dispatch_residence(self, stage_id, processed, wait_ms, request_ids):
            assert wait_ms >= 0.0
            self.log.append(("record", stage_id, processed, sorted(request_ids)))

        async def _handle_processed_outputs(self, stage_id, replica_id, outputs):
            self.log.append(("route", stage_id, replica_id, outputs))
            if self._events_queue is not None:
                self.readers_seen.append(sorted(self._events_readers))
            if on_route is not None:
                on_route(self, outputs)

        async def _finish_raw_terminal_requests(self, stage_id, replica_id, request_ids):
            self.log.append(("finish", stage_id, replica_id, sorted(request_ids)))

        async def _handle_dead_replica(self, stage_id, replica_id, error):
            self.stage_pools[stage_id].live.remove(replica_id)
            self.log.append(("dead", stage_id, replica_id, type(error).__name__))
            if on_route is not None:
                on_route(self, ["dead"])

        def _forbidden(self, *args, **kwargs):
            raise AssertionError("Python output control must stay unused")

        _orchestration_loop = _orchestration_loop_event_driven = _orchestration_output_handler = _forbidden
        _output_events = _plan_output_readers = _forbidden
        run = _request_handler = _dispatch_message = _forbidden

    class PythonHost(Host):
        _orchestration_loop_event_driven = SharedSource._orchestration_loop_event_driven
        _output_events = SharedSource._output_events
        _plan_output_readers = SharedSource._plan_output_readers

    return PythonHost() if python else Host()


def drive(host):
    """Run the host's output loop to completion and check that the event source left nothing behind."""

    async def scenario():
        if isinstance(host, SharedSource) and type(host)._output_events is SharedSource._output_events:
            await host._orchestration_loop_event_driven()
        else:
            await host._run_native_outputs()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
    assert host._events_queue is None
    assert all(pool.membership_listener is None for pool in host.stage_pools)


def test_poll_mode_routes_before_finishing_and_paces_idle_cycles(port):
    host = make_host(port, [("llm", [0, 1]), ("diffusion", [0])])
    host.stage_pools[0].items[1].append("a")
    host.stage_pools[1].items[0].extend(["metrics", "started-x"])
    asyncio.run(host._run_native_outputs())
    assert host.log == [
        ("route", 0, 1, ["p:a"]),
        ("finish", 0, 1, ["t:a"]),
        ("route", 1, 0, ["started-x"]),
        ("finish", 1, 0, []),
    ]
    assert host._orch_monitor.notes == [False, False]
    assert host.sleeps == [0.0, 0.0]
    assert host.stage_pools[1].timestamps == []

    host = make_host(port, [("diffusion", [0])], stop_after=3)
    host.stage_pools[0].items[0].append("img")
    asyncio.run(host._run_native_outputs())
    assert host.log == [("route", 0, 0, ["p:img"]), ("finish", 0, 0, [])]
    assert host.stage_pools[0].timestamps == ["p:img"]
    assert host._orch_monitor.notes == [False, True, True]
    assert host.sleeps == [0.0, 0.001, 0.001]


@pytest.mark.parametrize("event_driven,python", [(False, False), (True, False), (True, True)])
def test_retired_diffusion_output_is_consumed_without_routing(port, event_driven, python):
    host = make_host(port, [("diffusion", [0])], event_driven=event_driven, stop_after=2, python=python)
    host.stage_pools[0].items[0].extend(["retired", "live"])
    drive(host)
    assert host.stage_pools[0].timestamps == ["p:live"]
    assert host._orch_monitor.notes == [False, False]
    assert [item for item in host.log if item[0] == "route"] == [("route", 0, 0, ["p:live"])]


def test_poll_mode_evicts_dead_replica_and_keeps_serving(port):
    host = make_host(port, [("llm", [0, 1])], stop_after=2)
    host.stage_pools[0].items[0].append(EngineDeadError("gone"))
    host.stage_pools[0].items[1].extend(["a", "b"])
    asyncio.run(host._run_native_outputs())
    assert host.log == [
        ("dead", 0, 0, "EngineDeadError"),
        ("route", 0, 1, ["p:a"]),
        ("finish", 0, 1, ["t:a"]),
        ("route", 0, 1, ["p:b"]),
        ("finish", 0, 1, ["t:b"]),
    ]
    assert host.stage_pools[0].live == [1]
    assert host._events_queue is None


def test_processing_failure_propagates_once_unless_shutting_down(port, caplog):
    error = RuntimeError("boom")
    host = make_host(port, [("llm", [0])])
    host.stage_pools[0].items[0].append(error)
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError) as raised:
        asyncio.run(host._run_native_outputs())
    assert raised.value is error
    assert "Stage-0 replica-0 processing failed" in caplog.text
    assert host.log == []

    host = make_host(port, [("llm", [0])])
    host._shutdown_event.set()
    asyncio.run(host._run_native_outputs())
    assert host.advances == [None]

    host = make_host(port, [("diffusion", [0])])
    host.stage_pools[0].items[0].append(ValueError("late"))
    original = host.stage_pools[0].poll_diffusion_output

    def poll_then_shutdown(replica_id):
        host._shutdown_event.set()
        return original(replica_id)

    host.stage_pools[0].poll_diffusion_output = poll_then_shutdown
    asyncio.run(host._run_native_outputs())
    assert host.log == []


STAGES = [("llm", [0]), ("diffusion", [0])]


def _by_stage(log, stage_id):
    return [entry for entry in log if entry[1] == stage_id]


def test_event_mode_matches_python_loop_over_shared_source(port):
    logs = []
    for python in (False, True):
        host = make_host(port, STAGES, event_driven=True, stop_after=4, python=python)
        host.stage_pools[0].clients[0].items.extend(["a", "b"])
        host.stage_pools[1].items[0].extend(["img", "metrics", "started-x"])
        drive(host)
        logs.append(host.log)
        assert host._orch_monitor.notes == [False] * 4
        assert host.sleeps == []
        assert host.stage_pools[1].timestamps == ["p:img"]
    assert logs[0] == logs[1]
    assert _by_stage(logs[0], 0) == [
        ("record", 0, ["p:a"], ["t:a"]),
        ("route", 0, 0, ["p:a"]),
        ("finish", 0, 0, ["t:a"]),
        ("record", 0, ["p:b"], ["t:b"]),
        ("route", 0, 0, ["p:b"]),
        ("finish", 0, 0, ["t:b"]),
    ]
    assert _by_stage(logs[0], 1)[:3] == [
        ("record", 1, ["p:img"], []),
        ("route", 1, 0, ["p:img"]),
        ("finish", 1, 0, []),
    ]


def _membership_script(host, outputs):
    pool = host.stage_pools[0]
    if outputs == ["p:a"]:
        pool.attach(Client("b"))
    elif outputs == ["p:b"]:
        pool.clients[0] = Client("c")
        pool.membership_listener()
    elif outputs == ["p:c"]:
        pool.clients[1].items.append(EngineDeadError("gone"))
    elif outputs == ["dead"]:
        pool.clients[0].items.append("d")


def test_event_mode_reconciles_on_membership_wake_client_swap_and_eviction(port):
    logs = []
    for python in (False, True):
        host = make_host(
            port, [("llm", [0])], event_driven=True, stop_after=4, python=python, on_route=_membership_script
        )
        host.stage_pools[0].clients[0].items.append("a")
        drive(host)
        logs.append(host.log)
        assert [entry for entry in host.log if entry[0] in ("route", "dead")] == [
            ("route", 0, 0, ["p:a"]),
            ("route", 0, 1, ["p:b"]),
            ("route", 0, 0, ["p:c"]),
            ("dead", 0, 1, "EngineDeadError"),
            ("route", 0, 0, ["p:d"]),
        ]
        assert host.readers_seen == [[(0, 0)], [(0, 0), (0, 1)], [(0, 0), (0, 1)], [(0, 0)]]
        assert host._orch_monitor.notes == [False] * 4
    assert logs[0] == logs[1]


def test_event_mode_unattributed_poller_failure_raises_and_closes_source(port, caplog):
    error = EngineDeadError("poller")
    host = make_host(port, [("diffusion", [0])], event_driven=True)

    def broken():
        raise error

    host.stage_pools[0].available_replica_ids = broken
    with caplog.at_level(logging.ERROR), pytest.raises(EngineDeadError) as raised:
        drive(host)
    assert raised.value is error
    assert "Stage-0 replica--1 reader failed" in caplog.text
    assert host._events_queue is None and host.stage_pools[0].membership_listener is None
    assert host.log == []


def test_event_mode_shutdown_wakes_the_wait_and_drops_late_items(port):
    host = make_host(port, [("llm", [0])], event_driven=True, stop_after=99)

    async def scenario():
        task = asyncio.create_task(host._run_native_outputs())
        while host._events_queue is None or not host._events_readers:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        host._shutdown_event.set()
        host.stage_pools[0].clients[0].items.append("late")
        await task
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
    assert host.log == []
    assert host._events_queue is None


def test_cancellation_closes_source_without_resuming_driver(port):
    host = make_host(port, [("llm", [0])], event_driven=True, stop_after=99)
    host.stage_pools[0].clients[0].items.append("a")

    async def scenario():
        task = asyncio.create_task(host._run_native_outputs())
        while not host.log or host.log[-1][0] != "finish":
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        advances = len(host.advances)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(host.advances) == advances
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
    assert host.log[-1] == ("finish", 0, 0, ["t:a"])
    assert host._events_queue is None and host.stage_pools[0].membership_listener is None


class PlanHost:
    """Reports one fixed topology to the driver and records the reconcile it plans."""

    def __init__(self, topology):
        self.topology = topology
        self.plans = []

    def _output_event_driven(self):
        return True

    def _output_open(self):
        return 0.0

    def _output_survey(self):
        return self.topology

    def _output_reconcile(self, *plan):
        self.plans.append(plan)

    def _output_shutdown(self):
        return True


def test_rust_and_python_reader_plans_agree(port):
    topology = (
        [
            ("llm", [(0, 1), (1, 2), (2, None), (4, 7), (5, 6)]),
            (None, []),
            ("diffusion", []),
            ("diffusion", []),
        ],
        [(0, 0, 1, False), (0, 1, 9, False), (0, 3, 5, False), (0, 2, 3, False), (0, 4, 8, True)],
        [(2, True), (3, False), (1, False)],
    )
    host = PlanHost(topology)
    driver = _omni_control.OutputDriver()
    assert driver.advance(host, None) is None
    expected = ([(0, 1), (0, 3), (0, 2)], [(0, 1), (0, 5)], [1], [2])
    assert host.plans == [(*expected, True)]
    python_host = SimpleNamespace(_output_survey=lambda: topology)
    assert SharedSource._plan_output_readers(python_host) == expected


def test_driver_protocol(port):
    driver = _omni_control.OutputDriver()
    host = make_host(port, [], stop_after=1)
    with pytest.raises(TypeError):
        driver.advance(host, 0)
    sleep = driver.advance(host, None)
    assert sleep is not None and not driver.finished
    asyncio.run(sleep)
    assert driver.advance(host, None) is None
    assert driver.finished
    assert "Poll" in repr(driver)
    with pytest.raises(RuntimeError, match="ended"):
        driver.advance(host, None)


def test_python_backend_refuses_native_loop(port):
    host = make_host(port, [])
    host._native_control = None
    with pytest.raises(RuntimeError, match="OMNI_CONTROL_BACKEND=rust"):
        asyncio.run(host._run_native_outputs())


def test_raw_sample_uses_its_parent_registration():
    source = SharedSource()
    registry = source._native_registry = _omni_control.RequestRegistry()
    source.stage_pools = [SimpleNamespace(parallel_sample_parent_id={"0_req": "req"}.get)]
    registry["req"] = object()
    source._output_sequence, _ = source._stamp_delivery(None)
    registry["other"] = object()
    assert not source._superseded("0_req", 0)
    assert source._superseded("other", 0)
    registry["req"] = object()
    assert source._superseded("0_req", 0)
    source._output_sequence, _ = source._stamp_delivery(None)
    assert not source._superseded("0_req", 0)
