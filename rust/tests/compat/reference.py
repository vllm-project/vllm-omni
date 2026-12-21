# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pinned-Python reference harness for RFC-1 replay fixtures.

AUTHENTIC (pinned upstream code, executed unmodified via upstream_loader):
  * messages.py           ReplicaStatus, ReplicaInfo, ReplicaList
  * load_balancer.py      Task, LoadBalancer, RoundRobinBalancer
  * omni_coordinator.py   OmniCoordinator.get_active_replicas, publish_replica_list_update
                          (snapshot bytes are exactly what the PUB socket would send)
  * omni_coord_client_for_hub.py  OmniCoordClientForHub._recv_loop, _decode_replica_list,
                          get_replica_list, get_replicas_for_stage
  * omni_scheduling_coordinator.py  uses_native_mrv2_data_plane, only when the
                          source StagePool references that transfer gate
  * stage_pool.py         StagePool.__init__, add_client/remove_client, preselect_replica_id,
                          _collect_serviceable_replicas, bindings, abort_requests, ...
                          (retire_worker_request_id where the source defines it)
  * orchestrator.py       OrchestratorBase._handle_abort, _abort_request_ids,
                          _cleanup_request_ids, _release_request_bindings, ...

FAKED (transport / engine stand-ins, no behaviour of interest):
  zmq sockets, stage engine clients, output processor, message dataclasses,
  request trace span, time().
  Pools get no stage config, so only the non-native CPU path runs: no async
  chunk adapter and no MRv2 native data plane. HarnessPool rejects any other.

MODELED (harness decisions that follow the RFC-1 replay contract rather than
code that runs in pinned Python; see README "Modeled vs authentic"):
  * which events are "late" and ignored (terminal or cancelling requests,
    completions for a stage the request is not running at, duplicate starts,
    ``fail``/``lost`` for a stage that was never submitted);
  * ``bind`` is replay-only initialization: it calls the real
    ``StagePool.bind`` only for a request that is not yet known;
  * the two-phase cancel: ``cancel`` runs real ``_handle_abort`` until the
    final pool's abort is awaited, ``aborted`` resolves that await;
  * abort error: the final (second) pool abort raises inside the real
    ``_cleanup_request_ids``, so release never runs. The harness records
    terminal ``failed`` and drops its own bookkeeping; it infers no cleanup;
  * a concurrent second cancel does not start a second ``_handle_abort``;
    its RPC is acknowledged after the first with the same error and no partial.
    While the abort is pending, callers are deduplicated by correlated RPC id
    (the first caller's id included), so a repeated id is acknowledged once;
    a fire-and-forget repeat adds no caller;
  * fail-closed after abort error (an explicitly modeled harness rule, NOT
    upstream behaviour): once a request was normalized to terminal ``failed``
    by an abort error, any later ``cancel`` RPC for it is acknowledged as
    failed with the stored error and no partial, without running
    ``_handle_abort`` again (no second abort/cleanup/release). This applies
    only to prior abort failure; other terminal requests are unchanged.

Contract actions are *observations* of the real code: route/submit/deferred
from StagePool, abort from calls into pool.abort_requests for a request that
still has orchestrator state, release from _release_request_bindings,
terminal from the request trace end/fail, ack and partial from the
AbortResultMessage / OutputMessage queues.
"""

from __future__ import annotations

import abc
import asyncio
import copy
import json
import logging
import math
import shutil
import threading
import typing
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import upstream_loader as up

_log = logging.getLogger("omni_compat.upstream")
_log.addHandler(logging.NullHandler())
_log.propagate = False


COORD_NS: dict[str, Any] = {
    "__name__": "upstream_omni_coordinator",
    "dataclass": dataclass,
    "Enum": Enum,
    "ABC": abc.ABC,
    "abstractmethod": abc.abstractmethod,
    "threading": threading,
    "TypedDict": typing.TypedDict,
    "Any": Any,
    "random": None,
}
up.extract_toplevel(up.MESSAGES, ["ReplicaStatus", "ReplicaInfo", "ReplicaList"], COORD_NS)
up.extract_toplevel(up.LOAD_BALANCER, ["Task", "LoadBalancer", "RoundRobinBalancer"], COORD_NS)
ReplicaStatus = COORD_NS["ReplicaStatus"]
ReplicaInfo = COORD_NS["ReplicaInfo"]
ReplicaList = COORD_NS["ReplicaList"]
RoundRobinBalancer = COORD_NS["RoundRobinBalancer"]


class _FakeZmq:
    SUB = "SUB"
    SUBSCRIBE = "SUBSCRIBE"
    RCVTIMEO = "RCVTIMEO"
    NOBLOCK = 1

    class AgainError(Exception):
        pass

    Again = AgainError

    class ZMQError(Exception):
        pass

    Socket = object


class _FakeSub:
    """SUB socket that yields queued frames, then stops the hub loop."""

    def __init__(self, frames: list[bytes], stop: threading.Event) -> None:
        self._frames = list(frames)
        self._stop = stop

    def setsockopt(self, *_: Any) -> None:
        pass

    def connect(self, _addr: str) -> None:
        pass

    def recv(self) -> bytes:
        if self._frames:
            return self._frames.pop(0)
        self._stop.set()
        raise _FakeZmq.Again()

    def close(self) -> None:
        pass


class _FakeCtx:
    def __init__(self, frames: list[bytes], stop: threading.Event) -> None:
        self._sub = _FakeSub(frames, stop)

    def socket(self, _kind: str) -> _FakeSub:
        return self._sub

    def term(self) -> None:
        pass


class _FakePub:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def send(self, data: bytes, flags: int = 0) -> None:
        del flags
        self.sent.append(data)


_clock = {"now": 0.0}
PUB_NS: dict[str, Any] = {
    **COORD_NS,
    "__name__": "upstream_omni_coordinator.omni_coordinator",
    "json": json,
    "asdict": asdict,
    "zmq": _FakeZmq,
    "time": lambda: _clock["now"],
    "logger": _log,
    "sleep": lambda _s: None,
}
Publisher = up.extract_methods(
    up.COORDINATOR, "OmniCoordinator", ["get_active_replicas", "publish_replica_list_update"], PUB_NS
)
Hub = up.extract_methods(
    up.HUB_CLIENT,
    "OmniCoordClientForHub",
    ["_decode_replica_list", "_recv_loop", "get_replica_list", "get_replicas_for_stage"],
    PUB_NS,
)


def publish(replicas: list[dict[str, Any]], timestamp: float) -> bytes:
    """Serialize a registry exactly like the pinned PUB path (UP-only filter).

    ``replicas`` items: stage_id, input_addr, output_addr, status, queue_length,
    last_heartbeat, registered_at.  Registry order = list order.
    """
    pub = object.__new__(Publisher)
    pub._lock = threading.Lock()
    pub._pub_lock = threading.Lock()
    pub._pub = _FakePub()
    pub._replicas = {r["input_addr"]: ReplicaInfo(**{**r, "status": ReplicaStatus(r["status"])}) for r in replicas}
    _clock["now"] = timestamp
    if not pub.publish_replica_list_update():
        raise RuntimeError("publish failed")
    (data,) = pub._pub.sent
    return data


def new_hub() -> Any:
    hub = object.__new__(Hub)
    hub._coord_zmq_addr = "inproc://fake"
    hub._lock = threading.Lock()
    hub._replica_list = None
    hub._init_error = []
    return hub


def hub_deliver(hub: Any, frame: bytes) -> None:
    """Run the real receive loop over one frame (invalid frames are skipped)."""
    hub._stop_event = threading.Event()
    hub._init_done = threading.Event()
    hub._ctx = _FakeCtx([frame], hub._stop_event)
    hub._recv_loop()


def hub_reencode(replica_list: Any) -> bytes:
    """Publisher-side encoding of a decoded list (same expression as upstream)."""
    return json.dumps(asdict(replica_list)).encode("utf-8")


POOL_NS: dict[str, Any] = {
    **COORD_NS,
    "__name__": "upstream_stage_pool",
    "asyncio": asyncio,
    "math": math,
    "OrderedDict": OrderedDict,
    "Mapping": Mapping,
    "Sequence": Sequence,
    "cast": typing.cast,
    "copy": copy.copy,
    "logger": _log,
    "Task": COORD_NS["Task"],
    "ReplicaStatus": ReplicaStatus,
}
if up.references_name(up.STAGE_POOL, "uses_native_mrv2_data_plane"):
    up.extract_toplevel(up.SCHED_COORDINATOR, ["uses_native_mrv2_data_plane"], POOL_NS)
up.extract_toplevel(up.STAGE_POOL, ["_ReplicaMetrics"], POOL_NS)
StagePool = up.extract_methods(
    up.STAGE_POOL,
    "StagePool",
    [
        "__init__",
        "is_distributed",
        "attach_hub",
        "attach_load_balancer",
        "_notify_membership_changed",
        "_set_replica_address",
        "add_client",
        "remove_client",
        "get_replica_id_by_addr",
        "preselect_replica_id",
        "_collect_serviceable_replicas",
        "_serviceable_replica_id_for_addr",
        "_select_talker_replica",
        "get_bound_replica_id",
        "bind",
        "release_binding",
        "release_bindings",
        "abort_requests",
    ],
    POOL_NS,
    optional=("retire_worker_request_id", "_abort_requests", "_worker_lost", "holds_client"),
)


@dataclass
class AbortRequestMessage:
    request_ids: list[str]
    rpc_id: str | None = None


@dataclass
class AbortResultMessage:
    rpc_id: str
    success: bool
    error: str | None = None
    abort_outputs: list[Any] | None = None


@dataclass
class OutputMessage:
    request_id: str
    stage_id: int
    replica_id: int | None
    engine_outputs: Any
    metrics: Any
    finished: bool
    stage_submit_ts: float | None = None


@dataclass
class ErrorMessage:
    request_id: str
    stage_id: int | None = None
    error: str = ""


class StageSubmissionMessage:
    pass


class OmniRequestOutput:
    def __init__(self, request_output: Any, stage_id: int) -> None:
        self.request_output = request_output
        self.stage_id = stage_id

    @classmethod
    def from_stage_output(cls, request_output: Any, *, stage_id: int, **_: Any) -> OmniRequestOutput:
        return cls(request_output, stage_id)


ORCH_NS: dict[str, Any] = {
    "__name__": "upstream_orchestrator",
    "shutil": shutil,
    "logger": _log,
    "AbortResultMessage": AbortResultMessage,
    "OutputMessage": OutputMessage,
    "ErrorMessage": ErrorMessage,
    "StageSubmissionMessage": StageSubmissionMessage,
    "OmniRequestOutput": OmniRequestOutput,
}
if up.references_name(up.ORCHESTRATOR, "PythonGraphPolicy"):
    up.extract_toplevel(up.GRAPH_POLICY, ["PythonGraphPolicy"], ORCH_NS)
up.extract_toplevel(up.ORCHESTRATOR, ["cleanup_request_artifact_dirs"], ORCH_NS)
OrchestratorBase = up.extract_methods(
    up.ORCHESTRATOR,
    "OrchestratorBase",
    [
        "_handle_abort",
        "_abort_request_ids",
        "_cleanup_request_ids",
        "_discard_shared_requests",
        "_release_request_bindings",
        "_release_stage_transfer_resources",
    ],
    ORCH_NS,
    optional=("_finish_request_state",),
)


class FakeClient:
    """Head-side stage client; aborts are no-ops (the RPC result is modeled)."""

    def __init__(self, input_addr: str) -> None:
        self.client_addresses = {"input_address": input_addr}

    async def abort_requests_async(self, _ids: list[str]) -> None:
        return None


class PartialBox:
    """Partial tokens collected by an AR output processor; filled on ``aborted``."""

    def __init__(self) -> None:
        self.text: str | None = None


class FakeOutputProcessor:
    """Collects one partial output per request that reached this AR stage."""

    def __init__(self) -> None:
        self.boxes: dict[str, PartialBox] = {}

    def abort_requests_collecting_outputs(self, ids: list[str], *, internal: bool, commit_state: bool):
        del internal, commit_state
        outs = [self.boxes[i] for i in ids if i in self.boxes and self.boxes[i].text is not None]
        return list(ids), outs


class HarnessPool(StagePool):
    """Real StagePool methods + the attributes whose upstream getters need engines."""

    stage_type = "llm"

    def __init__(self, stage_id: int, harness: Harness, final: bool) -> None:
        self.processor = FakeOutputProcessor()
        super().__init__(stage_id, [], output_processor=self.processor)
        gates = ("_has_chunk_transfer_adapter", "_has_native_mrv2_data_plane")
        if any(getattr(self, gate, False) is not False for gate in gates):
            raise RuntimeError(f"stage {stage_id}: harness models only the non-native CPU path")
        self.final_output = final
        self.stage_client = None
        self._harness = harness

    def schedule_release_request_resources(self, _ids: list[str]) -> None:
        pass

    async def abort_requests(self, request_ids: list[str]):
        h = self._harness
        for rid in request_ids:
            if rid in h.orch.request_states:
                h.emit({"kind": "abort", "id": rid, "stage": self.stage_id})
        if self.final_output:
            for rid in [r for r in request_ids if r in h.cancelling]:
                pending = h.cancelling[rid]
                pending.blocked.set()
                partial, error = await pending.gate
                if error is not None:
                    raise RuntimeError(error)
                for pool in h.pools:
                    if rid in pool.processor.boxes:
                        pool.processor.boxes[rid].text = partial
        return await super().abort_requests(request_ids)


class FakeSpan:
    def set_attribute(self, *_: Any) -> None:
        pass


class FakeTrace:
    def __init__(self) -> None:
        self.span = FakeSpan()
        self.failed: str | None = None
        self.ended: str | None = None

    def fail(self, reason: str) -> None:
        self.failed = reason

    def end(self, status: str) -> None:
        self.ended = status


@dataclass
class RequestState:
    request_id: str
    final_stage_id: int = 1
    final_output_stage_ids: set[int] = field(default_factory=set)
    stage_submit_ts: dict[int, float] = field(default_factory=dict)
    pipeline_timings: dict[str, float] = field(default_factory=dict)
    request_artifact_dirs: set[str] = field(default_factory=set)
    running_counter_registered: bool = False
    trace: FakeTrace = field(default_factory=FakeTrace)


class _NoCfg:
    def get_parent_id(self, _rid: str) -> None:
        return None

    def is_companion_done(self, _rid: str) -> bool:
        return True

    def cleanup_parent(self, _rid: str) -> list[str]:
        return []


class HarnessOrchestrator(OrchestratorBase):
    _route_policy = ORCH_NS.get("PythonGraphPolicy")

    def __init__(self, harness: Harness) -> None:
        self._harness = harness
        self.stage_pools = harness.pools
        self.request_states: dict[str, RequestState] = {}
        self._cfg_tracker = _NoCfg()
        self._pd_kv_params: dict[str, Any] = {}
        self._running_counter = None
        self._shared_requests = None
        self.rpc_async_queue: asyncio.Queue = asyncio.Queue()
        self.output_async_queue: asyncio.Queue = asyncio.Queue()

    def _release_request_bindings(self, request_ids: list[str]) -> None:
        for rid in request_ids:
            if rid in self.request_states:
                self._harness.emit({"kind": "release", "id": rid})
        super()._release_request_bindings(request_ids)


@dataclass
class PendingCancel:
    gate: asyncio.Future
    blocked: asyncio.Event
    task: asyncio.Task
    first_rpc: str | None = None
    extra_rpcs: list[str] = field(default_factory=list)


class Harness:
    """Feeds contract events to the real upstream objects and records actions."""

    def __init__(self, cursors: dict[int, int]) -> None:
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.hub = new_hub()
        self.pools = [HarnessPool(0, self, final=False), HarnessPool(1, self, final=True)]
        for pool in self.pools:
            pool.attach_hub(self.hub)
            pool.attach_load_balancer(RoundRobinBalancer(start_index=cursors[pool.stage_id]))
        self.orch = self.loop.run_until_complete(self._make_orch())
        self.phase: dict[str, str] = {}
        self.submitted: dict[str, dict[int, int]] = {}
        self.cancelling: dict[str, PendingCancel] = {}
        self.abort_failed: dict[str, str] = {}
        self.actions: list[dict[str, Any]] = []
        self.last_frame: bytes | None = None

    async def _make_orch(self) -> HarnessOrchestrator:
        return HarnessOrchestrator(self)

    def close(self) -> None:
        self.loop.close()
        asyncio.set_event_loop(None)

    def emit(self, action: dict[str, Any]) -> None:
        self.actions.append(action)

    def set_snapshot(self, frame: bytes) -> None:
        if frame != self.last_frame:
            hub_deliver(self.hub, frame)
            self.last_frame = frame

    def set_attached(self, attached: list[dict[str, Any]]) -> None:
        for pool in self.pools:
            want = {a["input_addr"]: a["replica_id"] for a in attached if a["stage_id"] == pool.stage_id}
            have = {
                addr: rid
                for addr, rid in pool._addr_to_replica_id.items()
                if rid < len(pool.clients) and pool.clients[rid] is not None
            }
            for addr in have:
                if addr not in want:
                    pool.remove_client(addr)
            for addr, rid in want.items():
                if have.get(addr) != rid:
                    pool.add_client(addr, FakeClient(addr), replica_id=rid)

    def step(self, event: dict[str, Any], now_ms: int) -> list[dict[str, Any]]:
        self.actions = []
        self.loop.run_until_complete(self._dispatch(event, now_ms))
        return self.actions

    async def _dispatch(self, ev: dict[str, Any], now_ms: int) -> None:
        kind, rid = ev["kind"], ev["id"]
        phase = self.phase.get(rid)
        st = self.orch.request_states.get(rid)
        active = phase in ("run0", "run1", "deferred0", "deferred1")
        submitted = active and st is not None and ev.get("stage") in st.stage_submit_ts
        if kind == "bind":
            if phase is None:
                self.pools[ev["stage"]].bind(rid, ev["input_addr"])
        elif kind == "start":
            if phase is None:
                self.orch.request_states[rid] = RequestState(rid)
                self._route(rid, 0, now_ms)
            elif phase == "deferred0":
                self._route(rid, 0, now_ms)
        elif kind == "complete":
            if ev["stage"] == 0 and phase in ("run0", "deferred1"):
                self._route(rid, 1, now_ms)
            elif ev["stage"] == 1 and phase == "run1":
                await self._finish(rid, None)
        elif kind == "fail":
            if submitted:
                await self._fail(rid, "stage_error")
        elif kind == "lost":
            if submitted:
                bound = self.pools[ev["stage"]].get_bound_replica_id(rid)
                recorded = self.submitted[rid][ev["stage"]]
                if bound != recorded:
                    raise AssertionError(f"{rid}: bound {bound} != submitted {recorded}")
                if bound == ev["replica_id"]:
                    await self._fail(rid, "engine_dead")
        elif kind == "cancel":
            await self._cancel(rid, ev["rpc_id"], phase)
        elif kind == "aborted":
            if phase == "cancelling":
                await self._aborted(rid, ev["partial"], ev["error"])
        else:
            raise ValueError(f"unknown event kind {kind!r}")

    def _route(self, rid: str, stage: int, now_ms: int) -> None:
        pool = self.pools[stage]
        candidates = [rep.input_addr for rep, _ in pool._collect_serviceable_replicas()]
        replica_id = pool.preselect_replica_id(rid)
        selected = None if replica_id is None else pool._affinity[rid]
        self.emit({"kind": "route", "id": rid, "stage": stage, "candidates": candidates, "selected": selected})
        if replica_id is None:
            self.emit({"kind": "deferred", "id": rid, "stage": stage})
            self.phase[rid] = f"deferred{stage}"
            return
        self.emit({"kind": "submit", "id": rid, "stage": stage, "replica_id": replica_id})
        self.orch.request_states[rid].stage_submit_ts[stage] = now_ms / 1000.0
        self.submitted.setdefault(rid, {})[stage] = replica_id
        pool.processor.boxes[rid] = PartialBox()
        self.phase[rid] = f"run{stage}"

    def _emit_terminal(self, rid: str, st: RequestState) -> None:
        if rid in self.orch.request_states:
            raise AssertionError(f"{rid}: cleanup did not drop request state")
        tr = st.trace
        if tr.failed is not None:
            status = "failed"
        elif tr.ended == "cancelled":
            status = "cancelled"
        elif tr.ended == "success":
            status = "completed"
        else:
            raise AssertionError(f"{rid}: no terminal trace status")
        self.emit({"kind": "terminal", "id": rid, "status": status})
        self.phase[rid] = "done"
        for pool in self.pools:
            pool.processor.boxes.pop(rid, None)

    async def _finish(self, rid: str, trace_error: str | None) -> None:
        """Successful Stage 1 completion: cleanup without abort."""
        st = self.orch.request_states[rid]
        await self.orch._cleanup_request_ids([rid], abort=False, trace_error=trace_error)
        self._emit_terminal(rid, st)

    async def _fail(self, rid: str, trace_error: str) -> None:
        """Synchronous failure cleanup, as in pinned _handle_stage_error and
        _handle_dead_replica: ``_cleanup_request_ids(abort=True)`` aborts in
        every pool, releases, then the trace records the failure."""
        st = self.orch.request_states[rid]
        await self.orch._cleanup_request_ids([rid], abort=True, trace_error=trace_error)
        self._emit_terminal(rid, st)
        self._drain(rid)

    async def _cancel(self, rid: str, rpc_id: str | None, phase: str | None) -> None:
        if phase == "cancelling":
            pending = self.cancelling[rid]
            if rpc_id is not None and rpc_id != pending.first_rpc and rpc_id not in pending.extra_rpcs:
                pending.extra_rpcs.append(rpc_id)
            return
        if rid in self.abort_failed:
            if rpc_id is not None:
                self.emit(
                    {"kind": "ack", "id": rid, "rpc_id": rpc_id, "partial": None, "error": self.abort_failed[rid]}
                )
            return
        if phase not in ("run0", "run1", "deferred0", "deferred1"):
            await self.orch._handle_abort(AbortRequestMessage([rid], rpc_id))
            self._drain(rid)
            return
        self.phase[rid] = "cancelling"
        pending = PendingCancel(
            gate=self.loop.create_future(),
            blocked=asyncio.Event(),
            task=None,  # type: ignore[arg-type]
            first_rpc=rpc_id,
        )
        self.cancelling[rid] = pending
        pending.task = asyncio.ensure_future(self.orch._handle_abort(AbortRequestMessage([rid], rpc_id)))
        waiter = asyncio.ensure_future(pending.blocked.wait())
        await asyncio.wait({pending.task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        waiter.cancel()
        if pending.task.done():
            raise AssertionError(f"{rid}: _handle_abort finished without awaiting the final pool")

    async def _aborted(self, rid: str, partial: str | None, error: str | None) -> None:
        pending = self.cancelling[rid]
        st = self.orch.request_states[rid]
        pending.gate.set_result((partial, error))
        try:
            await pending.task
        except RuntimeError:
            if error is None:
                raise
        del self.cancelling[rid]
        if error is None:
            self._emit_terminal(rid, st)
        else:
            if self.orch.request_states.pop(rid, None) is not st:
                raise AssertionError(f"{rid}: abort error but state was cleaned up")
            self.emit({"kind": "terminal", "id": rid, "status": "failed"})
            self.phase[rid] = "done"
            self.abort_failed[rid] = error
            for pool in self.pools:
                pool.processor.boxes.pop(rid, None)
        self._drain(rid)
        for extra in pending.extra_rpcs:
            self.emit({"kind": "ack", "id": rid, "rpc_id": extra, "partial": None, "error": error})

    def _drain(self, rid: str) -> None:
        while not self.orch.rpc_async_queue.empty():
            msg = self.orch.rpc_async_queue.get_nowait()
            outs = [o for o in (msg.abort_outputs or []) if o.request_id == rid]
            partial = outs[-1].engine_outputs.request_output.text if outs else None
            self.emit({"kind": "ack", "id": rid, "rpc_id": msg.rpc_id, "partial": partial, "error": msg.error})
        while not self.orch.output_async_queue.empty():
            msg = self.orch.output_async_queue.get_nowait()
            if isinstance(msg, OutputMessage):
                self.emit({"kind": "partial", "id": msg.request_id, "value": msg.engine_outputs.request_output.text})
            else:
                raise AssertionError(f"unexpected output message {msg!r}")
