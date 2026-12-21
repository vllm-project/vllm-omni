# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ordered differential traces of the live request and output loops.

Each scenario runs twice over the same scripted stage pools, admission and
session manager. The reference run uses ``OrchestratorBase._request_handler``,
the turn-based and duplex ``_dispatch_message`` overrides and
``OrchestratorBase._orchestration_loop`` with the Python graph decisions. The
native run uses ``NativeRequestPort`` and ``NativeOutputPort``, whose
``_omni_control.drive`` runs the ``RequestDriver`` and ``OutputDriver`` under
``GraphPolicy`` and ``RequestRegistry``. Output handling, routing, abort,
cleanup and the registration guard are the engine's own methods, compiled
from ``vllm_omni/engine``. Stage I/O, admission and session dispatch append to
one ordered log, and the two logs must be equal.
"""

from __future__ import annotations
import __future__

import ast
import asyncio
import logging
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import pytest

from tests.rust._extension import native as _omni_control
from tests.rust.bindings.test_graph import (
    CfgTracker,
    ErrorMessage,
    Output,
    OutputMessage,
    PythonGraphPolicy,
    ReqState,
    StageMetricsMessage,
    _abort_output,
    _terminal_empty_output,
)
from tests.rust.bindings.test_outputs import ROOT, EngineDeadError, _started, load_output_port
from tests.rust.bindings.test_requests import (
    AddCompanionRequestMessage,
    EngineQueueMessage,
    NextStageInputMessage,
    RegisterRemoteReplicaMessage,
    ShutdownRequestMessage,
    UnregisterRemoteReplicaMessage,
)
from tests.rust.bindings.test_requests import port as request_port

if TYPE_CHECKING:
    from vllm_omni.engine.orchestrator import SubmissionIdentity

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]

CHUNKS = (2, 2, 3)
LAST = len(CHUNKS) - 1
SOURCES = (
    (
        "vllm_omni/engine/orchestrator.py",
        "OrchestratorBase",
        {
            "_request_handler",
            "_handle_abort",
            "_abort_request_ids",
            "_release_stage_transfer_resources",
            "_release_request_bindings",
            "_orchestration_loop",
            "_output_close",
            "_superseded",
            "_handle_processed_outputs",
            "_discard_shared_requests",
            "_finish_request_state",
            "_cleanup_request_ids",
            "_note_routed_stage_output",
            "_finish_raw_terminal_requests",
            "_capture_registration",
            "_registration_current",
            "_route_output",
            "_intercept_stage_output",
            "_is_auxiliary_stage",
            "_stage_graph",
            "_resolve_next_stage_id",
            "_stage_receives_async_chunks",
        },
    ),
    ("vllm_omni/engine/orchestrator.py", "Orchestrator", {"_dispatch_message"}),
    ("vllm_omni/engine/duplex_orchestrator.py", "DuplexOrchestrator", {"_dispatch_message"}),
)


with pytest.MonkeyPatch.context() as _patch:
    output_port = load_output_port(_patch)

if TYPE_CHECKING:
    from vllm_omni.engine._native_outputs import NativeOutputPort
    from vllm_omni.engine._native_requests import NativeRequestPort
else:
    # The ports are loaded from source with stub dependencies; mypy sees the engine classes.
    NativeRequestPort = request_port.NativeRequestPort
    NativeOutputPort = output_port.NativeOutputPort


def _lift():
    """Compile ``SubmissionIdentity`` and the engine methods into ``Base``, ``Turn(Base)`` and ``Duplex(Turn)``."""
    module = ast.parse("class Base:\n    pass\nclass Turn(Base):\n    pass\nclass Duplex(Turn):\n    pass\n")
    orchestrator = ast.parse((ROOT / SOURCES[0][0]).read_text())
    identity = [node for node in orchestrator.body if getattr(node, "name", None) == "SubmissionIdentity"]
    for target, (relative, owner, names) in zip(cast(list[ast.ClassDef], module.body), SOURCES, strict=True):
        tree = ast.parse((ROOT / relative).read_text())
        source = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
        methods = [
            node
            for node in source.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names
        ]
        target.body = [*methods]
        assert {node.name for node in methods} == names
    module.body[:0] = identity
    namespace = {
        "asyncio": asyncio,
        "Any": Any,
        "NamedTuple": NamedTuple,
        "cast": cast,
        "logger": logging.getLogger(__name__),
        "EngineDeadError": EngineDeadError,
        "is_diffusion_request_started_output": _started,
        "OutputMessage": OutputMessage,
        "StageMetricsMessage": StageMetricsMessage,
        "ErrorMessage": ErrorMessage,
        "AbortResultMessage": OutputMessage,
        "RequestOutputKind": SimpleNamespace(FINAL_ONLY="FINAL_ONLY"),
        "OmniRequestOutput": SimpleNamespace(from_stage_output=_abort_output),
        "PythonGraphPolicy": PythonGraphPolicy,
        "_build_terminal_empty_output": _terminal_empty_output,
        "cleanup_request_artifact_dirs": lambda dirs: None,
        "stage_receives_chunks": lambda model_config: False,
        "AddCompanionRequestMessage": AddCompanionRequestMessage,
        "NextStageInputMessage": NextStageInputMessage,
        "RegisterRemoteReplicaMessage": RegisterRemoteReplicaMessage,
        "UnregisterRemoteReplicaMessage": UnregisterRemoteReplicaMessage,
        "ShutdownRequestMessage": ShutdownRequestMessage,
        "StageSubmissionMessage": EngineQueueMessage,
        "TextInputUpdate": EngineQueueMessage,
        "InteractionMessage": EngineQueueMessage,
    }
    flags = __future__.annotations.compiler_flag
    exec(compile(module, "live_trace", "exec", flags=flags, dont_inherit=True), namespace)
    return namespace["Turn"], namespace["Duplex"]


Turn, Duplex = _lift()


@dataclass(frozen=True)
class Fence:
    epoch: int
    turn_id: int


@dataclass(eq=False)
class State(ReqState):
    _native_progress_enabled = True
    tag: str = ""
    session_id: str | None = None
    fence: Fence | None = None


def _state(rid, tag, **fields):
    return State(
        request_id=rid,
        final_stage_id=LAST,
        final_output_stage_ids={LAST},
        sampling_params_list=[None] * len(CHUNKS),
        tag=tag,
        **fields,
    )


class Stage:
    stage_type = "llm"
    stage_vllm_config = None

    def __init__(self, host, stage_id):
        self.host = host
        self.stage_id = stage_id
        self.final_output = stage_id == LAST
        self.stage_client = SimpleNamespace(final_output_type="text")
        self.clients = []
        self.batches: deque[list[Output]] = deque()

    def available_replica_ids(self):
        return [0]

    live_replica_ids = available_replica_ids

    def has_non_empty_output(self, output):
        return True

    def get_bound_replica_id(self, request_id):
        return 0

    async def poll_llm_raw_output(self, replica_id, *, timeout_s):
        await asyncio.sleep(0)
        if not self.batches:
            return None
        batch = self.batches.popleft()
        self.host.note("poll", self.stage_id, batch[0].multimodal_output)
        return batch

    async def abort_requests(self, request_ids):
        self.host.note("abort", self.stage_id, *request_ids)
        await self.host.until(*self.host.delays.pop(("abort", self.stage_id), ()))
        self.batches = deque(batch for batch in self.batches if batch[0].request_id not in request_ids)
        await asyncio.sleep(0)
        return []

    def release_bindings(self, request_ids):
        self.host.note("release", self.stage_id, *request_ids)

    def schedule_release_request_resources(self, request_ids):
        pass


class Client:
    def __init__(self, host):
        self.host = host

    async def put(self, message):
        engine = getattr(message, "engine_outputs", None)
        label = getattr(engine, "multimodal_output", None)
        finished = getattr(message, "finished", None)
        self.host.note("client", type(message).__name__, message.request_id, message.stage_id, finished, label)


class Feed:
    """Request queue that releases each message once its ``after`` entries are logged."""

    def __init__(self, host, script):
        self.host = host
        self.script = deque(script)

    async def get(self):
        await self.host.until(*self.script[0][1])
        return self.script.popleft()[0]


class Sessions:
    """Session manager whose dispatch registers or advances a session-owned request in place."""

    def __init__(self, host):
        self.host = host

    def accepts(self, msg):
        return msg.type == "session"

    def dispatch(self, msg):
        host = self.host
        state = host.request_states.get(msg.request_id)
        if state is None:
            state = _state(msg.request_id, msg.tag, session_owned=True, session_id="s", fence=msg.fence)
            host.request_states[msg.request_id] = state
        else:
            state.fence = msg.fence
            state.tag = msg.tag
            if host._native_registry is not None:
                host._native_registry.refresh(msg.request_id)
        host.note("session", msg.request_id, msg.tag)
        host._submit(0, state)


class Host:
    _events_queue = None
    _output_sequence = None
    _native_graph = None
    _native_registry = None
    _route_policy = PythonGraphPolicy
    _shared_requests = None
    _running_counter = None
    _membership = None
    weight_sharing = None
    stage_metadata = None
    async_chunk = False
    _pd_pair = None
    _event_driven_orch = False

    def __init__(self, script, delays):
        self.log = []
        self.changed = asyncio.Event()
        self.delays = dict(delays)
        self.num_stages = len(CHUNKS)
        self.stage_pools = [Stage(self, stage_id) for stage_id in range(self.num_stages)]
        self.request_states = {}
        self._pd_kv_params = {}
        self._cfg_tracker = CfgTracker([], {}, set())
        self._orch_monitor = SimpleNamespace(note_loop=lambda idle: None, register_replica=lambda *args: None)
        self._shutdown_event = asyncio.Event()
        self.output_async_queue = self.rpc_async_queue = Client(self)
        self.request_async_queue = Feed(self, script)
        self.session_manager = Sessions(self)
        self._native_abort_latches = None

    if TYPE_CHECKING:
        # Lifted from ``OrchestratorBase`` into ``Turn``, which every concrete host mixes in.
        def _resolve_next_stage_id(self, src_stage_id: int, target_stage_id: int | None = None) -> int: ...

        def _capture_registration(self, state: ReqState, request_id: str | None = None) -> SubmissionIdentity: ...

        def _registration_current(self, state: ReqState | None, guard: SubmissionIdentity) -> bool: ...

    def note(self, *entry):
        self.log.append(entry)
        self.changed.set()
        self.changed = asyncio.Event()

    async def until(self, *entries):
        while not all(entry in self.log for entry in entries):
            await self.changed.wait()

    def _submit(self, stage_id, state):
        state.stage_submit_ts[stage_id] = float(stage_id)
        self.note("submit", stage_id, state.request_id, state.tag)
        count = CHUNKS[stage_id]
        self.stage_pools[stage_id].batches.extend(
            [Output(state.request_id, index == count - 1, multimodal_output=f"{state.tag}@{stage_id}.{index}")]
            for index in range(count)
        )

    async def _handle_add_request(self, msg):
        state = _state(msg.request_id, msg.tag)
        self.request_states[msg.request_id] = state
        self._submit(0, state)

    async def _process_llm_stage_outputs(self, stage_id, replica_id, raw_outputs, raw_terminal_request_ids):
        return list(raw_outputs)

    def _attach_finished_stage_metrics(self, stage_id, replica_id, output, req_state):
        return f"metrics{stage_id}"

    async def _forward_to_next_stage(
        self, req_id, stage_id, output, req_state, *, src_replica_id, is_streaming_session, is_final_update
    ):
        next_stage = self._resolve_next_stage_id(stage_id)
        guard = self._capture_registration(req_state)
        self.note("forward", req_id, stage_id, next_stage, is_final_update)
        await self.until(*self.delays.pop((req_id, next_stage), ()))
        if self._registration_current(req_state, guard):
            self._submit(next_stage, req_state)
        else:
            self.note("stale", req_id, next_stage)


class NativeHost(NativeRequestPort, NativeOutputPort, Host):
    _native_control = _omni_control
    _route_policy = _omni_control.GraphPolicy

    def __init__(self, script, delays):
        super().__init__(script, delays)
        self.request_states = self._native_registry = _omni_control.RequestRegistry()
        self._native_abort_latches = {}


HOSTS = {
    (False, False): type("PythonTurnHost", (Host, Turn), {}),
    (False, True): type("PythonDuplexHost", (Host, Duplex), {}),
    (True, False): type("NativeTurnHost", (NativeHost, Turn), {}),
    (True, True): type("NativeDuplexHost", (NativeHost, Duplex), {"_native_duplex": object()}),
}


def _message(kind, rid, tag=None, cls=EngineQueueMessage, **attrs):
    msg = cls(0, kind)
    del msg.parent_id
    msg.__dict__.update(ident=rid, request_id=rid, tag=tag or rid, **attrs)
    return msg


def _client(rid, tag):
    return ("client", "OutputMessage", rid, LAST, True, f"{tag}@{LAST}.{CHUNKS[LAST] - 1}")


def _shutdown(*after):
    return _message("shutdown", "shutdown", cls=ShutdownRequestMessage), after


def stream():
    script = [
        (_message("add_request", "a"), ()),
        (_message("add_request", "b"), [("poll", 0, "a@0.1")]),
        _shutdown(_client("a", "a"), _client("b", "b")),
    ]
    expect = [("submit", stage, rid, rid) for stage in range(len(CHUNKS)) for rid in "ab"]
    return script, {}, expect + [("client", "OutputMessage", "a", LAST, False, "a@2.0"), ("release", LAST, "b")]


def abort_retry():
    script = [
        (_message("add_request", "r", "r1"), ()),
        (_message("abort", "r", request_ids=["r"], rpc_id=None), [("forward", "r", 1, 2, False)]),
        (_message("add_request", "r", "r2"), ()),
        _shutdown(_client("r", "r2")),
    ]
    delays = {("r", 2): [("submit", 0, "r", "r2")]}
    return script, delays, [("abort", LAST, "r"), ("stale", "r", 2), ("submit", 2, "r", "r2")]


def turn_advance():
    script = [
        (_message("session", "d", "d1", fence=Fence(0, 1)), ()),
        (_message("add_request", "t"), ()),
        (_message("session", "d", "d2", fence=Fence(0, 2)), [("forward", "d", 0, 1, False)]),
        _shutdown(("poll", LAST, f"d2@{LAST}.{CHUNKS[LAST] - 1}"), _client("t", "t")),
    ]
    delays = {("d", 1): [("session", "d", "d2")]}
    return script, delays, [("stale", "d", 1), ("submit", 1, "d", "d2"), ("submit", LAST, "d", "d2")]


def abort_window():
    script = [
        (_message("add_request", "o"), ()),
        (_message("add_request", "w"), ()),
        (_message("abort", "w", request_ids=["w"], rpc_id=None), [("poll", 0, "w@0.0")]),
        _shutdown(_client("o", "o"), ("release", LAST, "w")),
    ]
    delays = {("abort", 0): [("poll", 0, "w@0.1")]}
    return script, delays, [("abort", 0, "w"), ("poll", 0, "w@0.1"), _client("o", "o")]


SCENARIOS = {
    "stream": (stream, False),
    "abort_retry": (abort_retry, False),
    "turn_advance": (turn_advance, True),
    "abort_window": (abort_window, False),
    "abort_window_duplex": (abort_window, True),
}


def observe(name, native, **overrides):
    """Run one scenario through both loops of one host and return its log and final request state."""
    build, duplex = SCENARIOS[name]
    script, delays, _ = build()

    async def main():
        host = HOSTS[native, duplex](script, delays)
        host.__dict__.update(overrides)
        output = host._run_native_outputs() if native else host._orchestration_loop()
        await asyncio.wait_for(asyncio.gather(host._request_handler(), output), timeout=10)
        states = {
            rid: (state.tag, sorted(state.finished_stage_ids), sorted(state.stage_submit_ts), state.fence)
            for rid in sorted(host.request_states)
            for state in [host.request_states[rid]]
        }
        return (
            host.log,
            states,
            bool(host._native_abort_latches or getattr(host, "_aborting_outputs", None)),
            len(host.request_async_queue.script),
        )

    return asyncio.run(main())


@pytest.mark.parametrize("name", SCENARIOS)
def test_live_loops_match_python_trace(name):
    expected = observe(name, False)
    log = expected[0]
    assert all(entry in log for entry in SCENARIOS[name][0]()[2]), log
    assert observe(name, True) == expected


@pytest.mark.parametrize("name", ["abort_window", "abort_window_duplex"])
@pytest.mark.parametrize("native", [False, True])
def test_abort_window_drops_pending_stage_outputs(name, native):
    log, states, latched, _ = observe(name, native)
    held = log.index(("poll", 0, "w@0.1"))
    assert log.index(("abort", 0, "w")) < held, log
    kinds = ("client", "forward", "submit", "stale")
    assert not [entry for entry in log[held:] if entry[0] in kinds and "w" in entry[1:4]], log
    assert _client("o", "o") in log and "w" not in states and not latched, log


class Perturbed:
    """Proxy whose ``name`` results, on the class or on instances it constructs, pass through ``change``."""

    def __init__(self, target, name, change):
        self.target = target
        self.name = name
        self.change = change

    def __call__(self, *args):
        return Perturbed(self.target(*args), self.name, self.change)

    def __getattr__(self, name):
        value = getattr(self.target, name)
        if name != self.name:
            return value
        return lambda *args, **kwargs: self.change(value(*args, **kwargs))


def _skip_stage(next_stage):
    return next_stage + 1 if next_stage == 1 else next_stage


def _keep_state(plan):
    return plan[0], False


def _policy(name, change):
    policy = Perturbed(_omni_control.GraphPolicy, name, change)
    return {"_route_policy": policy}


PERTURBATIONS = {
    "next_stage": ("stream", _policy("next_stage", _skip_stage)),
    "completion": ("abort_retry", _policy("plan_completion", _keep_state)),
    "turn_guard": ("turn_advance", {"_registration_current": lambda state, guard: True}),
}


@pytest.mark.parametrize("perturbation", PERTURBATIONS)
def test_perturbed_live_decision_fails_the_comparison(perturbation):
    name, overrides = PERTURBATIONS[perturbation]
    assert observe(name, True, **overrides) != observe(name, False)
