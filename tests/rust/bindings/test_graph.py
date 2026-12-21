# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Differential tests for ``_omni_control.GraphPolicy``.

The routing, raw-terminal, abort and cleanup drivers are compiled straight from
``OrchestratorBase`` in ``vllm_omni/engine/orchestrator.py`` onto a harness whose
I/O and hooks append to an effect log, so vLLM is not imported. Each randomized
scenario runs through the same driver code twice, once with the Python
decisions (``PythonGraphPolicy`` as the route
policy) and once with ``GraphPolicy``; effects, hook probes and the resulting
request state must match exactly. Registration and duplex fence checks use the
host's ``_capture_registration`` and ``_registration_current``.
"""

from __future__ import annotations
import __future__

import ast
import asyncio
import copy
import importlib.util
import inspect
import logging
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import pytest

from tests.rust._extension import native as _omni_control

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]

GraphPolicy = _omni_control.GraphPolicy
SEEDS = range(3000)
ORCHESTRATOR = Path(__file__).resolve().parents[3] / "vllm_omni" / "engine" / "orchestrator.py"
_FALLBACK_SPEC = importlib.util.spec_from_file_location(
    "_omni_python_graph_policy", ORCHESTRATOR.with_name("_python_graph_policy.py")
)
assert _FALLBACK_SPEC is not None and _FALLBACK_SPEC.loader is not None
_FALLBACK = sys.modules[_FALLBACK_SPEC.name] = importlib.util.module_from_spec(_FALLBACK_SPEC)
_FALLBACK_SPEC.loader.exec_module(_FALLBACK)
PythonGraphPolicy = _FALLBACK.PythonGraphPolicy
ROUTE_METHODS = (
    "plan_stage_output",
    "commit_stage_marks",
    "forward_decision",
    "first_forward_is_final",
    "needs_terminal_forward",
    "plan_completion",
    "plan_raw_terminal_mark",
    "raw_terminal_action",
    "collects_abort_outputs",
    "abort_output_targets",
    "terminal_abort_flags",
    "plan_cleanup",
    "extend_cleanup_ids",
)
DRIVERS = (
    "_route_output",
    "_finish_raw_terminal_requests",
    "_apply_raw_terminal_stage_finish",
    "_abort_request_ids",
    "_cleanup_request_ids",
    "_finish_request_state",
    "_superseded",
    "_stage_graph",
    "_resolve_next_stage_id",
    "_capture_registration",
    "_registration_current",
)


class OutputMessage(SimpleNamespace):
    pass


class StageMetricsMessage(SimpleNamespace):
    pass


class ErrorMessage(SimpleNamespace):
    pass


def _terminal_empty_output(request_id: str, *, final_output_type: Any, audio_sample_rate: Any) -> tuple[Any, ...]:
    return ("empty", request_id, final_output_type, audio_sample_rate)


def _abort_output(request_output: Any, **kwargs: Any) -> tuple[Any, ...]:
    return ("abort", request_output, sorted(kwargs.items()))


def load_drivers() -> dict[str, Any]:
    tree = ast.parse(ORCHESTRATOR.read_text(), str(ORCHESTRATOR))
    base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OrchestratorBase")
    methods = [
        node for node in base.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in DRIVERS
    ]
    assert sorted(method.name for method in methods) == sorted(DRIVERS)
    namespace: dict[str, Any] = {
        "Any": Any,
        "NamedTuple": NamedTuple,
        "PythonGraphPolicy": PythonGraphPolicy,
        "OutputMessage": OutputMessage,
        "StageMetricsMessage": StageMetricsMessage,
        "ErrorMessage": ErrorMessage,
        "RequestOutputKind": SimpleNamespace(FINAL_ONLY="FINAL_ONLY"),
        "OmniRequestOutput": SimpleNamespace(from_stage_output=_abort_output),
        "logger": logging.getLogger(__name__),
        "_build_terminal_empty_output": _terminal_empty_output,
        "cleanup_request_artifact_dirs": lambda dirs: None,
    }
    identity = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SubmissionIdentity")
    module = ast.Module(body=[identity, *methods], type_ignores=[])
    flags = __future__.annotations.compiler_flag
    exec(compile(module, str(ORCHESTRATOR), "exec", flags=flags, dont_inherit=True), namespace)
    return {name: namespace[name] for name in DRIVERS}


def run(coro: Any) -> Any:
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    coro.close()
    raise AssertionError("driver suspended on a harness that never blocks")


@dataclass
class Segment:
    finished: bool = False


@dataclass
class Streaming:
    enabled: bool = False
    segments: dict[int, Segment] = field(default_factory=dict)

    def segment(self, stage_id: int) -> Segment:
        return self.segments.get(stage_id) or Segment()


@dataclass
class ReqState:
    request_id: str = "r"
    final_stage_id: int = -1
    final_output_stage_ids: set[int] = field(default_factory=set)
    finished_final_output_stage_ids: set[int] = field(default_factory=set)
    finished_stage_ids: set[int] = field(default_factory=set)
    stage_submit_ts: dict[int, float] = field(default_factory=dict)
    session_owned: bool = False
    streaming: Streaming = field(default_factory=Streaming)
    skip_legacy_stage_forward: bool = False
    yield_stage_id: int | None = None
    yield_stage_output: Any = None
    pending_final_output: Any = None
    sampling_params_list: list[Any] = field(default_factory=list)
    pd_prefill_multimodal_output: Any = None
    pipeline_timings: dict[str, float] = field(default_factory=dict)
    running_counter_registered: bool = False
    request_artifact_dirs: set[str] = field(default_factory=set)
    trace: Any = None
    fence: Any = None


@dataclass
class Output:
    request_id: str
    finished: bool
    kv_transfer_params: Any = None
    multimodal_output: Any = None


@dataclass
class World:
    metadata: list[list[int] | None] | None
    auxiliary: list[bool]
    num_stages: int
    final_output: list[bool] = field(default_factory=list)
    stage_types: list[str | None] = field(default_factory=list)
    receives: list[bool] = field(default_factory=list)
    async_chunk: bool = False
    pd_pair: tuple[int, int] | None = None
    intercept: bool = False
    forward_effect: str = "none"
    states: dict[str, ReqState] = field(default_factory=dict)
    traced: set[str] = field(default_factory=set)
    parent_of: dict[str, str] = field(default_factory=dict)
    companions_done: set[str] = field(default_factory=set)
    abort_replies: dict[int, list[str]] = field(default_factory=dict)
    events: list[tuple[Any, ...]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.final_output = self.final_output or [False] * self.num_stages
        self.stage_types = self.stage_types or [None] * self.num_stages


class Trace:
    def __init__(self, rid: str, log: list[tuple[Any, ...]]) -> None:
        self.rid = rid
        self.log = log
        self.first_outputs: set[int] = set()
        self.span = SimpleNamespace(set_attribute=lambda *args: None)

    def output(self, stage_id: int) -> None:
        self.first_outputs.add(stage_id)
        self.log.append(("trace.output", self.rid, stage_id))

    def finish_stage(self, stage_id: int) -> None:
        self.log.append(("trace.finish_stage", self.rid, stage_id))

    def fail(self, error_type: str) -> None:
        self.log.append(("trace.fail", self.rid, error_type))

    def end(self, outcome: str) -> None:
        self.log.append(("trace.end", self.rid, outcome))


class CfgTracker:
    def __init__(self, log: list[tuple[Any, ...]], parent_of: dict[str, str], done: set[str]) -> None:
        self.log = log
        self.parent_of = dict(parent_of)
        self.done = set(done)
        self.deferred: dict[str, dict[str, Any]] = {}
        self.companions: dict[str, list[str]] = {}
        for companion, parent in parent_of.items():
            self.companions.setdefault(parent, []).append(companion)

    def is_companion(self, rid: str) -> bool:
        self.log.append(("cfg.is_companion", rid))
        return rid in self.parent_of

    def has_companions(self, rid: str) -> bool:
        self.log.append(("cfg.has_companions", rid))
        return bool(self.companions.get(rid))

    def all_companions_done(self, rid: str) -> bool:
        self.log.append(("cfg.all_companions_done", rid))
        return all(companion in self.done for companion in self.companions.get(rid, ()))

    def set_companion_output(self, rid: str, output: Any) -> None:
        self.log.append(("cfg.set_companion_output", rid))
        self.done.add(rid)

    def defer_parent(self, rid: str, output: Any, stage_id: int) -> None:
        self.log.append(("cfg.defer_parent", rid, stage_id))
        self.deferred[rid] = {"stage_id": stage_id}

    def get_parent_id(self, rid: str) -> str | None:
        return self.parent_of.get(rid)

    def is_companion_done(self, rid: str) -> bool:
        return rid in self.done

    def pop_pending_parent(self, rid: str) -> dict[str, Any] | None:
        self.log.append(("cfg.pop_pending_parent", rid))
        return self.deferred.pop(rid, None)

    def cleanup_parent(self, rid: str) -> list[str]:
        self.log.append(("cfg.cleanup_parent", rid))
        return self.companions.pop(rid, [])


class Pool:
    def __init__(self, orch: Orchestrator, stage_id: int) -> None:
        world = orch.world
        self.log = orch.log
        self.stage_id = stage_id
        self.final_output = world.final_output[stage_id]
        self.stage_type = world.stage_types[stage_id]
        self.stage_client = SimpleNamespace(final_output_type=None if stage_id % 2 else "audio")
        self.replies = world.abort_replies.get(stage_id, [])

    def has_non_empty_output(self, output: Any) -> bool:
        return True

    def _infer_audio_sample_rate(self) -> int:
        return 24000

    async def abort_requests(self, request_ids: list[str]) -> list[tuple[str, str]]:
        self.log.append(("pool.abort", self.stage_id, list(request_ids)))
        return [(rid, f"partial-{self.stage_id}") for rid in self.replies]

    def get_bound_replica_id(self, rid: str) -> int:
        return self.stage_id

    def release_bindings(self, request_ids: list[str]) -> None:
        self.log.append(("pool.release", self.stage_id, list(request_ids)))


class Queue:
    def __init__(self, log: list[tuple[Any, ...]]) -> None:
        self.log = log

    async def put(self, message: Any) -> None:
        self.log.append(("put", type(message).__name__, dict(vars(message))))


class Orchestrator:
    """``OrchestratorBase`` routing drivers over logged hooks and I/O."""

    _route_policy: Any = PythonGraphPolicy
    _native_registry: Any = None
    _output_sequence = None
    _native_graph: Any = None
    _shared_requests: Any = None
    _running_counter: Any = None

    def __init__(self, world: World, native: Any) -> None:
        self.world = copy.deepcopy(world)
        self.log: list[tuple[Any, ...]] = []
        if native is not None:
            self._route_policy = native
        self.auxiliary = self.world.auxiliary
        self.stage_metadata = (
            None
            if self.world.metadata is None
            else [SimpleNamespace(engine_input_source=sources) for sources in self.world.metadata]
        )
        self.stage_pools = [Pool(self, stage_id) for stage_id in range(self.world.num_stages)]
        self.request_states = self.world.states
        for rid in self.world.traced & self.request_states.keys():
            self.request_states[rid].trace = Trace(rid, self.log)
        self._cfg_tracker = CfgTracker(self.log, self.world.parent_of, self.world.companions_done)
        self.async_chunk = self.world.async_chunk
        self._pd_pair = self.world.pd_pair
        self._pd_kv_params: dict[str, Any] = {}
        self.output_async_queue = Queue(self.log)

    if TYPE_CHECKING:
        # Installed from ``OrchestratorBase`` by ``load_drivers`` below.
        async def _route_output(
            self, stage_id: int, replica_id: int, output: Any, req_state: ReqState, stage_metrics: Any
        ) -> None: ...

        async def _apply_raw_terminal_stage_finish(self, stage_id: int, eco: Any, req_state: ReqState) -> bool: ...

        async def _finish_raw_terminal_requests(
            self, stage_id: int, replica_id: int, request_ids: set[str]
        ) -> None: ...

        async def _cleanup_request_ids(
            self,
            request_ids: list[str],
            *,
            abort: bool = False,
            release_owners: bool = False,
            trace_error: str | None = None,
        ) -> list[OutputMessage]: ...

        def _stage_graph(self) -> Any: ...

        def _resolve_next_stage_id(self, src_stage_id: int, target_stage_id: int | None = None) -> int: ...

    def _is_auxiliary_stage(self, stage_id: int) -> bool:
        return 0 <= stage_id < len(self.auxiliary) and self.auxiliary[stage_id]

    def _stage_receives_async_chunks(self, stage_id: int) -> bool:
        self.log.append(("probe", stage_id))
        return self.world.receives[stage_id]

    async def _intercept_stage_output(self, stage_id: int, *args: Any) -> bool:
        self.log.append(("intercept", stage_id))
        return self.world.intercept

    async def _handle_cfg_companion_ready(self, req_id: str) -> None:
        self.log.append(("cfg_ready", req_id))

    async def _forward_to_next_stage(
        self,
        req_id: str,
        stage_id: int,
        output: Any,
        req_state: ReqState,
        *,
        src_replica_id: int,
        is_streaming_session: bool,
        is_final_update: bool,
    ) -> None:
        next_stage = self._resolve_next_stage_id(stage_id)
        self.log.append(("forward", req_id, stage_id, next_stage, is_streaming_session, is_final_update))
        if self.world.forward_effect == "submit":
            req_state.stage_submit_ts[next_stage] = 2.0
        elif self.world.forward_effect == "drop":
            self.request_states.pop(req_id, None)

    def _attach_finished_stage_metrics(self, stage_id: int, replica_id: int, output: Any, req_state: Any) -> Any:
        return ("finished_metrics", stage_id, replica_id)

    async def _finish_session_owned_raw_terminal(self, stage_id: int, replica_id: int, rid: str, *args: Any) -> None:
        self.log.append(("session_raw_terminal", stage_id, rid))

    def _discard_shared_requests(self, request_ids: list[str]) -> None:
        self.log.append(("discard_shared", list(request_ids)))

    def _release_request_bindings(self, request_ids: list[str]) -> None:
        self.log.append(("release_bindings", list(request_ids)))

    def _release_stage_transfer_resources(self, request_ids: list[str]) -> None:
        self.log.append(("release_transfer", list(request_ids)))

    def apply(self, event: tuple[Any, ...]) -> None:
        kind = event[0]
        if kind == "route":
            _, stage_id, finished, metrics, kv_params = event
            req_state = self.request_states.get("r")
            if req_state is not None:
                output = Output("r", finished, kv_transfer_params=kv_params, multimodal_output=("mm", stage_id))
                run(self._route_output(stage_id, 0, output, req_state, metrics))
        elif kind == "raw":
            _, stage_id, finish_reason, segment_finished = event
            req_state = self.request_states.get("r")
            if req_state is not None:
                eco = SimpleNamespace(finish_reason=finish_reason, is_segment_finished=segment_finished)
                terminal = run(self._apply_raw_terminal_stage_finish(stage_id, eco, req_state))
                self.log.append(("raw_terminal", stage_id, terminal))
                if terminal:
                    run(self._finish_raw_terminal_requests(stage_id, 1, {"r"}))
        else:
            _, request_ids, abort = event
            outputs = run(self._cleanup_request_ids(list(request_ids), abort=abort))
            self.log.append(("cleanup_returned", [dict(vars(message)) for message in outputs]))

    def snapshot(self) -> tuple[Any, ...]:
        states = {
            rid: {name: value for name, value in vars(state).items() if name != "trace"}
            for rid, state in self.request_states.items()
        }
        tracker = {name: value for name, value in vars(self._cfg_tracker).items() if name != "log"}
        return self.log, states, tracker, self._pd_kv_params


for _name, _driver in load_drivers().items():
    setattr(Orchestrator, _name, _driver)


class Recorder:
    """Stands in for the ``GraphPolicy`` class and records every class-level decision."""

    def __init__(self) -> None:
        self.seen: set[tuple[str, Any]] = set()

    def __call__(self, *args: Any) -> Any:
        return GraphPolicy(*args)

    def __getattr__(self, name: str) -> Any:
        target = getattr(GraphPolicy, name)

        def record(*args: Any, **kwargs: Any) -> Any:
            result = target(*args, **kwargs)
            decision = result.delivery if name == "plan_stage_output" else result
            self.seen.add((name, decision if isinstance(decision, (str, bool)) else type(decision).__name__))
            return result

        return record


def random_subset(rng: random.Random, universe: range) -> set[int]:
    return {stage for stage in universe if rng.random() < 0.5}


def random_topology(rng: random.Random) -> World:
    num_stages = rng.randint(1, 6)
    num_meta = rng.choice([0, num_stages, num_stages, max(0, num_stages - 1), num_stages + 1])
    metadata: list[list[int] | None] = []
    for stage in range(num_meta):
        if stage == 0 or rng.random() < 0.3:
            metadata.append(rng.choice([None, []]))
        else:
            metadata.append(rng.sample(range(stage), rng.randint(1, min(3, stage))))
    auxiliary = [stage > 0 and rng.random() < 0.2 for stage in range(max(num_meta, num_stages))]
    return World(
        metadata=metadata if metadata or rng.random() < 0.5 else None, auxiliary=auxiliary, num_stages=num_stages
    )


def random_state(rng: random.Random, rid: str, stages: range) -> ReqState:
    return ReqState(
        request_id=rid,
        final_stage_id=rng.randint(-1, len(stages)),
        final_output_stage_ids=random_subset(rng, stages) if rng.random() < 0.4 else set(),
        finished_final_output_stage_ids=random_subset(rng, stages),
        finished_stage_ids=random_subset(rng, stages),
        stage_submit_ts={stage: 1.0 for stage in random_subset(rng, stages)},
        session_owned=rng.random() < 0.15,
        streaming=Streaming(
            enabled=rng.random() < 0.35,
            segments={stage: Segment(rng.random() < 0.4) for stage in random_subset(rng, stages)},
        ),
        skip_legacy_stage_forward=rng.random() < 0.1,
        yield_stage_id=rng.choice([None, None, *stages]),
        pending_final_output=OutputMessage(request_id=rid, earlier=True) if rng.random() < 0.2 else None,
        sampling_params_list=[
            SimpleNamespace(output_kind=rng.choice([None, "FINAL_ONLY", "CUMULATIVE"])) for _ in stages
        ],
        running_counter_registered=rng.random() < 0.5,
    )


def random_world(seed: int) -> World:
    rng = random.Random(seed)
    world = random_topology(rng)
    stages = range(world.num_stages)
    world.final_output = [rng.random() < 0.5 for _ in stages]
    world.stage_types = [rng.choice(["llm", "llm", "diffusion", None]) for _ in stages]
    world.receives = [rng.random() < 0.5 for _ in range(world.num_stages + 2)]
    world.async_chunk = rng.random() < 0.5
    world.pd_pair = rng.choice([None, (0, 1)])
    world.intercept = rng.random() < 0.1
    world.forward_effect = rng.choice(["submit", "submit", "drop", "none"])
    world.states = {rid: random_state(rng, rid, stages) for rid in ("r", "p", "c") if rid == "r" or rng.random() < 0.5}
    world.traced = {rid for rid in world.states if rng.random() < 0.5}
    world.parent_of = rng.choice([{}, {}, {"r": "p"}, {"c": "r"}])
    world.companions_done = {rid for rid in world.parent_of if rng.random() < 0.5}
    world.abort_replies = {stage: rng.sample(["r", "p", "c", "x"], rng.randint(0, 3)) for stage in stages}
    for _ in range(rng.randint(1, 4)):
        roll = rng.random()
        stage_id = rng.randrange(world.num_stages)
        if roll < 0.6:
            metrics = ("metrics", stage_id) if rng.random() < 0.5 else None
            kv_params = rng.choice([None, {"remote": stage_id}, [("remote", stage_id)]])
            world.events.append(("route", stage_id, rng.random() < 0.7, metrics, kv_params))
        elif roll < 0.9:
            world.events.append(("raw", stage_id, rng.choice([None, "stop"]), rng.random() < 0.3))
        else:
            request_ids = tuple(rng.choice(["r", "p", "c"]) for _ in range(rng.randint(1, 3)))
            world.events.append(("cleanup", request_ids, rng.random() < 0.5))
    return world


def test_graph_drivers_match_python_decisions() -> None:
    recorder = Recorder()
    for seed in SEEDS:
        world = random_world(seed)
        python = Orchestrator(world, None)
        native = Orchestrator(world, recorder)
        for event in world.events:
            python.apply(event)
            native.apply(event)
        assert native.snapshot() == python.snapshot(), (seed, world.events)
    expected = {
        *(("plan_stage_output", delivery) for delivery in ("emit", "defer_final", "yield", "metrics", "none")),
        *(("forward_decision", decision) for decision in ("skip", "defer_cfg", "forward")),
        *(
            ("raw_terminal_action", action)
            for action in ("session", "flush_pending", "await_pending", "ignore", "emit_empty")
        ),
        ("first_forward_is_final", True),
        ("needs_terminal_forward", True),
        ("plan_completion", "tuple"),
        ("commit_stage_marks", "NoneType"),
    }
    assert expected <= recorder.seen, expected - recorder.seen


def test_graph_next_stage_matches_python_resolver() -> None:
    for seed in SEEDS:
        world = random_topology(random.Random(seed))
        python = Orchestrator(world, None)
        native = Orchestrator(world, GraphPolicy)
        for src in range(world.num_stages + 1):
            assert native._resolve_next_stage_id(src) == python._resolve_next_stage_id(src), (seed, src, world)
            assert native._resolve_next_stage_id(src, 7) == 7
        assert native._stage_graph().num_stages == world.num_stages


def test_graph_policy_follows_in_place_topology_edits() -> None:
    world = World(metadata=[None, [0], [0], [1, 2]], auxiliary=[False] * 4, num_stages=4)
    python = Orchestrator(world, None)
    native = Orchestrator(world, GraphPolicy)

    def assert_same() -> None:
        for src in range(5):
            assert native._resolve_next_stage_id(src) == python._resolve_next_stage_id(src), src

    assert_same()
    policy = native._stage_graph()
    assert native._stage_graph() is policy
    edits = (
        lambda orch: orch.stage_metadata[1].engine_input_source.clear(),
        lambda orch: orch.auxiliary.__setitem__(2, True),
        lambda orch: orch.stage_metadata.append(SimpleNamespace(engine_input_source=[0])),
        lambda orch: orch.auxiliary.append(True),
        lambda orch: setattr(orch.stage_metadata[3], "engine_input_source", [0]),
    )
    for edit in edits:
        edit(python)
        edit(native)
        assert_same()
        assert native._stage_graph() is not policy
        policy = native._stage_graph()


def test_graph_prewarm_and_upstream_source() -> None:
    for seed in SEEDS:
        rng = random.Random(seed)
        world = random_topology(rng)
        native = Orchestrator(world, GraphPolicy)
        policy = native._stage_graph()
        entry = rng.randrange(world.num_stages)
        final_stage = rng.randint(entry - 1, world.num_stages + 1)
        expected = [stage for stage in range(entry + 1, final_stage + 1) if not native._is_auxiliary_stage(stage)]
        python = Orchestrator(world, None)._stage_graph()
        assert list(python.prewarm_stages(entry, final_stage)) == policy.prewarm_stages(entry, final_stage) == expected
        metadata = world.metadata or []
        for stage in expected:
            sources = metadata[stage] if stage < len(metadata) else None
            assert (
                python.upstream_source(stage) == policy.upstream_source(stage) == (sources[0] if sources else stage - 1)
            )


def test_graph_rejects_invalid_topology_and_stage_ids() -> None:
    with pytest.raises(ValueError, match="auxiliary"):
        GraphPolicy([[], []], [False], 1)
    policy = GraphPolicy([[], [0]], [False, False], 2)
    with pytest.raises(ValueError, match="negative"):
        policy.next_stage(-1)
    with pytest.raises(ValueError, match="negative"):
        policy.prewarm_stages(-1, 1)


def test_graph_forward_probes_are_lazy_and_errors_propagate() -> None:
    state = ReqState(final_stage_id=1, stage_submit_ts={0: 1.0})
    calls: list[Any] = []

    def probe(stage_id: int) -> bool:
        calls.append(stage_id)
        raise RuntimeError("probe failed")

    def cfg_pending() -> bool:
        calls.append("cfg")
        raise RuntimeError("cfg failed")

    kwargs = dict(next_stage=1, num_stages=2, segment_finished=True, receives_async_chunks=probe)
    decide = GraphPolicy.forward_decision
    assert decide(state, finished=False, async_chunk=False, cfg_companions_pending=cfg_pending, **kwargs) == "forward"
    assert decide(state, finished=True, async_chunk=False, cfg_companions_pending=lambda: False, **kwargs) == "forward"
    assert calls == []
    with pytest.raises(RuntimeError, match="cfg failed"):
        decide(state, finished=True, async_chunk=False, cfg_companions_pending=cfg_pending, **kwargs)
    with pytest.raises(RuntimeError, match="probe failed"):
        decide(state, finished=True, async_chunk=True, cfg_companions_pending=cfg_pending, **kwargs)
    assert calls == ["cfg", 1]


def test_graph_fanout_and_join_topology() -> None:
    policy = GraphPolicy([[], [0], [0], [1, 2]], [False, False, False, False], 4)
    assert policy.successors(0) == [1, 2]
    assert policy.next_stage(0) == 1
    assert policy.next_stage(1) == 3
    assert policy.next_stage(2) == 3
    assert policy.upstream_source(3) == 1
    assert policy.prewarm_stages(0, 3) == [1, 2, 3]
    duplex_like = GraphPolicy([[], [0], [0]], [False, True, False], 3)
    assert duplex_like.next_stage(0) == 2
    assert duplex_like.prewarm_stages(0, 2) == [2]


def test_route_policies_share_method_shapes() -> None:
    for name in ROUTE_METHODS:
        native = inspect.signature(getattr(GraphPolicy, name))
        python = inspect.signature(getattr(PythonGraphPolicy, name))
        assert [(p.name, p.kind) for p in native.parameters.values()] == [
            (p.name, p.kind) for p in python.parameters.values()
        ], name


def test_raw_terminal_abort_and_cleanup_decisions_match() -> None:
    for seed in SEEDS:
        rng = random.Random(seed)
        stages = range(rng.randint(1, 5))
        state = random_state(rng, "r", stages)
        stage_id = rng.randrange(-1, len(stages) + 1)
        has_finish_reason, segment_finished, has_pending, final_output = (rng.random() < 0.5 for _ in range(4))
        stage_type = rng.choice(["llm", "diffusion", None])
        ids = [rng.choice("rpcx") for _ in range(rng.randint(0, 6))]
        members = [(rid, rng.choice([None, "p", "r", "q"]), rng.random() < 0.5) for rid in ids]
        groups = [rng.sample("rpcxy", rng.randint(0, 3)) for _ in ids]

        def decide(policy: Any) -> tuple[Any, ...]:
            return (
                policy.plan_raw_terminal_mark(
                    state, stage_id=stage_id, has_finish_reason=has_finish_reason, segment_finished=segment_finished
                ),
                policy.raw_terminal_action(state, has_pending=has_pending, final_output=final_output),
                policy.collects_abort_outputs(final_output=final_output, stage_type=stage_type),
                policy.abort_output_targets(state, stage_id=stage_id),
                policy.terminal_abort_flags(ids),
                policy.plan_cleanup(members),
                policy.extend_cleanup_ids(list(dict.fromkeys(ids)), groups),
            )

        assert decide(GraphPolicy) == decide(PythonGraphPolicy), (seed, state, stage_id, members, groups)


@dataclass
class RegisteredState(ReqState):
    _native_progress_enabled = True


@pytest.mark.parametrize("policy", [PythonGraphPolicy, GraphPolicy])
def test_commit_stage_marks_updates_registered_progress(policy: Any) -> None:
    state = RegisteredState(final_stage_id=1, finished_stage_ids={0}, stage_submit_ts={0: 1.0, 1: 2.0})
    registry = _omni_control.RequestRegistry()
    registry["r"] = state
    views = (state.finished_stage_ids, state.finished_final_output_stage_ids)
    assert all(type(view).__name__ == "StageIdSet" for view in views)
    plan = policy.plan_stage_output(
        state,
        stage_id=1,
        finished=True,
        segment_finished=False,
        cfg_companion=False,
        final_output=True,
        yield_stage=False,
        has_stage_metrics=False,
        async_chunk=False,
    )
    assert (plan.stage_id, plan.delivery, plan.request_finished) == (1, "emit", True)
    assert state.finished_stage_ids == {0} and state.finished_final_output_stage_ids == set()
    policy.commit_stage_marks(state, plan)
    assert (state.finished_stage_ids, state.finished_final_output_stage_ids) == views
    assert views[0] == {0, 1} and views[1] == {1}
    assert policy.plan_completion(state, has_pending=False, request_finished=plan.request_finished) == (False, True)


class GatedOrchestrator(Orchestrator):
    """Harness whose forward and CFG-ready hooks can pause on a future."""

    def __init__(self, world: World, native: Any) -> None:
        super().__init__(world, native)
        self.gates: dict[str, asyncio.Future[None]] = {}

    async def _pause(self, hook: str) -> None:
        gate = self.gates.pop(hook, None)
        if gate is not None:
            await gate

    async def _forward_to_next_stage(self, req_id: str, stage_id: int, *args: Any, **kwargs: Any) -> None:
        await super()._forward_to_next_stage(req_id, stage_id, *args, **kwargs)
        await self._pause("forward")

    async def _handle_cfg_companion_ready(self, req_id: str) -> None:
        await super()._handle_cfg_companion_ready(req_id)
        await self._pause("cfg_ready")


def _streaming_world() -> World:
    state = ReqState(
        final_stage_id=2,
        stage_submit_ts={0: 1.0},
        streaming=Streaming(enabled=True),
        pending_final_output=OutputMessage(request_id="r", earlier=True),
        sampling_params_list=[SimpleNamespace(output_kind=None) for _ in range(3)],
        fence=("epoch", 1, "turn", 1),
    )
    return World(metadata=None, auxiliary=[False] * 3, num_stages=3, states={"r": state})


def _new_registration(orch: Orchestrator, state: ReqState) -> ReqState:
    orch.request_states["r"] = ReqState(
        final_stage_id=2,
        finished_stage_ids={1},
        stage_submit_ts={1: 3.0},
        pending_final_output=OutputMessage(request_id="r", reused=True),
        fence=("epoch", 2, "turn", 1),
    )
    return orch.request_states["r"]


def _next_turn(orch: Orchestrator, state: ReqState) -> ReqState:
    state.fence = ("epoch", 1, "turn", 2)
    return state


def _state_view(state: ReqState) -> dict[str, Any]:
    return copy.deepcopy({name: value for name, value in vars(state).items() if name != "trace"})


async def _route_through_pause(
    orch: GatedOrchestrator, hook: str, advance: Any, output: Output
) -> tuple[ReqState | None, dict[str, Any] | None, list[tuple[Any, ...]]]:
    gate = asyncio.get_running_loop().create_future()
    orch.gates[hook] = gate
    task = asyncio.create_task(orch._route_output(0, 0, output, orch.request_states["r"], None))
    while hook in orch.gates:
        await asyncio.sleep(0)
    paused_at = len(orch.log)
    current = None if advance is None else advance(orch, orch.request_states["r"])
    before = None if current is None else _state_view(current)
    gate.set_result(None)
    await task
    return current, before, orch.log[paused_at:]


@pytest.mark.parametrize("native", [None, GraphPolicy], ids=["python", "rust"])
@pytest.mark.parametrize("advance", [None, _new_registration, _next_turn], ids=["live", "reused_id", "next_turn"])
def test_stale_forward_commits_no_follow_up(native: Any, advance: Any) -> None:
    orch = GatedOrchestrator(_streaming_world(), native)
    original = orch.request_states["r"]
    current, before, after_pause = asyncio.run(_route_through_pause(orch, "forward", advance, Output("r", True)))
    forwards = [event for event in orch.log if event[0] == "forward"]
    if advance is None:
        assert forwards == [("forward", "r", 0, 1, True, False), ("forward", "r", 0, 1, True, True)]
        assert ("put", "OutputMessage", {"request_id": "r", "earlier": True}) in after_pause
        assert ("release_bindings", ["r"]) in after_pause and "r" not in orch.request_states
        return
    assert forwards == [("forward", "r", 0, 1, True, False)]
    assert after_pause == []
    assert orch.request_states["r"] is current
    assert _state_view(current) == before
    assert original.finished_stage_ids == {0}
    assert original.pending_final_output == OutputMessage(request_id="r", earlier=True)


@pytest.mark.parametrize("native", [None, GraphPolicy], ids=["python", "rust"])
@pytest.mark.parametrize("advance", [None, _new_registration], ids=["live", "reused_id"])
def test_stale_cfg_companion_skips_cleanup(native: Any, advance: Any) -> None:
    world = _streaming_world()
    world.parent_of = {"r": "p"}
    orch = GatedOrchestrator(world, native)
    current, before, after_pause = asyncio.run(_route_through_pause(orch, "cfg_ready", advance, Output("r", True)))
    released = ("release_bindings", ["r"]) in after_pause
    assert released is (advance is None)
    if advance is not None:
        assert after_pause == [] and orch.request_states["r"] is current
        assert _state_view(current) == before
