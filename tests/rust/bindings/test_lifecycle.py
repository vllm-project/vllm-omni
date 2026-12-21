# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Differential tests for ``_omni_control.LifecyclePolicy`` and ``PythonLifecyclePolicy``.

Each ``reference_*`` function transcribes the Python-backend control flow that
``vllm_omni/engine/orchestrator.py`` had before both backends shared one host,
with effects recorded in a log. Each ``host_*`` function mirrors that shared
host and runs once per policy. Both
run on identical randomized fakes and share the production streaming-input
capability adapter, ``Orchestrator._streaming_input_rejection``, which is
compiled from the orchestrator source via AST onto the fake with the fake
model-capability helpers as its dependencies; probes that raise check that
facts are read no earlier than the reference reads them.
"""

from __future__ import annotations
import __future__

import ast
import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.rust._extension import native as _omni_control

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]

ORCHESTRATOR = Path(__file__).resolve().parents[3] / "vllm_omni" / "engine" / "orchestrator.py"
LifecyclePolicy = _omni_control.LifecyclePolicy
_FALLBACK_SPEC = importlib.util.spec_from_file_location(
    "_omni_python_lifecycle_policy", ORCHESTRATOR.with_name("_python_lifecycle_policy.py")
)
assert _FALLBACK_SPEC is not None and _FALLBACK_SPEC.loader is not None
_FALLBACK = sys.modules[_FALLBACK_SPEC.name] = importlib.util.module_from_spec(_FALLBACK_SPEC)
_FALLBACK_SPEC.loader.exec_module(_FALLBACK)
PythonLifecyclePolicy = _FALLBACK.PythonLifecyclePolicy
POLICIES = pytest.mark.parametrize("policy", [LifecyclePolicy(), PythonLifecyclePolicy], ids=["native", "python"])
SEEDS = range(3000)
DEFAULT_STATUS = 400
DEFAULT_TYPE = "BadRequestError"


class PoisonedError(RuntimeError):
    pass


class StageUnavailableError(RuntimeError):
    pass


class NativeKVHandoffError(RuntimeError):
    pass


class EngineDeadError(Exception):
    pass


class OmniClientError(ValueError):
    def __init__(self, message: str, *, status_code: int = 400, error_type: str = DEFAULT_TYPE) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type: str | None = error_type


def uses_native_mrv2_data_plane(model_config: Any) -> bool:
    return bool(getattr(model_config, "supports_native_mrv2_data_plane", False))


def uses_native_qwen3_omni_resumable(model_config: Any) -> bool:
    return (
        uses_native_mrv2_data_plane(model_config)
        and getattr(model_config, "async_chunk", False)
        and getattr(model_config, "session_mode", "turn") == "turn"
        and getattr(getattr(model_config, "hf_config", None), "model_type", None) == "qwen3_omni_moe"
    )


def load_streaming_input_rejection() -> Any:
    tree = ast.parse(ORCHESTRATOR.read_text(), str(ORCHESTRATOR))
    orchestrator = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Orchestrator")
    method = next(
        node
        for node in orchestrator.body
        if isinstance(node, ast.FunctionDef) and node.name == "_streaming_input_rejection"
    )
    namespace: dict[str, Any] = {
        "uses_native_mrv2_data_plane": uses_native_mrv2_data_plane,
        "uses_native_qwen3_omni_resumable": uses_native_qwen3_omni_resumable,
    }
    module = ast.Module(body=[method], type_ignores=[])
    flags = __future__.annotations.compiler_flag
    exec(compile(module, str(ORCHESTRATOR), "exec", flags=flags, dont_inherit=True), namespace)
    return namespace["_streaming_input_rejection"]


STREAMING_INPUT_REJECTION = load_streaming_input_rejection()


class FakePool:
    def __init__(self, rng: random.Random, poison: set[str], stage_id: int) -> None:
        self._poison = poison
        self._stage = stage_id
        self.clients = [object() if rng.random() < 0.8 else None for _ in range(rng.randint(1, 3))]
        self._stage_type = rng.choice(["llm", "llm", "diffusion", None])
        self._per_sample_kv = rng.random() < 0.6
        self._full_payload = rng.random() < 0.5
        self.watermark = rng.random() < 0.3
        self.receives_chunks = rng.random() < 0.6
        self.bindings: dict[str, int] = {}
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type=rng.choice(["qwen3_omni_moe", "qwen3_omni_moe", "other"])),
            supports_native_mrv2_data_plane=rng.random() < 0.4,
            async_chunk=rng.random() < 0.7,
            session_mode=rng.choice(["turn", "turn", "duplex"]),
            supports_duplex_mrv2=rng.random() < 0.4,
        )
        self.stage_vllm_config = SimpleNamespace(
            model_config=model_config,
            speculative_config=rng.choice([None, SimpleNamespace(method="dflash"), SimpleNamespace(method="eagle")]),
            scheduler_config=SimpleNamespace(
                async_scheduling=rng.random() < 0.3, max_num_seqs=rng.choice([None, 1, 2, 4])
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=rng.random() < 0.3),
        )

    def _read(self, name: str) -> None:
        if f"{name}:{self._stage}" in self._poison:
            raise PoisonedError(f"{name}:{self._stage}")

    def live_replica_ids(self) -> list[int]:
        self._read("live")
        return [i for i, c in enumerate(self.clients) if c is not None]

    @property
    def stage_type(self) -> str | None:
        self._read("stage_type")
        return self._stage_type

    @property
    def per_sample_kv(self) -> bool:
        self._read("per_sample_kv")
        return self._per_sample_kv

    @property
    def takes_full_payload_input(self) -> bool:
        self._read("full_payload")
        return self._full_payload

    def will_watermark(self, params: Any) -> bool:
        self._read("watermark")
        return self.watermark

    def get_bound_replica_id(self, request_id: str) -> int | None:
        return self.bindings.get(request_id)


class FakeOrchestrator:
    """Holds the facts the reference reads; hooks match orchestrator.py."""

    def __init__(self, rng: random.Random, num_stages: int, poison: set[str]) -> None:
        self.stage_pools = [FakePool(rng, poison, stage_id) for stage_id in range(num_stages)]
        self.num_stages = num_stages
        self.async_chunk = rng.random() < 0.5
        self.poison = poison
        self.streaming_calls: list[tuple[int, int]] = []

    def _stage_receives_async_chunks(self, stage_id: int) -> bool:
        if f"chunks:{stage_id}" in self.poison:
            raise PoisonedError(f"chunks:{stage_id}")
        return self.stage_pools[stage_id].receives_chunks

    def _native_mrv2_receiver_stage(self, final_stage_id: int) -> int | None:
        for stage_id in range(1, min(final_stage_id, len(self.stage_pools) - 1) + 1):
            vllm_config = getattr(self.stage_pools[stage_id], "stage_vllm_config", None)
            model_config = getattr(vllm_config, "model_config", None)
            if uses_native_mrv2_data_plane(model_config) and not getattr(model_config, "supports_duplex_mrv2", False):
                return stage_id
        return None

    def _feeds_per_sample_kv_stage(self, stage_id: int, final_stage_id: int) -> bool:
        return (
            not self.async_chunk
            and final_stage_id == stage_id + 1
            and self.stage_pools[stage_id].per_sample_kv
            and self.stage_pools[final_stage_id].stage_type == "diffusion"
        )

    def _per_sample_kv_limit(self, stage_id: int) -> float:
        if f"limit:{stage_id}" in self.poison:
            raise PoisonedError(f"limit:{stage_id}")
        scheduler_config = getattr(self.stage_pools[stage_id].stage_vllm_config, "scheduler_config", None)
        max_num_seqs = getattr(scheduler_config, "max_num_seqs", None)
        return float("inf") if max_num_seqs is None else int(max_num_seqs)

    def _streaming_input_rejection(self, stage_id: int, final_stage_id: int) -> str | None:
        self.streaming_calls.append((stage_id, final_stage_id))
        return STREAMING_INPUT_REJECTION(self, stage_id, final_stage_id)


def client(
    stage: int,
    message: str,
    status: int = DEFAULT_STATUS,
    error_type: str | None = DEFAULT_TYPE,
    release_owners: bool = False,
) -> tuple[Any, ...]:
    return ("client", stage, message, status, error_type, release_owners)


def apply_failure(log: list[Any], req_id: str, failure: Any, error: Any = None) -> None:
    """Mirror of ``OrchestratorBase._apply_lifecycle_failure``."""
    if failure.kind == "dead_stage":
        log.append(("dead_stage", failure.stage_id))
    elif failure.kind == "dead_replica":
        log.append(
            ("dead_replica", failure.stage_id, failure.replica_id, req_id if failure.attributed else None, error)
        )
    else:
        options: dict[str, Any] = {}
        if failure.status_code is not None:
            options["status"] = failure.status_code
            options["error_type"] = failure.error_type
        if failure.release_owners:
            options["release_owners"] = True
        log.append(client(failure.stage_id, failure.message, **options))


def reference_fail_if_cannot_submit(orch: FakeOrchestrator, log: list[Any], stage_id: int, run: bool) -> bool:
    if not orch.stage_pools[stage_id].live_replica_ids():
        log.append(("dead_stage", stage_id))
        return True
    if run and orch.async_chunk:
        log.append(client(stage_id, "Async chunking is not supported for individual stage processing"))
        return True
    return False


def reference_admit(orch: FakeOrchestrator, msg: SimpleNamespace) -> list[Any]:
    log: list[Any] = []
    stage_id, final_stage_id, prompt = msg.entry_stage_id, msg.final_stage_id, msg.prompt
    sampling_params_list = msg.sampling_params_list
    if reference_fail_if_cannot_submit(orch, log, stage_id, msg.yield_stage_id is not None):
        log.append("cleanup")
        return log
    if getattr(prompt, "resumable", False):
        reason = orch._streaming_input_rejection(stage_id, final_stage_id)
        if reason is not None:
            log.append("cleanup")
            log.append(client(stage_id, reason))
            return log
    for later_stage_id in range(stage_id + 1, min(final_stage_id, len(sampling_params_list) - 1) + 1):
        later_n = getattr(sampling_params_list[later_stage_id], "n", 1) or 1
        if later_n > 1:
            log.append("cleanup")
            log.append(
                client(
                    stage_id,
                    f"n > 1 is supported only on the entry stage {stage_id}; stage {later_stage_id} has n={later_n}",
                )
            )
            return log
    entry_params = sampling_params_list[stage_id]
    entry_n = getattr(entry_params, "n", 1) or 1
    if entry_n > 1:
        reason = None
        if final_stage_id != stage_id and not orch._feeds_per_sample_kv_stage(stage_id, final_stage_id):
            reason = (
                f"n > 1 is supported only when stage {stage_id} gives the final output; this request continues "
                f"to stage {final_stage_id}"
            )
        elif final_stage_id != stage_id and entry_n > (limit := orch._per_sample_kv_limit(stage_id)):
            reason = f"n={entry_n} exceeds stage {stage_id}'s max_num_seqs={limit} for per-sample KV transfer"
        elif getattr(prompt, "resumable", False):
            reason = "n > 1 is not supported for streaming (resumable) input"
        elif orch.stage_pools[stage_id].will_watermark(entry_params):
            reason = f"n > 1 is not supported with output watermarking on stage {stage_id}"
        if reason is not None:
            log.append("cleanup")
            log.append(client(stage_id, reason))
            return log
    return log


def host_admit(policy: Any, orch: FakeOrchestrator, msg: SimpleNamespace) -> list[Any]:
    log: list[Any] = []
    rejection = policy.admit(
        orch,
        msg.sampling_params_list,
        entry_stage_id=msg.entry_stage_id,
        final_stage_id=msg.final_stage_id,
        resumable=bool(getattr(msg.prompt, "resumable", False)),
        run_request=msg.yield_stage_id is not None,
        async_chunk=orch.async_chunk,
    )
    if rejection is not None:
        if rejection.release_artifacts_first:
            log.append("cleanup")
        apply_failure(log, msg.request_id, rejection.failure)
        if not rejection.release_artifacts_first:
            log.append("cleanup")
    return log


def outcome(run: Any, *args: Any) -> Any:
    try:
        return ("ok", run(*args))
    except Exception as exc:
        return ("raised", type(exc).__name__, str(exc))


def random_params(rng: random.Random) -> SimpleNamespace:
    params = SimpleNamespace()
    if rng.random() < 0.85:
        params.n = rng.choice([None, 0, 1, 1, 1, 2, 3, 5])
    return params


def random_poison(rng: random.Random, num_stages: int) -> set[str]:
    if rng.random() < 0.6:
        return set()
    names = ["live", "stage_type", "per_sample_kv", "full_payload", "watermark", "chunks", "limit"]
    return {f"{rng.choice(names)}:{rng.randrange(num_stages)}" for _ in range(rng.randint(1, 2))}


@POLICIES
@pytest.mark.parametrize("seed", SEEDS)
def test_lifecycle_admission_matches_reference(policy: Any, seed: int) -> None:
    rng = random.Random(seed)
    num_stages = rng.randint(1, 4)
    poison = random_poison(rng, num_stages)
    entry = rng.randrange(num_stages)
    final_stage = rng.randint(entry, num_stages - 1)
    num_params = rng.choice([num_stages, num_stages, max(1, entry), entry + 1])
    msg = SimpleNamespace(
        request_id=f"req-{seed}",
        entry_stage_id=entry,
        final_stage_id=final_stage,
        prompt=SimpleNamespace(resumable=rng.random() < 0.4),
        yield_stage_id=rng.choice([None, None, entry]),
        sampling_params_list=[random_params(rng) for _ in range(num_params)],
    )
    orch = FakeOrchestrator(rng, num_stages, poison)
    shared = outcome(host_admit, policy, orch, msg)
    shared_calls, orch.streaming_calls = orch.streaming_calls, []
    assert shared == outcome(reference_admit, orch, msg)
    assert shared_calls == orch.streaming_calls


ADMISSION_RULES = {
    "Async chunking is not supported": "run_request",
    "streaming (resumable) input is not supported with Qwen3-Omni DFlash": "dflash",
    "streaming (resumable) input is not supported: stage": "mrv2",
    "n > 1 is supported only on the entry stage": "later_n",
    "n > 1 is supported only when stage": "continues",
    "exceeds stage": "kv_limit",
    "n > 1 is not supported for streaming": "streaming_n",
    "n > 1 is not supported with output watermarking": "watermark",
}


@POLICIES
def test_lifecycle_admission_covers_every_rule(policy: Any) -> None:
    seen = set()
    for seed in SEEDS:
        rng = random.Random(seed)
        num_stages = rng.randint(1, 4)
        random_poison(rng, num_stages)
        entry = rng.randrange(num_stages)
        final_stage = rng.randint(entry, num_stages - 1)
        num_params = rng.choice([num_stages, num_stages, max(1, entry), entry + 1])
        msg = SimpleNamespace(
            request_id="r",
            entry_stage_id=entry,
            final_stage_id=final_stage,
            prompt=SimpleNamespace(resumable=rng.random() < 0.4),
            yield_stage_id=rng.choice([None, None, entry]),
            sampling_params_list=[random_params(rng) for _ in range(num_params)],
        )
        result = outcome(host_admit, policy, FakeOrchestrator(rng, num_stages, set()), msg)
        if result[0] != "ok":
            continue
        effects = [item for item in result[1] if item != "cleanup"]
        if not effects:
            seen.add("admitted")
        elif effects[0][0] == "dead_stage":
            seen.add("dead_stage")
        else:
            seen.update(rule for prefix, rule in ADMISSION_RULES.items() if prefix in effects[0][2])
    assert seen == {"admitted", "dead_stage", *ADMISSION_RULES.values()}


def qwen3_omni_speech(
    *,
    async_chunk: bool = True,
    native_mrv2: tuple[bool, bool, bool] = (False, False, False),
    duplex_mrv2: bool = False,
    async_scheduling: bool = False,
    prefix_caching: bool = False,
    receives_chunks: bool = True,
) -> FakeOrchestrator:
    orch = FakeOrchestrator(random.Random(0), 3, set())
    orch.async_chunk = async_chunk
    for stage_id, pool in enumerate(orch.stage_pools):
        pool.clients = [object()]
        pool.receives_chunks = receives_chunks
        pool.stage_vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen3_omni_moe"),
                supports_native_mrv2_data_plane=native_mrv2[stage_id],
                async_chunk=async_chunk,
                session_mode="turn",
                supports_duplex_mrv2=duplex_mrv2,
            ),
            speculative_config=SimpleNamespace(method="dflash") if stage_id == 0 else None,
            scheduler_config=SimpleNamespace(async_scheduling=async_scheduling and stage_id == 0, max_num_seqs=4),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching and stage_id == 0),
        )
    return orch


DFLASH_REASON = (
    "streaming (resumable) input is not supported with Qwen3-Omni DFlash on stage 0 in this configuration; "
    "speech requires async_chunk, synchronous Thinker scheduling and disabled Thinker prefix caching"
)
MRV2_REASON = (
    "streaming (resumable) input is not supported: stage 2 supports turn-based requests only. "
    "Select a deployment with duplex support for that stage."
)


@pytest.mark.parametrize(
    ("final_stage", "options", "reason"),
    [
        (0, {"async_chunk": False}, None),
        (0, {"async_chunk": False, "prefix_caching": True, "native_mrv2": (False, True, True)}, None),
        (2, {"async_chunk": False}, DFLASH_REASON),
        (2, {}, None),
        (2, {"async_scheduling": True}, DFLASH_REASON),
        (2, {"prefix_caching": True}, DFLASH_REASON),
        (2, {"receives_chunks": False}, DFLASH_REASON),
        (2, {"native_mrv2": (False, False, True)}, MRV2_REASON),
        (2, {"native_mrv2": (False, False, True), "duplex_mrv2": True}, None),
        (2, {"native_mrv2": (True, True, True)}, None),
        (2, {"native_mrv2": (True, True, True), "async_scheduling": True}, DFLASH_REASON),
    ],
)
@POLICIES
def test_lifecycle_streaming_admission_uses_shared_capability(
    policy: Any, final_stage: int, options: dict[str, Any], reason: str | None
) -> None:
    msg = SimpleNamespace(
        request_id="speech",
        entry_stage_id=0,
        final_stage_id=final_stage,
        prompt=SimpleNamespace(resumable=True),
        yield_stage_id=None,
        sampling_params_list=[SimpleNamespace(n=1) for _ in range(3)],
    )
    expected = [] if reason is None else ["cleanup", client(0, reason)]
    for admit in (lambda orch, msg: host_admit(policy, orch, msg), reference_admit):
        orch = qwen3_omni_speech(**options)
        assert admit(orch, msg) == expected
        assert orch.streaming_calls == [(0, final_stage)]
    msg.prompt.resumable = False
    orch = qwen3_omni_speech(**options)
    assert host_admit(policy, orch, msg) == []
    assert orch.streaming_calls == []


def per_sample_kv_case(entry_n: Any, later_n: Any) -> tuple[FakeOrchestrator, SimpleNamespace]:
    orch = FakeOrchestrator(random.Random(0), 2, set())
    orch.async_chunk = False
    for pool in orch.stage_pools:
        pool.clients = [object()]
        pool.watermark = False
    orch.stage_pools[0]._per_sample_kv = True
    orch.stage_pools[0].stage_vllm_config.scheduler_config.max_num_seqs = 4
    orch.stage_pools[1]._stage_type = "diffusion"
    msg = SimpleNamespace(
        request_id="req-n",
        entry_stage_id=0,
        final_stage_id=1,
        prompt=SimpleNamespace(resumable=False),
        yield_stage_id=None,
        sampling_params_list=[SimpleNamespace(n=entry_n), SimpleNamespace(n=later_n)],
    )
    return orch, msg


@pytest.mark.parametrize(
    ("entry_n", "later_n", "expected"),
    [
        (1, 2**63, f"stage 1 has n={2**63}"),
        (1, 10**50, f"stage 1 has n={10**50}"),
        (2**63, 1, f"n={2**63} exceeds stage 0's max_num_seqs=4"),
        (10**50, 1, f"n={10**50} exceeds stage 0's max_num_seqs=4"),
        (10**50, -(10**50), f"n={10**50} exceeds stage 0's max_num_seqs=4"),
        (-(2**63) - 1, -(10**50), None),
        (-(10**50), 1, None),
    ],
)
@POLICIES
def test_lifecycle_admission_handles_unbounded_sample_counts(
    policy: Any, entry_n: int, later_n: int, expected: str | None
) -> None:
    orch, msg = per_sample_kv_case(entry_n, later_n)
    shared = outcome(host_admit, policy, orch, msg)
    assert shared == outcome(reference_admit, orch, msg)
    assert shared[0] == "ok"
    if expected is None:
        assert shared[1] == []
    else:
        assert shared[1][0] == "cleanup"
        assert expected in shared[1][1][2]


def reference_continuation(orch: FakeOrchestrator, receiver: int) -> list[Any]:
    log: list[Any] = []
    if reference_fail_if_cannot_submit(orch, log, receiver, True):
        return log
    final_stage_id = orch.num_stages - 1
    yield_stage_id = receiver if receiver < final_stage_id else None
    log.append(("state", final_stage_id, yield_stage_id))
    if orch.stage_pools[receiver].stage_type == "llm":
        return_stage_payload = (
            yield_stage_id is not None and orch.stage_pools[yield_stage_id + 1].takes_full_payload_input
        )
        log.append(("stale", return_stage_payload))
    return log


def host_continuation(policy: Any, orch: FakeOrchestrator, receiver: int) -> list[Any]:
    log: list[Any] = []
    plan = policy.plan_continuation(
        orch, receiver_stage_id=receiver, num_stages=orch.num_stages, async_chunk=orch.async_chunk
    )
    if plan.failure is not None:
        apply_failure(log, "r", plan.failure)
        return log
    log.append(("state", plan.final_stage_id, plan.yield_stage_id))
    if plan.stale_metadata is not None:
        log.append(("stale", plan.stale_metadata))
    return log


@POLICIES
@pytest.mark.parametrize("seed", range(1000))
def test_lifecycle_continuation_matches_reference(policy: Any, seed: int) -> None:
    rng = random.Random(seed)
    num_stages = rng.randint(1, 4)
    orch = FakeOrchestrator(rng, num_stages, random_poison(rng, num_stages))
    receiver = rng.randrange(num_stages)
    assert outcome(host_continuation, policy, orch, receiver) == outcome(reference_continuation, orch, receiver)


def test_lifecycle_rejected_continuation_has_no_placement() -> None:
    orch = FakeOrchestrator(random.Random(0), 2, set())
    orch.stage_pools[1].clients = [None]
    plan = LifecyclePolicy().plan_continuation(orch, receiver_stage_id=1, num_stages=2, async_chunk=False)
    assert plan.failure.kind == "dead_stage"
    with pytest.raises(ValueError):
        _ = plan.final_stage_id


def make_dispatch_case(rng: random.Random) -> tuple[FakeOrchestrator, BaseException, dict[str, Any], Any]:
    orch = FakeOrchestrator(rng, 2, set())
    pool = orch.stage_pools[1]
    pool.clients = [object() if rng.random() < 0.6 else None for _ in range(3)]
    for key in ("r", "companion"):
        if rng.random() < 0.7:
            pool.bindings[key] = rng.randrange(4)
    error = rng.choice(
        [
            NativeKVHandoffError("lost producer"),
            StageUnavailableError("no live replica"),
            EngineDeadError("engine died"),
            OmniClientError("bad field", status_code=rng.choice([400, 413, 422]), error_type="Guardrail"),
            OverflowError("seed too large"),
        ]
    )
    request_states: dict[str, Any] = {}
    if rng.random() < 0.7:
        request_states["r"] = SimpleNamespace(session_owned=rng.random() < 0.5)
    route = rng.choice([None, None, 0, 2, "unavailable"])
    context = dict(
        req_id="r",
        stage_id=1,
        operation=rng.choice(["add_request", "next_stage_input", "streaming_update"]),
        dispatch_req_id=rng.choice([None, "companion"]),
    )
    return orch, error, context, (request_states, route)


def session_route(route: Any) -> int | None:
    if route == "unavailable":
        raise StageUnavailableError("route gone")
    return route


def reference_dispatch_failure(orch: FakeOrchestrator, e: BaseException, ctx: dict[str, Any], extra: Any) -> list:
    request_states, route = extra
    req_id, stage_id, operation, dispatch_req_id = (
        ctx["req_id"],
        ctx["stage_id"],
        ctx["operation"],
        ctx["dispatch_req_id"],
    )
    log: list[Any] = []
    if isinstance(e, NativeKVHandoffError):
        log.append(client(stage_id, str(e), 502, "NativeKVHandoffError", True))
    elif isinstance(e, StageUnavailableError):
        log.append((40, f"[Orchestrator] {operation} dispatch for req={req_id} hit unavailable stage-{stage_id}: {e}"))
        log.append(("dead_stage", stage_id))
    elif isinstance(e, EngineDeadError):
        pool = orch.stage_pools[stage_id]
        dead_replica = pool.get_bound_replica_id(dispatch_req_id or req_id)
        req_state = request_states.get(req_id)
        pinned_replica = None
        if req_state is not None:
            try:
                pinned_replica = session_route(route)
            except StageUnavailableError:
                pass
        if pinned_replica is not None:
            log.append(("dead_replica", stage_id, pinned_replica, None, e))
            return log
        log.append(
            (
                40,
                f"[Orchestrator] {operation} dispatch for req={req_id} hit dead stage-{stage_id} "
                f"replica-{dead_replica}: {e}",
            )
        )
        if dead_replica is not None and dead_replica in pool.live_replica_ids():
            log.append(("dead_replica", stage_id, dead_replica, req_id, e))
        else:
            log.append(("dead_stage", stage_id))
    elif isinstance(e, OmniClientError):
        log.append((30, f"[Orchestrator] {operation} dispatch for req={req_id} rejected by stage-{stage_id}: {e}"))
        req_state = request_states.get(req_id)
        log.append(
            client(stage_id, str(e), e.status_code, e.error_type, bool(getattr(req_state, "session_owned", False)))
        )
    else:
        log.append(
            (
                30,
                f"[Orchestrator] {operation} dispatch for req={req_id} hit an unserializable value on "
                f"stage-{stage_id}: {e}",
            )
        )
        log.append(client(stage_id, f"Request contains a value that cannot be serialized: {e}"))
    return log


def host_dispatch_failure(
    policy: Any, orch: FakeOrchestrator, error: BaseException, ctx: dict[str, Any], extra: Any
) -> list:
    """Mirror of ``OrchestratorBase._fail_dispatch``."""
    request_states, route = extra
    req_id, stage_id = ctx["req_id"], ctx["stage_id"]
    facts: dict[str, Any] = {}
    if isinstance(error, NativeKVHandoffError):
        kind = "native_kv_handoff"
    elif isinstance(error, StageUnavailableError):
        kind = "stage_unavailable"
    elif isinstance(error, EngineDeadError):
        kind = "engine_dead"
        pool = orch.stage_pools[stage_id]
        facts["bound_replica_id"] = pool.get_bound_replica_id(ctx["dispatch_req_id"] or req_id)
        if request_states.get(req_id) is not None:
            try:
                facts["pinned_replica_id"] = session_route(route)
            except StageUnavailableError:
                pass
        facts["live_replica_ids"] = pool.live_replica_ids()
    elif isinstance(error, OmniClientError):
        kind = "client"
        req_state = request_states.get(req_id)
        facts.update(
            status_code=error.status_code,
            error_type=error.error_type,
            session_owned=bool(getattr(req_state, "session_owned", False)),
        )
    else:
        kind = "overflow"
    plan = policy.plan_dispatch_failure(
        kind, operation=ctx["operation"], request_id=req_id, stage_id=stage_id, error=str(error), **facts
    )
    log: list[Any] = []
    if plan.log_level is not None:
        log.append((plan.log_level, plan.log_message))
    apply_failure(log, req_id, plan.failure, error)
    return log


@POLICIES
@pytest.mark.parametrize("seed", range(1000))
def test_lifecycle_dispatch_failure_matches_reference(policy: Any, seed: int) -> None:
    orch, error, ctx, extra = make_dispatch_case(random.Random(seed))
    shared = host_dispatch_failure(policy, orch, error, ctx, extra)
    assert shared == reference_dispatch_failure(orch, error, ctx, extra)


@POLICIES
def test_lifecycle_dispatch_failure_rejects_unknown_kind(policy: Any) -> None:
    with pytest.raises(ValueError):
        policy.plan_dispatch_failure("timeout", operation="op", request_id="r", stage_id=0, error="e")


def test_lifecycle_native_dispatch_failure_requires_client_facts() -> None:
    with pytest.raises(ValueError):
        LifecyclePolicy().plan_dispatch_failure("client", operation="op", request_id="r", stage_id=0, error="e")


def test_lifecycle_python_dispatch_failure_keeps_client_error_type() -> None:
    error = OmniClientError("bad field", status_code=422, error_type="Guardrail")
    error.error_type = None
    ctx = dict(req_id="r", stage_id=1, operation="add_request", dispatch_req_id=None)
    extra = ({"r": SimpleNamespace(session_owned=True)}, None)
    orch = FakeOrchestrator(random.Random(0), 2, set())
    shared = host_dispatch_failure(PythonLifecyclePolicy, orch, error, ctx, extra)
    assert shared == reference_dispatch_failure(orch, error, ctx, extra)
    assert shared[-1] == client(1, "bad field", 422, None, True)


class TracingPool:
    def __init__(self, bindings: dict[str, int], events: list[Any]) -> None:
        self.bindings = bindings
        self.events = events

    def get_bound_replica_id(self, request_id: str) -> int | None:
        self.events.append(("bound", request_id))
        return self.bindings.get(request_id)


def stranded_case(seed: int) -> tuple[list[tuple[str, Any]], dict[str, int], int, int, bool]:
    rng = random.Random(seed)
    stage_id = rng.randrange(3)
    states = [
        (f"req-{i}", SimpleNamespace(stage_submit_ts={s: 0.0 for s in range(3) if rng.random() < 0.5}))
        for i in range(rng.randint(0, 6))
    ]
    bindings = {req_id: rng.randrange(3) for req_id, _ in states if rng.random() < 0.7}
    return states, bindings, stage_id, rng.randrange(3), rng.random() < 0.7


@POLICIES
@pytest.mark.parametrize("seed", range(500))
def test_lifecycle_stranded_requests_match_reference_lazily(policy: Any, seed: int) -> None:
    states, bindings, stage_id, replica_id, stage_has_live = stranded_case(seed)

    reference_events: list[Any] = []
    pool = TracingPool(bindings, reference_events)
    for req_id in (
        req_id
        for req_id, req_state in list(states)
        if stage_id in req_state.stage_submit_ts
        and (pool.get_bound_replica_id(req_id) == replica_id or not stage_has_live)
    ):
        reference_events.append(("fail", req_id))

    shared_events: list[Any] = []
    stranded = policy.stranded_requests(
        list(states),
        TracingPool(bindings, shared_events),
        stage_id=stage_id,
        replica_id=replica_id,
        stage_has_live=stage_has_live,
    )
    for req_id in stranded:
        shared_events.append(("fail", req_id))
    assert shared_events == reference_events


@POLICIES
def test_lifecycle_stranded_requests_propagate_binding_errors(policy: Any) -> None:
    class BrokenPool:
        def get_bound_replica_id(self, request_id: str) -> int | None:
            raise PoisonedError(request_id)

    states = [("a", SimpleNamespace(stage_submit_ts={})), ("b", SimpleNamespace(stage_submit_ts={0: 1.0}))]
    stranded = policy.stranded_requests(states, BrokenPool(), stage_id=0, replica_id=0, stage_has_live=True)
    with pytest.raises(PoisonedError, match="b"):
        next(iter(stranded))
