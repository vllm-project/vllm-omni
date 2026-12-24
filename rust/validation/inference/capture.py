#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in capture of one real local two-stage Qwen3-TTS offline request as a v1 replay trace.

Run against the pinned vLLM-Omni sources (``PYTHONPATH``) on a GPU host. See README.md.
Route decisions come from the recorded inputs and outputs of the pinned
``StagePool.select_replica_id``. Only allowlisted, validated values reach the output:
synthetic aliases, local replica ids, stage order and monotonic offsets. Nothing is
written unless the run succeeds and every required observation is present.
"""

from __future__ import annotations

import argparse
import contextvars
import functools
import hashlib
import itertools
import json
import os
import sys
import threading
import time
import types
from pathlib import Path

PIN = "1729151118ce95b3afc69bbd3cee8d4f0759d5b9"
STAGE_POOL_FILE = "vllm_omni/engine/stage_pool.py"
ORCHESTRATOR_FILE = "vllm_omni/engine/orchestrator.py"
EXAMPLE_FILE = "examples/offline_inference/text_to_speech/qwen3_tts/end2end.py"
SOURCE_SHA256 = {
    STAGE_POOL_FILE: "7deefa0b129fe2ab33fd7e840c6a022cca94ffcdd35500b39deab9259ab75820",
    ORCHESTRATOR_FILE: "4ddfe70c097757e25719da052c49e2083b81c3bfade6b080c3990f7486ed5f74",
    EXAMPLE_FILE: "de1df74bd7c326dcacf35aa5c22b289f075eff46d1ab5b93874094fdecae07fa",
}
MAIN_PIN = "b839226cdc4ac480124551552978cebe446741f1"
REVISIONS = {
    PIN: SOURCE_SHA256,
    MAIN_PIN: {
        STAGE_POOL_FILE: "38dcf18c9482452d181709fcbf1e0b2e0564cfd633651ea5d1dbfd5f5b15b720",
        ORCHESTRATOR_FILE: "c6876cd534d19565e29b78f6e00a6e4e9cb3400f9a184707511295e54c3865c4",
        EXAMPLE_FILE: SOURCE_SHA256[EXAMPLE_FILE],
    },
}
RID = "r1"
PROMPT = {"task_type": "CustomVoice", "text": "Hello.", "language": "English", "speaker": "Ryan", "instruct": ""}
ROUTE_KWARGS = ("pinned_replica_id", "requested_replica_id", "affinity_request_id", "expected_replica_id")
SYNTHETIC = {
    "snapshot_frame": "legacy JSON frame built from the measured selection candidates; "
    "a local run has no Coordinator broadcast",
    "input_addr": "alias tcp://stage{S}-replica{R}.invalid:0 per measured (stage, replica id)",
    "output_addr": "alias tcp://stage{S}-replica{R}.invalid:1 per measured (stage, replica id)",
    "status": "up for every measured candidate",
    "queue_length": 0,
    "last_heartbeat": 0.0,
    "registered_at": 0.0,
    "timestamp": 0.0,
    "request_id": RID,
    "cursors": {"0": 0, "1": 0},
}
LIMITATIONS = [
    "Local real trace of one in-process, non-distributed run. It is not distributed inference "
    "and contains no Coordinator, hub or load-balancer observation.",
    "Each stage had exactly one live, available replica, so the measured candidate list has one "
    "entry and round-robin cursors are not exercised.",
    "The snapshot frame and its metadata are synthetic; see the provenance 'synthetic' map. "
    "Replica ids, candidate lists, prior bindings and the chosen replica are measured.",
    "time_ms values are monotonic offsets from Omni.generate entry, taken after each observed "
    "call returned. Expected actions are a projection of observed calls, not Rust output.",
    "One successful request only: no cancellation, failure, replica loss or multi-replica routing.",
]

SUBMIT = contextvars.ContextVar("capture_submit", default=None)
FRAME = contextvars.ContextVar("capture_select", default=None)


class CaptureError(RuntimeError):
    pass


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise CaptureError(msg)


def _replica(x: object) -> int:
    require(type(x) is int and 0 <= x < 1024, "replica id is not a small non-negative int")
    return x  # type: ignore[return-value]


def alias(stage: int, replica: int, port: int = 0) -> str:
    """Sanitized address standing for local replica ``replica`` of ``stage``."""
    return f"tcp://stage{stage}-replica{_replica(replica)}.invalid:{port}"


def sha256_file(path: str | os.PathLike) -> tuple[str, bytes]:
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest(), data


def verify_source(name: str, path: str | os.PathLike | None, *, revision: str = PIN) -> bytes:
    """Return the bytes of ``path`` after checking them against the pinned digest of ``name``."""
    require(path is not None, f"{name}: no source file to verify")
    digest, data = sha256_file(path)
    require(digest == REVISIONS[revision][name], f"{name}: sha256 {digest} differs from pin {revision[:10]}")
    return data


class Recorder:
    """In-process log of instrumented pinned calls, populated only while armed."""

    def __init__(self, clock=time.monotonic) -> None:
        self.armed = False
        self.events: list[dict] = []
        self._clock = clock
        self._lock = threading.Lock()
        self._seq = itertools.count()

    def add(self, kind: str, **fields) -> dict:
        with self._lock:
            fields.update(kind=kind, seq=next(self._seq), t=self._clock())
            self.events.append(fields)
        return fields

    def probe(self, where: str, fn):
        """Return ``fn()``, or record a ``probe_error`` event and return None if it raises."""
        try:
            return fn()
        except Exception:
            self.add("probe_error", where=where)
            return None


def instrument(rec: Recorder, pool_cls: type, orch_cls: type) -> None:
    """Wrap the pinned selection, submit and cleanup methods; record only successful returns.

    Each original runs exactly once and its result or exception passes through unchanged.
    A failing observation is recorded as a ``probe_error`` event, which ``validate`` rejects.
    """
    names = ("select_replica_id", "_select_talker_replica", "submit_initial")
    for name in names:
        require(not hasattr(getattr(pool_cls, name), "__wrapped__"), f"StagePool.{name} is already wrapped")
    require(not hasattr(orch_cls._release_request_bindings, "__wrapped__"), "cleanup is already wrapped")
    orig_select, orig_talker, orig_submit = (getattr(pool_cls, n) for n in names)
    orig_release = orch_cls._release_request_bindings

    def select_frame(pool, request_id, args, kwargs) -> dict:
        live = list(pool.live_replica_ids())
        return {
            "stage": pool.stage_id,
            "request": str(request_id),
            "submit": SUBMIT.get(),
            "prior": pool.get_bound_replica_id(request_id),
            "live": live,
            "entry_candidates": [r for r in live if pool.is_replica_available(r)],
            "affinity": kwargs.get("affinity_request_id") is not None,
            "session": kwargs.get("session_id") is not None,
            "positional": len(args),
            "distributed": pool.is_distributed,
            "candidate_calls": [],
            "talker": [],
        }

    @functools.wraps(orig_select)
    def select_replica_id(self, request_id, *args, **kwargs):
        frame = rec.probe("select", lambda: select_frame(self, request_id, args, kwargs)) if rec.armed else None
        if frame is None:
            return orig_select(self, request_id, *args, **kwargs)
        token = FRAME.set(frame)
        try:
            chosen = orig_select(self, request_id, *args, **kwargs)
        finally:
            FRAME.reset(token)
        rec.probe(
            "select",
            lambda: rec.add("select", chosen=chosen, bound=self.get_bound_replica_id(request_id), **frame),
        )
        return chosen

    @functools.wraps(orig_talker)
    def select_talker_replica(self, live):
        frame = FRAME.get()
        candidates = list(live)
        result = orig_talker(self, live)
        if frame is not None and frame["stage"] == self.stage_id:
            frame["candidate_calls"].append(candidates)
            frame["talker"].append(result)
        elif rec.armed:
            rec.add("talker_outside_select", stage=self.stage_id)
        return result

    @functools.wraps(orig_submit)
    async def submit_initial(self, request_id, *args, **kwargs):
        if not rec.armed:
            return await orig_submit(self, request_id, *args, **kwargs)
        enter = rec.probe(
            "submit", lambda: rec.add("submit_enter", stage=self.stage_id, request=str(request_id))["seq"]
        )
        token = SUBMIT.set(enter)
        try:
            replica_id = await orig_submit(self, request_id, *args, **kwargs)
        finally:
            SUBMIT.reset(token)
        if enter is not None:
            rec.probe(
                "submit",
                lambda: rec.add(
                    "submit",
                    enter=enter,
                    stage=self.stage_id,
                    request=str(request_id),
                    replica_id=replica_id,
                    live=list(self.live_replica_ids()),
                    distributed=self.is_distributed,
                    bound=self.get_bound_replica_id(request_id),
                    route_kwargs=sorted(k for k in ROUTE_KWARGS if kwargs.get(k) is not None),
                ),
            )
        return replica_id

    @functools.wraps(orig_release)
    def release(self, request_ids):
        if not rec.armed:
            return orig_release(self, request_ids)

        def bound(ids: list[str]) -> dict:
            return {r: tuple(p.get_bound_replica_id(r) for p in self.stage_pools) for r in ids}

        ids = rec.probe("release", lambda: [str(r) for r in request_ids])
        before = rec.probe("release", lambda: bound(ids)) if ids is not None else None
        result = orig_release(self, request_ids)
        if before is not None:
            rec.probe(
                "release",
                lambda: rec.add(
                    "release",
                    ids=ids,
                    stages=[p.stage_id for p in self.stage_pools],
                    before=before,
                    after=bound(ids),
                ),
            )
        return result

    pool_cls.select_replica_id = select_replica_id
    pool_cls._select_talker_replica = select_talker_replica
    pool_cls.submit_initial = submit_initial
    orch_cls._release_request_bindings = release


def _stage_route(stage: int, sub: dict, frames: list[dict], admission: int) -> dict:
    """Derive one stage's measured route decision from its select_replica_id calls."""
    where = f"stage {stage}"
    require(not sub["distributed"], f"{where} pool is distributed; only local runs are supported")
    require(
        not set(sub["route_kwargs"]) - {"expected_replica_id"},
        f"{where} submit used {sub['route_kwargs']}; only automatic local selection is captured",
    )
    require(bool(frames), f"{where}: no StagePool.select_replica_id observation")
    require(all(f["submit"] in (None, sub["enter"]) for f in frames), f"{where}: selection inside another submit")
    inside = [f for f in frames if f["submit"] == sub["enter"]]
    require(
        len(inside) == 1 and inside[0] is frames[-1],
        f"{where}: expected the last selection inside submit_initial, saw {len(inside)} inside",
    )
    fresh, *reuses = frames
    require(
        not fresh["affinity"] and not fresh["session"] and fresh["positional"] == 0,
        f"{where}: selection used affinity or session routing",
    )
    require(fresh["prior"] is None, f"{where}: first selection found a prior binding {fresh['prior']}")
    require(len(fresh["candidate_calls"]) == 1, f"{where}: candidate list was not observed exactly once")
    candidates = [_replica(r) for r in fresh["candidate_calls"][0]]
    require(candidates == fresh["entry_candidates"], f"{where}: candidates changed during selection")
    require(fresh["talker"] == [None], f"{where}: talker balancing chose the replica")
    require(
        len(candidates) == 1 and fresh["live"] == candidates,
        f"{where}: expected one live, available replica, saw live {fresh['live']} candidates {candidates}",
    )
    chosen = _replica(fresh["chosen"])
    require(chosen in candidates and fresh["bound"] == chosen, f"{where}: chosen replica was not bound")
    for r in reuses:
        require(
            not r["candidate_calls"] and r["prior"] == chosen and r["chosen"] == chosen and r["bound"] == chosen,
            f"{where}: a repeated selection did not reuse the binding",
        )
        require(
            not r["affinity"] and not r["session"] and r["positional"] == 0,
            f"{where}: repeated selection used affinity or session routing",
        )
    require(
        sub["replica_id"] == chosen and sub["bound"] == chosen and sub["live"] == candidates,
        f"{where}: submitted replica differs from the selection",
    )
    preselected = fresh["submit"] is None
    require(not preselected or fresh["seq"] < admission, f"{where}: preselection after Stage 0 admission")
    return {
        "stage": stage,
        "live": list(fresh["live"]),
        "candidates": candidates,
        "chosen": chosen,
        "prior": fresh["prior"],
        "preselected": preselected,
        "calls": len(frames),
        "t": fresh["t"],
        "seq": fresh["seq"],
    }


def validate(events: list[dict], t0: float) -> tuple[list[dict], dict]:
    """Accept exactly one request routed by local selection to Stage 0 then 1, then one cleanup."""
    require(bool(events), "no instrumented calls observed (orchestrator outside this process?)")
    require(not any(e["kind"] == "probe_error" for e in events), "an observation of a pinned call failed")
    require(not any(e["kind"] == "talker_outside_select" for e in events), "candidate list seen outside selection")
    subs = [e for e in events if e["kind"] == "submit"]
    enters = [e for e in events if e["kind"] == "submit_enter"]
    stages = [e["stage"] for e in subs]
    require(stages == [0, 1], f"expected submits to stages [0, 1], saw {stages}")
    require([e["seq"] for e in enters] == [s["enter"] for s in subs], "a submit_initial did not return")
    rid = subs[0]["request"]
    require(subs[1]["request"] == rid, "stage 1 submit is for a different request")
    sels = [e for e in events if e["kind"] == "select"]
    require(all(e["request"] == rid for e in sels), "selection observed for another request")
    routes = [
        _stage_route(s["stage"], s, [f for f in sels if f["stage"] == s["stage"]], subs[0]["enter"]) for s in subs
    ]
    rels = [e for e in events if e["kind"] == "release"]
    require(len(rels) == 1 and rels[0]["ids"] == [rid], "expected exactly one cleanup, for the captured request")
    rel = rels[0]
    require(rel["stages"] == [0, 1], f"expected stage pools [0, 1], saw {rel['stages']}")
    require(
        rel["before"][rid][1] == routes[1]["chosen"] and rel["before"][rid][0] in (routes[0]["chosen"], None),
        "cleanup was not on the success path",
    )
    require(rel["after"][rid] == (None, None), "bindings survived cleanup")
    require(rel["seq"] > max(e["seq"] for e in sels + subs), "cleanup preceded a selection or submit")

    def ms(t: float) -> int:
        v = int((t - t0) * 1000)
        require(v >= 0, "observation precedes generate entry")
        return v

    for r in routes:
        r["time_ms"] = ms(r.pop("t"))
    times = {"start": ms(subs[0]["t"]), "complete0": ms(subs[1]["t"]), "complete1": ms(rel["t"])}
    return routes, times


def build_trace(routes: list[dict], times: dict) -> dict:
    """Project validated observations onto TraceV1 (docs/prototype-contract.md)."""
    require([r["stage"] for r in routes] == [0, 1], "routes must cover stages [0, 1]")
    for r in routes:
        require(bool(r["candidates"]) and r["chosen"] in r["candidates"], f"stage {r['stage']}: missing observation")
        require(len(r["candidates"]) == 1, f"stage {r['stage']}: only single-replica captures are supported")
    members = [(r["stage"], _replica(c)) for r in routes for c in r["candidates"]]
    frame = json.dumps(
        {
            "replicas": [
                {
                    "input_addr": alias(s, c),
                    "output_addr": alias(s, c, 1),
                    "stage_id": s,
                    "status": "up",
                    "queue_length": 0,
                    "last_heartbeat": 0.0,
                    "registered_at": 0.0,
                }
                for s, c in members
            ],
            "timestamp": 0.0,
        }
    )
    digest = hashlib.sha256(frame.encode()).hexdigest()
    attached = [{"stage_id": s, "input_addr": alias(s, c), "replica_id": c} for s, c in members]

    def route(r: dict) -> list[dict]:
        s = r["stage"]
        return [
            {
                "kind": "route",
                "id": RID,
                "stage": s,
                "candidates": [alias(s, c) for c in r["candidates"]],
                "selected": alias(s, r["chosen"]),
            },
            {"kind": "submit", "id": RID, "stage": s, "replica_id": r["chosen"]},
        ]

    binds = [r for r in sorted(routes, key=lambda r: r["seq"]) if r["preselected"]]
    timed = [
        (
            r["time_ms"],
            {"kind": "bind", "id": RID, "stage": r["stage"], "input_addr": alias(r["stage"], r["chosen"])},
            [],
        )
        for r in binds
    ] + [
        (times["start"], {"kind": "start", "id": RID}, route(routes[0])),
        (times["complete0"], {"kind": "complete", "id": RID, "stage": 0}, route(routes[1])),
        (
            times["complete1"],
            {"kind": "complete", "id": RID, "stage": 1},
            [{"kind": "release", "id": RID}, {"kind": "terminal", "id": RID, "status": "completed"}],
        ),
    ]
    ts = [t for t, _, _ in timed]
    require(all(type(t) is int and t >= 0 for t in ts) and ts == sorted(ts), "bad times")
    steps = [{"time_ms": t, "snapshot": digest, "attached": attached, "event": e, "expected": x} for t, e, x in timed]
    return {"version": 1, "snapshots": {digest: frame}, "cursors": dict(SYNTHETIC["cursors"]), "steps": steps}


def provenance(routes: list[dict]) -> dict:
    membership = [
        {
            "stage": r["stage"],
            "live_replica_ids": r["live"],
            "available_candidates": r["candidates"],
            "prior_binding": r["prior"],
            "selected": r["chosen"],
            "submitted": r["chosen"],
            "decided_in": "preselection" if r["preselected"] else "submit_initial",
            "select_calls": r["calls"],
            "binding_reuse_calls": r["calls"] - 1,
        }
        for r in routes
    ]
    return {
        "script": "validation/inference/capture.py",
        "scope": "local real trace; not distributed inference",
        "upstream_pin": PIN,
        "source_sha256": dict(SOURCE_SHA256),
        "entry_point": "vllm_omni.Omni.generate (offline, one request)",
        "instrumented": [
            "StagePool.select_replica_id",
            "StagePool._select_talker_replica",
            "StagePool.submit_initial",
            "OrchestratorBase._release_request_bindings",
        ],
        "observed": {
            "stage_order": [0, 1],
            "membership": membership,
            "distributed": False,
            "cleanup_bindings_cleared": True,
            "final_audio_nonempty": True,
        },
        "aliases": {
            alias(r["stage"], c): {"stage": r["stage"], "replica_id": c} for r in routes for c in r["candidates"]
        },
        "synthetic": SYNTHETIC,
        "limitations": LIMITATIONS,
    }


def audio_nonempty(out) -> bool:
    audio = (out.outputs[0].multimodal_output or {}).get("audio")
    chunks = audio if isinstance(audio, list) else [audio]
    return sum(int(c.numel()) for c in chunks if c is not None and hasattr(c, "numel")) > 0


def load_example(path: str) -> types.ModuleType:
    """Execute exactly the verified example bytes, to reuse its prompt-length estimator."""
    data = verify_source(EXAMPLE_FILE, path)
    module = types.ModuleType("qwen3_tts_end2end")
    module.__file__ = str(path)
    exec(compile(data, str(path), "exec"), module.__dict__)
    require(callable(getattr(module, "_estimate_prompt_len", None)), "example lacks _estimate_prompt_len")
    return module


def load_pinned_classes(revision: str = PIN) -> tuple[type, type]:
    import vllm_omni.engine.orchestrator as orch_mod
    import vllm_omni.engine.stage_pool as pool_mod

    verify_source(STAGE_POOL_FILE, pool_mod.__file__, revision=revision)
    verify_source(ORCHESTRATOR_FILE, orch_mod.__file__, revision=revision)
    pool_cls, orch_cls = pool_mod.StagePool, orch_mod.OrchestratorBase
    require(
        pool_cls.__module__ == pool_mod.__name__ and orch_cls.__module__ == orch_mod.__name__,
        "instrumented classes are not defined in the verified sources",
    )
    return pool_cls, orch_cls


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Local Qwen3-TTS CustomVoice checkpoint directory")
    ap.add_argument("--deploy-config", required=True, help="Two-stage deploy YAML (eager, async_chunk: false)")
    ap.add_argument("--output", required=True, type=Path, help="Trace path; a .provenance.json sidecar is added")
    ap.add_argument("--example", required=True, help=f"Pinned {EXAMPLE_FILE}")
    args = ap.parse_args()

    pool_cls, orch_cls = load_pinned_classes()
    example = load_example(args.example)
    from vllm_omni import Omni

    info = {k: [v] for k, v in PROMPT.items()} | {"max_new_tokens": [256]}
    prompt = {"prompt_token_ids": [0] * example._estimate_prompt_len(info, args.model), "additional_information": info}
    rec = Recorder()
    instrument(rec, pool_cls, orch_cls)
    omni = Omni(model=args.model, deploy_config=args.deploy_config, stage_init_timeout=300, init_timeout=300)
    t0 = time.monotonic()
    rec.armed = True
    outputs = list(omni.generate([prompt]))
    rec.armed = False
    require(len(outputs) == 1 and audio_nonempty(outputs[0]), "expected exactly one final output with audio")
    routes, times = validate(list(rec.events), t0)

    trace = build_trace(routes, times)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output.with_name(args.output.name + ".provenance.json"), provenance(routes))
    write_json(args.output, trace)
    print(
        f"captured {len(trace['steps'])} steps, replicas {[r['chosen'] for r in routes]}, "
        f"times_ms {[s['time_ms'] for s in trace['steps']]}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CaptureError as e:
        print(f"capture rejected: {e}", file=sys.stderr)
        sys.exit(1)
