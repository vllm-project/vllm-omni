#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Generate RFC-1 TraceV1 replay fixtures from the pinned Python reference.

Usage:
  python3 validation/compat/gen_traces.py            # (re)write validation/compat/fixtures/
  python3 validation/compat/gen_traces.py --check    # fail if checked-in fixtures differ
  OMNI_COMPARE_HEAD=1 python3 validation/compat/gen_traces.py --check
                                                # regenerate from OMNI_SRC HEAD, compare traces

Requires OMNI_SRC to point at a vllm-omni checkout containing the pinned
commit (verified with ``git ls-tree`` plus the actual file bytes).  With
OMNI_COMPARE_HEAD set, the sources are verified against that commit instead,
nothing is written, and only the ``*.trace.json`` contents are compared with
the committed, pin-generated fixtures (MANIFEST.json is pin-specific).

Scenarios below only script *inputs* (snapshots, attachments, events). Every
``expected`` list is recorded from reference.Harness, i.e. from pinned
upstream code plus the documented modeled glue; nothing here hand-writes an
expected action. ``replay_trace`` re-derives every ``expected`` from a trace's
own inputs, so a fixture is self-contained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import reference  # noqa: E402
import upstream_loader  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
EPOCH = 1_700_000_000.0


def _line(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True)


def canonical(obj: dict) -> bytes:
    """Sorted ASCII JSON with one line per top-level map entry or list item.

    A trace step or a snapshot is a single line, so fixture diffs stay local.
    """
    fields = []
    for key in sorted(obj):
        value = obj[key]
        if isinstance(value, dict) and value:
            body = "{\n" + ",\n".join(f"    {_line(k)}: {_line(value[k])}" for k in sorted(value)) + "\n  }"
        elif isinstance(value, list) and value:
            body = "[\n" + ",\n".join(f"    {_line(item)}" for item in value) + "\n  ]"
        else:
            body = _line(value)
        fields.append(f"  {_line(key)}: {body}")
    return ("{\n" + ",\n".join(fields) + "\n}\n").encode("utf-8")


def bind(rid: str, stage: int, name: str) -> dict:
    """Replay-only: seed an existing per-request address affinity."""
    return {"kind": "bind", "id": rid, "stage": stage, "input_addr": addr(name)}


def start(rid: str) -> dict:
    return {"kind": "start", "id": rid}


def complete(rid: str, stage: int) -> dict:
    return {"kind": "complete", "id": rid, "stage": stage}


def fail(rid: str, stage: int) -> dict:
    return {"kind": "fail", "id": rid, "stage": stage}


def cancel(rid: str, rpc_id: str | None) -> dict:
    return {"kind": "cancel", "id": rid, "rpc_id": rpc_id}


def aborted(rid: str, partial: str | None = None, error: str | None = None) -> dict:
    return {"kind": "aborted", "id": rid, "partial": partial, "error": error}


def lost(rid: str, stage: int, replica_id: int) -> dict:
    return {"kind": "lost", "id": rid, "stage": stage, "replica_id": replica_id}


def rep(stage: int, name: str, queue: int = 0, status: str = "up") -> dict:
    return {
        "input_addr": f"tcp://{name}:7000",
        "output_addr": f"tcp://{name}:7001",
        "stage_id": stage,
        "status": status,
        "queue_length": queue,
        "last_heartbeat": EPOCH + 0.25,
        "registered_at": EPOCH - 30.5,
    }


def addr(name: str) -> str:
    return f"tcp://{name}:7000"


class Scenario:
    def __init__(self, cursors: tuple[int, int] = (0, 0)) -> None:
        self.cursors = {0: cursors[0], 1: cursors[1]}
        self.h = reference.Harness(self.cursors)
        self.snapshots: dict[str, str] = {}
        self.steps: list[dict] = []
        self.time_ms = 0
        self.digest: str | None = None
        self.frame: bytes | None = None
        self.attached: list[dict] = []

    def snapshot(self, *replicas: dict) -> None:
        frame = reference.publish(list(replicas), EPOCH + self.time_ms / 1000.0)
        text = frame.decode("utf-8")
        digest = hashlib.sha256(frame).hexdigest()
        self.snapshots[digest] = text
        self.digest, self.frame = digest, frame

    def attach(self, *members: tuple[int, str, int]) -> None:
        self.attached = [{"stage_id": s, "input_addr": addr(n), "replica_id": r} for s, n, r in sorted(members)]

    def ev(self, *events: dict) -> None:
        for event in events:
            self.time_ms += 100
            assert self.frame is not None, "scenario must publish a snapshot first"
            self.h.set_snapshot(self.frame)
            self.h.set_attached(self.attached)
            expected = self.h.step(event, self.time_ms)
            self.steps.append(
                {
                    "time_ms": self.time_ms,
                    "snapshot": self.digest,
                    "attached": [dict(a) for a in self.attached],
                    "event": event,
                    "expected": expected,
                }
            )

    def bound(self, rid: str, stage: int) -> int:
        """Replica id ``rid`` was submitted to at ``stage`` (scripting aid)."""
        return self.h.submitted[rid][stage]

    def trace(self) -> dict:
        self.h.close()
        used = {s["snapshot"] for s in self.steps}
        return {
            "version": 1,
            "snapshots": {d: t for d, t in self.snapshots.items() if d in used},
            "cursors": {str(k): v for k, v in sorted(self.cursors.items())},
            "steps": self.steps,
        }


def routing_round_robin() -> dict:
    """Distinct successes; snapshot order != replica-id order; per-stage cursors."""
    s = Scenario(cursors=(0, 1))
    s.snapshot(
        rep(0, "s0-b"),
        rep(0, "s0-c"),
        rep(0, "s0-d", status="down"),
        rep(0, "s0-a", queue=3),
        rep(1, "s1-y"),
        rep(1, "s1-x"),
    )
    s.attach((0, "s0-a", 0), (0, "s0-b", 2), (0, "s0-d", 1), (1, "s1-x", 0), (1, "s1-y", 1))
    s.ev(start("r1"), start("r2"), start("r3"))
    s.ev(complete("r1", 0), complete("r2", 0), complete("r2", 0))
    s.ev(complete("r1", 1), start("r1"))
    s.ev(complete("r3", 0), complete("r3", 1), complete("r2", 1))
    s.snapshot(
        rep(0, "s0-b", queue=1),
        rep(0, "s0-c"),
        rep(0, "s0-a"),
        rep(1, "s1-y"),
        rep(1, "s1-x"),
    )
    s.attach((0, "s0-a", 0), (0, "s0-b", 2), (0, "s0-c", 3), (1, "s1-x", 0), (1, "s1-y", 1))
    s.ev(start("r4"), start("r5"), complete("r4", 0), complete("r5", 0))
    s.ev(complete("r5", 1), complete("r4", 1))
    return s.trace()


def stage_failure() -> dict:
    """Failure cleanup aborts every pool, releases, then fails (abort=True)."""
    s = Scenario()
    s.snapshot(rep(0, "s0-a"), rep(1, "s1-x"))
    s.attach((0, "s0-a", 0), (1, "s1-x", 0))
    s.ev(start("r1"), fail("r1", 0), complete("r1", 0))
    s.ev(start("r2"), complete("r2", 0), fail("r2", 1), fail("r2", 1))
    s.ev(start("r3"), start("r4"), fail("r3", 1), complete("r4", 0), complete("r3", 0))
    s.ev(fail("r4", 0), complete("r3", 1), complete("r4", 1))
    s.attach((0, "s0-a", 0))
    s.ev(start("r5"), complete("r5", 0), fail("r5", 1), fail("r5", 0))
    s.attach((0, "s0-a", 0), (1, "s1-x", 0))
    s.ev(complete("r5", 0))
    return s.trace()


def replica_lost() -> dict:
    """Per-request loss of the replica a submitted stage is bound to."""
    s = Scenario()
    s.snapshot(rep(0, "s0-a"), rep(0, "s0-b"), rep(1, "s1-x"), rep(1, "s1-y"))
    s.attach((0, "s0-a", 0), (0, "s0-b", 1), (1, "s1-x", 0), (1, "s1-y", 1))
    s.ev(start("r1"), start("r2"), complete("r1", 0), complete("r2", 0))
    s.ev(lost("r1", 1, 1))
    s.ev(lost("r1", 1, 0), complete("r1", 1))
    s.snapshot(rep(0, "s0-a"), rep(0, "s0-b"), rep(1, "s1-y"))
    s.attach((0, "s0-a", 0), (0, "s0-b", 1), (1, "s1-y", 1))
    s.ev(start("r3"), complete("r3", 0))
    s.ev(lost("r2", 1, 1), lost("r2", 1, 1))
    s.ev(complete("r3", 1))
    s.ev(start("r4"), complete("r4", 0))
    r4_s0 = s.bound("r4", 0)
    s.ev(lost("r4", 0, 1 - r4_s0), lost("r4", 0, r4_s0), complete("r4", 1))
    s.attach((0, "s0-a", 0), (0, "s0-b", 1))
    s.ev(start("r5"), complete("r5", 0))
    r5_s0 = s.bound("r5", 0)
    s.ev(lost("r5", 1, 1), lost("r5", 0, r5_s0))
    s.attach((1, "s1-y", 1))
    s.ev(start("r6"), lost("r6", 0, 0))
    s.attach((0, "s0-a", 0), (0, "s0-b", 1), (1, "s1-y", 1))
    s.ev(complete("r5", 0), start("r6"), complete("r6", 0), complete("r6", 1))
    return s.trace()


def deferred() -> dict:
    s = Scenario()
    s.snapshot()
    s.ev(start("r1"))
    s.snapshot(rep(0, "s0-a"))
    s.ev(start("r1"))
    s.attach((0, "s0-a", 0))
    s.ev(start("r1"), start("r1"))
    s.ev(complete("r1", 0))
    s.snapshot(rep(0, "s0-a"), rep(1, "s1-x"))
    s.attach((0, "s0-a", 0), (1, "s1-x", 0))
    s.ev(complete("r1", 0), complete("r1", 1))
    s.attach((0, "s0-a", 0))
    s.ev(start("r2"), complete("r2", 0))
    return s.trace()


def cancel_partial() -> dict:
    s = Scenario()
    s.snapshot(rep(0, "s0-a"), rep(1, "s1-x"))
    s.attach((0, "s0-a", 0), (1, "s1-x", 0))
    s.ev(start("r1"), complete("r1", 0), cancel("r1", "c1"), complete("r1", 1))
    s.ev(aborted("r1", partial="tok-r1"))
    s.ev(start("r2"), complete("r2", 0), cancel("r2", None), aborted("r2", partial="tok-r2"))
    s.ev(start("r3"), cancel("r3", "c3"), complete("r3", 0), aborted("r3", partial="tok-r3"))
    s.ev(start("r5"), complete("r5", 0), cancel("r5", None), aborted("r5"))
    s.attach((0, "s0-a", 0))
    s.ev(start("r4"), complete("r4", 0), cancel("r4", "c4"))
    s.attach((0, "s0-a", 0), (1, "s1-x", 0))
    s.ev(complete("r4", 0), aborted("r4", partial="tok-r4"), complete("r4", 0))
    return s.trace()


def cancel_races() -> dict:
    s = Scenario()
    s.snapshot(rep(0, "s0-a"), rep(1, "s1-x"))
    s.attach((0, "s0-a", 0), (1, "s1-x", 0))
    s.ev(start("r1"), complete("r1", 0), cancel("r1", "c1"), cancel("r1", "c1b"))
    s.ev(fail("r1", 1), lost("r1", 1, 0))
    s.ev(aborted("r1", partial="tok-r1", error="abort rpc failed"))
    s.ev(complete("r1", 1))
    s.ev(start("r2"), cancel("r2", None), aborted("r2", error="abort rpc failed"))
    s.ev(start("r3"), complete("r3", 0), complete("r3", 1), cancel("r3", "c3"), cancel("r3", None))
    s.ev(start("r4"), cancel("r4", "c4a"), cancel("r4", "c4b"), cancel("r4", None))
    s.ev(cancel("r4", "c4a"), cancel("r4", "c4b"))
    s.ev(aborted("r4"), aborted("r4"), cancel("r4", "c4c"))
    s.ev(start("r5"), cancel("r5", None), cancel("r5", "c5"), cancel("r5", "c5"), aborted("r5"))
    return s.trace()


def bind_affinity() -> dict:
    """Seeded per-request affinity: a live binding beats the cursor without
    advancing it, a stale one is evicted, binds after admission are ignored,
    and a cancel before admission drops the seeded binding."""
    s = Scenario()
    s.snapshot(
        rep(0, "s0-a"),
        rep(0, "s0-b"),
        rep(0, "s0-c"),
        rep(0, "s0-d", status="down"),
        rep(1, "s1-x"),
        rep(1, "s1-y"),
        rep(1, "s1-z"),
    )
    s.attach((0, "s0-a", 0), (0, "s0-b", 1), (0, "s0-c", 2), (0, "s0-d", 3), (1, "s1-x", 0), (1, "s1-y", 1))
    s.ev(bind("r1", 0, "s0-c"), bind("r1", 1, "s1-y"))
    s.ev(bind("r3", 0, "s0-d"), bind("r3", 1, "s1-z"))
    s.ev(start("r1"), start("r2"))
    s.ev(bind("r2", 1, "s1-y"), bind("r1", 0, "s0-a"))
    s.ev(lost("r1", 1, 1))
    s.ev(complete("r2", 0), complete("r1", 0))
    s.ev(start("r3"), complete("r3", 0))
    s.ev(start("r4"), complete("r4", 0))
    s.ev(complete("r1", 1), complete("r2", 1), complete("r3", 1), complete("r4", 1))
    s.ev(bind("r1", 0, "s0-b"), start("r1"))
    s.snapshot(rep(0, "s0-a"), rep(0, "s0-b"), rep(1, "s1-x"))
    s.attach((0, "s0-a", 0), (0, "s0-b", 1), (1, "s1-x", 0))
    s.ev(bind("r5", 0, "s0-b"), cancel("r5", "c5"), start("r5"))
    s.ev(complete("r5", 0), complete("r5", 1))
    s.ev(bind("r6", 0, "s0-a"), cancel("r6", None), start("r6"))
    s.ev(complete("r6", 0), complete("r6", 1))
    return s.trace()


def replay_trace(trace: dict) -> list[str]:
    """Replay a trace's inputs through the reference; return mismatches.

    Only the trace itself is used (cursors, snapshot bytes by digest,
    attachments, events), so this also proves fixtures are self-contained.
    """
    cursors = {int(k): v for k, v in trace["cursors"].items()}
    h = reference.Harness(cursors)
    problems = []
    try:
        for i, step in enumerate(trace["steps"]):
            h.set_snapshot(trace["snapshots"][step["snapshot"]].encode("utf-8"))
            h.set_attached(step["attached"])
            got = h.step(step["event"], step["time_ms"])
            if got != step["expected"]:
                problems.append(f"step {i} {step['event']}: expected {step['expected']} got {got}")
    finally:
        h.close()
    return problems


SCENARIOS: dict[str, Callable[[], dict]] = {
    "routing_round_robin": routing_round_robin,
    "stage_failure": stage_failure,
    "replica_lost": replica_lost,
    "deferred": deferred,
    "cancel_partial": cancel_partial,
    "cancel_races": cancel_races,
    "bind_affinity": bind_affinity,
}


def generate() -> dict[str, bytes]:
    """Trace files plus MANIFEST.json; compare mode yields the trace files only."""
    blobs = upstream_loader.verify_pin()
    files = {f"{name}.trace.json": canonical(build()) for name, build in SCENARIOS.items()}
    if upstream_loader.compare_mode():
        return files
    manifest = {
        "pinned_commit": upstream_loader.PINNED_COMMIT,
        "upstream_git_blobs": blobs,
        "generator": "validation/compat/gen_traces.py",
        "fixtures_sha256": {n: hashlib.sha256(b).hexdigest() for n, b in sorted(files.items())},
    }
    files["MANIFEST.json"] = canonical(manifest)
    return files


def compare_committed(out: Path) -> int:
    """Compare traces regenerated from the compare source with pin-generated ones."""
    source = upstream_loader.source_commit()
    manifest = json.loads((out / "MANIFEST.json").read_bytes())
    if manifest.get("pinned_commit") != upstream_loader.PINNED_COMMIT:
        print(f"MANIFEST pinned_commit {manifest.get('pinned_commit')!r} != {upstream_loader.PINNED_COMMIT}")
        return 1
    committed = {p.name: p.read_bytes() for p in sorted(out.glob("*.trace.json"))}
    recorded = manifest.get("fixtures_sha256", {})
    unpinned = sorted(
        n
        for n in {*committed, *recorded}
        if n not in committed or recorded.get(n) != hashlib.sha256(committed[n]).hexdigest()
    )
    for name in unpinned:
        print(f"UNPINNED {name}: committed bytes do not match MANIFEST")
    if unpinned:
        return 1
    blobs = upstream_loader.verify_pin()
    pinned_blobs = manifest.get("upstream_git_blobs", {})
    for rel, blob in blobs.items():
        state = "same" if pinned_blobs.get(rel) == blob else "unused at pin" if rel not in pinned_blobs else "changed"
        print(f"source {rel}: {state}")
    files = generate()
    bad = []
    for name in sorted({*files, *committed}):
        new, old = files.get(name), committed.get(name)
        if new == old:
            continue
        bad.append(name)
        if new is None or old is None:
            print(f"{'MISSING' if new is None else 'UNEXPECTED'} {name}")
            continue
        new_lines, old_lines = new.splitlines(), old.splitlines()
        pairs = enumerate(zip(new_lines, old_lines))
        line = next((i for i, (a, b) in pairs if a != b), min(len(new_lines), len(old_lines)))
        print(f"DIFFERS {name} at line {line + 1}")
    verdict = "OK" if not bad else "MISMATCH"
    print(f"compared {len(files)} traces from {source} with pinned {upstream_loader.PINNED_COMMIT}: {verdict}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=FIXTURES)
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args()
    if upstream_loader.compare_mode():
        if not args.check:
            print(f"{upstream_loader.COMPARE_ENV} is set: compare mode never writes; pass --check", file=sys.stderr)
            return 2
        return compare_committed(args.out)
    files = generate()
    if args.check:
        bad = []
        for name, data in sorted(files.items()):
            path = args.out / name
            if not path.exists() or path.read_bytes() != data:
                bad.append(name)
        extra = sorted(p.name for p in args.out.glob("*.json") if p.name not in files) if args.out.exists() else []
        for name in bad:
            print(f"STALE {name}")
        for name in extra:
            print(f"UNEXPECTED {name}")
        print(f"checked {len(files)} files: {'OK' if not bad and not extra else 'MISMATCH'}")
        return 1 if bad or extra else 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in sorted(files.items()):
        (args.out / name).write_bytes(data)
    print(f"wrote {len(files)} files to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
