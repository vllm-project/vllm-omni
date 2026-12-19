# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compatibility checks for the RFC-1 fixtures (stdlib unittest only).

  OMNI_SRC=<pinned vllm-omni checkout> python3 -m unittest discover -s tests/compat -p 'test_*.py'

Rust-side checks run only with OMNI_COMPAT_RUST=1 (they invoke cargo).
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import upstream_loader  # noqa: E402

if upstream_loader.compare_mode():
    raise RuntimeError(
        f"unset {upstream_loader.COMPARE_ENV}: this suite checks the pinned commit; "
        "run gen_traces.py --check for the compare mode"
    )

import gen_traces  # noqa: E402
import hub_roundtrip  # noqa: E402
import reference  # noqa: E402

ROOT = HERE.parents[1]
FIXTURES = HERE / "fixtures"
TRACES = sorted(FIXTURES.glob("*.trace.json"))

EVENT_KEYS = {
    "bind": {"kind", "id", "stage", "input_addr"},
    "start": {"kind", "id"},
    "complete": {"kind", "id", "stage"},
    "fail": {"kind", "id", "stage"},
    "cancel": {"kind", "id", "rpc_id"},
    "aborted": {"kind", "id", "partial", "error"},
    "lost": {"kind", "id", "stage", "replica_id"},
}
ACTION_KEYS = {
    "route": {"kind", "id", "stage", "candidates", "selected"},
    "submit": {"kind", "id", "stage", "replica_id"},
    "deferred": {"kind", "id", "stage"},
    "release": {"kind", "id"},
    "terminal": {"kind", "id", "status"},
    "abort": {"kind", "id", "stage"},
    "ack": {"kind", "id", "rpc_id", "partial", "error"},
    "partial": {"kind", "id", "value"},
}


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def tamper_cases(t: dict) -> dict:
    """Content-only edits of ``expected`` (envelope and keys stay valid)."""

    def find(pred):
        for step in t["steps"]:
            for i, a in enumerate(step["expected"]):
                if pred(a):
                    return step["expected"], i
        raise LookupError("fixture lacks the action to tamper")

    def edit(pred, **fields):
        return lambda: (lambda exp, i: exp[i].update(fields))(*find(pred))

    def swap_aborts():
        exp, i = find(lambda a: a["kind"] == "abort" and a["stage"] == 0)
        exp[i], exp[i + 1] = exp[i + 1], exp[i]

    def drop(kind):
        return lambda: (lambda exp, i: exp.pop(i))(*find(lambda a: a["kind"] == kind))

    def reverse_candidates():
        exp, i = find(lambda a: a["kind"] == "route" and len(a["candidates"]) > 1)
        exp[i]["candidates"].reverse()

    def add_to_empty():
        step = next(s for s in t["steps"] if not s["expected"])
        step["expected"].append({"kind": "release", "id": step["event"]["id"]})

    return {
        "wrong-replica-id": edit(lambda a: a["kind"] == "submit", replica_id=99),
        "wrong-selected": edit(
            lambda a: a["kind"] == "route" and a["selected"] is not None, selected="tcp://nope:7000"
        ),
        "reordered-candidates": reverse_candidates,
        "wrong-terminal-status": edit(
            lambda a: a["kind"] == "terminal" and a["status"] == "failed", status="cancelled"
        ),
        "swapped-abort-order": swap_aborts,
        "missing-release": drop("release"),
        "wrong-ack-error": edit(lambda a: a["kind"] == "ack", error="boom"),
        "wrong-deferred-stage": edit(lambda a: a["kind"] == "deferred", stage=1 - a_stage(t, "deferred")),
        "wrong-partial": edit(lambda a: a["kind"] == "partial", value="other"),
        "extra-action": add_to_empty,
    }


def a_stage(t: dict, kind: str) -> int:
    for step in t["steps"]:
        for a in step["expected"]:
            if a["kind"] == kind:
                return a["stage"]
    return 0


def tampered_fixtures():
    """Yield ``(case, trace_name, tampered, original)`` for every applicable pair."""
    for path in TRACES:
        original = load(path)
        for name in tamper_cases(json.loads(json.dumps(original))):
            bad = json.loads(json.dumps(original))
            try:
                tamper_cases(bad)[name]()
            except LookupError:
                continue
            yield name, path.name, bad, original


class FixtureTests(unittest.TestCase):
    def test_fixtures_are_current_and_deterministic(self):
        first = gen_traces.generate()
        self.assertEqual(first, gen_traces.generate(), "generator is not deterministic")
        on_disk = {p.name: p.read_bytes() for p in FIXTURES.glob("*.json")}
        self.assertEqual(sorted(first), sorted(on_disk))
        for name, data in first.items():
            self.assertEqual(on_disk[name], data, f"{name} is stale; run gen_traces.py")

    def test_scenario_coverage(self):
        kinds = Counter()
        for path in TRACES:
            for step in load(path)["steps"]:
                kinds[step["event"]["kind"]] += 1
                for a in step["expected"]:
                    kinds["action:" + a["kind"]] += 1
                    if a["kind"] == "terminal":
                        kinds["status:" + a["status"]] += 1
        for k in [*EVENT_KEYS, *("action:" + a for a in ACTION_KEYS)]:
            self.assertGreater(kinds[k], 0, k)
        for status in ("completed", "failed", "cancelled"):
            self.assertGreater(kinds["status:" + status], 0, status)

    def test_envelope_is_strict(self):
        for path in TRACES:
            with self.subTest(path.name):
                t = load(path)
                self.assertEqual(set(t), {"version", "snapshots", "cursors", "steps"})
                self.assertEqual(t["version"], 1)
                self.assertEqual(set(t["cursors"]), {"0", "1"})
                for digest, text in t["snapshots"].items():
                    self.assertRegex(digest, r"^[0-9a-f]{64}$")
                    self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), digest)
                used = set()
                last = -1
                for step in t["steps"]:
                    self.assertEqual(set(step), {"time_ms", "snapshot", "attached", "event", "expected"})
                    self.assertGreater(step["time_ms"], last)
                    last = step["time_ms"]
                    self.assertIn(step["snapshot"], t["snapshots"])
                    used.add(step["snapshot"])
                    for a in step["attached"]:
                        self.assertEqual(set(a), {"stage_id", "input_addr", "replica_id"})
                    ev = step["event"]
                    self.assertEqual(set(ev), EVENT_KEYS[ev["kind"]])
                    for a in step["expected"]:
                        self.assertEqual(set(a), ACTION_KEYS[a["kind"]], a)
                        self.assertEqual(a["id"], ev["id"], "actions belong to the event's request")
                self.assertEqual(used, set(t["snapshots"]), "unused snapshot")

    def test_contract_invariants(self):
        """Invariants only; expected values themselves come from the reference."""
        for path in TRACES:
            with self.subTest(path.name):
                terminal, submits, aborts, acks = set(), Counter(), Counter(), Counter()
                for step in load(path)["steps"]:
                    exp = step["expected"]
                    attached = {(a["stage_id"], a["input_addr"]): a["replica_id"] for a in step["attached"]}
                    for i, a in enumerate(exp):
                        rid, kind = a["id"], a["kind"]
                        if rid in terminal:
                            self.assertIn(kind, ("ack", "partial"), f"{rid}: {kind} after terminal")
                        if kind == "route":
                            nxt = exp[i + 1]
                            if a["selected"] is None:
                                self.assertEqual(a["candidates"], [])
                                self.assertEqual(nxt["kind"], "deferred")
                            else:
                                self.assertIn(a["selected"], a["candidates"])
                                self.assertEqual(nxt["kind"], "submit")
                                self.assertEqual(attached[(a["stage"], a["selected"])], nxt["replica_id"])
                            for c in a["candidates"]:
                                self.assertIn((a["stage"], c), attached, "candidate not attached")
                        elif kind == "submit":
                            submits[(rid, a["stage"])] += 1
                            self.assertEqual(submits[(rid, a["stage"])], 1, "duplicate submit")
                        elif kind == "abort":
                            aborts[(rid, a["stage"])] += 1
                            self.assertEqual(aborts[(rid, a["stage"])], 1, "duplicate abort")
                        elif kind == "release":
                            self.assertEqual(exp[i + 1]["kind"], "terminal")
                        elif kind == "terminal":
                            ev = step["event"]
                            if ev["kind"] == "aborted" and ev["error"] is not None:
                                self.assertEqual(a["status"], "failed")
                                self.assertNotIn("release", [x["kind"] for x in exp])
                            else:
                                self.assertEqual(exp[i - 1]["kind"], "release")
                            terminal.add(rid)
                        elif kind == "ack":
                            acks[(rid, a["rpc_id"])] += 1
                            self.assertEqual(acks[(rid, a["rpc_id"])], 1, "duplicate ack")

    def test_architect_review_semantics(self):
        """Shapes required by the architect review (values still come from the reference)."""
        seen = Counter()
        for path in TRACES:
            t = load(path)
            submitted: dict[str, set[int]] = {}
            for step in t["steps"]:
                ev, exp = step["event"], step["expected"]
                kinds = [a["kind"] for a in exp]
                for a in exp:
                    if a["kind"] == "submit":
                        submitted.setdefault(a["id"], set()).add(a["stage"])
                if ev["kind"] == "bind":
                    self.assertEqual(exp, [], "bind never produces actions")
                    seen["bind"] += 1
                elif ev["kind"] in ("fail", "lost") and exp:
                    self.assertEqual(kinds, ["abort", "abort", "release", "terminal"])
                    self.assertEqual([a.get("stage") for a in exp[:2]], [0, 1])
                    self.assertEqual(exp[3]["status"], "failed")
                    self.assertIn(ev["stage"], submitted.get(ev["id"], set()))
                    if ev["stage"] == 0 and 1 in submitted.get(ev["id"], set()):
                        seen[f"{ev['kind']}-stage0-after-advance"] += 1
                elif ev["kind"] in ("fail", "lost"):
                    if ev["stage"] not in submitted.get(ev["id"], set()):
                        seen[f"{ev['kind']}-never-submitted-ignored"] += 1
                elif ev["kind"] == "aborted" and ev["error"] is not None and exp:
                    self.assertEqual(exp[0], {"kind": "terminal", "id": ev["id"], "status": "failed"})
                    self.assertNotIn("release", kinds)
                    for a in exp[1:]:
                        self.assertEqual(a["kind"], "ack")
                        self.assertIsNone(a["partial"])
                        self.assertEqual(a["error"], ev["error"])
                    seen["abort-error-rpc" if len(exp) > 1 else "abort-error-ff"] += 1
                elif ev["kind"] == "aborted" and exp:
                    self.assertEqual(kinds[:2], ["release", "terminal"])
                    self.assertEqual(exp[1]["status"], "cancelled")
                elif ev["kind"] == "cancel" and exp and kinds[0] == "abort":
                    self.assertEqual(exp, [{"kind": "abort", "id": ev["id"], "stage": s} for s in (0, 1)])
        for key in (
            "bind",
            "fail-stage0-after-advance",
            "lost-stage0-after-advance",
            "fail-never-submitted-ignored",
            "lost-never-submitted-ignored",
            "abort-error-rpc",
            "abort-error-ff",
        ):
            self.assertGreater(seen[key], 0, key)

    def test_bind_selection_and_cursor(self):
        steps = load(FIXTURES / "bind_affinity.trace.json")["steps"]
        routes = {}
        for step in steps:
            for a in step["expected"]:
                if a["kind"] == "route":
                    routes[(a["id"], a["stage"])] = a["selected"]
        addr = gen_traces.addr
        self.assertEqual(routes[("r1", 0)], addr("s0-c"))
        self.assertEqual(routes[("r2", 0)], addr("s0-a"))
        self.assertEqual(routes[("r1", 1)], addr("s1-y"))
        self.assertEqual(routes[("r2", 1)], addr("s1-x"))
        self.assertNotIn(routes[("r3", 0)], (addr("s0-d"), None))
        self.assertNotIn(routes[("r3", 1)], (addr("s1-z"), None))
        self.assertEqual(routes[("r5", 0)], addr("s0-a"))
        self.assertEqual(routes[("r6", 0)], addr("s0-b"))
        seeded = {s["event"]["id"]: s["event"]["input_addr"] for s in steps if s["event"]["kind"] == "bind"}
        for rid in ("r5", "r6"):
            self.assertNotEqual(routes[(rid, 0)], seeded[rid], f"{rid}: seeded binding survived cancel")
        cancels = {s["event"]["id"]: s for s in steps if s["event"]["kind"] == "cancel"}
        self.assertEqual(
            cancels["r5"]["expected"], [{"kind": "ack", "id": "r5", "rpc_id": "c5", "partial": None, "error": None}]
        )
        self.assertEqual(cancels["r6"]["expected"], [])

    def test_repeated_rpc_cancel_while_pending_acked_once(self):
        """MODELED outstanding-caller policy: a correlated RPC id repeated while
        the abort is pending (first caller's or a later one's) is acked once,
        in first-arrival order; fire-and-forget adds no caller."""
        steps = load(FIXTURES / "cancel_races.trace.json")["steps"]
        pending: dict[str, list] = {}
        repeats = Counter()
        acked: dict[str, list[str]] = {}
        for step in steps:
            ev = step["event"]
            if ev["kind"] == "cancel" and ev["id"] in pending:
                self.assertEqual(step["expected"], [], "cancel while pending only registers a caller")
                callers = pending[ev["id"]]
                if ev["rpc_id"] in callers and ev["rpc_id"] is not None:
                    repeats[ev["id"]] += 1
                elif ev["rpc_id"] is not None:
                    callers.append(ev["rpc_id"])
            elif ev["kind"] == "cancel" and step["expected"][:1] == [{"kind": "abort", "id": ev["id"], "stage": 0}]:
                pending[ev["id"]] = [ev["rpc_id"]]
            elif ev["kind"] == "aborted" and ev["id"] in pending:
                callers = [c for c in pending.pop(ev["id"]) if c is not None]
                acked[ev["id"]] = [a["rpc_id"] for a in step["expected"] if a["kind"] == "ack"]
                self.assertEqual(acked[ev["id"]], callers)
        self.assertEqual(repeats["r4"], 2, "first and later RPC id repeated while pending")
        self.assertEqual(repeats["r5"], 1, "RPC repeated after a fire-and-forget first cancel")
        self.assertEqual(acked["r4"], ["c4a", "c4b"])
        self.assertEqual(acked["r5"], ["c5"])

    def test_interleaved_requests_in_one_trace(self):
        interleaved = []
        for path in TRACES:
            open_ids: set[str] = set()
            hit = False
            for step in load(path)["steps"]:
                for a in step["expected"]:
                    if a["kind"] == "route" and a["stage"] == 0:
                        open_ids.add(a["id"])
                    elif a["kind"] == "terminal":
                        open_ids.discard(a["id"])
                hit = hit or len(open_ids) > 1
            if hit:
                interleaved.append(path.name)
        self.assertGreaterEqual(len(interleaved), 3, interleaved)

    def test_python_replay_of_fixture_inputs(self):
        """Every expected list is re-derived from the trace's own inputs."""
        for path in TRACES:
            with self.subTest(path.name):
                self.assertEqual(gen_traces.replay_trace(load(path)), [])

    def test_python_replay_rejects_wrong_contents(self):
        applied = set()
        for name, trace, bad, original in tampered_fixtures():
            with self.subTest(name, trace=trace):
                self.assertNotEqual(bad, original)
                self.assertNotEqual(gen_traces.replay_trace(bad), [], name)
                applied.add(name)
        self.assertEqual(applied, set(tamper_cases({"steps": []})))

    def test_no_machine_specific_paths(self):
        needles = ["/" + "home/", "/" + "Users/", ".local" + "/clean", ".local" + "/upstream"]
        root = os.environ.get("OMNI_SRC", "")
        if root:
            needles.append(str(Path(root).resolve()))
        for path in sorted(HERE.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            text = path.read_text(errors="replace")
            for needle in needles:
                self.assertFalse(needle in text, f"{path.relative_to(HERE)} contains {needle!r}")

    def test_loader_requires_explicit_pinned_omni_src(self):
        env = {k: v for k, v in os.environ.items() if k != "OMNI_SRC"}
        code = "import upstream_loader as u; u.verify_pin()"
        with tempfile.TemporaryDirectory() as tmp:
            for label, extra in (("unset", {}), ("no-commit", {"OMNI_SRC": tmp})):
                with self.subTest(label):
                    proc = subprocess.run(
                        [sys.executable, "-c", code],
                        cwd=HERE,
                        env={**env, **extra},
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("UpstreamDriftError", proc.stderr)
        self.assertEqual(set(upstream_loader.verify_pin()), set(upstream_loader.USED_FILES))

    def test_snapshots_roundtrip_through_upstream_hub(self):
        for path in TRACES:
            for digest, text in load(path)["snapshots"].items():
                frame = text.encode("utf-8")
                decoded = hub_roundtrip.hub_decode(frame)
                self.assertIsNotNone(decoded, digest)
                self.assertEqual(hub_roundtrip.drift(frame), [])
                self.assertEqual(reference.hub_reencode(decoded), frame)

    def test_upstream_hub_keeps_last_valid_snapshot(self):
        hub = reference.new_hub()
        good = hub_roundtrip.valid_samples()["all-statuses"]
        reference.hub_deliver(hub, good)
        before = hub.get_replica_list()
        reference.hub_deliver(hub, b"{not json")
        self.assertIs(hub.get_replica_list(), before)
        self.assertEqual([r.status.value for r in before.replicas], ["up", "down", "error"])

    def test_drift_detector_flags_every_invalid_sample(self):
        for name, frame in hub_roundtrip.invalid_samples().items():
            with self.subTest(name):
                self.assertTrue(hub_roundtrip.hub_decode(frame) is None or hub_roundtrip.drift(frame), name)


class CompareModeTests(unittest.TestCase):
    PIN = upstream_loader.PINNED_COMMIT

    def run_gen(self, value: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "gen_traces.py", *args],
            cwd=HERE,
            env={**os.environ, upstream_loader.COMPARE_ENV: value},
            capture_output=True,
            text=True,
            timeout=300,
        )

    def test_rejects_ambiguous_source(self):
        for value in ("0", "true", "HEAD", self.PIN[:12], self.PIN.upper()):
            with self.subTest(value):
                proc = self.run_gen(value, "--check")
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("UpstreamDriftError", proc.stderr)

    def test_never_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.run_gen(self.PIN, "--out", tmp)
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_pinned_source_reproduces_traces(self):
        proc = self.run_gen(self.PIN, "--check")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn(f"traces from {self.PIN} with pinned {self.PIN}: OK", proc.stdout)

    def test_requires_pin_generated_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in FIXTURES.glob("*.json"):
                (Path(tmp) / path.name).write_bytes(path.read_bytes())
            target = Path(tmp) / TRACES[0].name
            target.write_bytes(target.read_bytes() + b"\n")
            proc = self.run_gen(self.PIN, "--check", "--out", tmp)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn(f"UNPINNED {TRACES[0].name}", proc.stdout)

    def test_reports_differing_trace_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in FIXTURES.glob("*.json"):
                (Path(tmp) / path.name).write_bytes(path.read_bytes())
            target = Path(tmp) / TRACES[0].name
            trace = load(target)
            trace["steps"][-1]["time_ms"] += 1
            target.write_bytes(gen_traces.canonical(trace))
            manifest = load(Path(tmp) / "MANIFEST.json")
            manifest["fixtures_sha256"][target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
            (Path(tmp) / "MANIFEST.json").write_bytes(gen_traces.canonical(manifest))
            last = len(target.read_bytes().splitlines()) - 3
            proc = self.run_gen(self.PIN, "--check", "--out", tmp)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn(f"DIFFERS {target.name} at line {last}", proc.stdout)

    def test_harness_rejects_native_transfer_paths(self):
        real = reference.StagePool.__init__
        for gate in ("_has_chunk_transfer_adapter", "_has_native_mrv2_data_plane"):

            def native(pool, *args, _gate=gate, **kwargs):
                real(pool, *args, **kwargs)
                setattr(pool, _gate, True)

            with self.subTest(gate), mock.patch.object(reference.StagePool, "__init__", native):
                with self.assertRaisesRegex(RuntimeError, "non-native"):
                    reference.HarnessPool(0, None, final=False)


@unittest.skipUnless(os.environ.get("OMNI_COMPAT_RUST") == "1", "set OMNI_COMPAT_RUST=1 to run cargo checks")
class RustTests(unittest.TestCase):
    CODEC = os.environ.get("OMNI_COMPAT_CODEC_CMD", "cargo run -q -p omni-wire-schema --example codec")
    REPLAY = os.environ.get("OMNI_COMPAT_REPLAY_CMD", "cargo run -q -p omni-orchestrator --bin omni-replay --")

    def run_replay(self, path: Path) -> subprocess.CompletedProcess:
        return subprocess.run([*shlex.split(self.REPLAY), str(path)], cwd=ROOT, capture_output=True, timeout=600)

    def test_rust_codec_matches_upstream_hub(self):
        old = os.getcwd()
        os.chdir(ROOT)
        try:
            self.assertEqual(hub_roundtrip.check_rust(self.CODEC), 0)
        finally:
            os.chdir(old)

    def test_rust_replay_accepts_fixtures(self):
        for path in TRACES:
            with self.subTest(path.name):
                proc = self.run_replay(path)
                self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace")[-2000:])

    def test_rust_replay_rejects_tampered_fixtures(self):
        t = load(FIXTURES / "routing_round_robin.trace.json")
        tampers = {
            "wrong-selection": lambda t: t["steps"][0]["expected"][1].update(replica_id=99),
            "missing-action": lambda t: t["steps"][0]["expected"].pop(),
            "bad-digest": lambda t: t["steps"][0].update(snapshot="0" * 64),
            "unknown-field": lambda t: t.update(extra=1),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, tamper in tampers.items():
                with self.subTest(name):
                    bad = json.loads(json.dumps(t))
                    tamper(bad)
                    path = Path(tmp) / f"{name}.json"
                    path.write_text(json.dumps(bad))
                    self.assertNotEqual(self.run_replay(path).returncode, 0, name)

    def test_rust_replay_rejects_wrong_expected_contents(self):
        """Step.expected with wrong contents (valid shape) must fail replay."""
        with tempfile.TemporaryDirectory() as tmp:
            for name, trace, bad, _ in tampered_fixtures():
                with self.subTest(name, trace=trace):
                    path = Path(tmp) / f"{name}-{trace}"
                    path.write_text(json.dumps(bad))
                    self.assertNotEqual(self.run_replay(path).returncode, 0, name)


if __name__ == "__main__":
    unittest.main()
