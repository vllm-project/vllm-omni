# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the shadow observer against scripted fake workers. Run with
``python3 -m unittest discover -s validation/shadow`` from ``rust/``."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import observer  # noqa: E402
from observer import Shadow  # noqa: E402

RUST = Path(__file__).resolve().parents[2]
FIXTURE = RUST / "validation/compat/fixtures/routing_round_robin.trace.json"
FRAME = '{"replicas":[]}'
ATTACHED = [{"stage_id": 0, "input_addr": "tcp://s0-a:7000", "replica_id": 0}]

WORKER = """#!{python} -I
import json, signal, subprocess, sys, time
MODE = {mode!r}
CHILD = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
if MODE == "deaf":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(60)
def out(text):
    sys.stdout.write(text + "\\n")
    sys.stdout.flush()
n = 0
for line in sys.stdin:
    msg = json.loads(line)
    if set(msg) - {{"kind", "cursors", "frame", "attached", "event"}}:
        out("leak")
    if msg["kind"] == "Reset":
        out("[1]" if MODE == "bad_reset" else "[]")
        if MODE == "orphan":
            child = subprocess.Popen([sys.executable, "-I", "-c", CHILD])
            with open(sys.argv[0] + ".child", "w") as f:
                f.write(str(child.pid))
        if MODE == "stall":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            time.sleep(60)
        continue
    n += 1
    if MODE == "garbage":
        out("not json")
        continue
    if MODE == "exit" and n == 2:
        sys.exit(0)
    if MODE == "nested":
        out('[{{"kind":"x","id":"r","v":{{}}}}]')
        continue
    if MODE == "empty":
        out("[]")
        continue
    ev = msg["event"]
    out(json.dumps([{{"kind": "ack", "id": ev["id"], "event": ev["kind"]}}]))
    if MODE == "extra":
        out("[]")
if MODE == "deep":
    out("[" * 20000 + "]" * 20000)
sys.exit(3 if MODE == "status" else 0)
"""


def ack(rid: str, kind: str = "start") -> list:
    return [{"kind": "ack", "id": rid, "event": kind}]


def wait_for(cond, limit: float = 5.0) -> bool:
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] in ("Z", "X")
    except (OSError, IndexError):
        return False


def replay_binary() -> Path | None:
    explicit = os.environ.get("OMNI_REPLAY")
    if explicit:
        return Path(explicit)
    target = os.environ.get("CARGO_TARGET_DIR")
    if target and (Path(target) / "debug/omni-replay").is_file():
        return Path(target) / "debug/omni-replay"
    return None


class ShadowTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.out = self.dir / "report.json"
        self.shadows: list[Shadow] = []

    def tearDown(self) -> None:
        for shadow in self.shadows:
            shadow.finish()
            if shadow._proc is not None:
                self.assertIsNotNone(shadow._proc.poll(), "worker left running")
        self._tmp.cleanup()

    def worker(self, mode: str = "ok") -> Path:
        path = self.dir / f"worker-{mode}"
        path.write_text(WORKER.format(python=sys.executable, mode=mode), encoding="utf-8")
        path.chmod(0o755)
        return path

    def shadow(self, mode: str = "ok", **kw) -> Shadow:
        kw.setdefault("timeout", 3.0)
        shadow = Shadow(self.worker(mode), self.out, **kw)
        self.shadows.append(shadow)
        return shadow

    def run_steps(self, shadow: Shadow, ids, observed=None) -> dict:
        for i, rid in enumerate(ids):
            seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": rid})
            shadow.observe(seq, observed[i] if observed else ack(rid))
        return shadow.finish()

    def saved(self) -> tuple[dict, dict | None]:
        report = json.loads(self.out.read_text())
        trace_path = Path(str(self.out) + ".trace.json")
        return report, json.loads(trace_path.read_text()) if trace_path.exists() else None

    def test_match_saves_report_and_trace(self) -> None:
        report = self.run_steps(self.shadow(cursors=(2, 5)), ["r1", "r2", "r3"])
        self.assertEqual(report["status"], "match")
        self.assertIsNone(report["reason"])
        self.assertEqual((report["steps"], report["actions"], report["sent"], report["received"]), (3, 3, 3, 3))
        self.assertIsNone(report["first_difference"])
        self.assertEqual(report["returncode"], 0)
        saved, trace = self.saved()
        self.assertEqual(saved, report)
        self.assertEqual(trace["version"], 1)
        self.assertEqual(trace["cursors"], {"0": 2, "1": 5})
        digest = hashlib.sha256(FRAME.encode()).hexdigest()
        self.assertEqual(trace["snapshots"], {digest: FRAME})
        self.assertEqual([s["event"]["id"] for s in trace["steps"]], ["r1", "r2", "r3"])
        self.assertEqual(trace["steps"][1]["expected"], ack("r2"))
        self.assertEqual(trace["steps"][0]["attached"], ATTACHED)
        times = [s["time_ms"] for s in trace["steps"]]
        self.assertEqual(times, sorted(times))

    def test_mismatch_records_first_difference(self) -> None:
        observed = [ack("r1"), [{"kind": "ack", "id": "r2", "event": "other"}], [{"kind": "z", "id": "r3"}]]
        report = self.run_steps(self.shadow(), ["r1", "r2", "r3"], observed)
        self.assertEqual(report["status"], "mismatch")
        self.assertEqual(report["mismatches"], 2)
        self.assertEqual(report["first_difference"]["step"], 1)
        self.assertEqual(report["first_difference"]["index"], 0)
        self.assertEqual(report["first_difference"]["expected"]["event"], "other")
        self.assertEqual(report["first_difference"]["actual"], ack("r2")[0])
        _, trace = self.saved()
        self.assertEqual(trace["steps"][1]["expected"], observed[1])

    def test_length_difference_points_past_common_prefix(self) -> None:
        report = self.run_steps(self.shadow(), ["r1"], [ack("r1") + [{"kind": "submit", "id": "r1"}]])
        self.assertEqual(report["status"], "mismatch")
        diff = report["first_difference"]
        self.assertEqual((diff["step"], diff["index"], diff["actual"]), (0, 1, None))

    def test_lowest_differing_step_wins_regardless_of_arrival(self) -> None:
        shadow = self.shadow()
        seqs = [shadow.send(FRAME, ATTACHED, {"kind": "start", "id": f"r{i}"}) for i in range(3)]
        shadow.observe(seqs[2], [{"kind": "x", "id": "r2"}])
        self.assertTrue(wait_for(lambda: shadow._compared == 1))
        shadow.observe(seqs[0], ack("r0"))
        shadow.observe(seqs[1], [{"kind": "x", "id": "r1"}])
        report = shadow.finish()
        self.assertEqual(report["status"], "mismatch")
        self.assertEqual(report["first_difference"]["step"], 1)

    def test_rust_receives_no_expected_or_time(self) -> None:
        report = self.run_steps(self.shadow(), ["r1"])
        self.assertEqual(report["status"], "match")

    def test_comparison_overlaps_with_input(self) -> None:
        shadow = self.shadow()
        seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
        self.assertTrue(wait_for(lambda: shadow._received == 1))
        shadow.observe(seq, ack("r1"))
        self.assertTrue(wait_for(lambda: shadow._compared == 1))
        seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r2"})
        shadow.observe(seq, ack("r2"))
        report = shadow.finish()
        self.assertEqual(report["status"], "match")
        overlap = report["overlap"]
        self.assertEqual(overlap["inputs_before_first_response"], 1)
        self.assertTrue(overlap["first_response_before_last_input"])
        self.assertTrue(overlap["first_response_before_finish"])
        self.assertGreaterEqual(overlap["compared_before_finish"], 1)
        self.assertLessEqual(overlap["first_response_ms"], overlap["last_input_ms"])

    def test_observation_before_response_is_compared(self) -> None:
        shadow = self.shadow()
        seqs = [shadow.send(FRAME, ATTACHED, {"kind": "start", "id": f"r{i}"}) for i in range(4)]
        for seq in reversed(seqs):
            shadow.observe(seq, ack(f"r{seq}"))
        self.assertEqual(shadow.finish()["status"], "match")

    def test_partial_thread_start_closes_worker_and_pipes(self) -> None:
        start = threading.Thread.start
        for name in ("shadow-reader", "shadow-writer", "shadow-compare"):

            def refuse(thread, name=name):
                if thread.name == name:
                    raise RuntimeError("thread unavailable")
                start(thread)

            with self.subTest(thread=name), patch.object(threading.Thread, "start", refuse):
                shadow = self.shadow()
                report = shadow.finish()
                self.assertEqual(report["status"], "incomplete")
                self.assertTrue(shadow._proc.stdin.closed and shadow._proc.stdout.closed)
                self.assertFalse(any(t.is_alive() for t in (shadow._writer, shadow._reader, shadow._comparator)))

    def test_missing_executable(self) -> None:
        shadow = Shadow(self.dir / "absent", self.out)
        self.shadows.append(shadow)
        seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
        self.assertIsInstance(seq, int)
        shadow.observe(seq, ack("r1"))
        report = shadow.finish()
        self.assertEqual((report["status"], report["reason"]), ("incomplete", "spawn"))
        self.assertEqual(self.saved(), (report, None))

    def test_invalid_config_does_not_spawn(self) -> None:
        self.out.write_text("existing report")
        for kw in ({"capacity": 0}, {"capacity": True}, {"timeout": -1}, {"cursors": (0,)}, {"cursors": (-1, 0)}):
            shadow = Shadow(self.worker(), self.out, **kw)
            self.assertIsNone(shadow._proc)
            self.assertEqual(shadow.finish()["reason"], "invalid_config")
        self.assertEqual(self.out.read_text(), "existing report")
        shadow = Shadow(self.worker(), None)
        self.assertIsNone(shadow._proc)
        self.assertEqual(shadow.finish()["reason"], "invalid_config")

    def test_worker_faults_invalidate(self) -> None:
        cases = {
            "exit": "worker_exit",
            "garbage": "protocol",
            "extra": "protocol",
            "bad_reset": "protocol",
            "nested": "protocol",
            "deep": "protocol",
            "status": "worker_status",
        }
        for mode, reason in cases.items():
            with self.subTest(mode=mode):
                shadow = self.shadow(mode)
                for i in range(3):
                    seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": f"r{i}"})
                    if mode in ("exit", "extra"):
                        wait_for(lambda: shadow._reason is not None or shadow._received > seq, 1.0)
                    shadow.observe(seq, ack(f"r{i}"))
                report = shadow.finish()
                self.assertEqual((report["status"], report["reason"]), ("incomplete", reason))

    def test_deeply_nested_trailing_response_is_protocol(self) -> None:
        shadow = self.shadow("deep")
        seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
        shadow.observe(seq, ack("r1"))
        self.assertTrue(wait_for(lambda: shadow._compared == 1))
        report = shadow.finish()
        self.assertEqual((report["status"], report["reason"]), ("incomplete", "protocol"))
        self.assertEqual((report["sent"], report["received"], report["mismatches"]), (1, 1, 0))

    @unittest.skipUnless(os.name == "posix", "process groups are POSIX only")
    def test_child_holding_worker_stdout_is_killed_within_bound(self) -> None:
        shadow = self.shadow("orphan", timeout=0.3)
        seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
        shadow.observe(seq, ack("r1"))
        pid_file = self.dir / "worker-orphan.child"
        self.assertTrue(wait_for(lambda: shadow._compared == 1 and pid_file.exists() and pid_file.read_text()))
        pid = int(pid_file.read_text())
        self.addCleanup(lambda: gone(pid) or os.kill(pid, 9))
        start = time.monotonic()
        report = shadow.finish()
        elapsed = time.monotonic() - start
        self.assertEqual((report["status"], report["reason"], report["returncode"]), ("incomplete", "stall", 0))
        self.assertLess(elapsed, 0.3 + 3 * observer.KILL_GRACE_S + 1.0)
        self.assertFalse(shadow._reader.is_alive() or shadow._writer.is_alive())
        self.assertTrue(wait_for(lambda: gone(pid)), "worker child left running")

    def test_missing_response_is_incomplete(self) -> None:
        shadow = self.shadow()
        shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
        shadow._lines.append(shadow._lines[0])
        shadow.observe(0, ack("r1"))
        shadow.observe(1, ack("r1"))
        report = shadow.finish()
        self.assertEqual((report["status"], report["reason"]), ("incomplete", "missing_response"))

    def test_stalled_worker_is_killed_within_bound(self) -> None:
        for mode in ("stall", "deaf"):
            with self.subTest(mode=mode):
                shadow = self.shadow(mode, timeout=0.3, capacity=64)
                big = json.dumps({"replicas": [], "pad": "x" * 60000})
                start = time.monotonic()
                for i in range(64):
                    seq = shadow.send(big, ATTACHED, {"kind": "start", "id": f"r{i}"})
                    shadow.observe(seq, ack(f"r{i}"))
                self.assertLess(time.monotonic() - start, 1.0, "send or observe blocked")
                start = time.monotonic()
                report = shadow.finish()
                elapsed = time.monotonic() - start
                self.assertEqual((report["status"], report["reason"]), ("incomplete", "stall"))
                self.assertLess(elapsed, 0.3 + 2 * observer.KILL_GRACE_S + 1.0)
                self.assertIsNotNone(shadow._proc.poll())
                self.assertFalse(shadow._reader.is_alive() or shadow._writer.is_alive())

    def test_pipe_fault(self) -> None:
        shadow = self.shadow("stall", timeout=0.3)
        shadow._proc.kill()
        shadow._proc.wait()
        for i in range(3):
            shadow.send(FRAME, ATTACHED, {"kind": "start", "id": f"r{i}"})
        self.assertTrue(wait_for(lambda: shadow._reason is not None))
        self.assertIn(shadow.finish()["reason"], ("pipe", "worker_exit"))

    def test_invalid_inputs(self) -> None:
        bad = [
            (None, ATTACHED, {"kind": "start", "id": "r"}),
            ("{not json", ATTACHED, {"kind": "start", "id": "r"}),
            ('{"a":1,"a":2}', ATTACHED, {"kind": "start", "id": "r"}),
            (FRAME, ATTACHED, {"kind": "start", "id": " "}),
            (FRAME, ATTACHED, {"kind": "start", "id": "r", "nested": {"x": 1}}),
            (FRAME, ATTACHED, {"kind": "start", "id": "r", "v": float("nan")}),
            (FRAME, ATTACHED, {"kind": "start", "id": "r", 1: "int key"}),
            (FRAME, ATTACHED * 2, {"kind": "start", "id": "r"}),
            (FRAME, [{"stage_id": 0, "input_addr": "a", "replica_id": -1}], {"kind": "start", "id": "r"}),
            (FRAME, [{"stage_id": 0, "input_addr": "a", "replica_id": 0, "x": 1}], {"kind": "start", "id": "r"}),
            ("x" * (observer.MAX_FRAME_CHARS + 1), ATTACHED, {"kind": "start", "id": "r"}),
        ]
        for args in bad:
            with self.subTest(args=repr(args)[:80]):
                shadow = self.shadow()
                self.assertIsInstance(shadow.send(*args), int)
                report = shadow.finish()
                self.assertEqual((report["status"], report["reason"]), ("incomplete", "invalid_input"))

    def test_invalid_observations(self) -> None:
        cases = [
            (lambda s, q: s.observe(q + 5, ack("r1")), "unknown_observation"),
            (lambda s, q: s.observe(-1, ack("r1")), "unknown_observation"),
            (lambda s, q: s.observe(q, [{"kind": "ack"}]), "invalid_observation"),
            (lambda s, q: s.observe(q, [{"kind": "", "id": "r"}]), "invalid_observation"),
            (lambda s, q: s.observe(q, "nope"), "invalid_observation"),
            (lambda s, q: s.observe(q, [{"kind": "a", "id": "r", "x": object()}]), "invalid_observation"),
            (lambda s, q: (s.observe(q, ack("r1")), s.observe(q, ack("r1"))), "duplicate_observation"),
        ]
        for act, reason in cases:
            with self.subTest(reason=reason):
                shadow = self.shadow()
                seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
                act(shadow, seq)
                report = shadow.finish()
                self.assertEqual((report["status"], report["reason"]), ("incomplete", reason))

    def test_missing_observation_and_empty_run(self) -> None:
        shadow = self.shadow()
        seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
        shadow.observe(seq, ack("r1"))
        shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r2"})
        report = shadow.finish()
        self.assertEqual((report["status"], report["reason"]), ("incomplete", "missing_observation"))
        self.assertEqual(report["trace_steps"], 1)
        self.assertEqual(self.shadow().finish()["reason"], "no_steps")

    def test_capacity_bounds_events(self) -> None:
        shadow = self.shadow(capacity=2)
        for i in range(3):
            seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": f"r{i}"})
            shadow.observe(seq, ack(f"r{i}"))
        report = shadow.finish()
        self.assertEqual((report["status"], report["reason"], report["sent"]), ("incomplete", "capacity", 2))

    def test_caller_invalidation_uses_static_labels(self) -> None:
        for label, reason in (("probe_lost", "caller:probe_lost"), ("Bad label: /x", "caller:invalid_label")):
            with self.subTest(label=label):
                shadow = self.shadow()
                seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
                shadow.observe(seq, ack("r1"))
                self.assertTrue(wait_for(lambda: shadow._compared == 1))
                shadow.invalidate(label)
                report = shadow.finish()
                self.assertEqual((report["status"], report["reason"]), ("incomplete", reason))

    def test_label_check_is_bounded_lowercase_ascii(self) -> None:
        for label in ("a", "probe_lost", "a" + "_9" * 23 + "x"):
            self.assertTrue(observer._label_ok(label), label)
        for label in ("", "9a", "_a", "Ab", "a-b", "a b", "\u00e9", "a" * 49, "a\n", None, 1):
            self.assertFalse(observer._label_ok(label), repr(label))

    def test_finish_is_idempotent_and_late_calls_are_ignored(self) -> None:
        shadow = self.shadow()
        report = self.run_steps(shadow, ["r1"])
        shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r2"})
        shadow.observe(0, ack("r1"))
        shadow.invalidate("late")
        self.assertIs(shadow.finish(), report)
        self.assertEqual(report["status"], "match")

    def test_unwritable_output_is_incomplete_and_fails_open(self) -> None:
        shadow = Shadow(self.worker(), self.dir / "missing-dir" / "report.json", timeout=3.0)
        self.shadows.append(shadow)
        seq = shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
        shadow.observe(seq, ack("r1"))
        report = shadow.finish()
        self.assertEqual((report["status"], report["reason"], report["steps"]), ("incomplete", "trace_write", 1))
        self.assertIsNone(report["trace"])

    def test_unwritable_trace_is_incomplete(self) -> None:
        Path(str(self.out) + ".trace.json").mkdir()
        for observed, steps in (([ack("r1")], 1), ([[{"kind": "x", "id": "r1"}]], 1)):
            with self.subTest(observed=observed):
                report = self.run_steps(self.shadow(), ["r1"], observed)
                self.assertEqual(
                    (report["status"], report["reason"], report["steps"]), ("incomplete", "trace_write", steps)
                )
                self.assertIsNone(report["trace"])
                self.assertEqual(json.loads(self.out.read_text()), report)
        self.assertIsNotNone(report["first_difference"])

    def test_unwritable_report_is_incomplete_and_drops_trace(self) -> None:
        self.out.mkdir()
        report = self.run_steps(self.shadow(), ["r1"])
        self.assertEqual((report["status"], report["reason"], report["trace"]), ("incomplete", "report_write", None))
        self.assertFalse(Path(str(self.out) + ".trace.json").exists())

    def test_stale_outputs_are_removed_at_start(self) -> None:
        trace_path = Path(str(self.out) + ".trace.json")
        self.out.write_text('{"status":"match"}')
        trace_path.write_text('{"version":1}')
        shadow = self.shadow()
        self.assertFalse(self.out.exists() or trace_path.exists())
        shadow.send(FRAME, ATTACHED, {"kind": "start", "id": "r1"})
        report = shadow.finish()
        self.assertEqual(
            (report["status"], report["reason"], report["trace"]), ("incomplete", "missing_observation", None)
        )
        self.assertEqual(self.saved(), (report, None))

    @unittest.skipUnless(replay_binary(), "omni-replay binary not built")
    def test_saved_trace_replays_with_omni_replay(self) -> None:
        fixture = json.loads(FIXTURE.read_text())
        cursors = (fixture["cursors"].get("0", 0), fixture["cursors"].get("1", 0))
        for tamper, code in ((False, 0), (True, 1)):
            with self.subTest(tamper=tamper):
                shadow = self.shadow("empty", cursors=cursors, capacity=len(fixture["steps"]))
                for i, step in enumerate(fixture["steps"]):
                    seq = shadow.send(fixture["snapshots"][step["snapshot"]], step["attached"], step["event"])
                    expected = step["expected"]
                    if tamper and i == 3:
                        expected = [{"kind": "noop", "id": step["event"]["id"]}]
                    shadow.observe(seq, expected)
                report = shadow.finish()
                self.assertEqual(report["trace_steps"], len(fixture["steps"]))
                run = subprocess.run(
                    [str(replay_binary()), str(self.out) + ".trace.json"],
                    capture_output=True,
                    timeout=60,
                )
                self.assertEqual(run.returncode, code, run.stdout[-400:] + run.stderr[-400:])
                if tamper:
                    self.assertIn(b"3", run.stdout + run.stderr)
                self.shadows.remove(shadow)


if __name__ == "__main__":
    unittest.main()
