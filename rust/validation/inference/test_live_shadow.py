# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests of live_shadow.py hooks with stand-ins for the pinned classes; no model or GPU."""

from __future__ import annotations

import asyncio
import collections
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_shadow  # noqa: E402

SECRET = "req-secret-7"


class ProbeFaultError(RuntimeError):
    pass


class Pool:
    """Stand-in StagePool whose original methods never call the observed probe methods."""

    def __init__(self, stage_id: int, live: list[int], orch) -> None:
        self.stage_id, self.live, self.bound, self.orch = stage_id, live, {}, orch
        self.is_distributed = False

    def _probe(self, name: str) -> None:
        self.orch.probes[name] += 1
        if self.orch.fault == (name, self.orch.probes[name]):
            raise ProbeFaultError(name)

    def live_replica_ids(self):
        self._probe("live_replica_ids")
        return list(self.live)

    def is_replica_available(self, r):
        return True

    def get_bound_replica_id(self, rid):
        self._probe("get_bound_replica_id")
        return self.bound.get(rid)

    def _select_talker_replica(self, live):
        return None

    def select_replica_id(self, rid, *args, **kwargs):
        self.orch.calls["select"] += 1
        if rid in self.bound:
            return self.bound[rid]
        cands = list(self.live)
        self._select_talker_replica(cands)
        self.bound[rid] = cands[-1]
        return cands[-1]

    async def submit_initial(self, rid, *args, **kwargs):
        self.orch.calls["submit"] += 1
        return self.select_replica_id(rid)


class Base:
    def __init__(self, live=(1, 0), mode: str = "") -> None:
        self.stage_pools = [Pool(0, [live[0]], self), Pool(1, [live[1]], self)]
        self.async_chunk = False
        self.mode = mode
        self.calls: collections.Counter = collections.Counter()
        self.probes: collections.Counter = collections.Counter()
        self.fault: tuple[str, int] | None = None

    def _release_request_bindings(self, ids):
        self.calls["release"] += 1
        for p in self.stage_pools:
            for r in ids:
                p.bound.pop(r, None)

    async def _route_output(self, stage_id, replica_id, output, req_state, stage_metrics):
        rid = output.request_id
        if not output.finished:
            if self.mode == "select_after_submit":
                self.stage_pools[stage_id].select_replica_id(rid)
            elif self.mode == "resubmit" and stage_id == 0:
                await self.stage_pools[0].submit_initial(rid)
            elif self.mode == "early_release" and stage_id == 1:
                self._release_request_bindings([rid])
            return
        if stage_id == 0 and self.mode != "prewarm":
            await self.stage_pools[1].submit_initial(rid)
        elif stage_id == 1 and self.mode != "no_release":
            self._release_request_bindings([rid])


class Orch(Base):
    async def _handle_add_request(self, msg):
        if self.mode == "preselect":
            self.stage_pools[0].select_replica_id(msg.request_id)
        await self.stage_pools[0].submit_initial(msg.request_id)
        if self.mode == "prewarm":
            await self.stage_pools[1].submit_initial(msg.request_id)


def out(stage: int, finished: bool = True):
    return types.SimpleNamespace(request_id=SECRET, finished=finished, stage=stage)


class Audio:
    def numel(self) -> int:
        return 4


def final(outputs=None):
    if outputs is None:
        outputs = [types.SimpleNamespace(multimodal_output={"audio": [Audio()]})]
    return types.SimpleNamespace(outputs=outputs, request_id=SECRET, finished=True, stage_id=1, replica_id=0)


def generate(orch: Orch, fail: bool = False, replicas=None, result=None):
    """Drive the fake orchestrator on its own thread and loop, like the in-process engine."""
    r0, r1 = replicas or (orch.stage_pools[0].live[0], orch.stage_pools[1].live[0])

    async def flow():
        msg = types.SimpleNamespace(request_id=SECRET, entry_stage_id=0, final_stage_id=1, requested_replica_id=None)
        await orch._handle_add_request(msg)
        await orch._route_output(0, r0, out(0, finished=False), None, None)
        await orch._route_output(0, r0, out(0), None, None)
        if fail:
            raise RuntimeError("inference failed")
        await orch._route_output(1, r1, out(1, finished=False), None, None)
        await orch._route_output(1, r1, out(1), None, None)

    errors = []
    t = threading.Thread(target=lambda: errors.extend(_run(flow)))
    t.start()
    t.join()
    if errors:
        raise errors[0]
    yield final() if result is None else result


def _run(flow) -> list:
    try:
        asyncio.run(flow())
        return []
    except Exception as e:
        return [e]


class FakeShadow:
    def __init__(self, raise_on=()) -> None:
        self.sent, self.observed, self.reasons, self.finished = [], {}, [], 0
        self.raise_on = raise_on

    def send(self, frame, attached, event):
        if "send" in self.raise_on:
            raise OSError("worker gone")
        self.sent.append((frame, attached, event))
        return len(self.sent) - 1

    def observe(self, seq, actions):
        if "observe" in self.raise_on:
            raise OSError("worker gone")
        self.observed[seq] = actions

    def invalidate(self, reason):
        self.reasons.append(reason)

    def finish(self):
        self.finished += 1
        ok = not self.reasons and len(self.observed) == len(self.sent) == 3
        return {"status": "match" if ok else "incomplete", "reason": self.reasons[0] if self.reasons else None}


def alias(s, r):
    return f"tcp://stage{s}-replica{r}.invalid:0"


EXPECTED = [
    [
        {"kind": "route", "id": "r1", "stage": 0, "candidates": [alias(0, 1)], "selected": alias(0, 1)},
        {"kind": "submit", "id": "r1", "stage": 0, "replica_id": 1},
    ],
    [
        {"kind": "route", "id": "r1", "stage": 1, "candidates": [alias(1, 0)], "selected": alias(1, 0)},
        {"kind": "submit", "id": "r1", "stage": 1, "replica_id": 0},
    ],
    [{"kind": "release", "id": "r1"}, {"kind": "terminal", "id": "r1", "status": "completed"}],
]
CLEAN_CALLS = {"select": 2, "submit": 2, "release": 1}


class LiveShadowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.before = {(c, n): c.__dict__.get(n) for c, n in live_shadow.targets(Pool, Orch, Base)}

    def tearDown(self) -> None:
        after = {(c, n): c.__dict__.get(n) for c, n in live_shadow.targets(Pool, Orch, Base)}
        self.assertEqual(after, self.before, "hooks were not restored")

    def run_once(self, shadow, orch=None, **kwargs):
        orch = orch or Orch()
        return live_shadow.run(lambda: generate(orch, **kwargs), shadow, Pool, Orch, Base)

    def assert_rejected(self, reason, orch=None, **kwargs):
        shadow = FakeShadow()
        count, report = self.run_once(shadow, orch, **kwargs)
        self.assertEqual((count, report["status"], shadow.reasons[:1]), (1, "incomplete", [reason]))
        self.assertEqual(shadow.finished, 1)
        return shadow

    def test_match_sends_inputs_before_python_and_observes_actions(self):
        shadow = FakeShadow()
        orch = Orch()
        count, report = self.run_once(shadow, orch)
        self.assertEqual((count, report["status"], shadow.reasons), (1, "match", []))
        self.assertEqual(
            [e for _, _, e in shadow.sent],
            [
                {"kind": "start", "id": "r1"},
                {"kind": "complete", "id": "r1", "stage": 0},
                {"kind": "complete", "id": "r1", "stage": 1},
            ],
        )
        self.assertEqual([shadow.observed[i] for i in range(3)], EXPECTED)
        frame, attached, _ = shadow.sent[0]
        self.assertEqual(
            [(r["stage_id"], r["input_addr"]) for r in json.loads(frame)["replicas"]],
            [(0, alias(0, 1)), (1, alias(1, 0))],
        )
        self.assertEqual(attached[1], {"stage_id": 1, "input_addr": alias(1, 0), "replica_id": 0})
        self.assertNotIn(SECRET, json.dumps([shadow.sent, shadow.observed, report]))
        self.assertEqual(shadow.finished, 1)
        self.assertEqual(dict(orch.calls), CLEAN_CALLS)

    def test_unsupported_python_order_is_rejected(self):
        cases = {
            "prewarm": "out_of_order_submit",
            "resubmit": "out_of_order_submit",
            "preselect": "select_outside_submit",
            "select_after_submit": "select_outside_submit",
            "early_release": "out_of_order_release",
        }
        for mode, reason in cases.items():
            with self.subTest(mode=mode):
                self.assert_rejected(reason, Orch(mode=mode))

    def test_async_chunk_is_rejected_at_admission(self):
        orch = Orch()
        orch.async_chunk = True
        shadow = self.assert_rejected("unsupported_async_chunk", orch)
        self.assertEqual(shadow.sent, [])

    def test_output_from_another_replica_is_rejected(self):
        self.assert_rejected("output_replica", replicas=(7, 0))
        self.assert_rejected("output_replica", replicas=(1, 7))

    def test_unusable_report_directory_does_not_block_generation(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "file"
            file.touch()
            shadow = live_shadow.open_shadow(Path(d) / "worker", file / "report.json")
            orch = Orch()
            count, report = self.run_once(shadow, orch)
            self.assertEqual((count, report["status"]), (1, "incomplete"))
            self.assertEqual(orch.calls, CLEAN_CALLS)

    def test_final_output_matches_admitted_request(self):
        for field, value in (("request_id", "other"), ("finished", False), ("stage_id", 0), ("replica_id", 9)):
            with self.subTest(field=field):
                output = final()
                setattr(output, field, value)
                self.assert_rejected("final_identity", result=output)

    def test_missing_release_is_rejected(self):
        with mock.patch.object(live_shadow, "RELEASE_WAIT_S", 0.05):
            self.assert_rejected("missing_observation", Orch(mode="no_release"))

    def test_malformed_or_silent_final_output_fails_open(self):
        silent = final([types.SimpleNamespace(multimodal_output={"audio": []})])
        for result in (final([]), silent):
            with self.subTest(result=result):
                self.assert_rejected("final_output", result=result)

    def test_probe_failures_fail_open_without_repeating_python_calls(self):
        clean = Orch()
        self.run_once(FakeShadow(), clean)
        for name, total in clean.probes.items():
            for n in range(1, total + 1):
                with self.subTest(probe=name, call=n):
                    orch = Orch()
                    orch.fault = (name, n)
                    shadow = FakeShadow()
                    count, report = self.run_once(shadow, orch)
                    self.assertEqual((count, report["status"], shadow.finished), (1, "incomplete", 1))
                    self.assertTrue(set(shadow.reasons[:1]) <= {"probe_error", "hook_error"}, shadow.reasons)
                    self.assertEqual(dict(orch.calls), CLEAN_CALLS)
                    self.assertEqual([p.bound for p in orch.stage_pools], [{}, {}])

    def test_python_errors_propagate_unchanged(self):
        orch = Orch()
        orch.stage_pools[1].live = []
        shadow = FakeShadow()
        with self.assertRaises(IndexError):
            self.run_once(shadow, orch, replicas=(1, 0))
        self.assertEqual((shadow.finished, orch.calls["select"]), (1, 2))

    def test_observer_failure_fails_open(self):
        for where in ("send", "observe"):
            with self.subTest(where=where):
                shadow = FakeShadow(raise_on=(where,))
                count, report = self.run_once(shadow)
                self.assertEqual((count, report["status"]), (1, "incomplete"))
                self.assertIn("hook_error" if where == "send" else "observe_failed", shadow.reasons)

    def test_hook_setup_failure_finishes_shadow(self):
        shadow = FakeShadow()
        with mock.patch.object(live_shadow, "hook", side_effect=RuntimeError("setup")):
            with self.assertRaisesRegex(RuntimeError, "setup"):
                self.run_once(shadow)
        self.assertEqual((shadow.finished, shadow.reasons), (1, ["missing_step"]))

    def test_multiple_replicas_are_unsupported(self):
        orch = Orch()
        orch.stage_pools[1].live = [0, 1]
        self.assert_rejected("unsupported_membership", orch)

    def test_inference_error_propagates_and_finishes(self):
        shadow = FakeShadow()
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.run_once(shadow, fail=True)
        self.assertEqual(shadow.finished, 1)
        self.assertIn("missing_step", shadow.reasons)

    def test_finish_failure_returns_empty_report(self):
        shadow = FakeShadow()
        shadow.finish = lambda: 1 / 0
        count, report = self.run_once(shadow)
        self.assertEqual((count, report), (1, {}))


if __name__ == "__main__":
    unittest.main()
