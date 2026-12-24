#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shadow the Python reference harness with omni-shadow, one isolated run per scenario.

Usage, from rust/ with OMNI_SRC at the pinned checkout:
  python3 validation/shadow/check_differential.py BINARY_PATH REPLAY_PATH

BINARY_PATH is omni-shadow and REPLAY_PATH is omni-replay. Each decision sends
the snapshot bytes and attachments the harness received, plus the event, before
Python decides. Python's actions are observed right after. Rust never receives
expected actions. A Rust-only cursor skew must be reported as a mismatch, and
its saved trace must fail omni-replay.
"""

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "replay"))
sys.path.insert(0, str(HERE.parent / "compat"))

import check_interleavings  # noqa: E402
import gen_traces  # noqa: E402
from observer import Shadow  # noqa: E402


def instrument(harness, shadow):
    """Route every harness decision through the shadow without changing it."""
    seen = {"frame": None, "attached": []}
    set_snapshot, set_attached, step = harness.set_snapshot, harness.set_attached, harness.step

    def snapshot(frame):
        seen["frame"] = frame.decode("utf-8")
        set_snapshot(frame)

    def attached(entries):
        seen["attached"] = [dict(entry) for entry in entries]
        set_attached(entries)

    def decide(event, now_ms):
        seq = shadow.send(seen["frame"], seen["attached"], dict(event))
        try:
            actions = step(event, now_ms)
        except BaseException:
            shadow.invalidate("reference_error")
            raise
        shadow.observe(seq, [dict(action) for action in actions])
        return actions

    harness.set_snapshot, harness.set_attached, harness.step = snapshot, attached, decide


def shadowed(build, binary, output, skew=(0, 0)):
    """Run one scenario builder under a fresh Shadow and return its trace and report."""
    shadows = []

    class Shadowed(gen_traces.Scenario):
        def __init__(self, cursors=(0, 0)):
            super().__init__(cursors)
            shadow = Shadow(binary, output, cursors=(cursors[0] + skew[0], cursors[1] + skew[1]))
            shadows.append(shadow)
            instrument(self.h, shadow)

    original = gen_traces.Scenario
    gen_traces.Scenario = check_interleavings.Scenario = Shadowed
    try:
        trace = build()
    finally:
        gen_traces.Scenario = check_interleavings.Scenario = original
        reports = [shadow.finish() for shadow in shadows]
    if len(reports) != 1:
        raise AssertionError(f"{output.name}: expected one shadow run, got {len(reports)}")
    saved = json.loads(output.read_text())
    if saved.get("status") != reports[0].get("status"):
        raise AssertionError(f"{output.name}: saved report differs from the returned report")
    return trace, reports[0]


def replay(binary, output):
    path = Path(str(output) + ".trace.json")
    result = subprocess.run([binary, path], capture_output=True, timeout=10)
    return result.returncode, (result.stdout + result.stderr)[:600]


def expect_match(label, trace, report, replay_binary, output):
    steps = len(trace["steps"])
    if report.get("status") != "match" or report.get("steps") != steps:
        raise AssertionError(f"{label}: expected match over {steps} steps: {json.dumps(report)[:600]}")
    code, text = replay(replay_binary, output)
    if code != 0:
        raise AssertionError(f"{label}: saved trace failed omni-replay with {code}: {text!r}")
    return steps, sum(len(step["expected"]) for step in trace["steps"])


def builders():
    for name, build in gen_traces.SCENARIOS.items():
        yield name, build, gen_traces.FIXTURES / f"{name}.trace.json"
    rng = random.Random(731)
    for index in range(96):
        yield f"interleaving-{index}", lambda index=index: check_interleavings.scenario(index, rng), None
    for name, at_cancel, foreign, at_aborted, _ in check_interleavings.SLOT_CASES:
        for rpc_id in ("rpc", None):
            for lose in (False, True):
                case = (at_cancel, foreign, at_aborted, rpc_id, lose)
                label = f"slot {name}, rpc={rpc_id}, loss={lose}"
                yield label, lambda case=case: check_interleavings.slot_scenario(*case), None


def check_divergence(binary, replay_binary, directory):
    output = directory / "divergence.json"
    build = gen_traces.SCENARIOS["routing_round_robin"]
    trace, report = shadowed(build, binary, output, skew=(1, 0))
    fixture = gen_traces.FIXTURES / "routing_round_robin.trace.json"
    if gen_traces.canonical(trace) != fixture.read_bytes():
        raise AssertionError("divergence: Rust-only skew changed Python decisions")
    if report.get("status") != "mismatch" or report.get("first_difference") is None:
        raise AssertionError(f"divergence: comparator missed the skew: {json.dumps(report)[:600]}")
    code, text = replay(replay_binary, output)
    if code != 1:
        raise AssertionError(f"divergence: omni-replay exited {code}, expected 1: {text!r}")
    print(f"PASS controlled Rust-only cursor skew: {json.dumps(report['first_difference'])[:300]}")
    print(f"PASS omni-replay of the saved divergence trace exits 1: {text.decode(errors='replace').strip()[:300]}")


def main(binary, replay_binary):
    runs = steps = actions = 0
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for label, build, fixture in builders():
            output = directory / f"run-{runs}.json"
            trace, report = shadowed(build, binary, output)
            if fixture is not None and gen_traces.canonical(trace) != fixture.read_bytes():
                raise AssertionError(f"{label}: shadowing changed the Python reference trace")
            counted = expect_match(label, trace, report, replay_binary, output)
            runs, steps, actions = runs + 1, steps + counted[0], actions + counted[1]
        print(f"PASS {runs} shadow runs matched, {steps} steps, {actions} actions, saved traces replayed")
        check_divergence(binary, replay_binary, directory)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
