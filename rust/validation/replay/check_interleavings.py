# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Differential checks that do not rely on the committed expected-action files."""

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compat"))
from gen_traces import Scenario, aborted, bind, cancel, complete, fail, lost, rep, start


def scenario(index, rng):
    names = ["alpha", "beta", "gamma"]
    rng.shuffle(names)
    s = Scenario((rng.randrange(5000), 0))
    s.snapshot(*(rep(0, name) for name in sorted(names)), rep(1, "other"))
    s.attach(*[(0, name, i) for i, name in enumerate(names)], (1, "other", 0))
    s.ev(bind("x", 0, names[1] if index % 2 else "missing"))
    s.ev(start("x"), start("y"))
    chosen = s.steps[1]["expected"][1]["replica_id"]

    if index % 3 == 0:
        s.snapshot(*(rep(0, name) for name in names))
    s.ev(complete("x", 0))
    if index % 4 == 0:
        s.ev(lost("x", 0, chosen))
    elif index % 4 == 1:
        s.ev(fail("x", 0))
    else:
        rpc_id = "rpc" if index % 4 == 2 else None
        s.ev(cancel("x", rpc_id), aborted("x", partial="ok"))
    s.ev(complete("x", 0), complete("x", 1))
    s.snapshot(*(rep(0, name) for name in names), rep(1, "other"))
    s.ev(complete("y", 0), complete("y", 1))
    return s.trace()


def check_abort_policy(binary, path):
    s = Scenario()
    s.snapshot(rep(0, "a"), rep(1, "b"))
    s.attach((0, "a", 0), (1, "b", 0))
    s.ev(start("r"), complete("r", 0), cancel("r", "c1"), aborted("r", error="abort rpc failed"))
    s.ev(cancel("r", "c1"), cancel("r", "c1c"))
    trace = s.trace()
    for step in trace["steps"][-2:]:
        expected = dict(kind="ack", id="r", rpc_id=step["event"]["rpc_id"], partial=None, error="abort rpc failed")
        if step["expected"] != [expected]:
            raise AssertionError("retry must preserve the unresolved abort error")
    path.write_text(json.dumps(trace))
    subprocess.run([binary, path], check=True, timeout=5, stdout=subprocess.DEVNULL)
    print("PASS unresolved abort policy for repeated and new RPC IDs")


ATTACHED = ((0, "a", 0), (1, "x", 0))
REUSED = ((0, "a", 0), (1, "y", 0))
DETACHED = ((0, "a", 0),)
ELSEWHERE = ((0, "a", 0), (1, "y", 1))
SLOT_CASES = (
    ("unchanged", ATTACHED, None, ATTACHED, True),
    ("detach before cancel", DETACHED, None, DETACHED, True),
    ("detach before aborted", ATTACHED, None, DETACHED, True),
    ("another slot before aborted", ATTACHED, None, ELSEWHERE, True),
    ("reuse before cancel", REUSED, None, REUSED, False),
    ("reuse before aborted", ATTACHED, None, REUSED, False),
    ("reuse then detach", REUSED, None, DETACHED, False),
    ("transient reuse", REUSED, None, ATTACHED, True),
    ("reuse on another request", ATTACHED, REUSED, DETACHED, False),
    ("transient reuse on another request", ATTACHED, REUSED, ATTACHED, True),
)


def slot_scenario(at_cancel, foreign, at_aborted, rpc_id, lose):
    s = Scenario()
    s.snapshot(rep(0, "a"), rep(1, "x"), rep(1, "y"))
    s.attach(*ATTACHED)
    s.ev(start("r"), complete("r", 0))
    if lose:
        s.snapshot(rep(0, "a"), rep(1, "y"))
    s.attach(*at_cancel)
    s.ev(cancel("r", rpc_id))
    if foreign is not None:
        s.attach(*foreign)
        s.ev(start("q"), fail("q", 0))
    s.attach(*at_aborted)
    s.ev(aborted("r", partial="ok"))
    return s.trace()


def check_slot_reuse(binary, directory):
    count = 0
    for name, at_cancel, foreign, at_aborted, bound in SLOT_CASES:
        for rpc_id in ("rpc", None):
            for lose in (False, True):
                trace = slot_scenario(at_cancel, foreign, at_aborted, rpc_id, lose)
                last = trace["steps"][-1]["expected"]
                partials = [a.get("partial", a.get("value")) for a in last if a["kind"] in ("ack", "partial")]
                expected = (["ok"] if bound else [None]) if rpc_id else (["ok"] if bound else [])
                label = f"{name}, rpc={rpc_id}, membership loss={lose}"
                if partials != expected:
                    raise AssertionError(f"reference changed for {label}: {partials!r}")
                path = directory / f"slot-{count}.json"
                path.write_text(json.dumps(trace))
                result = subprocess.run([binary, path], capture_output=True, timeout=5)
                if result.returncode:
                    raise AssertionError(f"{label}: {result.stderr[:600]!r}")
                count += 1
    print(f"PASS {count} slot reuse cases around cancellation")


def main(binary):
    rng = random.Random(731)
    steps = actions = 0
    with tempfile.TemporaryDirectory() as directory:
        check_abort_policy(binary, Path(directory) / "abort-policy.json")
        check_slot_reuse(binary, Path(directory))
        for index in range(96):
            trace = scenario(index, rng)
            path = Path(directory) / f"interleaving-{index}.json"
            path.write_text(json.dumps(trace))
            result = subprocess.run([binary, path], capture_output=True, timeout=5)
            if result.returncode:
                raise AssertionError(f"seed 731, case {index}: {result.stderr[:600]!r}")
            steps += len(trace["steps"])
            actions += sum(len(step["expected"]) for step in trace["steps"])
    print(f"PASS 96 differential cases, {steps} steps, {actions} actions")


if __name__ == "__main__":
    main(sys.argv[1])
