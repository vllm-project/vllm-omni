# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Black-box checks independent of the Python generator and Rust test helpers."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def trace():
    members = [(0, "b", 7), (0, "z", 2), (0, "a", 9), (1, "u", 2)]
    replicas = [
        dict(
            stage_id=s,
            input_addr=a,
            output_addr=a + "-out",
            queue_length=0,
            last_heartbeat=1.0,
            registered_at=0.5,
            status="up",
        )
        for s, a, _ in members
    ]
    raw = json.dumps(dict(replicas=replicas, timestamp=1.0))
    digest = hashlib.sha256(raw.encode()).hexdigest()
    connected = [dict(stage_id=s, input_addr=a, replica_id=r) for s, a, r in reversed(members) if a != "b"]
    steps = []

    def step(req, event, *actions):
        steps.append(
            dict(
                time_ms=len(steps),
                snapshot=digest,
                attached=connected,
                event=dict(id=req, **event),
                expected=[dict(id=req, **a) for a in actions],
            )
        )

    for req, address, local_id in [("x", "a", 9), ("y", "z", 2)]:
        step(
            req,
            dict(kind="start"),
            dict(kind="route", stage=0, candidates=["z", "a"], selected=address),
            dict(kind="submit", stage=0, replica_id=local_id),
        )
    step(
        "x",
        dict(kind="complete", stage=0),
        dict(kind="route", stage=1, candidates=["u"], selected="u"),
        dict(kind="submit", stage=1, replica_id=2),
    )
    step("y", dict(kind="cancel", rpc_id="rpc"), dict(kind="abort", stage=0), dict(kind="abort", stage=1))
    step("y", dict(kind="complete", stage=0))
    step("x", dict(kind="complete", stage=1), dict(kind="release"), dict(kind="terminal", status="completed"))
    step(
        "y",
        dict(kind="aborted", partial=None, error=None),
        dict(kind="release"),
        dict(kind="terminal", status="cancelled"),
        dict(kind="ack", rpc_id="rpc", partial=None, error=None),
    )
    step("y", dict(kind="complete", stage=1))
    return dict(version=1, snapshots={digest: raw}, cursors={"0": 1, "1": 0}, steps=steps)


def main(binary, path):
    def check(label, data, valid=False):
        path.write_text(json.dumps(data))
        p = subprocess.run([binary, path], capture_output=True, timeout=10)
        if (
            (p.returncode == 0) != valid
            or p.returncode < 0
            or b"panicked" in p.stderr
            or (not valid and not p.stderr.strip())
        ):
            raise AssertionError(f"{label}: exit={p.returncode}, stderr={p.stderr[:350]!r}")
        return p.stdout

    first = check("interleaved", trace(), True)
    if check("repeat", trace(), True) != first:
        raise AssertionError("non-deterministic replay output")
    for field in ("version", "cursors", "snapshots", "steps"):
        malformed = trace()
        del malformed[field]
        check("missing " + field, malformed)
    wrong = trace()
    wrong["steps"][0]["expected"][0]["selected"] = "z"
    check("incorrect oracle", wrong)
    stale = trace()
    stale["steps"][5]["time_ms"] = 0
    check("clock regression", stale)
    duplicate = trace()
    duplicate["steps"][0]["attached"].append(duplicate["steps"][0]["attached"][0])
    check("ambiguous attachment", duplicate)
    changed = trace()
    changed["snapshots"][next(iter(changed["snapshots"]))] += " "
    check("changed bytes", changed)
    empty = trace()
    empty["steps"] = []
    check("no decisions", empty)
    empty["steps"] = trace()["steps"][-1:]
    check("orphan completion only", empty)
    print("PASS replay CLI: interleaved requests, repeatability and 10 rejection cases")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(sys.argv[1], Path(temp) / "interleaved.json")
