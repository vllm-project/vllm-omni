#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Cross-check ReplicaList JSON against the pinned upstream hub decoder.

Modes:
  hub_roundtrip.py [--expect ORIGINAL] < FRAME
      Feed FRAME through the real OmniCoordClientForHub._recv_loop/_decode_replica_list.
      Exit 2 if the hub would skip it, 3 on schema drift (keys the lenient Python
      decoder ignores or defaults), 1 if it decodes to a different ReplicaList than
      ORIGINAL. Prints one summary line.
  hub_roundtrip.py --rust-cmd "CMD"
      Pipe every sample frame (fixture snapshots + publisher-encoded edge cases)
      through CMD (e.g. the omni-wire-schema `codec` example) and require the
      output to decode, via the upstream hub, to the same ReplicaList. Byte identity
      is reported but not required. Malformed frames must make CMD exit non-zero.
  hub_roundtrip.py --write-samples DIR
      Write the sample frames for use by other tools.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import reference  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TOP_KEYS = {"replicas", "timestamp"}
REPLICA_KEYS = {f.name for f in fields(reference.ReplicaInfo)}


def hub_decode(frame: bytes):
    """ReplicaList as the pinned hub caches it, or None if the hub skips the frame."""
    hub = reference.new_hub()
    reference.hub_deliver(hub, frame)
    return hub._replica_list


def drift(frame: bytes) -> list[str]:
    """Differences the lenient upstream decoder would silently accept."""
    try:
        obj = json.loads(frame)
    except ValueError as exc:
        return [f"not json: {exc}"]
    if not isinstance(obj, dict):
        return ["top level is not an object"]
    out = []
    if set(obj) != TOP_KEYS:
        out.append(f"top-level keys {sorted(obj)}")
    for i, rep in enumerate(obj.get("replicas") or []):
        if not isinstance(rep, dict) or set(rep) != REPLICA_KEYS:
            out.append(f"replica[{i}] keys {sorted(rep) if isinstance(rep, dict) else type(rep).__name__}")
            continue
        for key in ("stage_id", "queue_length"):
            if type(rep[key]) is not int or rep[key] < 0:
                out.append(f"replica[{i}].{key}={rep[key]!r} is not a non-negative int")
        for key in ("last_heartbeat", "registered_at"):
            if type(rep[key]) not in (int, float):
                out.append(f"replica[{i}].{key}={rep[key]!r} is not a number")
        for key in ("input_addr", "output_addr"):
            if not isinstance(rep[key], str):
                out.append(f"replica[{i}].{key} is not a string")
    if "timestamp" in obj and type(obj["timestamp"]) not in (int, float):
        out.append("timestamp is not a number")
    return out


def _info(stage, name, status="up", queue=0, hb=1700000000.25, reg=1699999969.5, host=None):
    host = host or name
    return {
        "input_addr": f"tcp://{host}:7000",
        "output_addr": f"tcp://{host}:7001",
        "stage_id": stage,
        "status": status,
        "queue_length": queue,
        "last_heartbeat": hb,
        "registered_at": reg,
    }


def _encode_list(replicas: list[dict], timestamp: float) -> bytes:
    """Upstream publisher expression on an explicit list (no UP filter)."""
    rl = reference.ReplicaList(
        replicas=[reference.ReplicaInfo(**{**r, "status": reference.ReplicaStatus(r["status"])}) for r in replicas],
        timestamp=timestamp,
    )
    return reference.hub_reencode(rl)


def valid_samples() -> dict[str, bytes]:
    samples = {}
    for path in sorted(FIXTURES.glob("*.trace.json")):
        for digest, text in json.loads(path.read_text())["snapshots"].items():
            samples[f"fixture-{digest[:12]}"] = text.encode("utf-8")
    samples["empty"] = reference.publish([], 1700000000.0)
    samples["publisher-floats"] = reference.publish(
        [
            _info(0, "f0", queue=2**53 + 1, hb=0.1, reg=0.0),
            _info(1, "f1", queue=0, hb=1700000000.123456, reg=1e-07),
        ],
        1700000000.987654321,
    )
    samples["non-ascii-addr"] = reference.publish([_info(0, "n0", host="h\u00f4te-\u03b1")], 1700000001.5)
    samples["all-statuses"] = _encode_list(
        [_info(0, "u"), _info(0, "d", status="down"), _info(1, "e", status="error")], 1700000002.0
    )
    return samples


def invalid_samples() -> dict[str, bytes]:
    good = json.loads(_encode_list([_info(0, "a")], 1700000000.0))
    rep = good["replicas"][0]

    def with_rep(**change):
        r = {k: v for k, v in rep.items() if change.get(k, 0) is not None}
        r.update({k: v for k, v in change.items() if v is not None})
        return json.dumps({"replicas": [r], "timestamp": good["timestamp"]}).encode()

    return {
        "not-json": b"{not json",
        "missing-field": with_rep(queue_length=None),
        "extra-field": with_rep(extra=1),
        "bad-status": with_rep(status="UP"),
        "negative-queue": with_rep(queue_length=-1),
        "stage-as-string": with_rep(stage_id="0"),
        "missing-timestamp": json.dumps({"replicas": [rep]}).encode(),
        "extra-top-level": json.dumps({**good, "generation": 1}).encode(),
    }


def check_stdin(expect: Path | None) -> int:
    frame = sys.stdin.buffer.read()
    decoded = hub_decode(frame)
    if decoded is None:
        print("REJECTED: upstream hub would skip this frame")
        return 2
    problems = drift(frame)
    if problems:
        print("DRIFT: " + "; ".join(problems[:5]))
        return 3
    if expect is not None:
        original = hub_decode(expect.read_bytes())
        if original != decoded:
            print("MISMATCH: decodes to a different ReplicaList than --expect")
            return 1
    same = reference.hub_reencode(decoded) == frame
    print(f"OK: {len(decoded.replicas)} replicas; byte-identical to upstream encoding: {same}")
    return 0


def check_rust(cmd: str) -> int:
    argv = shlex.split(cmd)
    failures = 0
    identical = 0
    valid = valid_samples()
    for name, frame in valid.items():
        proc = subprocess.run(argv, input=frame, capture_output=True, timeout=120)
        expected = hub_decode(frame)
        if proc.returncode != 0:
            failures += 1
            print(f"FAIL {name}: codec rejected a valid frame: {proc.stderr.decode(errors='replace')[:200]}")
            continue
        got = hub_decode(proc.stdout)
        problems = drift(proc.stdout)
        if got is None or got != expected or problems:
            failures += 1
            print(f"FAIL {name}: output differs after upstream decode {problems[:3]}")
            continue
        identical += proc.stdout == frame
    invalid = invalid_samples()
    for name, frame in invalid.items():
        proc = subprocess.run(argv, input=frame, capture_output=True, timeout=120)
        if proc.returncode == 0:
            failures += 1
            print(f"FAIL {name}: codec accepted a malformed frame")
    print(f"rust codec: {len(valid)} valid ({identical} byte-identical), {len(invalid)} malformed, {failures} failures")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expect", type=Path)
    ap.add_argument("--rust-cmd")
    ap.add_argument("--write-samples", type=Path)
    args = ap.parse_args()
    if args.write_samples:
        args.write_samples.mkdir(parents=True, exist_ok=True)
        for kind, samples in (("valid", valid_samples()), ("invalid", invalid_samples())):
            for name, frame in samples.items():
                (args.write_samples / f"{kind}-{name}.json").write_bytes(frame)
        print(f"wrote samples to {args.write_samples}")
        return 0
    if args.rust_cmd:
        return check_rust(args.rust_cmd)
    return check_stdin(args.expect)


if __name__ == "__main__":
    sys.exit(main())
