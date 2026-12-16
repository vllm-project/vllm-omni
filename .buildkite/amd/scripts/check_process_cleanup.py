# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Detect surviving CI processes without wall-clock-sensitive start timestamps."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TypedDict


class Process(TypedDict):
    """Kernel process identity plus parent and command fields for diagnostics."""

    pid: int
    ppid: int
    start_ticks: int
    comm: str


def parse_stat(text: str, pid: int) -> Process:
    """Read field 22's boot-relative start ticks after the final command ')'.

    The command field may contain spaces and parentheses, so splitting the
    whole record on whitespace would misidentify the start-time field.
    """
    prefix, separator, suffix = text.rpartition(")")
    expected_prefix = f"{pid} ("
    fields = suffix.split()
    if not separator or not prefix.startswith(expected_prefix) or len(fields) < 20:
        raise ValueError(f"Malformed stat record for PID {pid}")
    ppid, start_ticks = int(fields[1]), int(fields[19])
    if ppid < 0 or start_ticks < 0:
        raise ValueError(f"Invalid process identity for PID {pid}")
    return Process(pid=pid, ppid=ppid, start_ticks=start_ticks, comm=prefix[len(expected_prefix) :])


def snapshot(proc_root: Path) -> list[Process]:
    """Capture other processes, tolerating exits during directory traversal.

    Unreadable or malformed live records and empty snapshots fail the check.
    """
    processes = []
    own_pid = os.getpid()
    for entry in proc_root.iterdir():
        if not entry.name.isdecimal() or int(entry.name) == own_pid:
            continue
        try:
            text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
        except (FileNotFoundError, ProcessLookupError):
            continue
        processes.append(parse_stat(text, int(entry.name)))
    if not processes:
        raise ValueError("Process snapshot is empty")
    return sorted(processes, key=lambda process: process["pid"])


def load_snapshot(path: Path) -> list[Process]:
    """Load a nonempty snapshot with valid identity fields and unique PIDs."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Invalid or empty process snapshot: {path}")
    pids = set()
    for record in records:
        if (
            not isinstance(record, dict)
            or any(type(record.get(key)) is not int for key in ("pid", "ppid", "start_ticks"))
            or not isinstance(record.get("comm"), str)
            or record["pid"] <= 0
            or record["ppid"] < 0
            or record["start_ticks"] < 0
            or record["pid"] in pids
        ):
            raise ValueError(f"Malformed process snapshot: {path}")
        pids.add(record["pid"])
    return records


def check_cleanup(before: list[Process], after: list[Process]) -> int:
    """Return nonzero when new identities, including reused PIDs, survive."""
    baseline = {(process["pid"], process["start_ticks"]) for process in before}
    leaked = [process for process in after if (process["pid"], process["start_ticks"]) not in baseline]
    for process in leaked:
        print(json.dumps(process, sort_keys=True))
    if leaked:
        print("status=FAIL leaked_processes_detected=1")
        return 1
    print("status=PASS leaked_processes=0")
    return 0


def main() -> int:
    """Write a process snapshot or check two saved snapshots for CI cleanup."""
    parser = argparse.ArgumentParser(description="Snapshot and compare Linux process identities for CI cleanup")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("snapshot")
    capture.add_argument("--proc-root", type=Path, default=Path("/proc"))
    check = commands.add_parser("check")
    check.add_argument("before", type=Path)
    check.add_argument("after", type=Path)
    args = parser.parse_args()
    if args.command == "snapshot":
        json.dump(snapshot(args.proc_root), sys.stdout, indent=2)
        print()
        return 0
    return check_cleanup(load_snapshot(args.before), load_snapshot(args.after))


if __name__ == "__main__":
    raise SystemExit(main())
