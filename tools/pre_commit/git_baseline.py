# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compare hook findings with a Git baseline or report all findings."""

import os
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path


def check_new_findings(
    paths: Iterable[str],
    findings: Callable[[str, bytes], Iterable[tuple[int, str, str]]],
) -> int:
    paths = list(paths)
    if not paths:
        return 0

    tracked: set[str] = set()
    changes: dict[str, str] = {}
    base = None
    if os.environ.get("VLLM_OMNI_PRE_COMMIT_FULL_SCAN") != "1":
        base, tracked, changes = _git_baseline()

    failed = False
    for path in paths:
        if path in tracked and path not in changes:
            continue
        old_path = changes.get(path, path)
        current = Path(path).read_bytes()
        try:
            old = Counter()
            if base is not None:
                previous = (
                    subprocess.check_output(["git", "show", f"{base}:{old_path}"]) if old_path in tracked else b""
                )
                try:
                    old = Counter((key, msg) for _, key, msg in findings(old_path, previous))
                except (SyntaxError, ValueError):
                    pass
            for line, fingerprint, message in findings(path, current):
                key = (fingerprint, message)
                if old[key]:
                    old[key] -= 1
                else:
                    print(f"{path}:{line}: {message}")
                    failed = True
        except SyntaxError as exc:
            print(f"{path}:{exc.lineno}: {exc.msg}")
            failed = True
        except ValueError as exc:
            print(f"{path}: {exc}")
            failed = True
    return int(failed)


def _git_baseline() -> tuple[str, set[str], dict[str, str]]:
    from_ref = os.environ.get("PRE_COMMIT_FROM_REF")
    to_ref = os.environ.get("PRE_COMMIT_TO_REF")
    base = (
        subprocess.check_output(["git", "merge-base", from_ref, to_ref], text=True).strip()
        if from_ref and to_ref
        else "HEAD"
    )
    tracked = set(subprocess.check_output(["git", "ls-tree", "-r", "-z", "--name-only", base]).decode().split("\0"))
    statuses = subprocess.check_output(["git", "diff", "--name-status", "-z", "-M", base]).decode().split("\0")
    fields = iter(statuses[:-1])
    changes = {}
    for status, path in zip(fields, fields, strict=True):
        destination = next(fields) if status.startswith("R") else path
        changes[destination] = path

    return base, tracked, changes
