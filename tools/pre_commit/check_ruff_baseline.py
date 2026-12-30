# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check new blanket suppressions and broad exception assertions with the hook's Ruff."""

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from git_baseline import check_new_findings

_RUFF = ["ruff", "check", "--no-fix", "--select", "PGH003,PGH004,B017"]


def _findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    if not source:
        return
    output = subprocess.check_output(
        [*_RUFF, "--exit-zero", "--output-format=json", "--stdin-filename", path, "-"],
        input=source,
    )
    lines = source.split(b"\n")
    for finding in json.loads(output):
        line = finding["location"]["row"]
        yield line, lines[line - 1].strip().decode("utf-8"), f"{finding['code']} {finding['message']}"


def main(paths: list[str]) -> int:
    if not paths:
        return 0
    if os.environ.get("VLLM_OMNI_PRE_COMMIT_FULL_SCAN") == "1":
        return subprocess.call([*_RUFF, *paths])
    return check_new_findings((Path(path).as_posix() for path in paths), _findings)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
