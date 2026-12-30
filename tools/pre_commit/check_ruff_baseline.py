# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Report new Ruff findings for the rules selected by a pre-commit hook."""

import argparse
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

from git_baseline import check_new_findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", required=True)
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()
    if not args.paths:
        return 0
    ruff = ["ruff", "check", "--no-fix", "--select", args.select]
    if os.environ.get("VLLM_OMNI_PRE_COMMIT_FULL_SCAN") == "1":
        return subprocess.call([*ruff, *args.paths])

    def findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
        if not source:
            return
        output = subprocess.check_output(
            [*ruff, "--exit-zero", "--output-format=json", "--stdin-filename", path, "-"],
            input=source,
        )
        lines = source.split(b"\n")
        for finding in json.loads(output):
            line = finding["location"]["row"]
            yield line, lines[line - 1].strip().decode("utf-8"), f"{finding['code']} {finding['message']}"

    return check_new_findings((Path(path).as_posix() for path in args.paths), findings)


if __name__ == "__main__":
    raise SystemExit(main())
