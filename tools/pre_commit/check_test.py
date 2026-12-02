# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check new test imports and module-level process launches."""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

from check_test_marks import is_test_file
from git_baseline import check_new_findings


def _test_findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    if not is_test_file(path):
        return
    tree = ast.parse(source, filename=path)
    top_level = {getattr(stmt, "value", None) for stmt in tree.body}
    process_apis = {("subprocess", "Popen"), ("subprocess", "run"), ("os", "system")}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.rsplit(".", 1)[-1].startswith("test_"):
            if any(alias.name == "*" or alias.name.startswith(("test_", "Test")) for alias in node.names):
                yield node.lineno, ast.dump(node), "Move reusable test logic into a helper or fixture."
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            node in top_level
            and isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and (func.value.id, func.attr) in process_apis
        ):
            yield node.lineno, ast.dump(node), "Start external processes in a test or fixture, not at module import."


def main(paths: list[str]) -> int:
    normalized = (Path(path).as_posix() for path in paths)
    return check_new_findings((path for path in normalized if is_test_file(path)), _test_findings)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
