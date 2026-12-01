# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reject boolean expressions used to combine context managers."""

import ast
import sys
from pathlib import Path


def main(paths: list[str]) -> int:
    failed = False
    for filename in paths:
        path = Path(filename)
        tree = ast.parse(path.read_bytes(), filename=filename)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.With, ast.AsyncWith)):
                continue
            for item in node.items:
                expr = item.context_expr
                if isinstance(expr, ast.BoolOp):
                    print(
                        f"{filename}:{expr.lineno}: Boolean context manager expression. "
                        "Use comma-separated managers to enter both, or select a manager before the with statement."
                    )
                    failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
