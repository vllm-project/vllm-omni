# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ast
import re
import sys
from collections.abc import Iterator
from pathlib import PurePosixPath

if __package__:
    from .git_baseline import check_new_findings
else:
    from git_baseline import check_new_findings

_PROVENANCE = re.compile(
    r"^[ \t]*(?:#[ \t]*)?Vendored from (?:https?://)?[\w.-]+(?:/[\w.-]+){2,} @ [\w./-]+[ \t]*$",
    re.MULTILINE,
)


def _is_vendored(path: str) -> bool:
    source = PurePosixPath(path)
    return (
        path.startswith("vllm_omni/")
        and source.suffix == ".py"
        and (
            source.stem.endswith("_vendored")
            or any(part in {"vendor", "vendored"} or part.endswith("_vendored") for part in source.parts[:-1])
        )
    )


def _findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    if not _is_vendored(path) or not source.strip():
        return
    tree = ast.parse(source, filename=path)
    first_statement = tree.body[0].lineno if tree.body else len(source.splitlines()) + 1
    leading_comments = "\n".join(source.decode("utf-8-sig").splitlines()[: first_statement - 1])
    if not _PROVENANCE.search(leading_comments) and not _PROVENANCE.search(ast.get_docstring(tree) or ""):
        yield 1, "source-provenance", "Add a source header: Vendored from <repository>/<source-path> @ <revision>."


if __name__ == "__main__":
    paths = (path.replace("\\", "/") for path in sys.argv[1:])
    raise SystemExit(check_new_findings((path for path in paths if _is_vendored(path)), _findings))
