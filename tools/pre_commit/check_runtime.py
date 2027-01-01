# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check new eager debug conversions and silent failures in runtime entry points."""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

if __package__:
    from .git_baseline import check_new_findings
else:
    from git_baseline import check_new_findings

_ENTRY_POINTS = {
    "__init__",
    "__post_init__",
    "from_config",
    "validate",
    "validate_config",
    "load_model",
    "load_weights",
    "forward",
}


def _silent_handler(node: ast.ExceptHandler) -> bool:
    if len(node.body) != 1:
        return False
    exceptions = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
    if not any(t is None or isinstance(t, ast.Name) and t.id in {"Exception", "BaseException"} for t in exceptions):
        return False
    stmt = node.body[0]
    return isinstance(stmt, (ast.Pass, ast.Continue)) or (
        isinstance(stmt, ast.Return)
        and (stmt.value is None or isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
    )


def _debug_guards(test: ast.expr) -> set[str]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return {logger for term in test.values for logger in _debug_guards(term)}
    if (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Attribute)
        and test.func.attr == "isEnabledFor"
        and len(test.args) == 1
        and ast.unparse(test.args[0]) in {"logging.DEBUG", "DEBUG"}
    ):
        return {ast.unparse(test.func.value)}
    return set()


def _eager_conversion(node: ast.AST) -> bool:
    if isinstance(node, ast.Lambda):
        return _eager_conversion(node.args)
    if isinstance(node, ast.GeneratorExp):
        return _eager_conversion(node.generators[0].iter)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"item", "cpu", "tolist"}
    ):
        return True
    return any(_eager_conversion(child) for child in ast.iter_child_nodes(node))


def _walk(node: ast.AST, function: str, guards: set[str]) -> Iterator[tuple[int, str, str]]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        function = node.name
        guards = set()
    elif isinstance(node, ast.If):
        guarded = guards | _debug_guards(node.test)
        yield from _walk(node.test, function, guards)
        for stmt in node.body:
            yield from _walk(stmt, function, guarded)
        for stmt in node.orelse:
            yield from _walk(stmt, function, guards)
        return
    elif isinstance(node, ast.ExceptHandler) and function in _ENTRY_POINTS and _silent_handler(node):
        yield (
            node.lineno,
            f"{function}:{ast.dump(node)}",
            f"Silent broad exception in {function}. Catch the expected error, log it or re-raise.",
        )
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "debug":
        logger = ast.unparse(node.func.value)
        if (
            logger.rsplit(".", 1)[-1] in {"logger", "log"}
            and logger not in guards
            and any(_eager_conversion(arg) for arg in (*node.args, *node.keywords))
        ):
            yield (
                node.lineno,
                f"{function}:{ast.dump(node)}",
                f"Guard eager debug arguments with if {logger}.isEnabledFor(logging.DEBUG):",
            )
    for child in ast.iter_child_nodes(node):
        yield from _walk(child, function, guards)


def runtime_findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    yield from _walk(ast.parse(source, filename=path), "", set())


if __name__ == "__main__":
    paths = (Path(path).as_posix() for path in sys.argv[1:])
    raise SystemExit(check_new_findings((path for path in paths if path.startswith("vllm_omni/")), runtime_findings))
