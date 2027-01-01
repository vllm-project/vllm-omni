# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pre-commit and test helper for the reviewed environment-variable inventory."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "vllm_omni"
INVENTORY_MODULE = PACKAGE_ROOT / "config" / "environment_variable_inventory.py"
REFERENCE_PAGE = REPO_ROOT / "docs" / "configuration" / "environment_variables.md"

LEGACY_PUBLIC_OMNI_NAMES = frozenset(
    {
        "DIFFUSION_ATTENTION_BACKEND",
        "DIFFUSION_ATTENTION_QUANT",
        "DIFFUSION_CACHE_ADAPTER",
        "DIFFUSION_CACHE_BACKEND",
        "OMNI_DIFFUSION_PROMPT_EMBED_CACHE",
        "OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE",
        "OMNI_DIFFUSION_SESSION_STATE_MANAGER",
        "OMNI_DIFFUSION_SESSION_STATE_MANAGER_MAX_SESSIONS",
        "SPEAKER_MAX_UPLOADED",
        "SPEAKER_SAMPLES_DIR",
        "VLLM_VIDEO_ASYNC_CHUNK",
        "VLLM_VIDEO_AUDIO_DELTA_MODE",
    }
)


def _load_inventory_module(inventory_path: Path = INVENTORY_MODULE) -> ModuleType:
    """Load the stdlib-only inventory module without importing ``vllm_omni``."""
    module_name = "_vllm_omni_env_inventory"
    spec = importlib.util.spec_from_file_location(module_name, inventory_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load inventory module from {inventory_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _module_string_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    for statement in tree.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(statement, ast.Assign):
            targets = statement.targets
            value = statement.value
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
            value = statement.value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value.value
    return constants


def _os_import_aliases(tree: ast.Module) -> tuple[set[str], set[str], set[str]]:
    os_names: set[str] = set()
    getenv_names: set[str] = set()
    environ_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for imported in node.names:
                if imported.name == "os":
                    os_names.add(imported.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for imported in node.names:
                if imported.name == "getenv":
                    getenv_names.add(imported.asname or imported.name)
                elif imported.name == "environ":
                    environ_names.add(imported.asname or imported.name)
    return os_names, getenv_names, environ_names


def _is_environ(node: ast.expr, os_names: set[str], environ_names: set[str]) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in os_names
        and node.attr == "environ"
    ) or (isinstance(node, ast.Name) and node.id in environ_names)


def _environment_key_expressions(
    node: ast.AST,
    os_names: set[str],
    getenv_names: set[str],
    environ_names: set[str],
) -> list[ast.expr]:
    """Return key expressions used by one direct environment access."""
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in os_names
            and func.attr == "getenv"
        ) or (isinstance(func, ast.Name) and func.id in getenv_names):
            return [node.args[0]]
        if (
            isinstance(func, ast.Attribute)
            and _is_environ(func.value, os_names, environ_names)
            and func.attr in {"get", "pop", "setdefault"}
        ):
            return [node.args[0]]
    elif isinstance(node, ast.Subscript) and _is_environ(node.value, os_names, environ_names):
        return [node.slice]
    elif isinstance(node, ast.Compare):
        expressions: list[ast.expr] = []
        left_values = [node.left, *node.comparators[:-1]]
        for left, operator, right in zip(left_values, node.ops, node.comparators):
            if isinstance(operator, (ast.In, ast.NotIn)) and _is_environ(right, os_names, environ_names):
                expressions.append(left)
        return expressions
    return []


def _resolve_environment_name(expression: ast.expr, constants: dict[str, str]) -> str | None:
    value: str | None = None
    if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        value = expression.value
    elif isinstance(expression, ast.Name):
        value = constants.get(expression.id)
    return value or None


def _environment_wrapper_parameters(
    tree: ast.Module,
    os_names: set[str],
    getenv_names: set[str],
    environ_names: set[str],
) -> dict[str, set[tuple[str, int | None]]]:
    """Find local helpers that forward one parameter as an environment key."""
    wrappers: dict[str, set[tuple[str, int | None]]] = {}
    for function in (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
        positional = [*function.args.posonlyargs, *function.args.args]
        parameter_indexes: dict[str, int | None] = {parameter.arg: index for index, parameter in enumerate(positional)}
        parameter_indexes.update({parameter.arg: None for parameter in function.args.kwonlyargs})
        forwarded: set[tuple[str, int | None]] = set()
        for node in ast.walk(function):
            for expression in _environment_key_expressions(node, os_names, getenv_names, environ_names):
                if isinstance(expression, ast.Name) and expression.id in parameter_indexes:
                    forwarded.add((expression.id, parameter_indexes[expression.id]))
        if forwarded:
            wrappers[function.name] = forwarded
    return wrappers


def _environment_accesses(path: Path) -> set[str]:
    """Return statically resolvable names accessed through ``os``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    constants = _module_string_constants(tree)
    os_names, getenv_names, environ_names = _os_import_aliases(tree)
    wrappers = _environment_wrapper_parameters(tree, os_names, getenv_names, environ_names)
    names: set[str] = set()

    for node in ast.walk(tree):
        for expression in _environment_key_expressions(node, os_names, getenv_names, environ_names):
            if name := _resolve_environment_name(expression, constants):
                names.add(name)

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            for parameter_name, position in wrappers.get(node.func.id, set()):
                argument = node.args[position] if position is not None and position < len(node.args) else None
                if argument is None:
                    argument = next(
                        (keyword.value for keyword in node.keywords if keyword.arg == parameter_name),
                        None,
                    )
                if argument is not None and (name := _resolve_environment_name(argument, constants)):
                    names.add(name)

    return names


def check_inventory(
    paths: list[str] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Return human-readable inventory drift errors (empty when clean)."""
    package_root = repo_root / "vllm_omni"
    inventory_module = package_root / "config" / "environment_variable_inventory.py"
    reference_page = repo_root / "docs" / "configuration" / "environment_variables.md"

    mod = _load_inventory_module(inventory_module)
    inventory = mod.ENVIRONMENT_VARIABLE_INVENTORY
    category_cls = mod.EnvironmentVariableCategory

    errors: list[str] = []

    full_triggers = {
        inventory_module.resolve(),
        reference_page.resolve(),
        Path(__file__).resolve(),
    }
    resolved_args = [
        (repo_root / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve() for raw in (paths or [])
    ]
    scan_all = not resolved_args or any(arg in full_triggers for arg in resolved_args)

    if scan_all:
        targets = sorted(package_root.rglob("*.py"))
    else:
        pkg_resolved = package_root.resolve()
        targets = sorted(
            {arg for arg in resolved_args if arg.is_file() and arg.suffix == ".py" and arg.is_relative_to(pkg_resolved)}
        )

    for target in targets:
        unclassified = sorted(_environment_accesses(target) - inventory.keys())
        for name in unclassified:
            rel = target.relative_to(repo_root.resolve()).as_posix()
            errors.append(
                f"{rel}: unclassified environment variable {name!r}; "
                "classify it in vllm_omni/config/environment_variable_inventory.py"
            )

    public_non_prefixed = {
        name
        for name, item in inventory.items()
        if item.category is category_cls.PUBLIC_OMNI and not name.startswith("VLLM_OMNI_")
    }
    unexpected_public = sorted(public_non_prefixed - LEGACY_PUBLIC_OMNI_NAMES)
    for name in unexpected_public:
        errors.append(f"PUBLIC_OMNI variable {name!r} must use the VLLM_OMNI_ prefix")

    reference_text = reference_page.read_text(encoding="utf-8")
    undocumented_public = sorted(
        name for name, item in inventory.items() if item.is_public_omni and f"`{name}`" not in reference_text
    )
    for name in undocumented_public:
        errors.append(f"PUBLIC_OMNI variable {name!r} is missing from docs/configuration/environment_variables.md")

    package_source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in package_root.rglob("*.py")
        if path.resolve() != inventory_module.resolve()
    )
    transitional = {category_cls.MODEL_SPECIFIC, category_cls.BENCHMARK_TRANSITIONAL}
    stale_names = sorted(
        name for name, item in inventory.items() if item.category in transitional and name not in package_source
    )
    for name in stale_names:
        errors.append(
            f"vllm_omni/config/environment_variable_inventory.py: transitional variable {name!r} "
            "is no longer referenced under vllm_omni/"
        )

    return errors


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    errors = check_inventory(args)
    for error in errors:
        print(error)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
