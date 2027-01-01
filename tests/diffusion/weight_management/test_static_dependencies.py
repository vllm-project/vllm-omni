# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Static dependency, coexistence registry, and frozen allowlist checks."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from tests.diffusion.weight_management.coexistence import registry

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[3]
VLLM_OMNI_ROOT = REPO_ROOT / "vllm_omni"
DIFFUSION_ROOT = VLLM_OMNI_ROOT / "diffusion"
WM_ROOT = DIFFUSION_ROOT / "weight_management"

FROZEN_ALLOWLIST_SHA256 = {
    "OFFLOADER_IMPORT_ALLOWLIST": "48fabf8883569714a18ae7e2a5a28444d0b793dc1ab918dfb012029ea0e18684",
    "HOOK_NAME_ALLOWLIST": "f7c02fce26542bd46b821a7099e9c7da3e36fd34035806296e93b1fc90f67b90",
    "CONFIG_FIELD_ALLOWLIST": "3dd14ab8666ab0ae3006734105a3063205d84004977d3d709f5620114ada3d59",
    "QUERY_CALLER_ALLOWLIST": "9f509ecc9c355f9006be2a15facd18a40cc8db2d888e4f20b56829f122a762bc",
}

CONFIG_FIELDS = frozenset(
    {
        "enable_cpu_offload",
        "enable_layerwise_offload",
        "enable_distributed_layerwise_offload",
        "dlo_use_allgather",
        "dlo_resident_layers",
        "dlo_host_registration_limit_gib",
        "diffusion_offload_config",
        "pin_cpu_memory",
        "host_weight_runtime_mode",
        "host_weight_runtime_root",
        "weight_backend",
        "diffusion_offload",
        "diffusion_offload_policy",
        "host_registration_limit_gib",
        "max_lora_rank",
    }
)

LEGACY_OFFLOAD_QUERIES = frozenset(
    {
        "resolve_offload",
        "resolve_offload_strategy",
        "offload_enabled",
        "offload_streams_blocks",
        "should_offload_component",
        "any_selected_component_uses_allgather",
        "selected_offload_components",
        "component_uses_allgather",
        "materialize_legacy_offload_flags",
    }
)

SELECTOR_FUNCS = frozenset({"using_unified_weights", "is_unified", "process_weight_backend", "is_building_structure"})


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


WM = "vllm_omni.diffusion.weight_management"
LEGACY = "vllm_omni.diffusion.offloader"


def _imports(node: ast.Import | ast.ImportFrom, package: str) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    module = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
    return [f"{module}.{alias.name}" for alias in node.names]


def _under(module: str, root: str) -> bool:
    return module == root or module.startswith(root + ".")


def _walk(node: ast.AST, scope: str = "", *, runtime: bool = False):
    """Yield qualified scopes, including local imports and calls inside nested functions."""
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        scope = f"{scope}.{node.name}" if scope else node.name
    yield scope, node
    children = (
        node.orelse
        if runtime and isinstance(node, ast.If) and _is_type_checking_guard(node)
        else ast.iter_child_nodes(node)
    )
    for child in children:
        yield from _walk(child, scope, runtime=runtime)


def _defined_qualnames(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        scope for scope, node in _walk(tree) if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _legacy_hook_names() -> set[str]:
    names: set[str] = set()
    for path in (DIFFUSION_ROOT / "offloader").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "_HOOK_NAME"
                        and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str)
                    ):
                        names.add(node.value.value)
    return names


def _check_import_direction(path: Path) -> list[str]:
    rel = path.relative_to(WM_ROOT).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    violations: list[str] = []
    package = ".".join((WM, *path.relative_to(WM_ROOT).parent.parts))
    for scope, node in _walk(tree, runtime=True):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for mod in _imports(node, package):
            if _under(mod, "vllm_omni.host_weight_runtime"):
                violations.append(f"{rel}:{scope} imports forbidden {mod}")
            if _under(mod, LEGACY) and not (
                rel == "startup.py" and scope == "execution_offload_facts" and _under(mod, f"{LEGACY}.config")
            ):
                violations.append(f"{rel}:{scope} imports legacy offloader {mod}")
            if rel in {"errors.py", "interfaces.py"} and not (
                mod.split(".")[0] in sys.stdlib_module_names or _under(mod, "torch") or _under(mod, f"{WM}.errors")
            ):
                violations.append(f"{rel}:{scope} imports {mod} outside the shared contract")
            if rel in {"group.py", "startup.py"} and any(
                _under(mod, f"{WM}.{name}") for name in ("loader", "host", "offload")
            ):
                violations.append(f"{rel}:{scope} imports concrete implementation {mod}")
            if (
                rel == "observability.py"
                and mod.split(".")[0] not in sys.stdlib_module_names
                and not _under(mod, f"{WM}.errors")
            ):
                violations.append(f"{rel}:{scope} imports non-stdlib {mod}")
            if rel.startswith("offload/") and mod != f"{WM}.host.layout.flatten_shard_unit":
                blocked = (
                    f"{WM}.loader",
                    f"{WM}.host",
                    "vllm_omni.diffusion.cache",
                    "vllm_omni.diffusion.model_loader",
                    "vllm.model_executor.model_loader",
                    "safetensors",
                )
                if any(_under(mod, name) for name in blocked):
                    violations.append(f"{rel}:{scope} imports concrete implementation {mod}")
            if rel.startswith("loader/") and any(_under(mod, f"{WM}.{name}") for name in ("host", "offload")):
                violations.append(f"{rel}:{scope} imports concrete implementation {mod}")
            if rel.startswith("host/") and any(
                _under(mod, name) for name in (f"{WM}.loader", f"{WM}.offload", "vllm_omni.diffusion.model_loader")
            ):
                violations.append(f"{rel}:{scope} imports concrete implementation {mod}")
    return violations


def _config_field(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            key = node.args[1]
            return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args):
            return None
        key = node.args[0]
    elif isinstance(node, ast.Subscript):
        key = node.slice
    else:
        return None
    return "weight_backend" if isinstance(key, ast.Constant) and key.value == "weight_backend" else None


def _scan_model_tree(root: Path, hook_names: set[str]) -> tuple[set[str], set[str], set[str], set[str]]:
    offloader_files: set[str] = set()
    hook_files: set[str] = set()
    config_files: set[str] = set()
    backend_field_files: set[str] = set()
    for sub in ("models", "lora", "cache"):
        base = root / sub
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    package = ".".join(("vllm_omni.diffusion", *path.relative_to(root).parent.parts))
                    for mod in _imports(node, package):
                        if _under(mod, LEGACY):
                            offloader_files.add(rel)
                        if _under(mod, WM):
                            if (rel, mod.removeprefix(WM + ".")) in {
                                ("models/minimax_h3/unified_build.py", "errors.ConstructionError"),
                                ("models/minimax_h3/unified_build.py", "policy.cached_policy"),
                                ("models/minimax_h3/fasth3.py", "loader.adapters.fasth3.FastH3Header"),
                                ("models/minimax_h3/fasth3.py", "loader.adapters.fasth3.read_header"),
                                ("models/minimax_h3/vdnh3.py", "loader.adapters.vdn.VDNHeader"),
                                ("models/minimax_h3/vdnh3.py", "loader.adapters.vdn.read_header"),
                            }:
                                continue
                            assert _under(mod, f"{WM}.components"), f"{rel} imports private implementation {mod}"
                elif (field := _config_field(node)) in CONFIG_FIELDS:
                    config_files.add(rel)
                    if field == "weight_backend":
                        backend_field_files.add(rel)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in hook_names:
                    hook_files.add(rel)
    return offloader_files, hook_files, config_files, backend_field_files


def _scan_calls(root: Path) -> tuple[Counter[str], Counter[str]]:
    selectors: Counter[str] = Counter()
    callers: Counter[str] = Counter()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent).as_posix()
        source = path.read_text(encoding="utf-8")
        if not any(
            name in source for name in SELECTOR_FUNCS | LEGACY_OFFLOAD_QUERIES | {"weight_backend", "offloader"}
        ):
            continue
        tree = ast.parse(source)
        model = rel.startswith(
            ("vllm_omni/diffusion/models/", "vllm_omni/diffusion/lora/", "vllm_omni/diffusion/cache/")
        )
        internal = rel.startswith("vllm_omni/diffusion/weight_management/") or rel in (
            "vllm_omni/diffusion/model_loader/construct.py",
            "vllm_omni/diffusion/model_loader/hub_prefetch.py",
        )
        package = ".".join(path.relative_to(root.parent).parent.parts)
        aliases: dict[str, set[str]] = {}
        for imp in ast.walk(tree):
            if isinstance(imp, (ast.Import, ast.ImportFrom)):
                for alias, target in zip(imp.names, _imports(imp, package), strict=True):
                    if isinstance(imp, ast.Import) and not alias.asname:
                        target = target.split(".")[0]
                    aliases.setdefault(alias.asname or alias.name.split(".")[0], set()).add(target)
        for scope, node in _walk(tree):
            if _config_field(node) == "weight_backend":
                assert rel in {
                    "vllm_omni/diffusion/data.py",
                    "vllm_omni/diffusion/weight_management/startup.py",
                    "vllm_omni/config/stage_config.py",
                    "vllm_omni/config/omni_config.py",
                    "vllm_omni/engine/arg_utils.py",
                    "vllm_omni/entrypoints/cli/serve.py",
                } or (
                    rel == "vllm_omni/diffusion/worker/diffusion_worker.py" and scope == "DiffusionWorker.__init__"
                ), f"{rel}:{scope} reads weight_backend directly"
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if name not in SELECTOR_FUNCS | LEGACY_OFFLOAD_QUERIES and name not in aliases:
                continue
            root_name, dot, suffix = ast.unparse(node.func).partition(".")
            targets = {target + dot + suffix for target in aliases.get(root_name, {root_name})}
            names = {name} | {target.rsplit(".", 1)[-1] for target in targets}
            site = f"{rel}::{scope or '<module>'}"
            if not internal and names & SELECTOR_FUNCS:
                assert not model or names & SELECTOR_FUNCS <= {"using_unified_weights", "is_building_structure"}, site
                selectors[site] += 1
            if (
                not model
                and not rel.startswith("vllm_omni/diffusion/offloader/")
                and names & LEGACY_OFFLOAD_QUERIES
                and any(_under(target, LEGACY) for target in targets)
            ):
                callers[site] += 1
    return selectors, callers


def test_internal_import_direction():
    violations = [v for path in sorted(WM_ROOT.rglob("*.py")) for v in _check_import_direction(path)]
    assert violations == []


def test_runtime_module_graph_isolation(tmp_path):
    out = tmp_path / "loaded.json"
    code = """
import json, sys
import vllm_omni  # noqa: F401
baseline = set(sys.modules)
from vllm_omni.diffusion.weight_management import errors, group, interfaces, startup  # noqa: F401
forbidden = (
    "vllm_omni.host_weight_runtime",
    "vllm_omni.diffusion.offloader",
    "vllm_omni.diffusion.weight_management.loader",
    "vllm_omni.diffusion.weight_management.host",
    "vllm_omni.diffusion.weight_management.offload",
)
loaded = sorted(m for m in (set(sys.modules) - baseline) if any(m == p or m.startswith(p + ".") for p in forbidden))
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(loaded, fh)
"""
    res = subprocess.run([sys.executable, "-c", code, str(out)], capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stderr
    assert json.loads(out.read_text(encoding="utf-8")) == []


def test_loader_runtime_graph_uses_interfaces_without_concrete_host_or_offloader():
    code = """
import sys
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
forbidden = (
    "vllm_omni.host_weight_runtime",
    "vllm_omni.diffusion.offloader",
    "vllm_omni.diffusion.weight_management.host",
    "vllm_omni.diffusion.weight_management.offload",
)
assert not [name for name in sys.modules if any(name == p or name.startswith(p + ".") for p in forbidden)]
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "statement",
    [
        "from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl",
        "from ..offload import create_offloader",
        "from .. import host",
    ],
)
def test_loader_concrete_dependencies_are_rejected(tmp_path, monkeypatch, statement):
    monkeypatch.setitem(globals(), "WM_ROOT", tmp_path)
    path = tmp_path / "loader" / "bad.py"
    path.parent.mkdir()
    path.write_text(statement + "\n")
    assert any("concrete implementation" in item for item in _check_import_direction(path))


def test_model_lora_cache_boundaries():
    hook_names = _legacy_hook_names()
    assert hook_names == {"distributed_layerwise_offload", "layerwise_offload", "sequential_offload"}
    offloader_files, hook_files, config_files, backend_field_files = _scan_model_tree(DIFFUSION_ROOT, hook_names)

    assert offloader_files <= registry.OFFLOADER_IMPORT_ALLOWLIST, sorted(
        offloader_files - registry.OFFLOADER_IMPORT_ALLOWLIST
    )
    assert hook_files <= registry.HOOK_NAME_ALLOWLIST, sorted(hook_files - registry.HOOK_NAME_ALLOWLIST)
    assert config_files <= registry.CONFIG_FIELD_ALLOWLIST, sorted(config_files - registry.CONFIG_FIELD_ALLOWLIST)
    assert backend_field_files == set(), f"model code must not read weight_backend directly: {backend_field_files}"


def test_registered_selector_targets_exist():
    for site, limit in registry.SELECTOR_CALL_LIMITS.items():
        file_rel, qual = site.split("::", 1)
        path = REPO_ROOT / file_rel
        assert limit > 0, site
        assert path.is_file(), site
        assert qual in _defined_qualnames(path), site


def test_registered_selectors_and_legacy_queries():
    _check_calls(VLLM_OMNI_ROOT, Counter(registry.SELECTOR_CALL_LIMITS))


def _check_calls(root: Path, registered: Counter[str]) -> None:
    actual, queries = _scan_calls(root)
    assert not (actual - registered), f"unregistered selector sites: {actual - registered}"
    allowed = Counter(registry.QUERY_CALLER_ALLOWLIST)
    for site in (
        "vllm_omni/diffusion/data.py::OmniDiffusionConfig.__post_init__",
        "vllm_omni/diffusion/worker/diffusion_model_runner.py::DiffusionModelRunner.load_model",
    ):
        allowed[site] += 1
    assert not (queries - allowed), f"unregistered legacy queries: {queries - allowed}"


def test_frozen_allowlist_digests():
    for name, expected_sha in FROZEN_ALLOWLIST_SHA256.items():
        items = sorted(getattr(registry, name))
        actual_sha = hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()
        assert actual_sha == expected_sha, f"{name} changed without updating frozen digest"


def test_synthetic_violations_are_detected(tmp_path):
    fake_model = tmp_path / "models" / "bad" / "pipeline_bad.py"
    fake_model.parent.mkdir(parents=True)
    fake_model.write_text(
        "from vllm_omni.diffusion.offloader import config\n"
        "HOOK = 'layerwise_offload'\n"
        "def f(cfg):\n"
        "    return cfg.weight_backend\n",
        encoding="utf-8",
    )
    offloader_f, hook_f, cfg_f, backend_f = _scan_model_tree(tmp_path, _legacy_hook_names())
    assert "models/bad/pipeline_bad.py" in offloader_f
    assert "models/bad/pipeline_bad.py" in hook_f
    assert "models/bad/pipeline_bad.py" in cfg_f
    assert "models/bad/pipeline_bad.py" in backend_f


@pytest.mark.parametrize(
    "statement",
    [
        "import vllm_omni.diffusion.weight_management.loader",
        "from vllm_omni.diffusion.weight_management.offload import plan",
        "from vllm_omni.diffusion import model_loader",
        "from .. import loader",
        "from ..offload import plan",
        "from ... import model_loader",
    ],
)
def test_host_rejects_concrete_dependencies(tmp_path, monkeypatch, statement):
    monkeypatch.setattr(sys.modules[__name__], "WM_ROOT", tmp_path)
    path = tmp_path / "host" / "bad.py"
    path.parent.mkdir()
    path.write_text(statement + "\n", encoding="utf-8")
    assert _check_import_direction(path), statement
    path.write_text("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    " + statement + "\n", encoding="utf-8")
    assert _check_import_direction(path) == []


def test_host_runtime_module_graph_isolation(tmp_path):
    out = tmp_path / "host-loaded.json"
    code = """
import json, sys
import vllm_omni
baseline = set(sys.modules)
from vllm_omni.diffusion.weight_management import host
forbidden = (
    "vllm_omni.diffusion.weight_management.loader",
    "vllm_omni.diffusion.weight_management.offload",
    "vllm_omni.diffusion.model_loader",
)
loaded = sorted(m for m in set(sys.modules) - baseline if any(m == p or m.startswith(p + ".") for p in forbidden))
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(loaded, fh)
"""
    res = subprocess.run([sys.executable, "-c", code, str(out)], capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stderr
    assert json.loads(out.read_text(encoding="utf-8")) == []


def test_relative_import_boundaries(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "WM_ROOT", tmp_path)
    path = tmp_path / "startup.py"
    path.write_text("if TYPE_CHECKING:\n    from . import host\nelse:\n    from . import loader\n")
    assert _check_import_direction(path) == [f"startup.py: imports concrete implementation {WM}.loader"]
    model = tmp_path / "models" / "bad.py"
    model.parent.mkdir()
    model.write_text("if TYPE_CHECKING:\n    from ..weight_management import startup\n")
    with pytest.raises(AssertionError, match="private implementation"):
        _scan_model_tree(tmp_path, set())


def test_aliases_cannot_bypass_registration(tmp_path):
    root = tmp_path / "vllm_omni"
    root.mkdir()
    (root / "extra.py").write_text(
        "from .diffusion.offloader.config import offload_enabled as enabled\n"
        "from .diffusion.weight_management.startup import is_unified as selected\n"
        "def extra(config):\n    return selected(config) or enabled(config)\n"
    )
    site = Counter({"vllm_omni/extra.py::extra": 1})
    assert _scan_calls(root) == (site, site)
    (root / "extra.py").write_text(
        "from vllm_omni.diffusion import offloader as legacy\n"
        "def extra(cfg):\n    return legacy.config.any_selected_component_uses_allgather(cfg)\n"
    )
    assert _scan_calls(root) == (Counter(), site)


@pytest.mark.parametrize(
    "read",
    [
        "cfg.weight_backend",
        'getattr(cfg, "weight_backend")',
        'vars(cfg).get("weight_backend")',
        'vars(cfg)["weight_backend"]',
    ],
)
def test_selector_field_is_confined_to_worker_init(tmp_path, read):
    root = tmp_path / "vllm_omni"
    model = root / "diffusion/models/bad.py"
    model.parent.mkdir(parents=True)
    model.write_text(f"def f(cfg): return {read}\n")
    assert _scan_model_tree(root / "diffusion", set())[3] == {"models/bad.py"}
    with pytest.raises(AssertionError, match="reads weight_backend directly"):
        _scan_calls(root)
    model.unlink()
    worker = root / "diffusion/worker/diffusion_worker.py"
    worker.parent.mkdir()
    worker.write_text(f"class DiffusionWorker:\n    def __init__(self, cfg): self.value = {read}\n")
    _scan_calls(root)
    worker.write_text(f"class DiffusionWorker:\n    def load_model(self, cfg): return {read}\n")
    with pytest.raises(AssertionError, match="reads weight_backend directly"):
        _scan_calls(root)


@pytest.mark.parametrize(
    "call, error", [("is_unified", "unregistered selector"), ("offload_enabled", "unregistered legacy")]
)
def test_second_call_in_registered_function(tmp_path, call, error):
    root = tmp_path / "vllm_omni"
    path = root / "diffusion/graph.py"
    path.parent.mkdir(parents=True)
    registered = Counter({"vllm_omni/diffusion/graph.py::_refusal": 1})
    source = f"from .offloader.config import offload_enabled\ndef _refusal(cfg):\n    {call}(cfg)\n"
    path.write_text(source)
    _check_calls(root, registered)
    path.write_text(source + f"    {call}(cfg)\n")
    with pytest.raises(AssertionError, match=error):
        _check_calls(root, registered)
