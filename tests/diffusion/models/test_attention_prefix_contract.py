# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Every diffusion ``Attention`` in a model must be built with ``prefix=``.

``Attention`` and its backend impls parse the transformer block index from
``prefix`` at construction (``layer_idx``). Without it, per-block options such
as RainFusion ``skip_layers`` and ``diffusion_kv_cache_skip_layers`` silently do
nothing on that model (the KV-cache option raises instead). This is a static
check over the model sources, so it runs on any host without building models.
"""

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

MODELS_DIR = Path(__file__).resolve().parents[3] / "vllm_omni" / "diffusion" / "models"
ATTENTION_MODULE = "vllm_omni.diffusion.attention.layer"

# (path relative to MODELS_DIR, enclosing class) -> why it carries no prefix.
EXEMPT = {
    ("wan2_2/wan2_2_s2v_transformer.py", "SimpleSelfAttention"): (
        "S2V motioner: its block indices 0-12 would alias the DiT blocks 0-12 for per-block options"
    ),
}


def _attention_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Names bound to the diffusion Attention class, and names bound to its module."""
    names, modules = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == ATTENTION_MODULE:
            names |= {alias.asname or alias.name for alias in node.names if alias.name == "Attention"}
        elif isinstance(node, ast.ImportFrom) and node.module == "vllm_omni.diffusion.attention":
            modules |= {alias.asname or alias.name for alias in node.names if alias.name == "layer"}
        elif isinstance(node, ast.Import):
            modules |= {alias.asname or alias.name for alias in node.names if alias.name == ATTENTION_MODULE}
    return names, modules


class _MissingPrefix(ast.NodeVisitor):
    def __init__(self, names: set[str], modules: set[str]) -> None:
        self.names, self.modules = names, modules
        self.owners = ["<module>"]
        self.found: list[tuple[str, int]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.owners.append(node.name)
        self.generic_visit(node)
        self.owners.pop()

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        is_attention = (isinstance(func, ast.Name) and func.id in self.names) or (
            isinstance(func, ast.Attribute)
            and func.attr == "Attention"
            and isinstance(func.value, ast.Name)
            and func.value.id in self.modules
        )
        # kw.arg is None for a **kwargs splat, which may carry the prefix.
        if is_attention and not any(kw.arg in ("prefix", None) for kw in node.keywords):
            self.found.append((self.owners[-1], node.lineno))
        self.generic_visit(node)


def _attention_calls_without_prefix() -> list[tuple[str, str, int]]:
    missing = []
    for path in sorted(MODELS_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        names, modules = _attention_names(tree)
        if not names and not modules:
            continue
        visitor = _MissingPrefix(names, modules)
        visitor.visit(tree)
        rel = path.relative_to(MODELS_DIR).as_posix()
        missing += [(rel, owner, line) for owner, line in visitor.found]
    return missing


def test_every_diffusion_attention_gets_a_prefix():
    missing = _attention_calls_without_prefix()
    unexpected = [(path, owner, line) for path, owner, line in missing if (path, owner) not in EXEMPT]
    assert not unexpected, (
        "diffusion Attention(...) built without prefix=, so its layer_idx is None and per-block "
        "options do not apply. Thread the module path down (see wan2_2_transformer.py):\n"
        + "\n".join(f"  {path}:{line} ({owner})" for path, owner, line in unexpected)
    )


def test_exemptions_are_still_needed():
    missing = {(path, owner) for path, owner, _ in _attention_calls_without_prefix()}
    stale = sorted(set(EXEMPT) - missing)
    assert not stale, f"remove stale EXEMPT entries: {stale}"
