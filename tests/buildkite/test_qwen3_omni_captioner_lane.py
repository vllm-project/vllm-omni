# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Captioner thinker-only stays on nightly; Thinking and both online configs stay on Merge."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_OFFLINE = Path("tests/e2e/offline_inference/test_qwen3_omni.py")
_ONLINE = Path("tests/e2e/online_serving/test_qwen3_omni.py")
_MERGE = Path(".buildkite/cuda/test-merge.yml")
_NIGHTLY = Path(".buildkite/cuda/test-nightly.yml")
_AMD_MERGE = Path(".buildkite/amd/test-amd-merge.yml")
_AMD_NIGHTLY = Path(".buildkite/amd/test-amd-nightly.yml")


def _assignment(tree: ast.Module, name: str) -> ast.AST:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return node.value
    raise AssertionError(f"missing assignment {name}")


def _mark_attrs(value: ast.AST) -> set[str]:
    assert isinstance(value, ast.List)
    names: set[str] = set()
    for elt in value.elts:
        if isinstance(elt, ast.Attribute):
            names.add(elt.attr)
    return names


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def test_captioner_is_nightly_and_thinking_stays_on_merge() -> None:
    tree = ast.parse(_OFFLINE.read_text(encoding="utf-8"))
    assert ast.literal_eval(_assignment(tree, "_CAPTIONER")) == "Qwen/Qwen3-Omni-30B-A3B-Captioner"
    assert ast.literal_eval(_assignment(tree, "_THINKING")) == "Qwen/Qwen3-Omni-30B-A3B-Thinking"

    captioner = _mark_attrs(_assignment(tree, "_CAPTIONER_MARKS"))
    thinking = _mark_attrs(_assignment(tree, "_THINKING_MARKS"))
    assert "full_model" in captioner
    assert "advanced_model" not in captioner
    assert "advanced_model" in thinking
    assert "full_model" not in thinking

    captioner_hw = ast.unparse(_assignment(tree, "_CAPTIONER_MARKS"))
    thinking_hw = ast.unparse(_assignment(tree, "_THINKING_MARKS"))
    assert "H100" in captioner_hw and "B200" in captioner_hw
    assert "H100" in thinking_hw
    assert "B200" not in thinking_hw

    thinker = _function(tree, "test_thinker_only_model_request")
    level_marks = {decorator.attr for decorator in thinker.decorator_list if isinstance(decorator, ast.Attribute)}
    assert "advanced_model" not in level_marks
    assert "full_model" not in level_marks


def test_merge_keeps_timeout_and_both_online_servers() -> None:
    merge = _MERGE.read_text(encoding="utf-8")
    start = merge.index('label: "Omni · Qwen3-Omni Test"')
    block = merge[start : merge.index("\n      - label:", start)]
    assert "timeout_in_minutes: 25" in block
    assert "automatic_shard: true" in block
    assert (
        "pytest -s -v tests/e2e/offline_inference/test_qwen3_omni.py "
        "tests/e2e/online_serving/test_qwen3_omni.py "
        "tests/e2e/online_serving/test_qwen3_omni_thinking.py "
        "-m 'advanced_model and cuda' --run-level 'advanced_model'"
    ) in block

    online = _ONLINE.read_text(encoding="utf-8")
    assert '"--no-async-chunk"' in online
    assert '"--async-chunk"' in online


def test_nightly_lanes_collect_captioner() -> None:
    nightly = _NIGHTLY.read_text(encoding="utf-8")
    assert 'label: ":full_moon: Omni · Function Test with H100 · Single-GPU"' in nightly
    assert (
        'pytest -sv tests/e2e --run-level "full_model" -m "full_model and H100 and B200 and omni and cards_1"'
        in nightly
    )

    amd_merge = _AMD_MERGE.read_text(encoding="utf-8")
    assert "assert-pytest-collection.sh 10" in amd_merge
    assert "assert-pytest-collection.sh 11" not in amd_merge

    amd_nightly = _AMD_NIGHTLY.read_text(encoding="utf-8")
    assert "14 omni rocm-omni-full-model-additions" in amd_nightly
    assert "tests/e2e/offline_inference/test_qwen3_omni.py" in amd_nightly
