# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for VAE benchmark sample validity and process placement."""

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
_BENCHMARK = Path(__file__).resolve().parents[4] / "benchmarks/diffusion/minimax_h3_vae_decode.py"


@pytest.mark.parametrize("option,value", [("--formals", "0"), ("--formals", "-1"), ("--warmups", "-1")])
def test_invalid_counts_fail_before_npu_initialization(tmp_path, option, value):
    command = [
        sys.executable,
        str(_BENCHMARK),
        "--arm",
        "invalid",
        "--model",
        str(tmp_path),
        "--inputs",
        str(tmp_path / "missing.pt"),
        "--output-dir",
        str(tmp_path / "output"),
        option,
        value,
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert "--formals must be >= 1 and --warmups must be >= 0" in result.stderr
    assert not (tmp_path / "output").exists()


def test_multinode_rank_binds_local_device(monkeypatch):
    tree = ast.parse(_BENCHMARK.read_text())
    start = next(
        i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "rank"
    )
    stop = next(
        i
        for i, node in enumerate(tree.body)
        if i > start and isinstance(node, ast.If) and ast.unparse(node.test) == "world > 1"
    )
    monkeypatch.setenv("RANK", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "16")
    torch_npu, torch = Mock(), Mock()
    torch.device.side_effect = lambda name, index: (name, index)
    namespace = {"os": os, "torch_npu": torch_npu, "torch": torch}
    exec(compile(ast.Module(tree.body[start:stop], []), str(_BENCHMARK), "exec"), namespace)
    torch_npu.npu.set_device.assert_called_once_with(0)
    assert namespace["device"] == ("npu", 0)
    assert namespace["rank"] == 8


@pytest.mark.parametrize(
    "requested,installed,counts,expected",
    [
        (False, False, None, True),
        (True, False, None, False),
        (True, True, {"deep": 0, "fallbacks": 0, "qk": 0}, False),
        (True, True, {"deep": 1, "fallbacks": 1, "qk": 0}, False),
        (True, True, {"deep": 0, "fallbacks": 0, "qk": 1}, False),
        (True, True, {"deep": 612, "fallbacks": 0, "qk": 0}, True),
    ],
)
def test_fusion_sample_requires_actual_deep_hits(requested, installed, counts, expected):
    tree = ast.parse(_BENCHMARK.read_text())
    function = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_qkv_sample_valid"), None
    )
    assert function is not None
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module([function], []), str(_BENCHMARK), "exec"), namespace)
    assert namespace["_qkv_sample_valid"](requested, installed, counts) is expected
