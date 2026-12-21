# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for opt-in BF16 FRACTAL_NZ weight conversion in MiniMax-H3 DiT."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

_TRANSFORMER_FILE = (
    Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py"
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _load_fractal_nz_helper() -> dict[str, Any]:
    source = _TRANSFORMER_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_TRANSFORMER_FILE))
    wanted_assigns = {
        "_ACL_FORMAT_FRACTAL_NZ",
        "_FRACTAL_NZ_ENV_VAR",
        "_FRACTAL_NZ_WEIGHT_SUFFIXES",
        "_FRACTAL_NZ_EXCLUDED_SUBSTRINGS",
    }
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "convert_minimax_h3_dit_weights_to_npu_fractal_nz")
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets)
        )
    ]
    ns: dict[str, Any] = {"nn": nn, "_BF16_DTYPE": torch.bfloat16}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_TRANSFORMER_FILE), "exec"), ns)
    return ns


class _FakeParam:
    def __init__(self, ndim: int, dtype: torch.dtype, device_type: str, tag: str) -> None:
        self.ndim = ndim
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type)
        self.data = _FakeData(tag)


class _FakeData:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.was_contiguous = False

    def contiguous(self) -> _FakeData:
        self.was_contiguous = True
        return self


class _FakeModel:
    def __init__(self, params: dict[str, _FakeParam]) -> None:
        self._params = params

    def named_parameters(self):
        return list(self._params.items())


def test_converts_only_eligible_2d_bf16_npu_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_fractal_nz_helper()
    cast_calls: list[tuple[str, int, bool]] = []

    def _fake_format_cast(data: _FakeData, fmt: int) -> _FakeData:
        cast_calls.append((data.tag, fmt, data.was_contiguous))
        return data

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=_fake_format_cast))

    model = _FakeModel(
        {
            "blocks.0.attn.qkv_proj.weight": _FakeParam(2, torch.bfloat16, "npu", "qkv"),
            "blocks.0.mlp.fc1.weight": _FakeParam(2, torch.bfloat16, "npu", "fc1"),
            "blocks.0.mlp.fc2.weight": _FakeParam(2, torch.bfloat16, "npu", "fc2"),
            # Excluded cases:
            "blocks.0.attn.out_proj.weight": _FakeParam(2, torch.bfloat16, "npu", "out_proj"),
            "blocks.0.attn.o_proj.weight": _FakeParam(2, torch.bfloat16, "npu", "o_proj"),
            "blocks.1.mlp.fc1.weight": _FakeParam(2, torch.float32, "npu", "fc1_fp32"),
            "blocks.1.mlp.fc2.weight": _FakeParam(1, torch.bfloat16, "npu", "fc2_1d"),
            "blocks.2.mlp.fc1.weight": _FakeParam(2, torch.bfloat16, "cpu", "fc1_cpu"),
            "blocks.0.attn.qkv_proj.bias": _FakeParam(1, torch.bfloat16, "npu", "qkv_bias"),
        }
    )

    converted = ns["convert_minimax_h3_dit_weights_to_npu_fractal_nz"](model)
    assert converted == 3
    assert cast_calls == [("qkv", 29, True), ("fc1", 29, True), ("fc2", 29, True)]


def test_returns_zero_when_torch_npu_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_fractal_nz_helper()
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    model = _FakeModel({"blocks.0.mlp.fc1.weight": _FakeParam(2, torch.bfloat16, "npu", "fc1")})
    assert ns["convert_minimax_h3_dit_weights_to_npu_fractal_nz"](model) == 0


def test_post_load_weights_is_opt_in_only() -> None:
    source = _TRANSFORMER_FILE.read_text(encoding="utf-8")
    assert 'os.environ.get(_FRACTAL_NZ_ENV_VAR) == "1"' in source
    assert "current_omni_platform.is_npu()" in source
