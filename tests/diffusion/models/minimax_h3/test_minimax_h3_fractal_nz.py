# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for opt-in BF16 FRACTAL_NZ weight conversion in MiniMax-H3 DiT."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[4]
_TRANSFORMER_FILE = _REPO_ROOT / "vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py"
_ENVS_FILE = _REPO_ROOT / "vllm_omni/diffusion/envs.py"

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _load_diffusion_envs_proxy() -> Any:
    source = _ENVS_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_ENVS_FILE))
    env_map_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "environment_variables"
    )
    ns: dict[str, Any] = {"os": os, "Any": Any, "Callable": Any}
    mod = ast.fix_missing_locations(ast.Module(body=[env_map_node], type_ignores=[]))
    exec(compile(mod, str(_ENVS_FILE), "exec"), ns)
    env_vars = ns["environment_variables"]

    class _EnvsProxy:
        def __getattr__(self, name: str) -> Any:
            return env_vars[name]()

    return _EnvsProxy()


def _load_fractal_nz_namespace() -> dict[str, Any]:
    source = _TRANSFORMER_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_TRANSFORMER_FILE))
    wanted_assigns = {
        "_ACL_FORMAT_FRACTAL_NZ",
        "_FRACTAL_NZ_ENV_VAR",
        "_FRACTAL_NZ_WEIGHT_SUFFIXES",
        "_FRACTAL_NZ_EXCLUDED_SUBSTRINGS",
    }
    dit_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3DiTModel")
    post_load_fn = next(
        node for node in dit_cls.body if isinstance(node, ast.FunctionDef) and node.name == "post_load_weights"
    )
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "convert_minimax_h3_dit_weights_to_npu_fractal_nz")
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets)
        )
    ]
    wrapper = ast.ClassDef(name="_StubDiT", bases=[], keywords=[], body=[post_load_fn], decorator_list=[])
    ns: dict[str, Any] = {
        "diffusion_envs": _load_diffusion_envs_proxy(),
        "nn": nn,
        "_BF16_DTYPE": torch.bfloat16,
        "_FP32_DTYPE": torch.float32,
        "MINIMAX_H3_FP32_PARAM_NAMES": frozenset(),
        "MINIMAX_H3_FP32_BUFFER_NAMES": frozenset(),
        "current_omni_platform": SimpleNamespace(is_npu=lambda: True),
        "logger": SimpleNamespace(info=lambda *_args, **_kwargs: None),
    }
    mod = ast.fix_missing_locations(ast.Module(body=[*nodes, wrapper], type_ignores=[]))
    exec(compile(mod, str(_TRANSFORMER_FILE), "exec"), ns)
    return ns


class _FakeData:
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.was_contiguous = False

    def contiguous(self) -> _FakeData:
        self.was_contiguous = True
        return self


class _FakeParam:
    def __init__(self, ndim: int, dtype: torch.dtype, device_type: str, tag: str) -> None:
        self.ndim = ndim
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type)
        self.data = _FakeData(tag)


def _make_stub_model(ns: dict[str, Any], params: dict[str, _FakeParam]):
    model = ns["_StubDiT"]()
    model.named_parameters = lambda: list(params.items())
    model.named_buffers = lambda: []
    return model


@pytest.mark.parametrize("env_value", [None, "0"])
def test_post_load_weights_default_or_explicit_off_skips_conversion(
    env_value: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns = _load_fractal_nz_namespace()
    if env_value is None:
        monkeypatch.delenv(ns["_FRACTAL_NZ_ENV_VAR"], raising=False)
    else:
        monkeypatch.setenv(ns["_FRACTAL_NZ_ENV_VAR"], env_value)
    cast_calls: list[tuple[str, int, bool]] = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_format_cast=lambda data, fmt: cast_calls.append((data.tag, fmt, data.was_contiguous)) or data
        ),
    )
    model = _make_stub_model(ns, {"blocks.0.attn.qkv_proj.weight": _FakeParam(2, torch.bfloat16, "npu", "qkv")})
    model.post_load_weights()
    assert cast_calls == []


def test_post_load_weights_opt_in_converts_eligible_npu_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_fractal_nz_namespace()
    monkeypatch.setenv(ns["_FRACTAL_NZ_ENV_VAR"], "1")
    cast_calls: list[tuple[str, int, bool]] = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_format_cast=lambda data, fmt: cast_calls.append((data.tag, fmt, data.was_contiguous)) or data
        ),
    )
    model = _make_stub_model(
        ns,
        {
            "blocks.0.attn.qkv_proj.weight": _FakeParam(2, torch.bfloat16, "npu", "qkv"),
            "blocks.0.mlp.fc1.weight": _FakeParam(2, torch.bfloat16, "npu", "fc1"),
            "blocks.0.mlp.fc2.weight": _FakeParam(2, torch.bfloat16, "npu", "fc2"),
            "blocks.0.attn.out_proj.weight": _FakeParam(2, torch.bfloat16, "npu", "out_proj"),
            "blocks.0.attn.o_proj.weight": _FakeParam(2, torch.bfloat16, "npu", "o_proj"),
            "blocks.1.mlp.fc1.weight": _FakeParam(2, torch.float32, "npu", "fc1_fp32"),
            "blocks.1.mlp.fc2.weight": _FakeParam(1, torch.bfloat16, "npu", "fc2_1d"),
            "blocks.0.attn.qkv_proj.bias": _FakeParam(1, torch.bfloat16, "npu", "qkv_bias"),
        },
    )
    model.post_load_weights()
    assert cast_calls == [("qkv", 29, True), ("fc1", 29, True), ("fc2", 29, True)]


def test_post_load_weights_opt_in_rejects_cpu_offloaded_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_fractal_nz_namespace()
    monkeypatch.setenv(ns["_FRACTAL_NZ_ENV_VAR"], "true")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=lambda data, _fmt: data))
    model = _make_stub_model(ns, {"blocks.0.mlp.fc1.weight": _FakeParam(2, torch.bfloat16, "cpu", "fc1_cpu")})
    with pytest.raises(ValueError, match="requires resident NPU DiT weights"):
        model.post_load_weights()


@pytest.mark.parametrize("fake_module", [None, SimpleNamespace()])
def test_post_load_weights_opt_in_raises_when_format_cast_unavailable(
    fake_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns = _load_fractal_nz_namespace()
    monkeypatch.setenv(ns["_FRACTAL_NZ_ENV_VAR"], "1")
    monkeypatch.setitem(sys.modules, "torch_npu", fake_module)
    model = _make_stub_model(ns, {"blocks.0.mlp.fc1.weight": _FakeParam(2, torch.bfloat16, "npu", "fc1")})
    with pytest.raises(RuntimeError, match="requires torch_npu.npu_format_cast"):
        model.post_load_weights()


def test_non_strict_returns_zero_when_torch_npu_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_fractal_nz_namespace()
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    model = _make_stub_model(ns, {"blocks.0.mlp.fc1.weight": _FakeParam(2, torch.bfloat16, "npu", "fc1")})
    assert ns["convert_minimax_h3_dit_weights_to_npu_fractal_nz"](model) == 0
