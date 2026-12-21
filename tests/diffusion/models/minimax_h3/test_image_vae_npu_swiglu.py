# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for opt-in NPU SwiGLU dispatch in MiniMax-H3 Image VAE."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[4]
_VAE_FILE = _REPO_ROOT / "vllm_omni/diffusion/models/minimax_h3/image_vae.py"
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


def _load_ff_namespace() -> dict[str, Any]:
    source = _VAE_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_VAE_FILE))
    wanted_funcs = {"_try_npu_swiglu"}
    wanted_classes = {"_FeedForward"}
    wanted_assigns = {"_UNSET", "_CACHED_NPU_SWIGLU"}
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted_funcs)
        or (isinstance(node, ast.ClassDef) and node.name in wanted_classes)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets)
        )
        or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted_assigns)
    ]
    ns: dict[str, Any] = {
        "diffusion_envs": _load_diffusion_envs_proxy(),
        "torch": torch,
        "F": F,
        "nn": nn,
        "Any": Any,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_VAE_FILE), "exec"), ns)
    return ns


class _FakeNpuTensor:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._t = tensor
        self.device = SimpleNamespace(type="npu")
        self.dtype = tensor.dtype

    def chunk(self, chunks: int, dim: int = 0):
        return self._t.chunk(chunks, dim=dim)


def test_default_env_keeps_pytorch_fallback_on_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_ff_namespace()
    monkeypatch.delenv("VLLM_OMNI_NPU_IMAGE_VAE_SWIGLU", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_swiglu=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected call"))),
    )
    ns["_CACHED_NPU_SWIGLU"] = ns["_UNSET"]
    assert ns["_try_npu_swiglu"](_FakeNpuTensor(torch.randn(2, 4, 8, dtype=torch.bfloat16))) is None


class _ConstModule(nn.Module):
    def __init__(self, out: Any) -> None:
        super().__init__()
        self._out = out

    def forward(self, _x: Any) -> Any:
        return self._out


def test_feedforward_explicit_off_uses_pytorch_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_ff_namespace()
    monkeypatch.setenv("VLLM_OMNI_NPU_IMAGE_VAE_SWIGLU", "0")
    calls: list[int] = []
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_swiglu=lambda t, dim=-1: calls.append(dim) or t),
    )
    ns["_CACHED_NPU_SWIGLU"] = ns["_UNSET"]

    ff = ns["_FeedForward"](8)
    raw = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    ff.w1 = _ConstModule(_FakeNpuTensor(raw))
    ff.w2 = nn.Identity()
    out = ff(torch.zeros(2, 4, 8, dtype=torch.bfloat16))
    gate, up = raw.chunk(2, dim=-1)
    assert calls == []
    assert torch.equal(out, F.silu(gate) * up)


def test_feedforward_opt_in_dispatches_to_npu_swiglu(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_ff_namespace()
    monkeypatch.setenv("VLLM_OMNI_NPU_IMAGE_VAE_SWIGLU", "1")
    calls: list[int] = []

    def _fake_npu_swiglu(t, dim=-1):
        calls.append(dim)
        gate, up = t.chunk(2, dim=dim)
        return F.silu(gate) * up

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_swiglu=_fake_npu_swiglu))
    ns["_CACHED_NPU_SWIGLU"] = ns["_UNSET"]

    ff = ns["_FeedForward"](8)
    raw = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    ff.w1 = _ConstModule(_FakeNpuTensor(raw))
    ff.w2 = nn.Identity()
    out = ff(torch.zeros(2, 4, 8, dtype=torch.bfloat16))
    gate, up = raw.chunk(2, dim=-1)
    assert calls == [-1]
    assert torch.equal(out, F.silu(gate) * up)


def test_cpu_uses_pytorch_swiglu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_ff_namespace()
    monkeypatch.setenv("VLLM_OMNI_NPU_IMAGE_VAE_SWIGLU", "1")
    ff = ns["_FeedForward"](8)
    x = torch.randn(2, 4, 8, dtype=torch.float32)

    with torch.no_grad():
        actual = ff(x)
        gate, up = ff.w1(x).chunk(2, dim=-1)
        expected = ff.w2(F.silu(gate) * up)

    assert torch.allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_opt_in_npu_bf16_fp16_dispatches_to_npu_swiglu(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_ff_namespace()
    monkeypatch.setenv("VLLM_OMNI_NPU_IMAGE_VAE_SWIGLU", "1")
    calls: list[int] = []

    def _fake_npu_swiglu(t, dim=-1):
        calls.append(dim)
        gate, up = t.chunk(2, dim=dim)
        return F.silu(gate) * up

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_swiglu=_fake_npu_swiglu))
    ns["_CACHED_NPU_SWIGLU"] = ns["_UNSET"]

    raw = torch.randn(2, 6, 16, dtype=dtype)
    out = ns["_try_npu_swiglu"](_FakeNpuTensor(raw))
    gate, up = raw.chunk(2, dim=-1)
    assert calls == [-1]
    assert out is not None
    assert torch.equal(out, F.silu(gate) * up)


def test_opt_in_npu_fp32_and_missing_torch_npu_stay_on_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    ns = _load_ff_namespace()
    monkeypatch.setenv("VLLM_OMNI_NPU_IMAGE_VAE_SWIGLU", "true")
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_swiglu=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected call"))),
    )
    ns["_CACHED_NPU_SWIGLU"] = ns["_UNSET"]
    assert ns["_try_npu_swiglu"](SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.float32)) is None

    monkeypatch.setitem(sys.modules, "torch_npu", None)
    ns["_CACHED_NPU_SWIGLU"] = ns["_UNSET"]
    assert ns["_try_npu_swiglu"](_FakeNpuTensor(torch.randn(2, 4, 8, dtype=torch.bfloat16))) is None
