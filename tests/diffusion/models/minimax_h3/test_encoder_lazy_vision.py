# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for lazy on-device loading of the MiniMax-H3 Qwen3-VL vision tower."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

_ENCODER_FILE = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/encoder.py"

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _load_encoder_methods() -> dict[str, Any]:
    source = _ENCODER_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_ENCODER_FILE))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Qwen3VLEncoder")
    wanted = {"load_to_device", "_ensure_vision_on_device", "offload_to_cpu"}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {m.name for m in methods} == wanted

    class _FakeAccelerator:
        empty_cache_calls = 0

        @classmethod
        def empty_cache(cls) -> None:
            cls.empty_cache_calls += 1

    fake_torch = SimpleNamespace(accelerator=_FakeAccelerator)
    ns: dict[str, Any] = {"torch": fake_torch, "nn": nn}
    wrapper = ast.ClassDef(name="StubEncoder", bases=[], keywords=[], body=methods, decorator_list=[])
    mod = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(mod, str(_ENCODER_FILE), "exec"), ns)
    ns["_FakeAccelerator"] = _FakeAccelerator
    return ns


class _TrackingModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))
        self.to_calls: list[str] = []

    def to(self, *args, **kwargs):
        if args:
            self.to_calls.append(str(args[0]))
        return super().to(*args, **kwargs)


def _make_stub_encoder(ns: dict[str, Any]):
    enc = ns["StubEncoder"]()
    enc.is_loaded = True
    enc.device_target = torch.device("cpu")
    enc.vision = _TrackingModule()
    enc.text_model = _TrackingModule()
    enc.text_model.block_offloader = None
    enc._vision_on_device = False
    return enc


def test_load_to_device_skips_vision_tower() -> None:
    ns = _load_encoder_methods()
    enc = _make_stub_encoder(ns)

    enc.load_to_device()

    assert enc.text_model.to_calls == ["cpu"]
    assert enc.vision.to_calls == []
    assert enc._vision_on_device is False


def test_ensure_vision_on_device_loads_once_and_offload_resets() -> None:
    ns = _load_encoder_methods()
    enc = _make_stub_encoder(ns)

    enc._ensure_vision_on_device()
    enc._ensure_vision_on_device()
    assert enc.vision.to_calls == ["cpu"]
    assert enc._vision_on_device is True

    enc.offload_to_cpu()
    assert enc.vision.to_calls == ["cpu", "cpu"]
    assert enc.text_model.to_calls == ["cpu"]
    assert enc._vision_on_device is False
    assert ns["_FakeAccelerator"].empty_cache_calls == 1


def test_offload_to_cpu_skips_vision_when_never_loaded() -> None:
    ns = _load_encoder_methods()
    enc = _make_stub_encoder(ns)

    enc.load_to_device()
    enc.offload_to_cpu()

    assert enc.vision.to_calls == []
    assert enc.text_model.to_calls == ["cpu", "cpu"]


def test_encode_calls_ensure_vision_before_multimodal_paths() -> None:
    source = _ENCODER_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_ENCODER_FILE))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Qwen3VLEncoder")
    encode_fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_encode")
    guard_ifs = [node for node in encode_fn.body if isinstance(node, ast.If)]
    mm_branches = [
        node
        for node in guard_ifs
        if isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id in {"pixel_values", "pixel_values_videos"}
    ]
    assert len(mm_branches) == 2
    for branch in mm_branches:
        first_stmt = branch.body[0]
        assert isinstance(first_stmt, ast.Expr)
        assert isinstance(first_stmt.value, ast.Call)
        assert isinstance(first_stmt.value.func, ast.Attribute)
        assert first_stmt.value.func.attr == "_ensure_vision_on_device"
