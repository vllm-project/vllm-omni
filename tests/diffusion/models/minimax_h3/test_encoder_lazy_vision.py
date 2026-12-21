# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for lazy on-device loading of the MiniMax-H3 Qwen3-VL vision tower."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

_ENCODER_FILE = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/encoder.py"

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _FakeAccelerator:
    empty_cache_calls = 0

    @classmethod
    def empty_cache(cls) -> None:
        cls.empty_cache_calls += 1


class _TrackingVision(nn.Module):
    def __init__(self, _cfg: Any) -> None:
        super().__init__()
        self.config = SimpleNamespace(spatial_merge_size=2)
        self.weight = nn.Parameter(torch.ones(4, dtype=torch.float32))
        self.to_calls: list[str] = []
        self.forward_calls = 0

    def to(self, *args, **kwargs):
        if args:
            self.to_calls.append(str(args[0]))
        return super().to(*args, **kwargs)

    def forward(self, pixels: torch.Tensor, _grid: torch.Tensor):
        self.forward_calls += 1
        return torch.full((1, 4), 2.0, dtype=pixels.dtype), [torch.zeros(1, 4, dtype=pixels.dtype)]


class _TrackingTextModel(nn.Module):
    def __init__(self, *_args, **_kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, dtype=torch.float32))
        self.block_offloader = None
        self.to_calls: list[str] = []

    def to(self, *args, **kwargs):
        if args:
            self.to_calls.append(str(args[0]))
        return super().to(*args, **kwargs)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((ids.shape[0], ids.shape[1], 4), dtype=torch.bfloat16)

    def forward(self, inputs_embeds: torch.Tensor, _positions, **_kwargs):
        return (inputs_embeds[0],)


def _load_encoder_class(monkeypatch: pytest.MonkeyPatch) -> tuple[type, dict[str, Any]]:
    _FakeAccelerator.empty_cache_calls = 0
    source = _ENCODER_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_ENCODER_FILE))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Qwen3VLEncoder")
    wanted = {
        "__init__",
        "is_loaded",
        "load_to_device",
        "_ensure_vision_on_device",
        "offload_to_cpu",
        "_encode",
        "_get_placeholder_mask",
        "_aggregate_deepstack",
    }
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {m.name for m in methods} == wanted

    fake_transformers = SimpleNamespace(
        Qwen3VLConfig=SimpleNamespace(
            from_pretrained=lambda *_args, **_kwargs: SimpleNamespace(
                image_token_id=10,
                video_token_id=11,
                vision_config=SimpleNamespace(),
                text_config=SimpleNamespace(),
            )
        )
    )
    fake_ckpt_quant = SimpleNamespace(FastH3NVFP4Config=type("FastH3NVFP4Config", (), {}))
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.models.minimax_h3.checkpoint_quantization",
        fake_ckpt_quant,
    )

    class _TorchProxy:
        bfloat16 = torch.bfloat16
        float32 = torch.float32
        int32 = torch.int32
        long = torch.long
        device = torch.device
        ones_like = staticmethod(torch.ones_like)
        zeros_like = staticmethod(torch.zeros_like)
        accelerator = _FakeAccelerator

    ns: dict[str, Any] = {
        "torch": _TorchProxy,
        "nn": nn,
        "Path": Path,
        "Any": Any,
        "MiniMaxH3Qwen3VLVisionModel": _TrackingVision,
        "MiniMaxH3Qwen3VLTextModel": _TrackingTextModel,
        "MINIMAX_H3_QWEN3VL_SELECTED_LM_LAYER": 1,
        "MINIMAX_H3_QWEN3VL_HIDDEN_DIM": 4,
        "_validate_encoder_quant_config": lambda _cfg: None,
        "_is_serialized_mxfp_auto_round": lambda _cfg: False,
        "_get_rope_index": lambda ids, **_kwargs: (torch.zeros_like(ids), None),
        "logger": SimpleNamespace(info=lambda *_args, **_kwargs: None),
        "__package__": "vllm_omni.diffusion.models.minimax_h3",
    }
    wrapper = ast.ClassDef(
        name="StubEncoder",
        bases=[ast.Attribute(value=ast.Name(id="nn", ctx=ast.Load()), attr="Module", ctx=ast.Load())],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    mod = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(mod, str(_ENCODER_FILE), "exec"), ns)
    return ns["StubEncoder"], ns


def test_init_places_vision_on_cpu_even_under_outer_device_context(monkeypatch: pytest.MonkeyPatch) -> None:
    enc_cls, _ = _load_encoder_class(monkeypatch)
    with torch.device("meta"):
        enc = enc_cls(".", device=torch.device("cpu"), load_model=True)
    assert enc.vision.weight.device.type == "cpu"
    assert enc.text_model.weight.device.type == "meta"
    assert enc._vision_on_device is False


def test_text_only_encode_keeps_vision_on_cpu_and_uncalled(monkeypatch: pytest.MonkeyPatch) -> None:
    enc_cls, _ = _load_encoder_class(monkeypatch)
    enc = enc_cls(".", device=torch.device("cpu"), load_model=True)
    enc.vision.to_calls.clear()
    enc.text_model.to_calls.clear()

    enc.load_to_device()
    out = enc._encode(torch.tensor([1, 2, 3], dtype=torch.long))

    assert out.shape == (3, 4)
    assert enc.text_model.to_calls == ["cpu"]
    assert enc.vision.to_calls == []
    assert enc.vision.forward_calls == 0
    assert enc._vision_on_device is False

    enc.offload_to_cpu()
    assert enc.vision.to_calls == []
    assert _FakeAccelerator.empty_cache_calls == 1


def test_multimodal_image_and_video_encode_load_vision_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    enc_cls, _ = _load_encoder_class(monkeypatch)
    enc = enc_cls(".", device=torch.device("cpu"), load_model=True)
    enc.vision.to_calls.clear()

    enc.load_to_device()
    out_img = enc._encode(
        torch.tensor([1, 10, 3], dtype=torch.long),
        pixel_values=torch.ones(1, 4, dtype=torch.bfloat16),
        image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
    )
    assert out_img[1].tolist() == [2.0, 2.0, 2.0, 2.0]
    assert enc.vision.forward_calls == 1
    assert enc.vision.to_calls == ["cpu"]
    assert enc._vision_on_device is True

    out_vid = enc._encode(
        torch.tensor([1, 11, 3], dtype=torch.long),
        pixel_values_videos=torch.ones(1, 4, dtype=torch.bfloat16),
        video_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
    )
    assert out_vid[1].tolist() == [2.0, 2.0, 2.0, 2.0]
    assert enc.vision.forward_calls == 2
    assert enc.vision.to_calls == ["cpu"]

    enc.offload_to_cpu()
    assert enc.vision.to_calls == ["cpu", "cpu"]
    assert enc._vision_on_device is False
