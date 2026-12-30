# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the MiniCPM-o 5.5 vLLM 0.36.0 runtime compatibility patch."""

from __future__ import annotations

import importlib
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_5_5 import vllm_compat as compat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_install_is_noop_when_upstream_has_minicpmo5_5(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_meta_path: list[object] = []
    monkeypatch.setattr(compat, "_upstream_has_minicpmo5_5", lambda: True)
    monkeypatch.setattr(sys, "meta_path", fake_meta_path)

    assert compat.install_minicpmo5_5_vllm_patch() is False
    assert fake_meta_path == []


def test_install_is_idempotent_and_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_meta_path: list[object] = []
    monkeypatch.setattr(compat, "_upstream_has_minicpmo5_5", lambda: False)
    monkeypatch.setattr(sys, "meta_path", fake_meta_path)
    for name in (
        compat._MINICPMO_MODULE,
        compat._MINICPMV4_6_MODULE,
        compat._MINICPMV4_7_MODULE,
        compat._MINICPMO55_MODULE,
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)

    assert compat.install_minicpmo5_5_vllm_patch() is True
    assert compat.install_minicpmo5_5_vllm_patch() is True
    assert len(fake_meta_path) == 1
    assert isinstance(fake_meta_path[0], compat._MiniCPMO55VllmFinder)
    assert compat._MINICPMO55_MODULE not in sys.modules
    assert compat._MINICPMO_MODULE not in sys.modules
    assert compat._MINICPMV4_6_MODULE not in sys.modules
    assert compat._MINICPMV4_7_MODULE not in sys.modules


def test_minicpmo5_5_importable_and_registered() -> None:
    mod = importlib.import_module("vllm.model_executor.models.minicpmo5_5")
    for cls_name in (
        "MiniCPMO5_5",
        "MiniCPMO5_5ImageProcessor",
        "MiniCPMO5_5ProcessingInfo",
        "MiniCPMO5_5MultiModalProcessor",
    ):
        cls = getattr(mod, cls_name)
        assert cls.__module__ == "vllm.model_executor.models.minicpmo5_5"
        assert cls.__qualname__ == cls_name

    # Thinker imports from vllm.model_executor.models.minicpmo5_5 must succeed on vLLM 0.36.0.
    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import (
        DuplexThinker,
        MiniCPMO55OmniForConditionalGeneration,
    )

    assert issubclass(DuplexThinker, mod.MiniCPMO5_5)
    assert MiniCPMO55OmniForConditionalGeneration.get_placeholder_str(
        "audio", 0
    ) == mod.MiniCPMO5_5.get_placeholder_str("audio", 0)


def test_minicpmo_audio_mixin_and_chunk_input() -> None:
    import vllm.model_executor.models.minicpmo as minicpmo

    assert hasattr(minicpmo, "MiniCPMOAudioMixin")
    for method in (
        "init_audio_module",
        "subsequent_chunk_mask",
        "_get_feat_extract_output_lengths",
        "get_audio_hidden_states",
        "_parse_and_validate_audio_input",
        "_process_audio_input",
    ):
        assert hasattr(minicpmo.MiniCPMOAudioMixin, method)

    info: Any = object.__new__(minicpmo.MiniCPMOProcessingInfo)
    info.get_model_version = lambda: (5, 5)
    assert info.get_audio_chunk_input({}) is False
    assert info.get_audio_chunk_input({"chunk_input": True}) is True
    info.get_model_version = lambda: (2, 6)
    assert info.get_audio_chunk_input({}) is True
    assert info.get_audio_chunk_input({"chunk_input": False}) is False


def test_minicpmo_process_audios_forwards_chunk_input(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.model_executor.models.minicpmo as minicpmo
    from vllm.multimodal.parse import AudioProcessorItems

    proc: Any = object.__new__(minicpmo.MiniCPMOMultiModalProcessor)
    info: Any = object.__new__(minicpmo.MiniCPMOProcessingInfo)
    info.get_model_version = lambda: (5, 5)
    info.parse_mm_data = lambda data, validate=False: SimpleNamespace(
        get_items=lambda _mod, _cls: AudioProcessorItems([torch.zeros(16_000)])
    )
    proc.info = info

    seen_kwargs: list[dict[str, object]] = []

    def fake_call_hf(*, prompts, mm_data, mm_kwargs, out_keys):
        seen_kwargs.append(dict(mm_kwargs))
        return {
            "audio_features": [torch.zeros(80, 10)],
            "audio_feature_lens": [torch.tensor([6])],
        }

    proc._call_hf_processor_on_prompts = fake_call_hf
    out: Any = proc.process_audios({"audio": [torch.zeros(16_000)]}, {})
    assert seen_kwargs == [{"chunk_input": False}]
    assert out["audio_features"][0].shape == (80, 6)


def test_minicpmv4_6_init_selects_moe_text_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.model_executor.models.qwen3_5 as qwen3_5

    created: list[tuple[str, str]] = []

    class FakeVision:
        def __init__(self, *args, **kwargs):
            self.encoder = SimpleNamespace(layers=[1, 2])

    class FakeMerger:
        def __init__(self, *args, **kwargs):
            pass

    class FakeMoELM:
        def __init__(self, *, vllm_config, prefix=""):
            created.append(("moe", vllm_config.model_config.hf_config.model_type))
            self.make_empty_intermediate_tensors = object()

    monkeypatch.setattr(qwen3_5, "Qwen3_5MoeForCausalLM", FakeMoELM)

    dummy_mod = ModuleType("dummy_v46")
    dummy_mod.Idefics2VisionTransformer = FakeVision  # type: ignore[attr-defined]
    dummy_mod.MiniCPMV4_6ViTWindowAttentionMerger = FakeMerger  # type: ignore[attr-defined]
    dummy_mod.MiniCPMV4_6Merger = FakeMerger  # type: ignore[attr-defined]
    dummy_mod.maybe_prefix = lambda p, n: f"{p}.{n}" if p else n  # type: ignore[attr-defined]

    dense_calls: list[str] = []

    class DummyProcessor:
        pass

    class DummyV46:
        def __init__(self, *, vllm_config, prefix=""):
            dense_calls.append(vllm_config.model_config.hf_text_config.model_type)

        def _mark_tower_model(self, *args, **kwargs):
            return nullcontext()

        def _mark_language_model(self, *args, **kwargs):
            return nullcontext()

        def _drop_vision_last_layer(self) -> bool:
            return False

    dummy_mod.MiniCPMV4_6MultiModalProcessor = DummyProcessor  # type: ignore[attr-defined]
    dummy_mod.MiniCPMV4_6ForConditionalGeneration = DummyV46  # type: ignore[attr-defined]
    compat._patch_minicpmv4_6_module(dummy_mod)

    hf_config = SimpleNamespace(
        model_type="minicpmo",
        vision_config=SimpleNamespace(hidden_size=16),
        text_config=SimpleNamespace(hidden_size=32),
    )
    moe_cfg = SimpleNamespace(
        quant_config=None,
        model_config=SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text"),
            multimodal_config=SimpleNamespace(mm_encoder_tp_mode="weights"),
        ),
    )
    moe_model: Any = DummyV46(vllm_config=moe_cfg)
    assert created == [("moe", "qwen3_5_moe_text")]
    assert hf_config.model_type == "minicpmo"
    assert moe_model.language_model is not None

    dense_cfg = SimpleNamespace(
        quant_config=None,
        model_config=SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=SimpleNamespace(model_type="qwen3_5_text"),
            multimodal_config=SimpleNamespace(mm_encoder_tp_mode="weights"),
        ),
    )
    DummyV46(vllm_config=dense_cfg)
    assert dense_calls == ["qwen3_5_text"]


def test_minicpmv4_7_audio_only_mrope_and_trailing_newline_canvas() -> None:
    import vllm.model_executor.models.minicpmv4_7 as minicpmv4_7
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange

    # Audio-only prompt must return sequential positions cleanly without image bounds.
    model = minicpmv4_7.MiniCPMV4_7ForConditionalGeneration.__new__(minicpmv4_7.MiniCPMV4_7ForConditionalGeneration)
    model._uses_canvas_mrope = True
    model._canvas_special_ids = {
        "im_start_id": 20,
        "im_end_id": 21,
        "slice_start_id": 22,
        "slice_end_id": 23,
        "newline_id": 24,
    }
    audio_feature = MultiModalFeatureSpec(
        data=None,
        modality="audio",
        identifier="audio-0",
        mm_position=PlaceholderRange(offset=1, length=3),
    )
    pos, delta = model.get_mrope_input_positions([10, 0, 0, 0, 11], [audio_feature])
    assert delta == 0
    torch.testing.assert_close(pos, torch.arange(5).unsqueeze(0).expand(3, -1))

    # Trailing newline after </image> must receive a 1D text position, not a canvas boundary position.
    assert not compat._canvas_packed_swallows_trailing_newline(minicpmv4_7._compute_canvas_packed)
    input_ids = torch.tensor([[20, 0, 21, 24, 1]], dtype=torch.long)
    pos2d = torch.arange(5, dtype=torch.long).unsqueeze(0)
    cu_seqlens = torch.tensor([0, 5], dtype=torch.long)
    image_bound = torch.tensor([[1, 2]], dtype=torch.long)
    target_sizes = torch.tensor([[1, 1]], dtype=torch.long)
    pos3d = minicpmv4_7._compute_canvas_packed(
        pos2d, cu_seqlens, image_bound, target_sizes, input_ids, model._canvas_special_ids
    )
    # Token 3 is '\n' (text pos 2), token 4 is text (text pos 3).
    assert pos3d[:, 0, 3].tolist() == [2, 2, 2]
    assert pos3d[:, 0, 4].tolist() == [3, 3, 3]

    # Two video frames separated by '\n' still merge while preserving the inter-frame '\n' as 1D text.
    vid_ids = torch.tensor([[20, 0, 21, 24, 20, 0, 21, 24, 1]], dtype=torch.long)
    vid_pos2d = torch.arange(9, dtype=torch.long).unsqueeze(0)
    vid_cu = torch.tensor([0, 9], dtype=torch.long)
    vid_bounds = torch.tensor([[1, 2], [5, 6]], dtype=torch.long)
    vid_sizes = torch.tensor([[1, 1], [1, 1]], dtype=torch.long)
    vid_pos3d = minicpmv4_7._compute_canvas_packed(
        vid_pos2d, vid_cu, vid_bounds, vid_sizes, vid_ids, model._canvas_special_ids
    )
    # Inter-frame '\n' at index 3 gets 1D text position [2, 2, 2]; trailing '\n' at index 7 is followed by text at 8.
    assert vid_pos3d[:, 0, 3].tolist() == [2, 2, 2]
    assert torch.equal(vid_pos3d[:, 0, 7] + 1, vid_pos3d[:, 0, 8])


def test_canvas_probe_uses_cpu_under_meta_default_device() -> None:
    import vllm.model_executor.models.minicpmv4_7 as minicpmv4_7

    seen_device_types: list[str] = []

    def compute_fn(*args: Any) -> Any:
        seen_device_types.extend(arg.device.type for arg in args[:5])
        seen_device_types.append(torch.get_default_device().type)
        seen_device_types.append(torch.empty(0).device.type)
        return minicpmv4_7._compute_canvas_packed(*args)

    def buggy_canvas(pos2d: Any, cu_seqlens: Any, *rest: Any) -> Any:
        cu_seqlens[0].item()
        out = pos2d.unsqueeze(0).expand(3, -1, -1).clone()
        out[:, 0, 3] = out[:, 0, 4]
        return out

    class DummyProcessor:
        pass

    class DummyV47:
        def get_mrope_input_positions(self, input_tokens: list[int], mm_features: list[Any]) -> tuple[Any, int]:
            return torch.zeros((3, len(input_tokens)), dtype=torch.long), 0

    dummy_mod = ModuleType("dummy_v47")
    dummy_mod.MiniCPMV4_7MultiModalProcessor = DummyProcessor  # type: ignore[attr-defined]
    dummy_mod.MiniCPMV4_7ForConditionalGeneration = DummyV47  # type: ignore[attr-defined]
    dummy_mod._sequential_positions = minicpmv4_7._sequential_positions  # type: ignore[attr-defined]
    dummy_mod._assign_canvas_span = minicpmv4_7._assign_canvas_span  # type: ignore[attr-defined]
    dummy_mod._compute_canvas_packed = buggy_canvas  # type: ignore[attr-defined]

    with torch.device("meta"):
        assert compat._canvas_packed_swallows_trailing_newline(compute_fn) is False
        compat._patch_minicpmv4_7_module(dummy_mod)
        assert torch.get_default_device() == torch.device("meta")

    assert seen_device_types == ["cpu"] * 7
    assert getattr(dummy_mod._compute_canvas_packed, "_omni_minicpmo5_5_patched", False) is True
