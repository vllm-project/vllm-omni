# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Callable
from dataclasses import dataclass
from unittest.mock import Mock

import pytest
import torch
from transformers import LlamaConfig

from vllm_omni.model_executor.models.breeze_tts_2 import compile_utils, depth_decoder
from vllm_omni.model_executor.models.breeze_tts_2.depth_decoder import BreezeDepthDecoder
from vllm_omni.platforms.interface import OmniPlatform
from vllm_omni.platforms.npu.graph_tools import CapturedDeviceGraph, NPUExactGraphRunner

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


@dataclass(frozen=True)
class _Device:
    type: str


@dataclass
class _TensorMetadata:
    shape: torch.Size
    dtype: torch.dtype
    device: _Device


@dataclass(frozen=True)
class _Replay:
    run: Callable[[], None]

    def replay(self) -> None:
        self.run()


class _NpuGraphPool:
    graph_pool_handle = staticmethod(object)


def _new_decoder():
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        vocab_size=35,
        rope_parameters={
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "low_freq_factor": 0.001953125,
            "high_freq_factor": 0.0078125,
            "original_max_position_embeddings": 16,
        },
    )
    config.num_codebooks = 16
    config.audio_embed_size = 32
    model = BreezeDepthDecoder(config, enable_npu_greedy_graph=True).to(dtype=torch.bfloat16).eval()
    model.codebooks_head.data = model.codebooks_head.data.float()
    torch.nn.init.normal_(model.codebooks_head, std=0.1)
    return model


def test_npu_greedy_graph_gate():
    model = _new_decoder()
    npu = _Device("npu")
    hidden = _TensorMetadata(torch.Size([1, 32]), torch.bfloat16, npu)
    first = _TensorMetadata(torch.Size([1]), torch.long, npu)
    gate = model._can_use_npu_greedy_graph
    assert gate(hidden, first, 0.0, 1.0)
    assert not gate(hidden, first, 0.9, 1.0)
    assert not gate(hidden, first, 0.0, 4.0)
    hidden.dtype = torch.float32
    assert not gate(hidden, first, 0.0, 1.0)
    hidden.dtype = torch.bfloat16
    hidden.shape = torch.Size([2, 32])
    assert not gate(hidden, first, 0.0, 1.0)
    hidden.shape = torch.Size([1, 32])
    model._enable_npu_greedy_graph = False
    assert not gate(hidden, first, 0.0, 1.0)


def _emulate_platform(monkeypatch, model):
    platform = Mock(spec=OmniPlatform)
    platform.is_npu.return_value = True
    platform.synchronize.return_value = None
    platform.capture_graph.return_value = None
    platform.replay_graph.side_effect = lambda graph, eager: eager() if graph is None else graph.replay()
    monkeypatch.setattr(compile_utils, "current_omni_platform", platform)
    monkeypatch.setattr(depth_decoder, "current_omni_platform", platform)
    monkeypatch.setattr(depth_decoder, "_depth_layer_compile_options", lambda: {})
    monkeypatch.setattr(model, "_can_use_npu_greedy_graph", lambda h, f, t, g: t == 0 and g == 1 and h.shape[0] == 1)
    monkeypatch.setattr(torch, "npu", _NpuGraphPool(), raising=False)
    monkeypatch.setattr(NPUExactGraphRunner, "_eligible", lambda *args: True)


def _emulate_capture(runner, inputs, compute):
    static = tuple(x.clone() for x in inputs)
    outputs = tuple(y.clone() for y in compute(*static))

    def replay():
        for dst, value in zip(outputs, compute(*static), strict=True):
            dst.copy_(value)

    return CapturedDeviceGraph(_Replay(replay), static, outputs)


@torch.inference_mode()
def test_npu_greedy_frame_replays_without_leaking_prefix_or_rng(monkeypatch):
    torch.manual_seed(42)
    model = _new_decoder()
    _emulate_platform(monkeypatch, model)
    monkeypatch.setattr(NPUExactGraphRunner, "capture", _emulate_capture)
    generator = torch.Generator().manual_seed(43)
    rng = generator.get_state()
    config = dict(temperature=0.0, top_k=0, top_p=1.0)
    frames = [(torch.randn(1, 32, dtype=torch.bfloat16), torch.tensor([j])) for j in (2, 8, 14)]
    expected = [model.generate_frame(h, f, generator=generator, **config) for h, f in frames]
    assert not torch.equal(expected[0], expected[1])
    actual = [model.generate_frames(h, f, generators=[generator], **config) for h, f in frames]
    for a, e in zip(actual, expected, strict=True):
        assert torch.equal(a, e)
    assert torch.equal(generator.get_state(), rng)
    assert model._npu_depth_runner.stats == {"captures": 1, "failed": 0, "hits": 2}

    random_config = dict(temperature=0.9, top_k=5, top_p=1.0)
    h, f = frames[0]
    sampled = model.generate_frames(h, f, generators=[generator], **random_config)
    assert sampled.shape == actual[0].shape
    assert not torch.equal(generator.get_state(), rng)
    assert model._npu_depth_runner.stats["hits"] == 2


@torch.inference_mode()
def test_failed_capture_rejects_later_sampled_requests(monkeypatch):
    model = _new_decoder()
    _emulate_platform(monkeypatch, model)
    capture = Mock(side_effect=RuntimeError("capture error"))
    monkeypatch.setattr(NPUExactGraphRunner, "capture", capture)
    h = torch.zeros(1, 32, dtype=torch.bfloat16)
    f = torch.tensor([1])
    g = torch.Generator().manual_seed(43)
    config = dict(top_k=5, top_p=1.0, generators=[g])
    with pytest.raises(RuntimeError, match="restart the stage"):
        model.generate_frames(h, f, temperature=0.0, **config)
    with pytest.raises(RuntimeError, match="cannot continue after NPUGraph execution failure"):
        model.generate_frames(h, f, temperature=0.9, **config)
    capture.assert_called_once()
