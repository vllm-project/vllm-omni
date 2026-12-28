# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU lifecycle tests for OmniVoice CUDA graph forwarding."""

from __future__ import annotations

import contextlib
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm_omni.model_executor.models.omnivoice import omnivoice_generator
from vllm_omni.transformers_utils.configs.omnivoice import OmniVoiceConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeGraph:
    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


class _StubAttention(nn.Module):
    def __init__(self, config: OmniVoiceConfig, layer_idx: int) -> None:
        super().__init__()
        self.use_packed_varlen = True
        self.fa2_varlen = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_table: torch.Tensor,
        attn_metadata: object,
    ) -> torch.Tensor:
        return hidden_states


def _patch_fake_cuda_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(omnivoice_generator, "OmniVoiceAttention", _StubAttention)
    monkeypatch.setattr(omnivoice_generator, "_attention_metadata_from_cu_seqs", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: 1)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)


def _make_generator() -> omnivoice_generator.OmniVoiceGenerator:
    config = OmniVoiceConfig(
        audio_vocab_size=16,
        num_audio_codebook=2,
        enable_cuda_graph=True,
        cuda_graph_capture_sizes=[8],
        llm_config={
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 32,
            "vocab_size": 64,
            "max_position_embeddings": 256,
            "head_dim": 8,
        },
    )
    return omnivoice_generator.OmniVoiceGenerator(config, SimpleNamespace(max_num_seqs=1)).eval()


def test_dropped_generator_frees_cuda_graphs_without_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropping OmniVoiceGenerator must release captured graphs via refcounting alone."""
    _patch_fake_cuda_graph(monkeypatch)
    gen = _make_generator()
    assert gen._cuda_graph_fwd is not None

    cpu = torch.device("cpu")
    gen._cuda_graph_fwd.warmup(cpu)
    assert (1, 8) in gen._cuda_graph_fwd._graphs

    # Trigger lazy capture outside warmup buckets as well.
    lazy_ids = torch.zeros(10, 2, dtype=torch.long)
    lazy_mask = torch.ones(10, dtype=torch.bool)
    lazy_cu_seqs = torch.tensor([0, 5, 10, 10], dtype=torch.int32)
    out = gen._cuda_graph_fwd(lazy_ids, lazy_mask, lazy_cu_seqs, 1)
    assert out.shape == (2, 10, 16)
    assert (1, 128) in gen._cuda_graph_fwd._lazy_graphs

    static_graph = gen._cuda_graph_fwd._graphs[(1, 8)]["graph"]
    lazy_graph = gen._cuda_graph_fwd._lazy_graphs[(1, 128)]["graph"]
    assert static_graph.replays == 0
    assert lazy_graph.replays == 1

    gen_ref = weakref.ref(gen)
    fwd_ref = weakref.ref(gen._cuda_graph_fwd)
    static_graph_ref = weakref.ref(static_graph)
    lazy_graph_ref = weakref.ref(lazy_graph)
    del static_graph, lazy_graph

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del gen
        assert gen_ref() is None
        assert fwd_ref() is None
        assert static_graph_ref() is None
        assert lazy_graph_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_cuda_graph_wrapper_raises_reference_error_when_generator_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Holding _cuda_graph_fwd alone does not keep OmniVoiceGenerator alive."""
    _patch_fake_cuda_graph(monkeypatch)
    gen = _make_generator()
    fwd = gen._cuda_graph_fwd
    assert fwd is not None

    gen_ref = weakref.ref(gen)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del gen
        assert gen_ref() is None
    finally:
        if was_enabled:
            gc.enable()

    with pytest.raises(ReferenceError):
        _ = fwd._gen.model_dtype
