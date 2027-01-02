# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests verifying all MiMo-Audio CUDA graph captures pause automatic GC."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen2Config

from vllm_omni.model_executor.models.mimo_audio import (
    cuda_graph_decoder_wrapper as decoder_graph_mod,
)
from vllm_omni.model_executor.models.mimo_audio import mimo_audio_llm as llm_mod
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DummyGraph:
    pass


def _install_cuda_fakes(monkeypatch, failure: str | None):
    """Observe the model call inside capture separately from eager warmup."""
    captures: list[tuple[object, dict[str, object], bool, bool]] = []
    body_gc: list[bool] = []
    capturing = False

    @contextmanager
    def record_capture(graph, **kwargs):
        nonlocal capturing
        captures.append((graph, dict(kwargs), gc.isenabled(), torch.is_grad_enabled()))
        if failure == "entry":
            raise RuntimeError("capture entry failed")
        capturing = True
        try:
            yield
        finally:
            capturing = False

    def on_forward() -> None:
        if capturing:
            body_gc.append(gc.isenabled())
            if failure == "body":
                raise RuntimeError("capture body failed")

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(torch.cuda, "graph", record_capture)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        current_omni_platform,
        "guarded_graph_capture",
        OmniPlatform.guarded_graph_capture,
    )
    return captures, body_gc, on_forward


@pytest.fixture
def restore_gc():
    was_enabled = gc.isenabled()
    gc.enable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


class _DummyAudioTokenizer(nn.Module):
    def __init__(self, on_forward: Callable[[], None]) -> None:
        super().__init__()
        self.on_forward = on_forward
        self.weight = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(
            num_quantizers=2,
            avg_pooler=1,
            stride_size=1,
            hop_length=4,
            vocoder_attn_window_size=(2, 2),
        )

    def decode_fixed(
        self,
        codes: torch.Tensor,
        size: int,
        *,
        vocoder_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        del codes, vocoder_attn_mask
        self.on_forward()
        return torch.zeros(1, size * self.config.hop_length)


class _DummyInputLocalTransformer(nn.Module):
    def __init__(self, hidden_size: int, on_forward: Callable[[], None]) -> None:
        super().__init__()
        self.on_forward = on_forward
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        return_dict: bool = True,
        is_causal: bool = False,
    ) -> SimpleNamespace:
        del return_dict, is_causal
        self.on_forward()
        return SimpleNamespace(last_hidden_state=self.proj(inputs_embeds))


def _bare_llm_model(on_forward: Callable[[], None]) -> llm_mod.MiMoAudioLLMForConditionalGeneration:
    model = llm_mod.MiMoAudioLLMForConditionalGeneration.__new__(llm_mod.MiMoAudioLLMForConditionalGeneration)
    nn.Module.__init__(model)
    model.group_size = 4
    model.audio_channels = 8
    model.local_config = Qwen2Config(hidden_size=4)
    model.input_local_config = Qwen2Config(hidden_size=4)
    model.hidden_states_downcast = nn.Linear(4, 4, bias=False)
    model.input_local_transformer = _DummyInputLocalTransformer(hidden_size=4, on_forward=on_forward)
    model.local_forward_cg_by_bs = {}
    model.input_local_transformer_cg_by_bs = {}
    return model


@pytest.mark.parametrize("failure", [None, "entry", "body"])
def test_decoder_wrapper_capture_pauses_gc_and_avoids_cycles(monkeypatch, restore_gc, failure: str | None) -> None:
    captures, body_gc, on_forward = _install_cuda_fakes(monkeypatch, failure)
    monkeypatch.setattr(decoder_graph_mod, "CUDAGraph", _DummyGraph)

    tokenizer = _DummyAudioTokenizer(on_forward)
    owner = SimpleNamespace(
        audio_tokenizer=tokenizer,
        cuda_graph_wrapper=decoder_graph_mod.CUDAGraphMiMoDecoderWrapper(
            tokenizer,
            capture_sizes=[4],
            code_rows=[2],
        ),
    )
    wrapper = owner.cuda_graph_wrapper
    wrapper.static_vocoder_masks[4] = torch.zeros(4, 4)

    if failure:
        with pytest.raises(RuntimeError, match=f"capture {failure} failed"):
            wrapper._capture(4, torch.device("cpu"), n_code_rows=2)
        assert wrapper.graphs == {}
        assert wrapper.static_code_inputs == {}
        assert wrapper.static_wav_outputs == {}
    else:
        wrapper._capture(4, torch.device("cpu"), n_code_rows=2)
        assert (2, 4) in wrapper.graphs

    assert gc.isenabled()
    assert len(captures) == 1
    graph, kwargs, gc_enabled, grad_enabled = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert body_gc == ([] if failure == "entry" else [False])
    assert grad_enabled is False
    assert kwargs == {"pool": None, "stream": None, "capture_error_mode": "global"}

    if not failure:
        assert wrapper.graphs[(2, 4)] is graph
        graph_ref = weakref.ref(wrapper.graphs[(2, 4)])
        captures.clear()
        del graph, captures, wrapper, tokenizer
        gc.disable()
        del owner
        assert graph_ref() is None


@pytest.mark.parametrize("failure", [None, "entry", "body"])
def test_local_decode_capture_pauses_gc_and_preserves_pool(monkeypatch, restore_gc, failure: str | None) -> None:
    captures, body_gc, on_forward = _install_cuda_fakes(monkeypatch, failure)
    shared_pool = object()
    monkeypatch.setattr(
        llm_mod.current_platform,
        "get_global_graph_pool",
        lambda: shared_pool,
        raising=False,
    )

    def local_forward(x, *, local_sampler, sampling_uniforms):
        on_forward()
        return torch.zeros(x.shape[0], 4, 8, dtype=torch.long)

    model = _bare_llm_model(on_forward)
    model.base_local_forward = local_forward
    buffer = llm_mod.MiMoLocalDecodeBuffer(model, max_batch_size=2)

    if failure:
        with pytest.raises(RuntimeError, match=f"capture {failure} failed"):
            llm_mod.MiMoLocalDecodeCudaGraph.capture(model, buffer, batch_size=1)
    else:
        captured = llm_mod.MiMoLocalDecodeCudaGraph.capture(model, buffer, batch_size=1)
        model.local_forward_cg_by_bs[1] = captured

    assert gc.isenabled()
    assert len(captures) == 1
    graph, kwargs, gc_enabled, _ = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert body_gc == ([] if failure == "entry" else [False])
    assert kwargs == {"pool": shared_pool, "stream": None, "capture_error_mode": "global"}

    if not failure:
        assert captured.cuda_graph is graph
        graph_ref = weakref.ref(captured.cuda_graph)
        captures.clear()
        del graph, captures, captured, buffer
        gc.disable()
        del model
        assert graph_ref() is None


@pytest.mark.parametrize("failure", [None, "entry", "body"])
def test_input_local_transformer_capture_pauses_gc_and_preserves_pool(
    monkeypatch, restore_gc, failure: str | None
) -> None:
    captures, body_gc, on_forward = _install_cuda_fakes(monkeypatch, failure)
    shared_pool = object()
    monkeypatch.setattr(
        llm_mod.current_platform,
        "get_global_graph_pool",
        lambda: shared_pool,
        raising=False,
    )

    model = _bare_llm_model(on_forward)
    buffer = llm_mod.MiMoInputLocalTransformerBuffer(model, max_batch_size=2)

    if failure:
        with pytest.raises(RuntimeError, match=f"capture {failure} failed"):
            llm_mod.MiMoInputLocalTransformerCudaGraph.capture(model, buffer, batch_size=1)
    else:
        captured = llm_mod.MiMoInputLocalTransformerCudaGraph.capture(model, buffer, batch_size=1)
        model.input_local_transformer_cg_by_bs[1] = captured

    assert gc.isenabled()
    assert len(captures) == 1
    graph, kwargs, gc_enabled, _ = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert body_gc == ([] if failure == "entry" else [False])
    assert kwargs == {"pool": shared_pool, "stream": None, "capture_error_mode": "global"}

    if not failure:
        assert captured.cuda_graph is graph
        graph_ref = weakref.ref(captured.cuda_graph)
        captures.clear()
        del graph, captures, captured, buffer
        gc.disable()
        del model
        assert graph_ref() is None
