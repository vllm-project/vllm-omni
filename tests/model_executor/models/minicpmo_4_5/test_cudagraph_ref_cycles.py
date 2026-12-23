# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for MiniCPM-o 4.5 CUDA graph and owner reference cycles."""

from __future__ import annotations

import contextlib
import gc
import inspect
import sys
import types
import weakref
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from vllm_omni.model_executor.models.minicpmo_4_5 import vision_fused
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.flow_encoder_graph import (
    FlowEncoderGraphs,
    TerminalFlowGraph,
)
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_audio_graph import (
    NormalizedReferenceCudaGraph,
    S3CudaGraph,
    SpeakerCudaGraph,
)
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import (
    BatchedToken2Wav,
    _weak_encode_chunk,
    _weak_position_tables,
    _weak_ragged_body,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_engine import _ProducerRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import MiniCPMO45DuplexSampler
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import _without_owner
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import MiniCPMO45TalkerSampler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _StandinGraph:
    pass


class _WeakModel:
    _mrv2_duplex_sampler: Any
    _mrv2_sampling_infos: dict[str, Any]
    _mrv2_sampler: Any
    _minicpmo45_duplex_data_plane_helper: Any
    thinker: Any
    model: Any
    processor: Any
    tokenizer: Any
    config: Any
    runtime: Any


def _assert_freed_without_gc(factory):
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        owner, extra_refs = factory()
        owner_ref = weakref.ref(owner)
        del owner
        assert owner_ref() is None
        for ref in extra_refs:
            assert ref() is None
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()


def test_token2wav_flow_encoder_graph_releases_without_gc():
    def build():
        owner = BatchedToken2Wav.__new__(BatchedToken2Wav)
        calls: list[bool] = []

        def _encode_chunk_eager(tokens, *, last_chunk, cnn_cache, att_cache):
            calls.append(last_chunk)
            return (tokens, cnn_cache, att_cache)

        owner._encode_chunk_eager = _encode_chunk_eager
        owner._encoder_position_tables = lambda: (torch.zeros(1),)
        owner_ref = weakref.ref(owner)
        graphs = FlowEncoderGraphs(
            _weak_encode_chunk(owner_ref, last_chunk=False),
            chunk_forward=_weak_encode_chunk(owner_ref),
            held_tensors=_weak_position_tables(owner_ref),
        )
        owner._chunk_encoder_graph = graphs
        standin = _StandinGraph()
        graphs.graphs[(1, 2, 3)] = (standin, {})

        t = torch.zeros(1, 2)
        assert graphs.encode_fn(t, cnn_cache=t, att_cache=t)[0] is t
        assert graphs.forward(t, last_chunk=True, cnn_cache=t, att_cache=t)[0] is t
        assert calls == [False, True]
        assert len(graphs._held_tensors()) == 1
        with pytest.raises(TypeError, match="last_chunk"):
            graphs.forward(t, cnn_cache=t, att_cache=t)

        return owner, (weakref.ref(graphs), weakref.ref(standin))

    _assert_freed_without_gc(build)

    owner = BatchedToken2Wav.__new__(BatchedToken2Wav)
    owner_ref = weakref.ref(owner)
    encode_fn = _weak_encode_chunk(owner_ref, last_chunk=False)
    pos_fn = _weak_position_tables(owner_ref)
    ragged_fn = _weak_ragged_body(owner_ref)
    del owner
    with pytest.raises(ReferenceError, match="BatchedToken2Wav"):
        encode_fn(torch.zeros(1), cnn_cache=torch.zeros(1), att_cache=torch.zeros(1))
    with pytest.raises(ReferenceError, match="BatchedToken2Wav"):
        pos_fn()
    with pytest.raises(ReferenceError, match="BatchedToken2Wav"):
        ragged_fn()


def test_token2wav_terminal_and_whole_euler_callbacks_release_without_gc(monkeypatch):
    import vllm_omni.model_executor.models.minicpmo_4_5.code2wav.flow_encoder_graph as feg

    monkeypatch.setattr(feg, "_capture_on_side_stream", lambda dev, amp, fn: (None, None, _StandinGraph(), None))

    def build_terminal():
        owner = BatchedToken2Wav.__new__(BatchedToken2Wav)
        owner._encoder_position_tables = lambda: (torch.ones(1),)
        owner._forward_padded_flow_encoder = lambda *a, **k: None
        owner_ref = weakref.ref(owner)
        term = TerminalFlowGraph(
            owner._forward_padded_flow_encoder,
            cnn=torch.zeros(1, 2, 6),
            att=torch.zeros(2, 1, 1, 4, 2),
            split=1,
            rows=1,
            width=2,
            history=4,
            position_tables=_weak_position_tables(owner_ref),
        )
        owner._terminal_flow_graph = term
        assert len(term.position_tables()) == 1
        return owner, (weakref.ref(term), weakref.ref(term.graph))

    def build_whole_euler():
        owner = BatchedToken2Wav.__new__(BatchedToken2Wav)
        owner._ragged_body = lambda *a, **k: torch.tensor(sum(a))
        owner_ref = weakref.ref(owner)
        standin = _StandinGraph()
        wrapper = SimpleNamespace(ragged_body=_weak_ragged_body(owner_ref), graph=standin)
        owner._whole_euler_graph_wrapper = wrapper
        assert wrapper.ragged_body(2, 3).item() == 5
        return owner, (weakref.ref(standin),)

    _assert_freed_without_gc(build_terminal)
    _assert_freed_without_gc(build_whole_euler)


def test_reference_audio_graphs_release_without_gc(monkeypatch):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(multimodal_config=SimpleNamespace()),
    )

    def build_speaker():
        speaker = SimpleNamespace(device=torch.device("cpu"), model=lambda x: x + 1)
        obj = SpeakerCudaGraph(speaker, cfg)
        standin = _StandinGraph()
        obj.graph.graphs[("k",)] = standin
        assert obj.graph.forward(torch.tensor(1)).item() == 2
        return obj, (weakref.ref(obj.graph), weakref.ref(standin))

    def build_s3():
        fake_s3: Any = types.ModuleType("s3tokenizer")
        fake_v2: Any = types.ModuleType("s3tokenizer.model_v2")

        class _AudioEncoderV2:
            def parameters(self):
                return iter(())

            def __call__(self, mels, lengths):
                return mels, lengths

        fake_v2.AudioEncoderV2 = _AudioEncoderV2
        fake_s3.model_v2 = fake_v2
        monkeypatch.setitem(sys.modules, "s3tokenizer", fake_s3)
        monkeypatch.setitem(sys.modules, "s3tokenizer.model_v2", fake_v2)

        tok = SimpleNamespace(
            encoder=_AudioEncoderV2(),
            quantizer=SimpleNamespace(encode=lambda h: h),
        )
        obj = S3CudaGraph(tok, cfg)
        standin = _StandinGraph()
        obj.graph.graphs[("k",)] = standin
        packed = obj.graph.forward(torch.zeros(1, 2), torch.tensor([2]))
        assert packed.shape == (1, 3)
        return obj, (weakref.ref(obj.graph), weakref.ref(standin))

    def build_normalized():
        monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: SimpleNamespace())
        tok = SimpleNamespace(encode_tokens=lambda *a: None, graph=SimpleNamespace(vllm_config=cfg))
        spk = SimpleNamespace(encode_features=lambda *a: None, device=torch.device("cpu"))
        obj = NormalizedReferenceCudaGraph(tok, spk, 16000, 2)
        standin = _StandinGraph()
        obj.graph.graphs[("k",)] = standin
        return obj, (weakref.ref(obj.graph), weakref.ref(standin))

    _assert_freed_without_gc(build_speaker)
    _assert_freed_without_gc(build_s3)
    _assert_freed_without_gc(build_normalized)


def test_vision_graph_encoder_releases_without_gc(monkeypatch):
    captured = {}

    class _FakeManager:
        def __init__(self, cfg, dev, dtype, adapter):
            self.adapter = adapter
            self.graph = _StandinGraph()
            captured["adapter"] = adapter

        def capture(self, graph_pool=None):
            pass

    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: SimpleNamespace(wait_stream=lambda _s: None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(wait_stream=lambda _s: None))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(vision_fused.current_platform, "get_global_graph_pool", lambda: None)
    monkeypatch.setattr(vision_fused, "EncoderCudaGraphManager", _FakeManager)

    vc = SimpleNamespace(model_config=None, compilation_config=SimpleNamespace(), parallel_config=SimpleNamespace())

    def build():
        enc = vision_fused.VisionGraphEncoder(
            SimpleNamespace(forward_packed=lambda p, r: torch.zeros(1, 2, 4)),
            SimpleNamespace(forward_packed=lambda x, r: x),
            vllm_config=vc,
        )
        # Plain-function monkeypatch must remain callable through the weak wrapper;
        # scope it so monkeypatch._setattr releases ``enc`` before drop assertions.
        with monkeypatch.context() as mp:
            mp.setattr(enc, "_run", lambda pixels, runs: torch.ones(1, 2, 4))
            mgr = enc._capture((1, 1, 1), torch.zeros(1, 3, 2, 4))
            assert mgr is not None
            assert captured["adapter"].forward(torch.zeros(1, 3, 2, 4), [(1, 1, 1)]).sum().item() == 8
        gref = weakref.ref(mgr.graph)
        captured.clear()
        del mgr
        return enc, (gref,)

    _assert_freed_without_gc(build)

    enc = vision_fused.VisionGraphEncoder(
        SimpleNamespace(forward_packed=lambda p, r: torch.zeros(1, 2, 4)),
        SimpleNamespace(forward_packed=lambda x, r: x),
        vllm_config=vc,
    )
    mgr = enc._capture((1, 1, 1), torch.zeros(1, 3, 2, 4))
    assert mgr is not None
    adapter = captured.pop("adapter")
    enc_ref = weakref.ref(enc)
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del enc, mgr
        assert enc_ref() is None
        with pytest.raises(ReferenceError, match="VisionGraphEncoder"):
            adapter.forward(torch.zeros(1, 3, 2, 4), [(1, 1, 1)])
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()


def test_without_owner_breaks_self_method_cycle():
    class _Stage(nn.Module):
        def __init__(self):
            super().__init__()
            self.hook = _without_owner(self._hook, self)

        def _hook(self, value: int, *, scale: int = 1) -> int:
            return value * scale

    stage = _Stage()
    assert stage.hook(3, scale=4) == 12
    assert inspect.signature(stage.hook) == inspect.signature(stage._hook)
    hook = stage.hook
    stage_ref = weakref.ref(stage)

    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del stage
        assert stage_ref() is None
        with pytest.raises(ReferenceError):
            hook(1)
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()

    other = lambda x: x + 1  # noqa: E731
    assert _without_owner(other, _Stage()) is other


def test_duplex_sampler_releases_model_without_gc():
    def build():
        model = _WeakModel()
        sampler = MiniCPMO45DuplexSampler(object(), model)
        assert model._mrv2_duplex_sampler is sampler
        assert sampler.model is model
        return model, (weakref.ref(sampler),)

    _assert_freed_without_gc(build)

    # An external reference to the sampler must not keep the model alive.
    model = _WeakModel()
    model._mrv2_sampling_infos = {"req-1": {}}
    sampler = MiniCPMO45DuplexSampler(object(), model)
    model_ref = weakref.ref(model)
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert model_ref() is None
        with pytest.raises(ReferenceError, match="MiniCPMO45DuplexSampler"):
            _ = sampler.model
        sampler.forget_requests(["req-1"])
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()

    # Non-weakrefable test doubles (SimpleNamespace on Python < 3.12) stay usable.
    ns_model = SimpleNamespace(_mrv2_sampling_infos={"req-2": {}})
    ns_sampler = MiniCPMO45DuplexSampler(object(), ns_model)
    assert ns_sampler.model is ns_model
    ns_sampler.forget_requests(["req-2"])
    assert ns_model._mrv2_sampling_infos == {}


def test_talker_sampler_releases_talker_without_gc():
    def build():
        talker = _WeakModel()
        sampler = MiniCPMO45TalkerSampler(object(), talker)
        talker._mrv2_sampler = sampler
        assert sampler.talker is talker
        return talker, (weakref.ref(sampler),)

    _assert_freed_without_gc(build)

    talker = _WeakModel()
    sampler = MiniCPMO45TalkerSampler(object(), talker)
    talker_ref = weakref.ref(talker)
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del talker
        assert talker_ref() is None
        with pytest.raises(ReferenceError, match="MiniCPMO45TalkerSampler"):
            _ = sampler.talker
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()

    ns_talker = SimpleNamespace()
    assert MiniCPMO45TalkerSampler(object(), ns_talker).talker is ns_talker


def test_stage0_runtime_weak_owner_releases_without_gc(monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0._vision_cpu_budget",
        lambda: 0,
    )
    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_init_token_ids", lambda self: None)
    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_require_special_token_ids", lambda self: None)

    def build_stage0():
        stage = _WeakModel()
        stage.thinker = _WeakModel()
        stage.thinker.processor = None
        stage.processor = SimpleNamespace(tokenizer=None)
        stage.tokenizer = None
        stage.config = SimpleNamespace()
        helper = MiniCPMO45Stage0DuplexRuntime(stage, device="cpu")
        helper._use_weak_owner()
        stage._minicpmo45_duplex_data_plane_helper = helper
        assert helper.stage_model is stage
        assert helper.thinker is stage.thinker
        return stage, (weakref.ref(helper), weakref.ref(stage.thinker))

    def build_producer():
        stage = _WeakModel()
        stage.thinker = None
        stage.model = None
        stage.processor = SimpleNamespace(tokenizer=None)
        stage.tokenizer = None
        stage.config = SimpleNamespace()
        runtime = _ProducerRuntime(stage, device="cpu")
        stage.runtime = runtime
        assert runtime.stage_model is stage
        assert runtime.thinker is stage
        return stage, (weakref.ref(runtime),)

    _assert_freed_without_gc(build_stage0)
    _assert_freed_without_gc(build_producer)

    # Standalone default stays strong (used by test helpers that drop stage).
    temp_stage = _WeakModel()
    temp_stage.thinker = None
    temp_stage.model = None
    temp_stage.processor = SimpleNamespace(tokenizer=None)
    temp_stage.tokenizer = None
    temp_stage.config = SimpleNamespace()
    standalone = MiniCPMO45Stage0DuplexRuntime(temp_stage, device="cpu")
    temp_ref = weakref.ref(temp_stage)
    del temp_stage
    assert temp_ref() is not None
    assert standalone.stage_model is temp_ref()
