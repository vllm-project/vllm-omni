# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU lifecycle regression tests for PersonaPlex CUDA graph and owner reference cycles."""

from __future__ import annotations

import gc
import inspect
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.personaplex import personaplex_mimi_cudagraph as mimi_cg
from vllm_omni.model_executor.models.personaplex.duplex.stage0 import PersonaPlexStage0DuplexRuntime
from vllm_omni.model_executor.models.personaplex.live.stage0 import PersonaPlexLiveStage0
from vllm_omni.model_executor.models.personaplex.personaplex_talker import (
    PersonaPlexTalkerForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _StandInGraph:
    def __init__(self) -> None:
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1


class _FakeCuda:
    CUDAGraph = _StandInGraph

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def graph_pool_handle() -> tuple[int, int]:
        return (0, 0)

    @staticmethod
    def current_stream(_device: object = None) -> None:
        return None

    @staticmethod
    def stream(_stream: object):
        return nullcontext()

    @staticmethod
    def graph(_graph: object, **_kwargs: object):
        return nullcontext()


class _FakeMimiCodec:
    def __init__(self) -> None:
        self.device = torch.device("cuda")
        self.dtype = torch.float32
        self._batch_size = 1
        self._cuda_graphs: dict[str, mimi_cg.MimiFrameGraph] = {}
        self.encode_calls = 0
        self.decode_calls = 0

    def _encode_frame_eager(self, pcm: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        return torch.zeros((pcm.shape[0], 8), dtype=torch.long)

    def _decode_frames_eager(self, codes: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        return torch.zeros((codes.shape[0], 1920 * codes.shape[-1]), dtype=torch.float32)

    def reset_streaming(self) -> None:
        pass


class _NonWeakrefableCodec:
    __slots__ = ("_encode_frame_eager",)

    def __init__(self, fn) -> None:
        self._encode_frame_eager = fn


class _NonWeakrefableModel:
    __slots__ = ("tag",)

    def __init__(self, tag: str) -> None:
        self.tag = tag


class _FakeTalker:
    _live_stage0 = PersonaPlexTalkerForConditionalGeneration._live_stage0
    _duplex_stage0_runtime = PersonaPlexTalkerForConditionalGeneration._duplex_stage0_runtime

    def __init__(self) -> None:
        self.vllm_config = SimpleNamespace(model_config=SimpleNamespace(model="/unused", duplex_max_sessions=1))
        self.config = SimpleNamespace(mimi_cuda_graphs=False)
        self._dtype = torch.float32
        self._depformer_graphs: SimpleNamespace | None = None
        self._param = torch.zeros(1)

    def parameters(self):
        yield self._param


class _StandInModel:
    def __init__(self, tag: str = "model") -> None:
        self.tag = tag


def test_mimi_frame_graphs_release_codec_and_graphs_without_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = SimpleNamespace(
        device=torch.device,
        cuda=_FakeCuda,
        zeros=torch.zeros,
        ones=torch.ones,
        long=torch.long,
        bool=torch.bool,
        no_grad=torch.no_grad,
        accelerator=SimpleNamespace(synchronize=lambda _device: None),
    )

    gc.collect()
    gc.disable()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(mimi_cg, "torch", fake_torch)
            codec = _FakeMimiCodec()
            codec._cuda_graphs = mimi_cg.capture_mimi_frame_graphs(
                codec,
                encode=True,
                decode_frame_counts=(1,),
                warmup_iters=1,
            )

        enc_graph = codec._cuda_graphs["encode"]
        dec_graph = codec._cuda_graphs["decode_f1"]

        # Signatures and live calls are preserved.
        assert list(inspect.signature(enc_graph.eager).parameters) == ["pcm", "active"]
        assert list(inspect.signature(dec_graph.eager).parameters) == ["codes", "active"]
        assert enc_graph.eager(torch.zeros(1, 1920), torch.ones(1, dtype=torch.bool)).shape == (1, 8)
        assert dec_graph.eager(torch.zeros(1, 8, 1, dtype=torch.long), torch.ones(1, dtype=torch.bool)).shape == (
            1,
            1920,
        )
        assert codec.encode_calls == 3  # 1 warmup + 1 capture + 1 live call
        assert codec.decode_calls == 3

        # Monkeypatching the instance method is still picked up lazily.
        patched_calls: list[str] = []
        with monkeypatch.context() as mp:

            def _patched_encode(pcm: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
                del active
                patched_calls.append("encode")
                return torch.ones((pcm.shape[0], 8), dtype=torch.long)

            mp.setattr(codec, "_encode_frame_eager", _patched_encode)
            out = enc_graph.eager(torch.zeros(1, 1920), torch.ones(1, dtype=torch.bool))
            assert torch.equal(out, torch.ones((1, 8), dtype=torch.long))
        assert patched_calls == ["encode"]

        detached_enc_eager = enc_graph.eager
        detached_dec_eager = dec_graph.eager
        codec_ref = weakref.ref(codec)
        enc_graph_ref = weakref.ref(enc_graph.graph)
        dec_graph_ref = weakref.ref(dec_graph.graph)

        del enc_graph, dec_graph, codec

        assert codec_ref() is None
        assert enc_graph_ref() is None
        assert dec_graph_ref() is None

        with pytest.raises(ReferenceError, match="_encode_frame_eager"):
            detached_enc_eager(torch.zeros(1, 1920), torch.ones(1, dtype=torch.bool))
        with pytest.raises(ReferenceError, match="_decode_frames_eager"):
            detached_dec_eager(torch.zeros(1, 8, 1, dtype=torch.long), torch.ones(1, dtype=torch.bool))
    finally:
        gc.enable()
        gc.collect()


def test_weak_codec_method_non_weakrefable_fallback() -> None:
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _eager(pcm: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        calls.append((tuple(pcm.shape), tuple(active.shape)))
        return torch.zeros((pcm.shape[0], 8), dtype=torch.long)

    codec = _NonWeakrefableCodec(_eager)
    wrapped = mimi_cg._weak_codec_method(codec, "_encode_frame_eager")
    assert wrapped is _eager
    out = wrapped(torch.zeros(1, 1920), torch.ones(1, dtype=torch.bool))
    assert out.shape == (1, 8)
    assert calls == [((1, 1920), (1,))]


def test_live_stage0_releases_talker_without_gc() -> None:
    gc.collect()
    gc.disable()
    try:
        talker = _FakeTalker()
        runtime = talker._live_stage0()
        assert talker._live_stage0() is runtime
        assert runtime.model is talker

        graph = _StandInGraph()
        talker._depformer_graphs = SimpleNamespace(graph=graph)

        talker_ref = weakref.ref(talker)
        runtime_ref = weakref.ref(runtime)
        graph_ref = weakref.ref(graph)

        del graph, runtime, talker

        assert talker_ref() is None
        assert runtime_ref() is None
        assert graph_ref() is None
    finally:
        gc.enable()
        gc.collect()


def test_live_stage0_standalone_dangling_reassignment_and_fallback() -> None:
    gc.collect()
    gc.disable()
    try:
        # Standalone callers remain strongly referenced by default.
        owner = _StandInModel("standalone")
        standalone = PersonaPlexLiveStage0(owner, model_path="/unused", max_sessions=1)
        owner_ref = weakref.ref(owner)
        del owner
        assert owner_ref() is not None
        assert standalone.model.tag == "standalone"

        # Opting in releases the owner immediately and makes subsequent access fail clearly.
        standalone._use_weak_owner()
        assert owner_ref() is None
        with pytest.raises(ReferenceError, match="PersonaPlexLiveStage0"):
            _ = standalone.model

        # Calling _use_weak_owner() after collection is a safe no-op.
        standalone._use_weak_owner()

        # Reassignment preserves weak-owner mode.
        replacement = _StandInModel("replacement")
        replacement_ref = weakref.ref(replacement)
        standalone.model = replacement
        assert standalone.model is replacement
        del replacement
        assert replacement_ref() is None

        # Non-weakrefable test doubles fall back cleanly (Python < 3.12 SimpleNamespace compat).
        non_weak = _NonWeakrefableModel("slots")
        non_weak_stage0 = PersonaPlexLiveStage0(non_weak, model_path="/unused", max_sessions=1)
        non_weak_stage0._use_weak_owner()
        assert non_weak_stage0.model is non_weak
    finally:
        gc.enable()
        gc.collect()


def test_duplex_stage0_runtime_releases_talker_and_graphs_without_gc() -> None:
    gc.collect()
    gc.disable()
    try:
        talker = _FakeTalker()
        runtime = talker._duplex_stage0_runtime()
        assert talker._duplex_stage0_runtime() is runtime
        assert runtime.stage_model is talker

        # Mirror the real talker -> _depformer_graphs -> runtime -> (weak) talker topology,
        # plus a codec graph held by runtime._codec.
        depformer_graph = _StandInGraph()
        codec_graph = _StandInGraph()
        runtime._codec = SimpleNamespace(_cuda_graphs={"encode": codec_graph})
        talker._depformer_graphs = SimpleNamespace(runtime=runtime, graph=depformer_graph)

        talker_ref = weakref.ref(talker)
        runtime_ref = weakref.ref(runtime)
        depformer_graph_ref = weakref.ref(depformer_graph)
        codec_graph_ref = weakref.ref(codec_graph)

        del codec_graph, depformer_graph, runtime, talker

        assert talker_ref() is None
        assert runtime_ref() is None
        assert depformer_graph_ref() is None
        assert codec_graph_ref() is None
    finally:
        gc.enable()
        gc.collect()


def test_duplex_stage0_runtime_standalone_dangling_reassignment_and_fallback() -> None:
    gc.collect()
    gc.disable()
    try:
        # Standalone callers remain strongly referenced by default.
        owner = _StandInModel("standalone")
        standalone = PersonaPlexStage0DuplexRuntime(owner, model_path="/unused", device="cpu", max_sessions=1)
        owner_ref = weakref.ref(owner)
        del owner
        assert owner_ref() is not None
        assert standalone.stage_model.tag == "standalone"

        # Opting in releases the owner immediately and raises ReferenceError when dereferenced.
        standalone._use_weak_owner()
        assert owner_ref() is None
        with pytest.raises(ReferenceError, match="PersonaPlexStage0DuplexRuntime"):
            _ = standalone.stage_model

        # Calling _use_weak_owner() after collection is a safe no-op.
        standalone._use_weak_owner()

        # Reassignment preserves weak-owner mode.
        replacement = _StandInModel("replacement")
        replacement_ref = weakref.ref(replacement)
        standalone.stage_model = replacement
        assert standalone.stage_model is replacement
        del replacement
        assert replacement_ref() is None

        # Non-weakrefable test doubles fall back cleanly (Python < 3.12 SimpleNamespace compat).
        non_weak = _NonWeakrefableModel("slots")
        non_weak_rt = PersonaPlexStage0DuplexRuntime(non_weak, model_path="/unused", device="cpu", max_sessions=1)
        non_weak_rt._use_weak_owner()
        assert non_weak_rt.stage_model is non_weak
    finally:
        gc.enable()
        gc.collect()


def test_stage0_init_signatures_unchanged() -> None:
    assert list(inspect.signature(PersonaPlexLiveStage0.__init__).parameters) == [
        "self",
        "model",
        "model_path",
        "max_sessions",
    ]
    assert list(inspect.signature(PersonaPlexStage0DuplexRuntime.__init__).parameters) == [
        "self",
        "stage_model",
        "model_path",
        "device",
        "codec",
        "codec_factory",
        "max_sessions",
        "tokenizer",
        "voice_loader",
        "codec_cuda_graphs",
    ]
