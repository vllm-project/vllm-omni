# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests verifying all MOSS-TTS CUDA graph captures pause automatic GC."""

import gc
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.moss_tts import (
    cuda_graph_streaming_decoder_wrapper as streaming_mod,
)
from vllm_omni.model_executor.models.moss_tts import (
    first_frame_special as first_frame_mod,
)
from vllm_omni.model_executor.models.moss_tts import (
    moss_codec_cudagraph as codec_graph_mod,
)
from vllm_omni.model_executor.models.moss_tts import packed_codec as packed_mod
from vllm_omni.model_executor.models.moss_tts import (
    reference_encoder_graphs as ref_enc_mod,
)
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DummyStream:
    def wait_stream(self, _stream) -> None:
        pass

    def synchronize(self) -> None:
        pass


class _DummyEvent:
    pass


class _DummyGraph:
    pass


def _install_cuda_fakes(monkeypatch, *, fail_on_capture: bool = False):
    """Stub CUDA stream/graph APIs on CPU and record guarded capture calls."""
    captures: list[tuple[object, dict[str, object], bool]] = []
    stream_instances: list[_DummyStream] = []

    def make_stream(*args, **kwargs) -> _DummyStream:
        s = _DummyStream()
        stream_instances.append(s)
        return s

    @contextmanager
    def record_capture(graph, **kwargs):
        captures.append((graph, dict(kwargs), gc.isenabled()))
        if fail_on_capture:
            raise RuntimeError("boom during capture")
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(torch.cuda, "Stream", make_stream)
    monkeypatch.setattr(torch.cuda, "Event", _DummyEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kwargs: _DummyStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", record_capture)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        current_omni_platform,
        "guarded_graph_capture",
        OmniPlatform.guarded_graph_capture,
    )
    return captures, stream_instances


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


@pytest.mark.parametrize("fail_on_capture", [False, True])
def test_streaming_decoder_capture_pauses_gc(monkeypatch, restore_gc, fail_on_capture: bool) -> None:
    captures, _ = _install_cuda_fakes(monkeypatch, fail_on_capture=fail_on_capture)
    pool = object()
    monkeypatch.setattr(streaming_mod, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(streaming_mod.current_platform, "get_global_graph_pool", lambda: pool, raising=False)

    wrapper = object.__new__(streaming_mod.CUDAGraphStreamingDecoderWrapper)
    wrapper.num_quantizers = 2
    wrapper._shared_kv = True
    wrapper.state_capacity = 4
    wrapper._pool = None
    wrapper.graphs = {}
    wrapper._reset_capture_slots = lambda _slots: None

    def decode(codes, lengths, slots, valid_rows):
        return torch.zeros(1, 1, 4), torch.ones(1, dtype=torch.long)

    if fail_on_capture:
        with pytest.raises(RuntimeError, match="boom during capture"):
            wrapper._capture_with_decode(1, 2, torch.device("cpu"), decode)
    else:
        wrapper._capture_with_decode(1, 2, torch.device("cpu"), decode)
        assert (1, 2) in wrapper.graphs

    assert gc.isenabled()
    assert len(captures) == 1
    graph, kwargs, gc_enabled = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert kwargs == {"pool": pool, "stream": None, "capture_error_mode": "thread_local"}


@pytest.mark.parametrize("fail_on_capture", [False, True])
def test_first_frame_special_capture_pauses_gc(monkeypatch, restore_gc, fail_on_capture: bool) -> None:
    captures, streams = _install_cuda_fakes(monkeypatch, fail_on_capture=fail_on_capture)
    pool = object()
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: pool)

    class _DummyCodec(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def _decode_frame_tensors(self, codes, lengths):
            return (torch.zeros(codes.shape[1], 1, 4),)

    codec = _DummyCodec()
    if fail_on_capture:
        with pytest.raises(RuntimeError, match="boom during capture"):
            first_frame_mod.StatelessFirstGraphs(codec, 2, (1,), warmups=1)
    else:
        graphs = first_frame_mod.StatelessFirstGraphs(codec, 2, (1,), warmups=1)
        assert list(graphs.entries) == [1]

    assert gc.isenabled()
    assert len(captures) == 1
    graph, kwargs, gc_enabled = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert kwargs == {"pool": pool, "stream": streams[0], "capture_error_mode": "global"}


@pytest.mark.parametrize("fail_on_capture", [False, True])
def test_moss_codec_cudagraph_capture_pauses_gc(monkeypatch, restore_gc, fail_on_capture: bool) -> None:
    captures, _ = _install_cuda_fakes(monkeypatch, fail_on_capture=fail_on_capture)
    pool = object()
    monkeypatch.setattr(codec_graph_mod, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(codec_graph_mod.current_platform, "get_global_graph_pool", lambda: pool, raising=False)

    wrapper = object.__new__(codec_graph_mod.MossTTSCUDAGraphCodecWrapper)
    wrapper.num_quantizers = 2
    wrapper.graphs = {}
    wrapper.static_codes = {}
    wrapper.static_lengths = {}
    wrapper.static_audio = {}
    wrapper.model = SimpleNamespace(_decode=lambda codes, lengths: SimpleNamespace(audio=torch.zeros(1, 1, 4)))

    if fail_on_capture:
        with pytest.raises(RuntimeError, match="boom during capture"):
            wrapper._capture(4, torch.device("cpu"))
    else:
        wrapper._capture(4, torch.device("cpu"))
        assert 4 in wrapper.graphs

    assert gc.isenabled()
    assert len(captures) == 1
    graph, kwargs, gc_enabled = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert kwargs == {"pool": pool, "stream": None, "capture_error_mode": "global"}


@pytest.mark.parametrize("fail_on_capture", [False, True])
def test_packed_codec_capture_pauses_gc(monkeypatch, restore_gc, fail_on_capture: bool) -> None:
    captures, _ = _install_cuda_fakes(monkeypatch, fail_on_capture=fail_on_capture)
    pool = object()
    stream = _DummyStream()
    monkeypatch.setattr(packed_mod, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(packed_mod.buffer_utils, "_DEFAULT_MAX_CONCURRENCY", 1)
    monkeypatch.setattr(
        torch, "empty", lambda shape, dtype=None, pin_memory=False, **kw: torch.zeros(shape, dtype=dtype)
    )

    wrapper = object.__new__(packed_mod.CUDAGraphPackedDecoderWrapper)
    wrapper.num_quantizers = 2
    wrapper.max_segments = 2
    wrapper.scratch_base = 2
    wrapper.frame_sizes = [4]
    wrapper._warmups = 1
    wrapper._pool = pool
    wrapper._stream = stream
    wrapper._host = []
    wrapper.graphs = {}
    wrapper.codec = SimpleNamespace(reset_decoder_state_slots=lambda _slots: None)
    wrapper._decode = lambda codes, meta: torch.zeros(4)

    if fail_on_capture:
        with pytest.raises(RuntimeError, match="boom during capture"):
            wrapper._capture(torch.device("cpu"))
    else:
        wrapper._capture(torch.device("cpu"))
        assert 4 in wrapper.graphs

    assert gc.isenabled()
    assert len(captures) == 1
    graph, kwargs, gc_enabled = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert kwargs == {"pool": pool, "stream": stream, "capture_error_mode": "thread_local"}


def test_reference_encoder_capture_pauses_gc(monkeypatch, restore_gc) -> None:
    captures, _ = _install_cuda_fakes(monkeypatch, fail_on_capture=False)
    pool = object()
    stream = _DummyStream()

    runner = object.__new__(ref_enc_mod.MossReferenceEncoderGraphs)
    runner._batch_sizes = [1]
    runner._buckets = [8]
    runner._singleton_buckets = [8]
    runner._max_batch_samples = 16.0
    runner._channels = 2
    runner._device = torch.device("cpu")
    runner._pool = pool
    runner._graphs = {}

    def core(audio, lengths):
        return torch.zeros(2, 1, 1, dtype=torch.long), lengths

    runner._capture_all(core, stream)

    assert gc.isenabled()
    assert (1, 8) in runner._graphs
    assert len(captures) == 1
    graph, kwargs, gc_enabled = captures[0]
    assert isinstance(graph, _DummyGraph)
    assert gc_enabled is False
    assert kwargs == {"pool": pool, "stream": stream, "capture_error_mode": "global"}

    # Exception during capture is caught internally by _capture_all and still restores GC.
    fail_captures, _ = _install_cuda_fakes(monkeypatch, fail_on_capture=True)
    runner._graphs = {}
    runner._capture_all(core, stream)
    assert gc.isenabled()
    assert runner._graphs == {}
    assert len(fail_captures) == 1
    assert fail_captures[0][2] is False
