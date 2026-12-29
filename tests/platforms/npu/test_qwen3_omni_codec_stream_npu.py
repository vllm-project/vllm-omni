# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPU graph capture, pinned H2D staging, and real-device parity for Qwen3-Omni CodecStream."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeCode2WavConfig,
    Qwen3OmniMoeConfig,
)

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.qwen3_omni.codec_stream import _NPU_WARMUP_ITERS, CodecStream, Replay
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav
from vllm_omni.platforms import current_omni_platform


@dataclass
class _FakeDevice:
    type: str


@dataclass
class _FakeCodeOffset:
    device: _FakeDevice


@dataclass
class _FakeCodecConfig:
    num_quantizers: int


@dataclass
class _FakeCodecModel:
    code_offset: _FakeCodeOffset
    config: _FakeCodecConfig
    total_upsample: int = 1


@dataclass
class _FakeMultimodalConfig:
    skip_mm_profiling: bool = False


@dataclass
class _FakeStageModelConfig:
    hf_config: Qwen3OmniMoeCode2WavConfig | Qwen3OmniMoeConfig | None = None
    model_stage: str = "code2wav"
    multimodal_config: _FakeMultimodalConfig = field(default_factory=_FakeMultimodalConfig)
    async_chunk: bool = True
    enforce_eager: bool = False
    stage_connector_config: dict[str, dict[str, object]] = field(default_factory=dict)


@dataclass
class _FakeSchedulerConfig:
    max_num_seqs: int = 2


@dataclass
class _FakeVllmConfig:
    model_config: _FakeStageModelConfig
    scheduler_config: _FakeSchedulerConfig = field(default_factory=_FakeSchedulerConfig)

    def with_hf_config(self, *_args: object, **_kwargs: object) -> None:
        return None


@dataclass
class _FakeCode2WavHandle:
    enable_cudagraph: Mock
    release_cudagraph: Mock = field(default_factory=Mock)
    _max_decode_rows: int = 8


@dataclass
class _FakeNPUConfig:
    allow_internal_format: bool = True


@dataclass
class _FakeStreamHandle:
    warmup: Mock


class _FakeStream:
    def __init__(self, device=None):
        self.device = device
        self.waited: list[object] = []

    def wait_stream(self, other) -> None:
        self.waited.append(other)


class _FakeNPUGraph:
    def __init__(self, *, reset_error: RuntimeError | None = None):
        self.replayed = 0
        self.reset_calls = 0
        self.reset_error = reset_error

    def replay(self) -> None:
        self.replayed += 1

    def reset(self) -> None:
        self.reset_calls += 1
        if self.reset_error is not None:
            raise self.reset_error


class _FakeNPUGraphContext:
    def __init__(self, npu_mod: "_FakeNPUModule", graph: _FakeNPUGraph, *, stream, pool):
        self._npu = npu_mod
        self._graph = graph
        self._stream = stream
        self._pool = pool
        self._prev_stream: _FakeStream | None = None

    def __enter__(self) -> None:
        self._npu.graph_calls.append({"graph": self._graph, "stream": self._stream, "pool": self._pool})
        self._prev_stream = self._npu._current_stream
        if self._stream is not None:
            self._npu._current_stream = self._stream
        if self._npu.graph_enter_hook is not None:
            self._npu.graph_enter_hook(len(self._npu.graph_calls))
        self._npu.in_capture = True

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        del exc_type, exc_val, exc_tb
        self._npu.in_capture = False
        if self._npu.graph_exit_hook is not None:
            self._npu.graph_exit_hook(len(self._npu.graph_calls))
        if self._prev_stream is not None:
            self._npu._current_stream = self._prev_stream


class _FakeNPUModule:
    def __init__(self):
        self.config = _FakeNPUConfig()
        self.compile_modes: list[bool] = []
        self.device_contexts: list[object] = []
        self.empty_cache_calls = 0
        self.pool = object()
        self.default_stream = _FakeStream("npu:0")
        self._current_stream = self.default_stream
        self.created_streams: list[_FakeStream] = []
        self.created_graphs: list[_FakeNPUGraph] = []
        self.graph_calls: list[dict[str, object]] = []
        self.sync_calls = 0
        self.in_capture = False
        self.sync_hook: Callable[[int], None] | None = None
        self.graph_enter_hook: Callable[[int], None] | None = None
        self.graph_exit_hook: Callable[[int], None] | None = None

    def set_compile_mode(self, *, jit_compile: bool) -> None:
        self.compile_modes.append(jit_compile)

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1

    @contextmanager
    def device(self, dev: object):
        self.device_contexts.append(dev)
        yield

    def graph_pool_handle(self):
        return self.pool

    def Stream(self, device=None):  # noqa: N802
        stream = _FakeStream(device=device)
        self.created_streams.append(stream)
        return stream

    def current_stream(self):
        return self._current_stream

    @contextmanager
    def stream(self, target_stream):
        prev = self._current_stream
        self._current_stream = target_stream
        try:
            yield
        finally:
            self._current_stream = prev

    def synchronize(self) -> None:
        self.sync_calls += 1
        if self.sync_hook is not None:
            self.sync_hook(self.sync_calls)

    def NPUGraph(self):  # noqa: N802
        graph = _FakeNPUGraph()
        self.created_graphs.append(graph)
        return graph

    def graph(self, graph, *, stream=None, pool=None):
        return _FakeNPUGraphContext(self, graph, stream=stream, pool=pool)


@pytest.mark.core_model
@pytest.mark.cpu
def test_codec_stream_npu_warmup_captures_graphs_and_zeros_tables(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni import codec_stream
    from vllm_omni.platforms.npu.models import code2wav_graph

    fake_npu = _FakeNPUModule()
    prepare_runtime = Mock()
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(code2wav_graph, "prepare_code2wav_graph_runtime", prepare_runtime)

    real_zeros = torch.zeros
    real_arange = torch.arange
    monkeypatch.setattr(
        codec_stream.torch,
        "zeros",
        lambda *args, device=None, **kwargs: real_zeros(*args, **kwargs),
    )
    monkeypatch.setattr(
        codec_stream.torch,
        "arange",
        lambda *args, device=None, **kwargs: real_arange(*args, **kwargs),
    )

    stream = CodecStream(capacity=4, first=4, steady=5)
    decode_calls: list[tuple[bool, int, int]] = []
    history_ref: list[torch.Tensor] = []

    def fake_decode(_model, codes, slots, starts, cold):
        del slots, starts
        decode_calls.append((cold, codes.shape[0], codes.shape[-1]))
        table = stream._table("history", codes.float(), (2, 3))
        if not history_ref:
            history_ref.append(table)
        table.fill_(7.0)
        return codes.float()

    monkeypatch.setattr(stream, "decode", fake_decode)
    model = _FakeCodecModel(
        code_offset=_FakeCodeOffset(device=_FakeDevice("npu")),
        config=_FakeCodecConfig(num_quantizers=2),
    )

    stream.warmup(model, [2, 16])

    prepare_runtime.assert_called_once_with()
    assert stream.batches == [2, 1]
    assert set(stream.graphs) == {(True, 2), (True, 1), (False, 2), (False, 1)}
    assert len(fake_npu.graph_calls) == 4
    assert all(call["pool"] is fake_npu.pool for call in fake_npu.graph_calls)
    assert all(call["stream"] is fake_npu.created_streams[0] for call in fake_npu.graph_calls)
    assert len(decode_calls) == 4 * (_NPU_WARMUP_ITERS + 1)
    assert fake_npu.sync_calls == 8
    assert fake_npu.empty_cache_calls == 1
    assert fake_npu.device_contexts == [model.code_offset.device]
    assert stream.tables["history"] is history_ref[0]
    assert stream.tables["history"].data_ptr() == history_ref[0].data_ptr()
    assert torch.equal(stream.tables["history"], torch.zeros_like(stream.tables["history"]))


@pytest.mark.core_model
@pytest.mark.cpu
def test_codec_stream_npu_warmup_rejects_launch_blocking(monkeypatch):
    from vllm_omni.platforms.npu.models import code2wav_graph

    fake_npu = _FakeNPUModule()
    monkeypatch.setenv("ASCEND_LAUNCH_BLOCKING", "1")
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    with pytest.raises(RuntimeError, match="ASCEND_LAUNCH_BLOCKING=1"):
        code2wav_graph.prepare_code2wav_graph_runtime()
    assert fake_npu.config.allow_internal_format is True
    assert not fake_npu.compile_modes

    stream = CodecStream(capacity=2, first=4, steady=5)
    model = _FakeCodecModel(
        code_offset=_FakeCodeOffset(device=_FakeDevice("npu")),
        config=_FakeCodecConfig(num_quantizers=2),
    )
    with pytest.raises(RuntimeError, match="ASCEND_LAUNCH_BLOCKING=1"):
        stream.warmup(model, [1])
    assert fake_npu.config.allow_internal_format is True
    assert not fake_npu.compile_modes
    assert not stream.graphs
    assert not fake_npu.graph_calls


@pytest.mark.core_model
@pytest.mark.cpu
def test_codec_stream_npu_warmup_rejects_missing_npu_apis(monkeypatch):
    from vllm_omni.platforms.npu.models import code2wav_graph

    class _IncompleteNPU:
        pass

    prepare_runtime = Mock()
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(torch, "npu", _IncompleteNPU(), raising=False)
    monkeypatch.setattr(code2wav_graph, "prepare_code2wav_graph_runtime", prepare_runtime)

    stream = CodecStream(capacity=2, first=4, steady=5)
    model = _FakeCodecModel(
        code_offset=_FakeCodeOffset(device=_FakeDevice("npu")),
        config=_FakeCodecConfig(num_quantizers=2),
    )
    with pytest.raises(RuntimeError, match="torch.npu graph and stream APIs"):
        stream.warmup(model, [1])
    prepare_runtime.assert_not_called()
    assert not stream.graphs


@pytest.mark.core_model
@pytest.mark.cpu
def test_codec_stream_warmup_clears_partial_graphs_and_tables_on_failure(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni import codec_stream
    from vllm_omni.platforms.npu.models import code2wav_graph

    fake_npu = _FakeNPUModule()
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(code2wav_graph, "prepare_code2wav_graph_runtime", Mock())
    real_zeros = torch.zeros
    real_arange = torch.arange
    monkeypatch.setattr(codec_stream.torch, "zeros", lambda *a, device=None, **kw: real_zeros(*a, **kw))
    monkeypatch.setattr(codec_stream.torch, "arange", lambda *a, device=None, **kw: real_arange(*a, **kw))

    stream = CodecStream(capacity=2, first=4, steady=5)
    calls = 0

    def fail_on_second_graph(_model, codes, slots, starts, cold):
        nonlocal calls
        del slots, starts, cold
        calls += 1
        stream._table("history", codes.float(), (2, 3)).fill_(3.0)
        if calls > _NPU_WARMUP_ITERS + 1:
            raise RuntimeError("boom during capture")
        return codes.float()

    monkeypatch.setattr(stream, "decode", fail_on_second_graph)
    model = _FakeCodecModel(
        code_offset=_FakeCodeOffset(device=_FakeDevice("npu")),
        config=_FakeCodecConfig(num_quantizers=2),
    )
    with pytest.raises(RuntimeError, match="boom during capture"):
        stream.warmup(model, [1])
    assert not stream.graphs
    assert not stream.tables
    captured_graph = fake_npu.graph_calls[0]["graph"]
    assert isinstance(captured_graph, _FakeNPUGraph)
    assert captured_graph.reset_calls == 1


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("failure_point", ["in_capture", "post_capture_sync"])
def test_codec_stream_warmup_resets_active_graph_on_capture_failure(monkeypatch, failure_point):
    from vllm_omni.model_executor.models.qwen3_omni import codec_stream
    from vllm_omni.platforms.npu.models import code2wav_graph

    fake_npu = _FakeNPUModule()
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(code2wav_graph, "prepare_code2wav_graph_runtime", Mock())
    real_zeros = torch.zeros
    real_arange = torch.arange
    monkeypatch.setattr(codec_stream.torch, "zeros", lambda *a, device=None, **kw: real_zeros(*a, **kw))
    monkeypatch.setattr(codec_stream.torch, "arange", lambda *a, device=None, **kw: real_arange(*a, **kw))

    stream = CodecStream(capacity=2, first=4, steady=5)

    def fake_decode(_model, codes, slots, starts, cold):
        del slots, starts, cold
        stream._table("history", codes.float(), (2, 3)).fill_(3.0)
        if failure_point == "in_capture" and fake_npu.in_capture and len(fake_npu.graph_calls) == 2:
            fake_npu.created_graphs[0].reset_error = RuntimeError("reset boom")
            raise RuntimeError("boom inside capture")
        return codes.float()

    if failure_point == "post_capture_sync":

        def fail_on_fourth_sync(count: int) -> None:
            if count == 4:
                raise RuntimeError("boom on post-capture sync")

        fake_npu.sync_hook = fail_on_fourth_sync

    monkeypatch.setattr(stream, "decode", fake_decode)
    model = _FakeCodecModel(
        code_offset=_FakeCodeOffset(device=_FakeDevice("npu")),
        config=_FakeCodecConfig(num_quantizers=2),
    )
    expected_msg = "boom inside capture" if failure_point == "in_capture" else "boom on post-capture sync"
    with pytest.raises(RuntimeError, match=expected_msg):
        stream.warmup(model, [1])
    assert not stream.graphs
    assert not stream.tables
    assert len(fake_npu.created_graphs) == 2
    assert fake_npu.created_graphs[0].reset_calls == 1
    assert fake_npu.created_graphs[1].reset_calls == 1
    assert fake_npu.current_stream() is fake_npu.default_stream


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("failure_point", ["graph_enter", "graph_exit"])
def test_codec_stream_warmup_restores_caller_stream_on_graph_context_failure(monkeypatch, failure_point):
    from vllm_omni.model_executor.models.qwen3_omni import codec_stream
    from vllm_omni.platforms.npu.models import code2wav_graph

    fake_npu = _FakeNPUModule()
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(code2wav_graph, "prepare_code2wav_graph_runtime", Mock())
    real_zeros = torch.zeros
    real_arange = torch.arange
    monkeypatch.setattr(codec_stream.torch, "zeros", lambda *a, device=None, **kw: real_zeros(*a, **kw))
    monkeypatch.setattr(codec_stream.torch, "arange", lambda *a, device=None, **kw: real_arange(*a, **kw))

    def fail_on_second_graph(call_count: int) -> None:
        if call_count == 2:
            raise RuntimeError(f"boom on {failure_point}")

    if failure_point == "graph_enter":
        fake_npu.graph_enter_hook = fail_on_second_graph
    else:
        fake_npu.graph_exit_hook = fail_on_second_graph

    stream = CodecStream(capacity=2, first=4, steady=5)
    monkeypatch.setattr(stream, "decode", lambda _model, codes, _slots, _starts, _cold: codes.float())
    model = _FakeCodecModel(
        code_offset=_FakeCodeOffset(device=_FakeDevice("npu")),
        config=_FakeCodecConfig(num_quantizers=2),
    )

    with pytest.raises(RuntimeError, match=f"boom on {failure_point}"):
        stream.warmup(model, [1])

    capture_stream = fake_npu.created_streams[0]
    assert fake_npu.current_stream() is fake_npu.default_stream
    assert capture_stream not in capture_stream.waited
    assert fake_npu.default_stream.waited == [capture_stream] * 4
    assert not stream.graphs
    assert not stream.tables
    assert len(fake_npu.created_graphs) == 2
    assert fake_npu.created_graphs[0].reset_calls == 1
    assert fake_npu.created_graphs[1].reset_calls == 1


@pytest.mark.core_model
@pytest.mark.cpu
def test_codec_stream_reset_synchronizes_and_resets_npu_graphs(monkeypatch):
    fake_npu = _FakeNPUModule()
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    class _NPUCodesStub:
        device = _FakeDevice("npu")

    stream = CodecStream(capacity=2, first=4, steady=5)
    graph_a = _FakeNPUGraph(reset_error=RuntimeError("reset failed"))
    graph_b = _FakeNPUGraph()
    stream.graphs[True, 1] = Replay(
        graph=graph_a,
        codes=_NPUCodesStub(),  # type: ignore[arg-type]
        slots=torch.zeros(1, dtype=torch.long),
        starts=torch.zeros(1, dtype=torch.long),
        output=torch.zeros(1),
    )
    stream.graphs[False, 1] = Replay(
        graph=graph_b,
        codes=_NPUCodesStub(),  # type: ignore[arg-type]
        slots=torch.zeros(1, dtype=torch.long),
        starts=torch.zeros(1, dtype=torch.long),
        output=torch.zeros(1),
    )
    stream.tables["history"] = torch.ones(2, 1)
    slot = stream.free.pop()
    stream.owners["req-1"] = (slot, 1, 4)

    stream.reset()

    assert fake_npu.sync_calls == 1
    assert fake_npu.device_contexts == [_FakeDevice("npu")]
    assert graph_a.reset_calls == 1
    assert graph_b.reset_calls == 1
    assert not stream.graphs
    assert not stream.tables
    assert not stream.owners
    assert len(stream.free) == 2


@pytest.mark.core_model
@pytest.mark.cpu
def test_codec_stream_warmup_reentrant_resets_prior_state_and_preserves_batches_on_failure(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni import codec_stream
    from vllm_omni.platforms.npu.models import code2wav_graph

    fake_npu = _FakeNPUModule()
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(code2wav_graph, "prepare_code2wav_graph_runtime", Mock())
    real_zeros = torch.zeros
    real_arange = torch.arange
    monkeypatch.setattr(codec_stream.torch, "zeros", lambda *a, device=None, **kw: real_zeros(*a, **kw))
    monkeypatch.setattr(codec_stream.torch, "arange", lambda *a, device=None, **kw: real_arange(*a, **kw))

    stream = CodecStream(capacity=4, first=4, steady=5)
    should_fail = False

    def fake_decode(_model, codes, slots, starts, cold):
        del slots, starts, cold
        if should_fail:
            raise RuntimeError("recapture boom")
        stream._table("history", codes.float(), (2, 3)).fill_(1.0)
        return codes.float()

    monkeypatch.setattr(stream, "decode", fake_decode)
    model = _FakeCodecModel(
        code_offset=_FakeCodeOffset(device=_FakeDevice("npu")),
        config=_FakeCodecConfig(num_quantizers=2),
    )

    stream.warmup(model, [2])
    assert stream.batches == [2, 1]
    prior_graphs = list(fake_npu.created_graphs)
    assert len(prior_graphs) == 4

    class _NPUCodesStub:
        device = _FakeDevice("npu")

    for key, replay in list(stream.graphs.items()):
        stream.graphs[key] = Replay(
            graph=replay.graph,
            codes=_NPUCodesStub(),  # type: ignore[arg-type]
            slots=replay.slots,
            starts=replay.starts,
            output=replay.output,
        )

    should_fail = True
    with pytest.raises(RuntimeError, match="recapture boom"):
        stream.warmup(model, [4])

    assert all(graph.reset_calls == 1 for graph in prior_graphs)
    assert fake_npu.device_contexts[-1] == _FakeDevice("npu")
    assert not stream.graphs
    assert not stream.tables
    assert stream.batches == [2, 1]


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(("device_type", "expected_pinned"), [("npu", True), ("cuda", True), ("cpu", False)])
def test_codec_stream_run_uses_pinned_non_blocking_staging(monkeypatch, device_type, expected_pinned):
    from vllm_omni.model_executor.models.qwen3_omni import codec_stream

    class _RecordingTarget:
        dtype = torch.long

        def __init__(self, dev_type: str):
            self.device = _FakeDevice(dev_type)
            self.copies: list[tuple[torch.Tensor, bool]] = []

        def copy_(self, src, non_blocking=False):
            self.copies.append((src, non_blocking))
            return self

    tensor_calls: list[tuple[torch.dtype | None, bool]] = []
    real_tensor = torch.tensor

    def spy_tensor(data, *, dtype=None, device=None, pin_memory=False):
        tensor_calls.append((dtype, bool(pin_memory)))
        return real_tensor(data, dtype=dtype, device=device, pin_memory=False)

    monkeypatch.setattr(codec_stream.torch, "tensor", spy_tensor)

    stream = CodecStream(capacity=2, first=4, steady=5)
    slots_target = _RecordingTarget(device_type)
    starts_target = _RecordingTarget(device_type)
    codes_buf = torch.zeros((1, 1, 4), dtype=torch.long)
    stream.graphs[True, 1] = Replay(
        graph=_FakeNPUGraph(),
        codes=codes_buf,
        slots=slots_target,  # type: ignore[arg-type]
        starts=starts_target,  # type: ignore[arg-type]
        output=codes_buf.float(),
    )
    model = _FakeCodecModel(
        code_offset=_FakeCodeOffset(device=_FakeDevice(device_type)),
        config=_FakeCodecConfig(num_quantizers=1),
        total_upsample=1,
    )
    codes = torch.arange(4).reshape(1, 1, 4)
    stream.run(model, codes, [4], [0], ["req-1"], [0], [True])

    assert tensor_calls == [(torch.long, expected_pinned), (torch.long, expected_pinned)]
    assert slots_target.copies[0][1] is expected_pinned
    assert starts_target.copies[0][1] is expected_pinned


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("extra", "async_chunk", "enforce_eager", "expect_stream"),
    [
        (
            {
                "codec_state_slots": 4,
                "initial_codec_chunk_frames": 4,
                "codec_chunk_frames": 25,
                "codec_chunk_ramp": None,
            },
            True,
            False,
            True,
        ),
        (
            {
                "codec_state_slots": 4,
                "initial_codec_chunk_frames": 4,
                "codec_chunk_frames": 25,
                "codec_chunk_ramp": [1, 25],
            },
            True,
            False,
            False,
        ),
        (
            {
                "codec_state_slots": 4,
                "initial_codec_chunk_frames": 4,
                "codec_chunk_frames": 25,
                "codec_chunk_ramp": None,
            },
            True,
            True,
            False,
        ),
        (
            {
                "codec_state_slots": 4,
                "initial_codec_chunk_frames": 4,
                "codec_chunk_frames": 25,
                "codec_chunk_ramp": None,
            },
            False,
            False,
            False,
        ),
    ],
    ids=["npu-optin", "npu-ramp", "npu-eager", "npu-sync"],
)
def test_qwen3_omni_init_enables_codec_stream_on_npu_when_opted_in(
    monkeypatch, extra, async_chunk, enforce_eager, expect_stream
):
    from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

    monkeypatch.setattr(qwen3_omni, "init_vllm_registered_model", lambda **_kwargs: nn.Identity())
    monkeypatch.setattr(qwen3_omni.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(qwen3_omni.current_omni_platform, "is_cuda", lambda: False)

    config = _FakeVllmConfig(
        model_config=_FakeStageModelConfig(
            hf_config=Qwen3OmniMoeConfig(),
            model_stage="code2wav",
            async_chunk=async_chunk,
            enforce_eager=enforce_eager,
            stage_connector_config={"extra": extra},
        ),
        scheduler_config=_FakeSchedulerConfig(max_num_seqs=4),
    )
    model = Qwen3OmniMoeForConditionalGeneration(vllm_config=config)  # type: ignore[arg-type]

    if expect_stream:
        assert isinstance(model.codec_stream, CodecStream)
        assert (model.codec_stream.first, model.codec_stream.steady, model.codec_stream.capacity) == (4, 25, 4)
        assert model.requires_request_ids is True
        assert model.on_requests_finished == model.codec_stream.release_requests
    else:
        assert not hasattr(model, "codec_stream")


@pytest.mark.core_model
@pytest.mark.cpu
def test_qwen3_omni_propagates_recoverable_codec_stream_capture_error_on_npu(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

    monkeypatch.setattr(qwen3_omni.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(qwen3_omni.current_omni_platform, "is_cuda", lambda: False)

    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.vllm_config = _FakeVllmConfig(
        model_config=_FakeStageModelConfig(
            async_chunk=True,
            enforce_eager=False,
            stage_connector_config={"extra": {"codec_state_slots": 4, "codec_chunk_frames": 5}},
        ),
        scheduler_config=_FakeSchedulerConfig(max_num_seqs=2),
    )
    model.code2wav = _FakeCode2WavHandle(enable_cudagraph=Mock())
    stream = _FakeStreamHandle(warmup=Mock(side_effect=torch.OutOfMemoryError("npu capture oom")))
    model.codec_stream = stream
    model.on_requests_finished = Mock()

    with pytest.raises(torch.OutOfMemoryError, match="npu capture oom"):
        model._maybe_enable_code2wav_cudagraph()
    model.code2wav.release_cudagraph.assert_called_once_with()
    assert model.codec_stream is stream


@pytest.mark.core_model
@pytest.mark.omni
@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_codec_stream_npu_real_device_matches_full_decode(dtype):
    config = Qwen3OmniMoeCode2WavConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=2,
        num_quantizers=2,
        codebook_size=16,
        sliding_window=6,
        decoder_dim=16,
        upsample_rates=[3],
        upsampling_ratios=[2],
    )
    config._attn_implementation = "sdpa"
    device = torch.device("npu:0")
    model = (
        Qwen3OmniMoeCode2Wav(
            vllm_config=_FakeVllmConfig(model_config=_FakeStageModelConfig(hf_config=config))  # type: ignore[arg-type]
        )
        .to(device=device, dtype=dtype)
        .eval()
    )
    codes = torch.randint(16, (2, 2, 17), generator=torch.Generator().manual_seed(719)).to(device)
    expected = model(codes)

    stream = CodecStream(capacity=4, first=4, steady=5)
    try:
        stream.warmup(model, [2])
        assert set(stream.graphs) == {(True, 2), (True, 1), (False, 2), (False, 1)}

        atol = 1e-2 if dtype == torch.bfloat16 else 1e-4
        rtol = 1e-2 if dtype == torch.bfloat16 else 1e-4

        out_chunks: list[list[torch.Tensor]] = [[], []]
        rids = ["req-0", "req-1"]
        step_widths = [(4, True), (5, False), (5, False), (3, False)]
        start = 0
        for seq, (width, fresh) in enumerate(step_widths):
            order = [1, 0] if seq % 2 else [0, 1]
            batch_codes = codes[order, :, start : start + width]
            waves = stream.run(
                model,
                batch_codes,
                [width, width],
                [0, 0],
                [rids[i] for i in order],
                [seq, seq],
                [fresh, fresh],
            )
            for idx, wave in zip(order, waves, strict=True):
                out_chunks[idx].append(wave)
            start += width
        assert not stream.owners and len(stream.free) == 4
        actual = torch.stack([torch.cat(parts, dim=-1) for parts in out_chunks], dim=0)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

        codes2 = torch.randint(16, (2, 2, 9), generator=torch.Generator().manual_seed(917)).to(device)
        expected2 = model(codes2)
        out_chunks2: list[list[torch.Tensor]] = [[], []]
        rids2 = ["req-2", "req-3"]
        start = 0
        for seq, (width, fresh) in enumerate([(4, True), (5, False)]):
            order = [1, 0] if seq % 2 else [0, 1]
            waves = stream.run(
                model,
                codes2[order, :, start : start + width],
                [width, width],
                [0, 0],
                [rids2[i] for i in order],
                [seq, seq],
                [fresh, fresh],
            )
            for idx, wave in zip(order, waves, strict=True):
                out_chunks2[idx].append(wave)
            start += width
        stream.release_requests(rids2)
        assert not stream.owners and len(stream.free) == 4
        actual2 = torch.stack([torch.cat(parts, dim=-1) for parts in out_chunks2], dim=0)
        torch.testing.assert_close(actual2, expected2, rtol=rtol, atol=atol)

        codes3 = torch.randint(16, (3, 2, 14), generator=torch.Generator().manual_seed(13282)).to(device)
        expected3 = model(codes3)
        out3: list[list[torch.Tensor]] = [[], [], []]
        rids3 = ["req-m0", "req-m1", "req-m2"]

        waves_a = stream.run(model, codes3[0:1, :, 0:4], [4], [0], [rids3[0]], [0], [True])
        out3[0].append(waves_a[0])

        step_b = torch.zeros((3, 2, 7), dtype=codes3.dtype, device=device)
        step_b[0, :, :7] = codes3[0, :, 2:9]
        step_b[1, :, :4] = codes3[1, :, 0:4]
        step_b[2, :, :4] = codes3[2, :, 0:4]
        waves_b = stream.run(model, step_b, [7, 4, 4], [2, 0, 0], rids3, [1, 0, 0], [False, True, True])
        for idx, wave in enumerate(waves_b):
            out3[idx].append(wave)

        step_c = torch.zeros((3, 2, 7), dtype=codes3.dtype, device=device)
        step_c[0, :, :7] = codes3[0, :, 7:14]
        step_c[1, :, :7] = codes3[1, :, 2:9]
        step_c[2, :, :7] = codes3[2, :, 2:9]
        waves_c = stream.run(model, step_c, [7, 7, 7], [2, 2, 2], rids3, [2, 1, 1], [False, False, False])
        for idx, wave in enumerate(waves_c):
            out3[idx].append(wave)

        waves_d = stream.run(model, codes3[1:3, :, 7:14], [7, 7], [2, 2], rids3[1:3], [2, 2], [False, False])
        out3[1].append(waves_d[0])
        out3[2].append(waves_d[1])
        stream.release_requests(rids3)
        assert not stream.owners and len(stream.free) == 4
        actual3 = torch.stack([torch.cat(parts, dim=-1) for parts in out3], dim=0)
        torch.testing.assert_close(actual3, expected3, rtol=rtol, atol=atol)

        stream.reset()
        assert not stream.graphs and not stream.tables and len(stream.free) == 4
        stream.warmup(model, [2])
        recaptured = stream.run(model, codes2[:, :, :4], [4, 4], [0, 0], ["req-4", "req-5"], [0, 0], [True, True])
        stream.release_requests(["req-4", "req-5"])
        assert not stream.owners and len(stream.free) == 4
        torch.testing.assert_close(torch.stack(recaptured, dim=0), model(codes2[:, :, :4]), rtol=rtol, atol=atol)
    finally:
        stream.reset()
