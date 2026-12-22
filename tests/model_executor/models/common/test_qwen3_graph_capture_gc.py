# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-TTS and Qwen3-Omni pause automatic GC while they capture device graphs."""

import gc
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

from tests.model_executor.models.qwen3_tts.test_mimi_encoder_graph import tiny_mimi
from tests.model_executor.models.qwen3_tts.test_qwen3_tts_incremental_decode import _make_small_decoder
from tests.model_executor.models.qwen3_tts.test_speaker_encoder_graph import small_ecapa
from vllm_omni.model_executor.models.common import qwen3_code_predictor
from vllm_omni.model_executor.models.qwen3_omni import codec_stream
from vllm_omni.model_executor.models.qwen3_omni import first_frame_decoder as omni_first_frame
from vllm_omni.model_executor.models.qwen3_tts import (
    cuda_graph_decoder_wrapper,
    first_frame_decoder,
    mimi_encoder_graph,
    segmented_graph_wrapper,
    speaker_encoder_graph,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz import streaming_decoder
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CPU = torch.device("cpu")
CUDA = torch.device("cuda")


class _CudaFactoriesOnCpu(TorchFunctionMode):
    """Build tensors requested on CUDA on the CPU, so capture code runs without a device."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if torch.device(kwargs.get("device") or CPU).type == "cuda":
            kwargs["device"] = CPU
        return func(*args, **kwargs)


class _Codec(torch.nn.Linear):
    config = SimpleNamespace(num_quantizers=2)

    def __init__(self) -> None:
        super().__init__(1, 1)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        return codes.float() * self.weight


def _code_predictor(*, prefix_graphs: bool) -> None:
    model = SimpleNamespace(
        _num_groups=3,
        _proj_buf=torch.zeros(1, 4, 8),
        _bucket_sizes=[1],
        _bucket_pos_ids={1: None, (1, 2): None},
        _device_graphs={},
        _compiled_model_fwd=lambda hidden, pos_ids: hidden + 1,
        _prefix_graphs_enabled=prefix_graphs,
        _prefix_reprefill_seq_lens=[2],
        _prefix_graph_buckets=None,
    )
    qwen3_code_predictor.CodePredictorWrapper._capture_cuda_graphs(model)


def _segmented(mode: str) -> None:
    decoder = _make_small_decoder()
    wrapper = segmented_graph_wrapper.CUDAGraphDecoderWrapper(decoder, num_quantizers=2)
    if mode == "stateless":
        wrapper._capture_stateless(1, 8, CPU, torch.long)
    elif mode == "icl":
        wrapper._capture_icl_prefix(1, CPU, torch.long)
    elif mode == "xvec":
        wrapper._capture_xvec_prefix(1, CPU, torch.long)
    else:
        caches = wrapper._make_dummy_icl_cache(1, CPU, torch.float32)
        target = min(wrapper._transitions_for_mode("icl"))
        wrapper._capture_combined_suffix("icl", 1, target, caches, CPU, torch.long)


def _padded_codec(*, compiled: bool) -> None:
    codec = _Codec()
    wrapper = cuda_graph_decoder_wrapper.CUDAGraphDecoderWrapper(codec, num_quantizers=2)
    wrapper._compiled_decoder = codec
    (wrapper._capture_compiled if compiled else wrapper._capture)(1, 8, CPU, torch.long)


def _tts_first_frame() -> None:
    decoder = first_frame_decoder.Qwen3TTSFirstFrameDecoder.__new__(first_frame_decoder.Qwen3TTSFirstFrameDecoder)
    torch.nn.Module.__init__(decoder)
    decoder.decoder, decoder.num_quantizers, decoder._graphs = _Codec(), 2, {}
    decoder._decode_single_frame = lambda codes: codes + 1
    decoder.capture([1, 2])


def _omni_first_frame() -> None:
    codec = _Codec()
    codec.parameters = lambda: iter([SimpleNamespace(device=CUDA)])
    omni_first_frame.Qwen3OmniFirstFrameDecoder(codec, sample_rate=24000).capture(2)


def _mimi_encoder() -> None:
    runner = mimi_encoder_graph.CUDAMimiEncoderGraphRunner(
        tiny_mimi(),
        device=CPU,
        dtype=torch.float32,
        downsample_rate=32,
        num_quantizers=4,
        batch_buckets=(1, 2),
        frame_buckets=(8,),
    )
    runner.device = CUDA
    runner.capture()


def _speaker_encoder() -> None:
    runner = speaker_encoder_graph.ECAPASpeakerGraphRunner(
        small_ecapa(), device=CPU, dtype=torch.float32, mel_dim=16, buckets=(32, 64)
    )
    runner.device = CUDA
    runner.capture()


def _streaming_decoder() -> None:
    class Decoder:
        device, nq, scratch_slot = CPU, 2, 0

        def __call__(self, codes, slots, pos, *, initial):
            return codes + 1

    streaming_decoder.StreamingDecodeGraphs(Decoder(), [1, 2])


def _codec_stream() -> None:
    stream = codec_stream.CodecStream(1, 4, 5)
    stream.decode = lambda model, codes, slots, starts, cold: codes + 1
    stream.warmup(SimpleNamespace(code_offset=torch.zeros(1), config=_Codec.config, _cudnn_benchmark=False), [1])


@pytest.mark.parametrize(
    ("capture", "pools"),
    [
        pytest.param(lambda: _code_predictor(prefix_graphs=False), ["shared"], id="code-predictor"),
        pytest.param(lambda: _code_predictor(prefix_graphs=True), ["shared"] * 2, id="code-predictor-prefix"),
        pytest.param(lambda: _segmented("stateless"), ["shared"], id="tts-codec-stateless"),
        pytest.param(lambda: _segmented("icl"), ["shared"], id="tts-codec-icl"),
        pytest.param(lambda: _segmented("xvec"), ["shared"], id="tts-codec-xvec"),
        pytest.param(lambda: _segmented("suffix"), ["shared"], id="tts-codec-suffix"),
        pytest.param(lambda: _padded_codec(compiled=False), ["shared"], id="omni-codec"),
        pytest.param(lambda: _padded_codec(compiled=True), ["shared"], id="omni-codec-compiled"),
        pytest.param(_tts_first_frame, ["private-0", "private-1"], id="tts-first-frame"),
        pytest.param(_omni_first_frame, ["private-0", "private-1"], id="omni-first-frame"),
        pytest.param(_mimi_encoder, ["private-0"] * 2, id="mimi-encoder"),
        pytest.param(_speaker_encoder, ["private-0"] * 2, id="speaker-encoder"),
        pytest.param(_streaming_decoder, ["private-0"] * 2, id="tts-streaming-codec"),
        pytest.param(_codec_stream, ["private-0"] * 2, id="omni-streaming-codec"),
    ],
)
def test_capture_pauses_gc_and_keeps_its_pool(monkeypatch, capture, pools):
    entered = []
    handles = iter(f"private-{index}" for index in range(8))

    @contextmanager
    def record_capture(graph, *, pool, **_):
        entered.append((pool, gc.isenabled()))
        yield

    class Graph:
        pass

    for module in (cuda_graph_decoder_wrapper, first_frame_decoder, omni_first_frame, segmented_graph_wrapper):
        monkeypatch.setattr(module, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", record_capture)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: next(handles))
    monkeypatch.setattr("vllm.platforms.current_platform.get_global_graph_pool", lambda: "shared", raising=False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *_: None)
    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(current_omni_platform, "guarded_graph_capture", OmniPlatform.guarded_graph_capture)

    was_enabled = gc.isenabled()
    gc.enable()
    try:
        with _CudaFactoriesOnCpu():
            capture()
        assert gc.isenabled()
    finally:
        if not was_enabled:
            gc.disable()

    assert entered == [(pool, False) for pool in pools]
