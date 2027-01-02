# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The cross-session batched streaming audio encoder against the per-session path."""

import contextlib
import gc
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.whisper.modeling_whisper import WhisperConfig

from tests.helpers.mark import hardware_test
from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from vllm_omni.model_executor.models.minicpmo_4_5 import streaming_audio_encoder
from vllm_omni.model_executor.models.minicpmo_4_5.config import (
    COLOCATED_NPU_DUPLEX_PLACEMENT_KEY,
    MiniCPMODuplexPlacement,
    supports_colocated_npu_duplex_preparation,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45AudioEncodeRequest,
    _MiniCPMO45Stage0SessionState,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMForConditionalGeneration,
    MiniCPMWhisperEncoder,
    MultiModalProjector,
    Resampler,
    SiglipVisionConfig,
    SiglipVisionTransformer,
)
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import (
    NPUAudioGraphCaptureError,
    StreamingAudioChunk,
    StreamingAudioGraphEncoder,
)
from vllm_omni.model_executor.models.minicpmo_4_5.vision_fused import VisionGraphEncoder

pytestmark = [pytest.mark.core_model]

N_MELS, POOL = 16, 5
# Per round, each session's unit frames (None: sits the round out): 22 / 24 frames mirror 1020 / 1040 ms
# at 1/10 scale, odd lengths pad conv2, 25 frames leave the pooler a remainder, and 40 positions force resets.
_SCHEDULE: list[list[int | None]] = [
    [22, 22, 23, 21],
    [24, None, 24, 25],
    [24, 24, None, 24],
    [24, 23, 24, 24],
    [24, 24, 24, None],
    [25, 24, 23, 24],
]


def test_streaming_graph_unit_must_fit_position_table(mocker):
    encoder = mocker.Mock()
    encoder.conv1.weight = SimpleNamespace(device=torch.device("cuda"), dtype=torch.float32)
    encoder.config = SimpleNamespace(d_model=32, encoder_attention_heads=2)
    encoder.embed_positions.weight = torch.empty(9, 32)
    graph = StreamingAudioGraphEncoder(encoder, nn.Identity(), nn.Identity(), unit_frames=22, pool_step=1)
    assert graph.unit_length == graph.max_positions == 9
    with pytest.raises(ValueError, match="unit needs 10 positions, encoder has 9"):
        StreamingAudioGraphEncoder(encoder, nn.Identity(), nn.Identity(), unit_frames=24, pool_step=1)


def _thinker(*, max_positions: int = 40) -> Any:
    """The audio half of the thinker: real modules and methods, toy sizes."""
    torch.manual_seed(0)
    config = WhisperConfig(num_mel_bins=N_MELS, d_model=32, encoder_layers=2, encoder_attention_heads=2)
    config.update(dict(encoder_ffn_dim=128, max_source_positions=max_positions, dropout=0.0, attention_dropout=0.0))
    config._attn_implementation = "sdpa"
    thinker = MiniCPMO45OmniLLMForConditionalGeneration.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    nn.Module.__init__(thinker)
    thinker.apm = MiniCPMWhisperEncoder(config).eval()
    thinker.audio_projection_layer = MultiModalProjector(in_dim=32, out_dim=24)  # takes ffn // 4, as the checkpoint
    thinker.audio_avg_pooler = nn.AvgPool1d(POOL, stride=POOL)
    thinker.audio_past_key_values = None
    thinker.config = SimpleNamespace(audio_pool_step=POOL, duplex_audio_kv_page_positions=16)
    return thinker


@pytest.mark.cpu
def test_batched_rounds_match_sequential_sessions() -> None:
    thinker = _thinker()
    legacy: list[Any] = [None] * 4
    batched: list[Any] = [None] * 4
    resets = 0
    for round_index, frames_per_session in enumerate(_SCHEDULE):
        chunks, active, expected = [], [], []
        for session, frames in enumerate(frames_per_session):
            if frames is None:
                continue
            mel = torch.randn((1, N_MELS, frames), generator=torch.Generator().manual_seed(100 * round_index + session))
            extra = dict(prefix_extra_frames=0 if legacy[session] is None else 2, suffix_extra_frames=2)
            features = {"audio_features": mel, "audio_feature_lens": [torch.tensor([frames])]}
            thinker.audio_past_key_values = legacy[session]
            with torch.no_grad():
                nested = thinker.get_audio_embedding_streaming(features, use_extra_context=True, **extra)
            legacy[session] = thinker.audio_past_key_values
            expected.append(torch.cat([t for row in nested for t in row]))
            chunks.append(StreamingAudioChunk(mel, batched[session], **extra))
            active.append(session)
        idle = {s: (cache, cache.length if cache else 0) for s, cache in enumerate(batched) if s not in active}
        outputs, caches = thinker.get_audio_embedding_streaming_batch(chunks)
        for session, output, cache, reference in zip(active, outputs, caches, expected, strict=True):
            torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-5)
            resets += batched[session] is not None and cache is not batched[session]
            batched[session] = cache
            want = legacy[session].self_attention_cache
            assert cache.length == want.get_seq_length()
            for got, ref in zip(cache.to_legacy_cache().self_attention_cache.layers, want.layers, strict=True):
                torch.testing.assert_close((got.keys, got.values), (ref.keys, ref.values))
        # Not in the batch: the same cache object, the same committed length.
        assert all(batched[s] is c and (c.length if c else 0) == n for s, (c, n) in idle.items())
    assert resets >= 2, "the schedule must cross the max_source_positions reset"


@pytest.mark.cpu
def test_native_cache_can_switch_between_batched_and_single_units(monkeypatch) -> None:
    thinker = _thinker()
    reference: list[Any] = [None, None]
    current: list[Any] = [None, None]
    concatenations: list[int] = []
    attend = streaming_audio_encoder._attend_native_cache

    def count_concatenations(row, *args):
        with patch.object(torch, "cat", wraps=torch.cat) as concatenate:
            output = attend(row, *args)
        if row.past:
            concatenations.append(concatenate.call_count)
        return output

    monkeypatch.setattr(streaming_audio_encoder, "_attend_native_cache", count_concatenations)

    def encode_one(chunk):
        thinker.audio_past_key_values = chunk.cache
        data = {"audio_features": chunk.features, "audio_feature_lens": [torch.tensor([24])]}
        output = thinker.get_audio_embedding_streaming(
            data, use_extra_context=True, prefix_extra_frames=2, suffix_extra_frames=2
        )
        return output[0][0], thinker.audio_past_key_values

    with torch.inference_mode():
        for active in ((0, 1), (0,), (0, 1), (1,), (0, 1), (0, 1)):
            features = [torch.randn(1, N_MELS, 24) for _ in active]
            expected = []
            for index, feat in zip(active, features, strict=True):
                output, reference[index] = encode_one(StreamingAudioChunk(feat, reference[index], 2, 2))
                expected.append(output)
            chunks = [StreamingAudioChunk(feat, current[index], 2, 2) for index, feat in zip(active, features)]
            if len(chunks) == 1:
                output, cache = encode_one(chunks[0])
                outputs, caches = [output], [cache]
            else:
                original_layers = [
                    [(layer.keys.clone(), layer.values.clone()) for layer in chunk.cache.self_attention_cache.layers]
                    if chunk.cache is not None
                    else []
                    for chunk in chunks
                ]
                outputs, caches = thinker.get_audio_embedding_streaming_batch(chunks, native_cache=True)
                for chunk, saved in zip(chunks, original_layers, strict=True):
                    if chunk.cache is not None:
                        for layer, want in zip(chunk.cache.self_attention_cache.layers, saved, strict=True):
                            torch.testing.assert_close((layer.keys, layer.values), want, rtol=0, atol=0)
            for index, output, cache, want in zip(active, outputs, caches, expected, strict=True):
                torch.testing.assert_close(output, want)
                for actual, original in zip(
                    cache.self_attention_cache.layers, reference[index].self_attention_cache.layers, strict=True
                ):
                    torch.testing.assert_close((actual.keys, actual.values), (original.keys, original.values))
                current[index] = cache
    assert concatenations and set(concatenations) == {2}


def _ascend_audio_runtime(mocker, soc, *, colocated=True, requested=None):
    mocker.patch("vllm_omni.platforms.npu.ascend_warmup_patch._probe_soc_name", return_value=soc)
    runtime = stage0_vision_runtime()
    runtime._colocated_npu_duplex = colocated and supports_colocated_npu_duplex_preparation()
    runtime._whisper_paged_kv = False
    runtime._audio_graph_attempted = True
    placement = {COLOCATED_NPU_DUPLEX_PLACEMENT_KEY: MiniCPMODuplexPlacement.COLOCATED_SINGLE_NPU}
    runtime.stage_model.vllm_config = SimpleNamespace(additional_config=placement if colocated else {})
    runtime.thinker = _thinker()
    runtime.thinker.apm.conv1 = nn.Module()
    runtime.thinker.apm.conv1.weight = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16)
    if requested is not None:
        runtime.thinker.config.duplex_audio_encoder_batching = requested
    return runtime


@pytest.mark.cpu
def test_native_audio_cache_without_stage_model(mocker):
    runtime = object.__new__(MiniCPMO45Stage0DuplexRuntime)
    probe = mocker.patch("vllm_omni.platforms.npu.ascend_warmup_patch._probe_soc_name")
    assert runtime._use_native_audio_cache is False
    probe.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("soc", "colocated", "requested", "route"),
    [
        ("Ascend910B1", True, None, "native"),
        ("Ascend910B1", True, True, "native"),
        ("Ascend910B1", True, False, "single"),
        ("Ascend910_9382", True, None, "native"),
        ("ascend910_9382", True, None, "native"),
        (" Ascend910_9382-rev1 ", True, None, "native"),
        ("Ascend910_9382", True, True, "native"),
        ("Ascend910_9382", True, False, "single"),
        ("Ascend910_9382", False, None, "single"),
        ("Ascend910_9382", False, True, "generic"),
        ("Ascend910_9362", True, None, "single"),
        ("Ascend910_9362", True, True, "generic"),
        ("Ascend910C", True, None, "single"),
        ("", True, None, "single"),
        ("Ascend910B2", True, None, "single"),
        ("Ascend910B2", True, True, "generic"),
    ],
)
def test_stage0_ascend_audio_batching(mocker, soc, colocated, requested, route):
    runtime = _ascend_audio_runtime(mocker, soc, colocated=colocated, requested=requested)
    assert runtime._colocated_npu_duplex is (soc == "Ascend910B1")
    batch = mocker.patch.object(runtime.thinker, "get_audio_embedding_streaming_batch")
    encoder = runtime._batched_audio_encoder()
    if route == "native":
        assert encoder is not None
        encoder([])
        batch.assert_called_once_with([], native_cache=True)
    elif route == "generic":
        assert encoder is batch
    else:
        assert encoder is None


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("device", "dtype", "attention"),
    [("npu", torch.float32, "sdpa"), ("npu", torch.bfloat16, "eager"), ("cpu", torch.bfloat16, "sdpa")],
)
def test_stage0_9382_native_batch_requires_bf16_sdpa(mocker, device, dtype, attention):
    runtime = _ascend_audio_runtime(mocker, "Ascend910_9382")
    runtime.thinker.apm.conv1.weight.device.type = device
    runtime.thinker.apm.conv1.weight.dtype = dtype
    runtime.thinker.apm.config._attn_implementation = attention
    info = mocker.patch("vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0.logger.info")
    for _ in range(2):
        assert runtime._batched_audio_encoder() is None
    info.assert_called_once()
    assert "Encoding per session" in info.call_args.args[0]


@pytest.mark.cpu
@pytest.mark.parametrize("soc", ["Ascend910B1", "Ascend910_9382"])
@pytest.mark.parametrize("batch_fails", [False, True])
def test_stage0_ascend_audio_pairs_and_fallback(mocker, soc, batch_fails):
    """Keep two-row batches and disable them for the remaining groups after a failure."""
    runtime = _ascend_audio_runtime(mocker, soc)
    states = [_MiniCPMO45Stage0SessionState(session_id=str(index)) for index in range(5)]
    requests = [
        _MiniCPMO45AudioEncodeRequest(
            {
                "audio_features": torch.full((1, N_MELS, 102), float(index)),
                "audio_feature_lens": torch.tensor([102]),
            },
            state,
        )
        for index, state in enumerate(states)
    ]
    caches: list[object] = [object() for _ in requests]

    def encode_pair(chunks, *, native_cache):
        assert native_cache
        assert len(chunks) == 2
        if batch_fails:
            raise RuntimeError("injected audio batch failure")
        ids = [int(chunk.features[0, 0, 0]) for chunk in chunks]
        return [torch.tensor(index) for index in ids], [caches[index] for index in ids]

    batch = mocker.patch.object(runtime.thinker, "get_audio_embedding_streaming_batch", side_effect=encode_pair)
    single = mocker.patch.object(
        runtime, "_stage_audio_embeddings", side_effect=lambda _feature, *, state: torch.tensor(int(state.session_id))
    )

    outputs = runtime._stage_audio_embeddings_batch(requests)

    assert [int(output) for output in outputs if output is not None] == list(range(5))
    assert batch.call_count == (1 if batch_fails else 2)
    assert single.call_count == (5 if batch_fails else 1)
    assert (runtime._batched_audio_encoder() is None) is batch_fails
    expected_caches: list[object] = [None] * 5 if batch_fails else [*caches[:4], None]
    assert [state.audio_past_key_values for state in states] == expected_caches


@pytest.mark.cpu
def test_graph_build_honors_eager_without_engine_config() -> None:
    # The thinker keeps no vllm_config: the gate reads the flag __init__ stored.
    thinker = _thinker()
    thinker._enforce_eager = True
    assert thinker.build_streaming_audio_graph_encoder(unit_frames=24) is False
    assert thinker._duplex_audio_cuda_graph_encoder is None


@pytest.mark.cpu
@pytest.mark.parametrize(("opt_in", "capture_fails"), [(False, False), (True, False), (True, True)])
def test_npu_audio_graph_capture_scopes_runtime_settings(mocker, opt_in: bool, capture_fails: bool) -> None:
    from vllm_omni.platforms import npu

    device = SimpleNamespace(type="npu")
    thinker = _thinker()
    thinker._enforce_eager = False
    if opt_in:
        thinker.config.duplex_audio_encoder_cuda_graph = True
    mocker.patch.object(thinker, "supports_streaming_audio_batch", return_value=True)
    weight = mocker.PropertyMock(return_value=SimpleNamespace(device=device))
    mocker.patch.object(type(thinker.apm.conv1), "weight", new=weight, create=True)
    mocker.patch("torch.accelerator.memory_allocated", return_value=0)
    graph = mocker.patch.object(streaming_audio_encoder, "StreamingAudioGraphEncoder").return_value
    graph.device = device
    graph.capture.side_effect = RuntimeError("capture failed") if capture_fails else None
    settings = mocker.patch.object(npu, "npu_runtime_settings")

    if not opt_in:
        assert not thinker.build_streaming_audio_graph_encoder(unit_frames=24)
        settings.assert_not_called()
        graph.capture.assert_not_called()
        return
    assert thinker.build_streaming_audio_graph_encoder(unit_frames=24) is (not capture_fails)
    settings.assert_called_once_with(disable_internal_format=True, disable_jit_compile=False)
    settings.return_value.__enter__.assert_called_once()
    graph.capture.assert_called_once()
    settings.return_value.__exit__.assert_called_once()
    assert thinker._duplex_audio_cuda_graph_encoder is (None if capture_fails else graph)


@pytest.mark.cpu
def test_native_audio_cache_keeps_eager_encoder(mocker) -> None:
    thinker = _thinker()
    graph = thinker._duplex_audio_cuda_graph_encoder = mocker.Mock()
    eager = mocker.patch.object(streaming_audio_encoder, "encode_streaming_audio_batch")
    chunks = [StreamingAudioChunk(torch.empty((1, N_MELS, 24)), None)]
    assert thinker.get_audio_embedding_streaming_batch(chunks, native_cache=True) is eager.return_value
    assert eager.call_args.kwargs["native_cache"] is True
    graph.encode.assert_not_called()


@pytest.mark.cpu
def test_stage0_stops_using_audio_encoder_after_npu_capture_failure(mocker) -> None:
    runtime = stage0_vision_runtime()
    runtime.processor = object()
    mocker.patch.object(
        runtime,
        "_configure_streaming_processor",
        return_value=SimpleNamespace(process_audio_streaming=lambda *_a, **_k: {"audio_features": torch.empty(1, 24)}),
    )
    mocker.patch.object(runtime, "_streaming_chunk_size", return_value=1)
    runtime.thinker.build_streaming_audio_graph_encoder = mocker.Mock(
        side_effect=NPUAudioGraphCaptureError("restart the stage worker"),
    )
    with pytest.raises(NPUAudioGraphCaptureError, match="restart"):
        runtime._batched_audio_encoder()
    with pytest.raises(RuntimeError, match="restart the stage worker"):
        runtime._batched_audio_encoder()
    runtime.thinker.build_streaming_audio_graph_encoder.assert_called_once_with(unit_frames=24)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("session_cap", "explicit_batches", "expected_batches"),
    [
        (None, [1, 2], [1, 2]),
        (2, None, [1, 2]),
        (3, None, [1, 2, 3]),
        (16, None, [1, 2, 4, 8, 16]),
        (64, None, [1, 2, 4, 8, 16, 32]),
        (3, [1, 2], [1, 2]),
    ],
)
def test_graph_batch_selection_honors_session_capacity_and_explicit_override(
    mocker, session_cap, explicit_batches, expected_batches
) -> None:
    module = "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm"
    wrapper = mocker.patch(f"{module}.streaming_audio.StreamingAudioGraphEncoder")
    mocker.patch("torch.accelerator.memory_allocated", return_value=0)
    thinker = SimpleNamespace(
        _enforce_eager=False,
        _duplex_max_sessions=session_cap,
        config=SimpleNamespace(audio_pool_step=POOL, duplex_audio_encoder_cuda_graph_batch_sizes=explicit_batches),
        apm=SimpleNamespace(conv1=SimpleNamespace(weight=SimpleNamespace(device=torch.device("cuda")))),
        audio_projection_layer=None,
        audio_avg_pooler=None,
        supports_streaming_audio_batch=lambda: True,
        _duplex_audio_kv_page_positions=lambda: 16,
    )
    assert MiniCPMO45OmniLLMForConditionalGeneration.build_streaming_audio_graph_encoder(thinker, unit_frames=24)
    assert list(wrapper.call_args.kwargs["batch_sizes"]) == expected_batches
    wrapper.return_value.capture.assert_called_once_with()


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_build_captures_on_cuda(mocker) -> None:
    thinker = _thinker().cuda()
    reference = _thinker().cuda()
    thinker._enforce_eager = False
    thinker._duplex_max_sessions = 3
    thinker.config.duplex_audio_encoder_cuda_graph_cache_buckets = [8, 24]
    assert thinker.build_streaming_audio_graph_encoder(unit_frames=24) is True
    assert thinker._duplex_audio_cuda_graph_encoder.max_batch == 3
    replay = mocker.spy(thinker._duplex_audio_cuda_graph_encoder, "_replay")

    graph_caches, eager_caches = [None] * 4, [None] * 4
    previous_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for round_index, frames_per_session in enumerate(_SCHEDULE):
        active, graph_chunks, eager_chunks = [], [], []
        for session, frames in enumerate(frames_per_session):
            if frames is None:
                continue
            mel = torch.randn((1, N_MELS, frames), generator=torch.Generator().manual_seed(100 * round_index + session))
            extra = dict(prefix_extra_frames=0 if round_index == 0 else 2, suffix_extra_frames=2)
            active.append(session)
            graph_chunks.append(StreamingAudioChunk(mel, graph_caches[session], **extra))
            eager_chunks.append(StreamingAudioChunk(mel, eager_caches[session], **extra))
        outputs, caches = thinker.get_audio_embedding_streaming_batch(graph_chunks)
        expected, reference_caches = reference.get_audio_embedding_streaming_batch(eager_chunks)
        for session, output, cache, want, reference_cache in zip(active, outputs, caches, expected, reference_caches):
            torch.testing.assert_close(output, want, rtol=1e-4, atol=1e-5)
            assert cache.length == reference_cache.length
            torch.testing.assert_close(cache.history(cache.length), reference_cache.history(cache.length))
            graph_caches[session], eager_caches[session] = cache, reference_cache
        # Reusing static graph buffers must not overwrite outputs returned by previous replays.
        for output, saved in previous_outputs:
            torch.testing.assert_close(output, saved, rtol=0, atol=0)
        previous_outputs.extend((output, output.clone()) for output in outputs)
    assert replay.call_count > 0


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_long_audio_graph_matches_fallback_across_cache_reset(mocker) -> None:
    def build(buckets):
        model = _thinker(max_positions=1500).cuda().bfloat16()
        model._enforce_eager = False
        model.config.duplex_audio_encoder_cuda_graph_cache_buckets = buckets
        model.config.duplex_audio_encoder_cuda_graph_batch_sizes = [1]
        assert model.build_streaming_audio_graph_encoder(unit_frames=104)
        return model

    short = [250, 500, 750, 900]
    baseline = build(short)
    extended = build([*short, *range(950, 1450, 50)])
    replay = mocker.spy(extended._duplex_audio_cuda_graph_encoder, "_replay")
    fallback = mocker.spy(baseline._duplex_audio_cuda_graph_encoder, "_replay")
    cache = reference = None
    rng = torch.Generator().manual_seed(42)
    for index in range(31):
        mel = torch.randn((1, N_MELS, 104 if index else 102), generator=rng)
        extra = dict(prefix_extra_frames=2 if index else 0, suffix_extra_frames=2)
        (output,), (cache,) = extended.get_audio_embedding_streaming_batch([StreamingAudioChunk(mel, cache, **extra)])
        (want,), (reference,) = baseline.get_audio_embedding_streaming_batch(
            [StreamingAudioChunk(mel, reference, **extra)]
        )
        assert cache.length == reference.length == (index % 29 + 1) * 50
        torch.testing.assert_close(output, want, rtol=0, atol=0)
        torch.testing.assert_close(cache.history(cache.length), reference.history(reference.length), rtol=0, atol=0)
    assert replay.call_count - fallback.call_count == 10


@pytest.mark.cpu
def test_isolated_graph_rejects_reentry_and_fences_work_on_error(mocker):
    device = torch.device("cuda")
    encoder = mocker.Mock()
    encoder.conv1.weight = SimpleNamespace(device=device, dtype=torch.float32)
    encoder.config = SimpleNamespace(d_model=32, encoder_attention_heads=2)
    encoder.embed_positions.weight = torch.empty(40, 32)
    event = mocker.patch("torch.Event").return_value
    stream = mocker.patch("torch.accelerator.current_stream").return_value
    graph = StreamingAudioGraphEncoder(
        encoder, nn.Identity(), nn.Identity(), unit_frames=24, pool_step=1, isolated_pool=True
    )
    chunk = StreamingAudioChunk(torch.zeros((1, N_MELS, 24)), SimpleNamespace(length=0), 2, 2)

    def reenter(*args):
        graph.encode([chunk])

    replay = mocker.patch.object(graph, "_replay", side_effect=reenter)
    with pytest.raises(RuntimeError, match="Concurrent submissions"):
        graph.encode([chunk])
    replay.assert_called_once()
    stream.wait_event.assert_called_once_with(event)
    stream.record_event.assert_called_once_with(event)

    replay.side_effect = None
    graph.encode([chunk])
    assert replay.call_count == stream.record_event.call_count == 2


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_camera_and_audio_append_matches_serial_eager_on_cuda(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # Deterministic host features, real stage-0 assembly, SigLIP/resampler and streaming Whisper.
    runtime = stage0_vision_runtime()
    del runtime._stage_vision_embeddings
    thinker = runtime.thinker = _thinker()
    vision = SiglipVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=4, patch_size=2
    )
    vision._attn_implementation = "eager"
    thinker.vpm = SiglipVisionTransformer(vision)
    thinker.resampler = Resampler(num_queries=64, embed_dim=24, num_heads=2, kv_dim=32, max_size=(2, 2))
    thinker.resampler.query.normal_()
    thinker.llm = SimpleNamespace(model=SimpleNamespace(embed_tokens=nn.Embedding(256, 24).to("cuda")))
    thinker.eval().to("cuda")
    thinker.config.vision_batch_size = 1
    thinker.vision_packed_encode = True
    thinker.vision_cuda_graph = False
    runtime._batched_audio_encoder_fn = thinker.get_audio_embedding_streaming_batch
    samples = N_MELS * 24
    runtime.processor.get_streaming_chunk_size = lambda: samples
    runtime.processor.process_audio_streaming = lambda pcm, **kwargs: BatchFeature(
        {
            "audio_features": torch.from_numpy(pcm).reshape(1, N_MELS, 24),
            "audio_feature_lens": torch.tensor([24]),
        }
    )

    def process_image(frames, **kwargs):
        pixels = torch.from_numpy(np.array(frames[0])).permute(2, 0, 1).float().div(255)
        return {"pixel_values": [[pixels.reshape(3, 2, 8)]], "tgt_sizes": [[[2, 2]]]}

    runtime.processor.process_image = process_image
    rng = np.random.default_rng(17)
    appends = [
        (rng.normal(size=samples).astype(np.float32), Image.fromarray(rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)))
        for _ in range(4)
    ]

    # An audio-only unit between camera units reuses the same graph on the owner stream.
    appends.insert(3, (rng.normal(size=samples).astype(np.float32), None))

    def run():
        state = _MiniCPMO45Stage0SessionState(session_id="camera")
        results = []
        for pcm, frame in appends:
            out = runtime._stage_prefill_embeddings_only(state, pcm, video_frames=[frame] if frame is not None else [])
            assert out["success"], out
            cache = state.audio_past_key_values
            results.append((out["input_token_ids"], out["inputs_embeds"], cache.history(cache.length).clone()))
        return results

    expected = run()
    thinker._enforce_eager = False
    thinker.config.duplex_overlap_encoders = thinker.vision_cuda_graph = True
    vision_graph = thinker._vision_graph_encoder = VisionGraphEncoder(thinker.vpm, thinker.resampler)
    thinker.config.duplex_audio_encoder_cuda_graph_cache_buckets = [32]
    thinker.config.duplex_audio_encoder_cuda_graph_batch_sizes = [1]
    assert thinker.build_streaming_audio_graph_encoder(unit_frames=24)
    graph = thinker._duplex_audio_cuda_graph_encoder
    replay = graph._replay
    replay_streams = []

    def observe_replay(*args):
        replay_streams.append(torch.accelerator.current_stream(graph.device))
        return replay(*args)

    monkeypatch.setattr(graph, "_replay", observe_replay)
    actual = run()
    assert vision_graph._managers
    side, owner = runtime._audio_side_stream, torch.accelerator.current_stream(graph.device)
    assert side != owner
    assert replay_streams == [side, side, owner, side]
    for (ids, embeds, kv), (want_ids, want_embeds, want_kv) in zip(actual, expected, strict=True):
        assert ids == want_ids
        torch.testing.assert_close(embeds, want_embeds, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(kv, want_kv, rtol=1e-4, atol=1e-5)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("session_mode", "device", "captures"),
    [("duplex", "cuda", 1), ("turn", "cuda", 0), ("duplex", "cpu", 0)],
)
def test_duplex_audio_graphs_capture_while_the_model_loads(monkeypatch, session_mode, device, captures) -> None:
    # Captured in load_weights, the graphs count against the KV budget instead of past it.
    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    nn.Module.__init__(model)
    model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode=session_mode))
    model.thinker = nn.Linear(1, 1)
    calls: list[None] = []
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(build_audio_cuda_graph=lambda: calls.append(None))
    monkeypatch.setattr(
        MiniCPMO45OmniForConditionalGeneration, "_module_device", staticmethod(lambda module: torch.device(device))
    )
    model._capture_duplex_audio_graphs()
    assert len(calls) == captures


@pytest.mark.cpu
def test_streaming_audio_graph_capture_pauses_gc(monkeypatch, mocker) -> None:
    encoder = mocker.Mock()
    encoder.conv1.weight = SimpleNamespace(device=torch.device("cuda"), dtype=torch.float32)
    encoder.config = SimpleNamespace(d_model=32, encoder_attention_heads=2, num_mel_bins=N_MELS)
    encoder.embed_positions.weight = torch.empty(40, 32)
    encoder.layers = [object()]
    mocker.patch("torch.Event")
    graph = StreamingAudioGraphEncoder(
        encoder,
        nn.Identity(),
        nn.Identity(),
        unit_frames=24,
        pool_step=1,
        batch_sizes=(1,),
        cache_buckets=(32,),
        isolated_pool=True,
    )
    graph.device = torch.device("cpu")

    monkeypatch.setattr(torch, "get_device_module", lambda _device: torch.cuda)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "Stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "graph", lambda *_a, **_k: contextlib.nullcontext())

    gc_states: list[bool] = []

    def fake_forward(*_args):
        gc_states.append(gc.isenabled())
        return torch.zeros(1, graph.pooled_length, 32)

    monkeypatch.setattr(graph, "_forward", fake_forward)

    was_enabled = gc.isenabled()
    try:
        gc.enable()
        graph.capture()
        gc_after = gc.isenabled()
    finally:
        (gc.enable if was_enabled else gc.disable)()

    assert gc_states == [True, True, True, False]
    assert gc_after


@pytest.mark.cpu
def test_ascend_eager_skips_paged_graph(mocker):
    runtime = stage0_vision_runtime()
    runtime._colocated_npu_duplex = True
    runtime._whisper_paged_kv = True
    runtime._audio_graph_attempted = True
    runtime.thinker = mocker.Mock(_enforce_eager=True)
    assert runtime._batched_audio_encoder() is None
    runtime.thinker.supports_streaming_audio_batch.assert_not_called()


@pytest.mark.cpu
def test_ascend_capture_failure_is_not_retried_as_ordinary_audio(mocker):
    from vllm_omni.platforms.npu.graph_tools import NPUGraphCaptureError

    runtime = stage0_vision_runtime()
    runtime._colocated_npu_duplex = True
    runtime._whisper_paged_kv = True
    runtime._batched_audio_encoder_fn = mocker.Mock(side_effect=NPUGraphCaptureError("restart"))
    request = _MiniCPMO45AudioEncodeRequest(
        {"audio_features": torch.zeros(1, N_MELS, 102), "audio_feature_lens": torch.tensor([102])},
        _MiniCPMO45Stage0SessionState(session_id="test"),
    )
    with pytest.raises(NPUGraphCaptureError):
        runtime._stage_audio_embeddings_batch([request])


@pytest.mark.cpu
def test_stage0_paged_whisper_wraps_all_sessions(mocker):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_whisper_paged import PagedWhisperHistory

    runtime = stage0_vision_runtime()
    runtime._colocated_npu_duplex = True
    runtime._whisper_paged_kv = True
    thinker = _thinker(max_positions=1500)
    pool = PagedWhisperHistory(thinker.apm)
    graph = SimpleNamespace(history=pool, run=lambda hidden, lengths, batch: hidden)

    def encode(chunks):
        return streaming_audio_encoder.encode_streaming_audio_batch(
            thinker.apm,
            thinker.audio_projection_layer,
            thinker.audio_avg_pooler,
            chunks,
            pool_step=POOL,
            paged_graph=graph,
        )

    runtime._batched_audio_encoder_fn = encode
    single = mocker.patch.object(runtime, "_stage_audio_embeddings", return_value=None)
    states = [_MiniCPMO45Stage0SessionState(session_id=str(i)) for i in range(pool.slots)]
    feature = {"audio_features": torch.zeros(1, N_MELS, 102), "audio_feature_lens": torch.tensor([102])}

    def steps(state, audio, *, seq):
        output = yield _MiniCPMO45AudioEncodeRequest(feature, state)
        return {"success": output is not None}

    runtime._stage_prefill_steps = steps
    for i, state in enumerate(states):
        cache = pool.new_session()
        cache.length = 1450 if i % 2 == 0 else 300
        state.audio_past_key_values = cache
    original = [state.audio_past_key_values for state in states]
    runtime.stage_prefill_batch([(state, None, {"seq": 1}) for state in states])
    single.assert_not_called()
    assert all(state.staged_prefill[1]["success"] for state in states)
    assert runtime._batched_audio_encoder_fn is encode
    active = [state.audio_past_key_values for state in states]
    assert active == original
    assert [cache.length for cache in active] == [50, 350] * (pool.slots // 2)
    assert len(pool._live) == pool.slots


@pytest.mark.cpu
def test_finished_request_releases_paged_history_and_ingress():
    from unittest.mock import Mock

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_ingress_fbank_prefetch import IngressFbankPrefetch
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_whisper_paged import PagedWhisperHistory

    pool = PagedWhisperHistory(_thinker().apm, slots=1)
    old = pool.new_session()
    runtime = stage0_vision_runtime()
    runtime.sessions = {"s": _MiniCPMO45Stage0SessionState(session_id="s", audio_past_key_values=old)}
    runtime._ingress = IngressFbankPrefetch(Mock())
    runtime._ingress.snapshots.update({"s": object(), "other": object()})
    model = SimpleNamespace(
        model=None, _minicpmo45_duplex_request_sessions={"r": "s"}, _minicpmo45_duplex_data_plane_helper=runtime
    )
    MiniCPMO45OmniForConditionalGeneration.on_requests_finished(model, ["r"])
    assert list(runtime._ingress.snapshots) == ["other"]
    replacement = pool.new_session()
    assert replacement.slot == old.slot
    with pytest.raises(ValueError, match="stale"):
        old.to_legacy_cache()


@pytest.mark.cpu
def test_paged_pool_pressure_only_falls_back_for_affected_group(mocker):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_whisper_paged import PagedWhisperPoolFullError

    runtime = stage0_vision_runtime()
    runtime._colocated_npu_duplex = True
    runtime._whisper_paged_kv = True
    batch = runtime._batched_audio_encoder_fn = mocker.Mock(
        side_effect=[PagedWhisperPoolFullError(), ([torch.tensor(3)], [object()])]
    )
    single = mocker.patch.object(runtime, "_stage_audio_embeddings", return_value=torch.tensor(1))
    feature = {"audio_features": torch.zeros(1, N_MELS, 22), "audio_feature_lens": torch.tensor([22])}
    requests = [
        _MiniCPMO45AudioEncodeRequest(feature, _MiniCPMO45Stage0SessionState(session_id=str(i))) for i in range(3)
    ]
    assert runtime._stage_audio_embeddings_batch(requests) == [1, 1, 3]
    assert single.call_count == 2
    assert runtime._batched_audio_encoder_fn is batch


@pytest.mark.cpu
@pytest.mark.parametrize("pool_full", [True, False])
def test_native_batch_across_chunks_without_free_pages(mocker, pool_full):
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_whisper_paged

    runtime = stage0_vision_runtime()
    runtime._colocated_npu_duplex = True
    runtime._whisper_paged_kv = pool_full
    if pool_full:
        paged = runtime._batched_audio_encoder_fn = mocker.Mock(
            side_effect=minicpmo_whisper_paged.PagedWhisperPoolFullError()
        )
    runtime._audio_graph_attempted = True
    pool = mocker.patch.object(minicpmo_whisper_paged, "PagedWhisperHistory")
    single = mocker.patch.object(runtime, "_stage_audio_embeddings")
    caches = [EncoderDecoderCache(DynamicCache(), DynamicCache()) for _ in range(2)]
    runtime.thinker = mocker.Mock(_enforce_eager=False)
    batch = runtime.thinker.get_audio_embedding_streaming_batch
    batch.return_value = ([1, 2], caches)
    feature = {"audio_features": torch.zeros(1, N_MELS, 102), "audio_feature_lens": torch.tensor([102])}
    requests = [
        _MiniCPMO45AudioEncodeRequest(feature, _MiniCPMO45Stage0SessionState(session_id=str(i))) for i in range(2)
    ]
    for _ in range(2):
        assert runtime._stage_audio_embeddings_batch(requests) == [1, 2]
    assert batch.call_count == 2 and batch.call_args.kwargs == {"native_cache": True}
    assert [c.cache for c in batch.call_args.args[0]] == caches
    single.assert_not_called()
    pool.assert_not_called()
    if pool_full:
        paged.assert_called_once()
        assert runtime._batched_audio_encoder_fn is paged


@pytest.mark.cpu
@pytest.mark.parametrize("mixed", [False, True])
@torch.inference_mode()
def test_native_rollover_reuses_pages_without_copying_expired_kv(mocker, mixed):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_whisper_paged import (
        PagedWhisperHistory,
        PagedWhisperSession,
    )

    runtime = stage0_vision_runtime()
    runtime._colocated_npu_duplex = runtime._whisper_paged_kv = True
    thinker = runtime.stage_model = runtime.thinker = _thinker(max_positions=1500)
    pool = PagedWhisperHistory(thinker.apm)
    pool.storage.normal_()
    graph = SimpleNamespace(history=pool)
    runtime._batched_audio_encoder_fn = lambda chunks: streaming_audio_encoder.encode_streaming_audio_batch(
        thinker.apm, thinker.audio_projection_layer, thinker.audio_avg_pooler, chunks, pool_step=POOL, paged_graph=graph
    )
    slots = [pool.new_session() for _ in range(10)]
    requests = []
    expected = []
    for i, slot in enumerate(slots):
        slot.length = 300 if mixed else 1450
        state = _MiniCPMO45Stage0SessionState(session_id=str(i))
        # A new partner still needs a free slot, even when the existing session wraps.
        state.audio_past_key_values = None if i % 2 else slot
        feature = {"audio_features": torch.randn(1, N_MELS, 102), "audio_feature_lens": [torch.tensor([102])]}
        requests.append(_MiniCPMO45AudioEncodeRequest(feature, state))
        expected.append(None if i % 2 else slot.to_legacy_cache())

    convert = mocker.spy(PagedWhisperSession, "to_legacy_cache")
    native = mocker.spy(runtime, "_native_audio_batch")
    for step in (1, 2):
        outputs = runtime._stage_audio_embeddings_batch(requests)
        assert native.call_count == step * (len(slots) // 2)
        assert convert.call_count == (5 if mixed else 0)
        for i, request in enumerate(requests):
            thinker.audio_past_key_values = expected[i]
            reference = thinker.get_audio_embedding_streaming(
                request.batch_feature, use_extra_context=True, prefix_extra_frames=0, suffix_extra_frames=2
            )
            reference_cache = thinker.audio_past_key_values
            assert reference_cache is not None
            expected[i] = reference_cache
            torch.testing.assert_close(outputs[i], reference[0][0], atol=1e-5, rtol=1e-4)
            actual = request.state.audio_past_key_values.self_attention_cache
            for layer, ref in zip(actual.layers, reference_cache.self_attention_cache.layers, strict=True):
                torch.testing.assert_close(layer.keys, ref.keys, atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(layer.values, ref.values, atol=1e-5, rtol=1e-4)
        if step == 1:
            reused = [pool.new_session() for _ in requests[::2]]
            assert {s.slot for s in reused} == set(range(0, len(slots), 2))
            pool.storage.zero_()
