# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Session A joint Toxic Review fixes (SHM, Stage 1, Stage 2)."""

from __future__ import annotations

import os
import tempfile
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import _u8_bytes_equal
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
    _STOP_INDEX_CACHE,
    _STOP_INDEX_CACHE_MAX,
    _stop_index_tensor,
)
from vllm_omni.model_executor.stage_input_processors import minicpmo_5_5 as proc55
from vllm_omni.utils.seeded_exponential import fill_exponential_steps

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_minicpmo55_tts2code2wav_exports_update_streaming_prompt_for_condition() -> None:
    """Ensure Stage 1->2 streaming prompt update hook is exposed on tts2code2wav."""
    assert hasattr(proc55.tts2code2wav, "update_streaming_prompt_for_condition")
    assert (
        proc55.tts2code2wav.update_streaming_prompt_for_condition
        is proc55.tts2code2wav_async_chunk.update_streaming_prompt_for_condition
    )


@pytest.mark.cpu
def test_shm_corrupt_atomic_returns_none() -> None:
    """Corrupt unlinked atomic SHM payloads must return None without counting as a get."""
    with tempfile.TemporaryDirectory() as tmpdir:
        conn = SharedMemoryConnector({})
        conn._atomic_dir = tmpdir
        try:
            conn.shm_directory = tmpdir
            bad_key = "corrupt_key"
            bad_path = os.path.join(tmpdir, conn._shm_name(bad_key))
            os.makedirs(os.path.dirname(bad_path), exist_ok=True)
            with open(bad_path, "wb") as f:
                f.write(b"not-valid-serialized-payload")
            assert conn._consume_atomic(bad_key) is None
            assert conn.health()["gets"] == 0
            assert not os.path.exists(bad_path)
        finally:
            conn.close()


@pytest.mark.cpu
def test_serialization_readonly_av_roundtrip_and_datetime64() -> None:
    """Decoded ndarrays stay zero-copy read-only for diffusion A/V, and datetime64 round-trips."""
    video = np.arange(4 * 8 * 8 * 3, dtype=np.uint8).reshape(4, 8, 8, 3)
    audio = np.linspace(-0.5, 0.5, 64, dtype=np.float32)
    decoded = OmniSerializer.deserialize(OmniSerializer.serialize({"video": video, "audio": audio}))
    assert not decoded["video"].flags.writeable
    assert not decoded["audio"].flags.writeable
    assert np.array_equal(decoded["video"], video)
    assert np.array_equal(decoded["audio"], audio)

    dt = np.array(["2026-12-29", "2026-12-30"], dtype="datetime64[D]")
    dt_decoded = OmniSerializer.deserialize(OmniSerializer.serialize(dt))
    assert np.array_equal(dt_decoded, dt)


@pytest.mark.cpu
def test_seeded_exponential_cpu_fallback_and_zero_numel() -> None:
    """fill_exponential_steps must safely handle CPU tensors and zero-numel tensors."""
    gens = [torch.Generator(device="cpu").manual_seed(123 + i) for i in range(3)]
    out = torch.empty((2, 3, 4), dtype=torch.float32, device="cpu")
    fill_exponential_steps(out, tuple(gens))
    assert torch.isfinite(out).all()
    assert (out > 0).all()

    empty = torch.empty((2, 3, 0), dtype=torch.float32, device="cpu")
    fill_exponential_steps(empty, tuple(gens))
    assert empty.numel() == 0


@pytest.mark.cpu
def test_u8_bytes_equal_native_memoryview_detects_single_byte_diff() -> None:
    """_u8_bytes_equal uses CPython memoryview C memcmp and detects single-byte diffs."""
    a = np.arange(4096, dtype=np.uint8)
    b = a.copy()
    assert _u8_bytes_equal(a, b) is True
    b[2047] ^= 1
    assert _u8_bytes_equal(a, b) is False


@pytest.mark.cpu
def test_stop_index_cache_is_bounded_lru_and_non_inference() -> None:
    """_STOP_INDEX_CACHE must cap size at _STOP_INDEX_CACHE_MAX and store non-inference tensors."""
    assert isinstance(_STOP_INDEX_CACHE, OrderedDict)
    saved = list(_STOP_INDEX_CACHE.items())
    try:
        _STOP_INDEX_CACHE.clear()
        with torch.inference_mode():
            for i in range(_STOP_INDEX_CACHE_MAX + 20):
                t = _stop_index_tensor((i, i + 1), torch.device("cpu"))
                assert not t.is_inference()
        assert len(_STOP_INDEX_CACHE) == _STOP_INDEX_CACHE_MAX
    finally:
        _STOP_INDEX_CACHE.clear()
        _STOP_INDEX_CACHE.update(saved)


@pytest.mark.cpu
def test_dit_fused_short_att_cache_raises_value_error() -> None:
    """blocks_forward_chunk_fused must reject att_cache shorter than len(blocks)."""
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.dit_fused import blocks_forward_chunk_fused

    fake_block = SimpleNamespace(
        attn=SimpleNamespace(num_heads=2, head_dim=8),
        norm1=SimpleNamespace(eps=1e-5),
        conv_block=SimpleNamespace(conv1=SimpleNamespace(kernel_size=(3,), dilation=(1,))),
    )
    fake_estimator = SimpleNamespace(
        in_proj=lambda t: t,
        blocks=[fake_block, fake_block],
    )
    x = torch.zeros((2, 16, 4), dtype=torch.float32)
    time_emb = torch.zeros((2, 16), dtype=torch.float32)
    cnn_cache = torch.zeros((2, 2, 16, 2), dtype=torch.float32)
    cnn_buf = torch.zeros_like(cnn_cache)
    att_buf = torch.zeros((2, 2, 2, 2, 8, 8), dtype=torch.float32)
    mod = torch.zeros((2, 9, 1, 1, 16), dtype=torch.float32)
    with pytest.raises(ValueError, match="att_cache"):
        blocks_forward_chunk_fused(
            fake_estimator,
            x,
            time_emb,
            None,
            cnn_cache,
            [None],  # shorter than depth=2
            cnn_buf,
            att_buf,
            [4],
            modulation=mod,
        )


@pytest.mark.cpu
def test_graph_wrapper_disable_syncs_streams_and_resets_graphs() -> None:
    """_F0PredictorGraphWrapper and _FastBvSourceGraphWrapper _disable must sync and reset."""
    from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import (
        _F0PredictorGraphWrapper,
        _FastBvSourceGraphWrapper,
    )

    for wrapper in (_F0PredictorGraphWrapper(lambda x, finalize=False: x), _FastBvSourceGraphWrapper()):
        s_primary, s_side = Mock(), Mock()
        g = Mock()
        wrapper._streams[0] = (s_primary, s_side)
        wrapper._graphs[("k",)] = (g, None, None)
        wrapper._disable()
        s_primary.synchronize.assert_called_once()
        s_side.synchronize.assert_called_once()
        g.reset.assert_called_once()
        assert len(wrapper._graphs) == 0
        assert len(wrapper._streams) == 0


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_fill_exponential_rows_shared_generator_parity() -> None:
    """Shared or default CUDA generators must match sequential Torch draws and final state."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from vllm_omni.utils.seeded_exponential import fill_exponential_rows

    dev_idx = torch.accelerator.current_device_index()
    default_gen = torch.cuda.default_generators[dev_idx]
    device = default_gen.device
    vocab = 1024
    # 1. Default global CUDA generator ([None, None])
    saved_state = default_gen.get_state()
    try:
        default_gen.manual_seed(12345)
        ref0 = torch.empty((1, vocab), device=device, dtype=torch.float32).exponential_(1.0)
        ref1 = torch.empty((1, vocab), device=device, dtype=torch.float32).exponential_(1.0)
        ref_state = default_gen.get_state()

        default_gen.manual_seed(12345)
        out = torch.empty((2, vocab), device=device, dtype=torch.float32)
        assert fill_exponential_rows(out, [None, None]) is out
        assert torch.equal(out[0], ref0[0])
        assert torch.equal(out[1], ref1[0])
        assert torch.equal(default_gen.get_state(), ref_state)

        # 2. Repeated explicit generator ([g, g])
        g_ref = torch.Generator(device=device).manual_seed(67890)
        g_ref0 = torch.empty((1, vocab), device=device, dtype=torch.float32).exponential_(1.0, generator=g_ref)
        g_ref1 = torch.empty((1, vocab), device=device, dtype=torch.float32).exponential_(1.0, generator=g_ref)
        g_ref_state = g_ref.get_state()

        g_test = torch.Generator(device=device).manual_seed(67890)
        out2 = torch.empty((2, vocab), device=device, dtype=torch.float32)
        assert fill_exponential_rows(out2, [g_test, g_test]) is out2
        assert torch.equal(out2[0], g_ref0[0])
        assert torch.equal(out2[1], g_ref1[0])
        assert torch.equal(g_test.get_state(), g_ref_state)
    finally:
        default_gen.set_state(saved_state)


@pytest.mark.cpu
def test_minicpmo55_code2wav_turn_mode_keeps_device_codec_transfer() -> None:
    """Turn mode (BatchedToken2Wav) must keep CUDA codec transfer; only Duplex CausalVocoder stays on CPU."""
    from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import CausalVocoder, MiniCPMO55Code2Wav

    model = MiniCPMO55Code2Wav.__new__(MiniCPMO55Code2Wav)
    model._batched_turn = False
    model.backend = CausalVocoder.__new__(CausalVocoder)
    assert model._keep_codec_tokens_on_cpu is True

    model._batched_turn = True
    assert model._keep_codec_tokens_on_cpu is False

    model._batched_turn = False
    model.backend = object()
    assert model._keep_codec_tokens_on_cpu is False


@pytest.mark.cpu
def test_causal_vocoder_cuda_graphs_false_skips_turbo_and_causal_graphs(monkeypatch, tmp_path) -> None:
    """Explicit cuda_graphs=False (tts_causal_cuda_graphs: false) must disable all graph capture."""
    import sys
    from types import ModuleType, SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_5_5 import causal_graphs, code2wav

    fake_stepaudio = ModuleType("stepaudio2")

    class _DummyDecoder:
        def __init__(self, *_a, **_k):
            self.prefix_wave_notch = None
            self.flow = SimpleNamespace(pre_lookahead_len=3)
            self.bounded_vocoder = SimpleNamespace(block_frames=64)

    fake_stepaudio.Token2wav = _DummyDecoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stepaudio2", fake_stepaudio)
    monkeypatch.setattr(code2wav, "_is_real_cuda_decoder", lambda _d: True)
    monkeypatch.setattr(code2wav.CausalVocoder, "_size_solver_workspace", lambda self: None)

    calls: list[str] = []
    monkeypatch.setattr(causal_graphs, "enable_causal_graphs", lambda *_a, **_k: calls.append("causal"))
    monkeypatch.setattr(code2wav.CausalVocoder, "_init_cuda_turbo", lambda self, **_k: calls.append("turbo"))

    code2wav.CausalVocoder(tmp_path / "m", cuda_graphs=False)
    assert calls == []

    code2wav.CausalVocoder(tmp_path / "m", cuda_graphs=None)
    assert calls == ["turbo"]

    calls.clear()
    code2wav.CausalVocoder(tmp_path / "m", cuda_graphs=True)
    assert calls == ["causal"]


@pytest.mark.cpu
def test_async_stage2_nonfinite_audio_isolated_by_request() -> None:
    """A NaN waveform in one request must fail only that request while sibling audio arrives intact."""
    from types import SimpleNamespace

    from vllm.v1.engine import FinishReason
    from vllm.v1.request import RequestStatus

    from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import _WorkItem
    from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import CausalVocoder, MiniCPMO55Code2Wav, _TurnState
    from vllm_omni.outputs import OmniModelRunnerOutput
    from vllm_omni.worker.omni_generation_model_runner import OmniGenerationAsyncOutput

    # 1. Verify _synthesize maps cuda_indices through active_indices -> output_index with an empty row.
    model = MiniCPMO55Code2Wav.__new__(MiniCPMO55Code2Wav)
    model._batched_turn = False
    model._emit_cuda_audio_async = True
    backend = CausalVocoder.__new__(CausalVocoder)
    valid_audio = torch.tensor([0.25, -0.5, 0.75], dtype=torch.float32)
    nan_audio = torch.tensor([0.1, float("nan"), 0.2], dtype=torch.float32)
    # Row 0 is unstarted/empty (skipped from active), row 1 is valid, row 2 has NaN.
    items = [
        _WorkItem(
            output_index=0,
            state_id="r0",
            request_id="r0",
            cache_epoch=0,
            chunk_seq=0,
            prompt_cache_id="p",
            prompt_wav="w",
            last_chunk=False,
            tokens=torch.empty(0, dtype=torch.long),
            previous=None,
            runtime_prompt_key=None,
            duplex_epoch=0,
            duplex_turn_id=-1,
            segment_text_utf8=torch.empty(0, dtype=torch.uint8),
            tts_is_last_chunk=False,
            segment_end=False,
            turn_end=False,
            has_payload=True,
        ),
        _WorkItem(
            output_index=1,
            state_id="r1",
            request_id="r1",
            cache_epoch=0,
            chunk_seq=0,
            prompt_cache_id="p",
            prompt_wav="w",
            last_chunk=True,
            tokens=torch.tensor([1, 2], dtype=torch.long),
            previous=None,
            runtime_prompt_key=None,
            duplex_epoch=0,
            duplex_turn_id=-1,
            segment_text_utf8=torch.empty(0, dtype=torch.uint8),
            tts_is_last_chunk=True,
            segment_end=True,
            turn_end=True,
            has_payload=True,
        ),
        _WorkItem(
            output_index=2,
            state_id="r2",
            request_id="r2",
            cache_epoch=0,
            chunk_seq=0,
            prompt_cache_id="p",
            prompt_wav="w",
            last_chunk=True,
            tokens=torch.tensor([3, 4], dtype=torch.long),
            previous=None,
            runtime_prompt_key=None,
            duplex_epoch=0,
            duplex_turn_id=-1,
            segment_text_utf8=torch.empty(0, dtype=torch.uint8),
            tts_is_last_chunk=True,
            segment_end=True,
            turn_end=True,
            has_payload=True,
        ),
    ]

    def _fake_decode_batch(active_items, *, async_cuda_audio=False):
        assert async_cuda_audio is True and len(active_items) == 2
        backend._last_async_finite_check = ([0, 1], torch.tensor([True, False], dtype=torch.bool))
        return [
            (valid_audio, _TurnState({}, {}, started=True)),
            (nan_audio, _TurnState({}, {}, started=True)),
        ]

    backend.decode_batch = _fake_decode_batch  # type: ignore[method-assign]
    model.backend = backend
    outputs = [torch.empty(0, dtype=torch.float32) for _ in items]
    model._synthesize(items, outputs)
    assert model._pending_async_finite_check is not None
    req_indices, flags, reason = model._pending_async_finite_check
    assert req_indices == [1, 2]
    assert flags.tolist() == [True, False]
    assert reason == "Causal vocoder returned non-finite audio"

    # 2. Verify OmniGenerationAsyncOutput isolates only req 2 into request_errors without dropping req 1 audio.
    runner_out = OmniModelRunnerOutput(
        req_ids=["r0", "r1", "r2"],
        sampled_token_ids=[[], [], []],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[None, None, None],
        pending_generation_req_ids={"r2"},
    )
    async_out = object.__new__(OmniGenerationAsyncOutput)
    async_out.model_runner_output = runner_out
    async_out.num_reqs = 3
    async_out.finalize_output = None
    async_out.pending_aux_output = None
    async_out.copy_event = SimpleNamespace(synchronize=lambda: None)
    async_out._event_pool = None
    async_out._event_pool_lock = None
    async_out._has_fault = None
    async_out._finite_slab = None
    async_out._finite_req_indices = req_indices
    async_out._finite_check_cpu = flags
    async_out._finite_error_reason = reason
    async_out.multimodal_outputs_cpu = {"audio": [outputs[0], outputs[1], outputs[2]]}

    materialized = async_out._materialize_output()
    assert materialized.request_errors == {"r2": "Causal vocoder returned non-finite audio"}
    assert "r2" not in materialized.pending_generation_req_ids
    assert materialized.multimodal_outputs is not None
    assert torch.equal(materialized.multimodal_outputs[1]["audio"], valid_audio)
    assert materialized.multimodal_outputs[2] == {}

    # 3. Verify OmniGenerationScheduler propagates FinishReason.ERROR only for r2 while r1 emits valid audio.
    class _FakeReq:
        def __init__(self, rid: str) -> None:
            self.request_id = rid
            self.client_index = 0
            self.status = RequestStatus.RUNNING
            self.resumable = False
            self.stop_reason: str | None = None
            self.num_prompt_tokens = 1
            self.num_computed_tokens = 1
            self.prompt_token_ids = [1]
            self.has_encoder_inputs = False
            self.sampling_params = None
            self.num_nans_in_logits = 0
            self.num_stale_output_tokens = 0
            self.num_in_flight_tokens = 1
            self.num_output_placeholders = 0
            self.num_output_placeholder_steps = 0
            self.trace_headers = None

        def take_events(self) -> list[object]:
            return []

        def is_finished(self) -> bool:
            return self.status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_ERROR)

        def get_finished_reason(self) -> FinishReason | None:
            if self.status == RequestStatus.FINISHED_ERROR:
                return FinishReason.ERROR
            if self.status == RequestStatus.FINISHED_STOPPED:
                return FinishReason.STOP
            return None

        def take_prefill_stats(self):
            return None

    sched = object.__new__(OmniGenerationScheduler)
    sched.requests = {rid: _FakeReq(rid) for rid in ("r0", "r1", "r2")}
    sched.running = list(sched.requests.values())
    sched.waiting = []
    sched.kv_cache_manager = SimpleNamespace(estimate_cached_tokens=lambda _r: 0, take_events=lambda: [])
    sched.connector = None
    sched.ec_connector = None
    sched.aux_output_connector = None
    sched.input_coordinator = None
    sched.async_chunk = False
    sched._supports_pending_generation = False
    sched._native_data_plane = False
    sched._pending_finish_reqs = []
    sched._pending_chunk_error_outputs = []
    sched._generation_pending_inputs = set()
    sched.perf_metrics = None
    sched.grammar_compile_error_reqs = {}
    sched.model_config = SimpleNamespace(async_chunk=False)
    sched._maybe_decode_pooling_output = lambda _r, _p: None
    sched._handle_stopped_request = lambda _r: True
    sched._free_request = lambda _r: (None, None)
    sched._remove_stopped_requests_from_queues = lambda *_a, **_k: None
    sched._handle_failed_kv_load_outputs = lambda *_a, **_k: None
    sched._publish_kv_cache_events = lambda: None
    sched._attach_finished_request_sets = lambda *_a, **_k: None
    sched._attach_scheduler_stats = lambda *_a, **_k: None
    sched._capture_omni_connector_output = lambda *_a, **_k: None
    sched.make_stats = lambda *_a, **_k: None

    sched_out = SimpleNamespace(
        num_scheduled_tokens={"r0": 1, "r1": 1, "r2": 1},
        scheduled_spec_decode_tokens={},
        kv_connector_metadata=None,
    )
    engine_outputs = sched.update_from_output(sched_out, materialized)
    by_id = {out.request_id: out for out in engine_outputs[0].outputs}
    assert by_id["r1"].finish_reason == FinishReason.STOP
    assert torch.equal(by_id["r1"].multimodal_output["audio"], valid_audio)
    assert by_id["r2"].finish_reason == FinishReason.ERROR
    assert by_id["r2"].stop_reason == "Causal vocoder returned non-finite audio"
    assert by_id["r2"].multimodal_output is None
