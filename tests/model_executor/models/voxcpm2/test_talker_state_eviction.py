# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for VoxCPM2 talker per-request state lifecycle."""

from __future__ import annotations

import contextlib
import functools
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.helpers.device import DEVICE_MODULE, DEVICE_TYPE
from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model]

torch = pytest.importorskip("torch")  # noqa: F811 — guard import for optional torch envs


@functools.lru_cache(maxsize=1)
def _voxcpm2_talker_mod():
    """Defer talker import (pulls vLLM model_executor) until first use."""
    from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
        VoxCPM2TalkerForConditionalGeneration,
        _RequestState,
        _VoxCPM2RuntimeConfig,
    )

    return VoxCPM2TalkerForConditionalGeneration, _RequestState, _VoxCPM2RuntimeConfig


def _make_bare_talker():
    VoxCPM2TalkerForConditionalGeneration, _, _ = _voxcpm2_talker_mod()
    talker = VoxCPM2TalkerForConditionalGeneration.__new__(VoxCPM2TalkerForConditionalGeneration)
    talker._active_states = {}
    talker._current_request_id = None
    talker._pending_requests = []
    talker._results_queue = []
    talker._audio_queue = []
    talker._deferred_cleanup_ids = set()
    talker._max_batch_size = 4
    talker._active_state_warn_threshold = 512
    talker._active_state_warned = False
    talker._enable_profiling = False
    talker._audio_emit_every = 1
    talker._vae_decode_every = 1
    # __new__ bypasses __init__, which normally derives this from the
    # deployment dtype; collect/decode paths read it unconditionally.
    talker._vae_dtype = torch.float32
    talker._enable_delayed_audio_copy = False
    talker._delayed_audio_copy_use_events = False
    talker._coalesce_audio_d2h = False
    talker._enable_batched_vae_decode = False
    # __new__ bypasses __init__, so the soft-limiter switch resolved from
    # VLLM_OMNI_SPEECH_SOFT_LIMIT is missing; these tests assert the raw
    # mock decoder samples, so keep the limiter off here (its own behavior
    # is covered by test_soft_limit.py).
    talker._soft_limit_enabled = False
    talker._audio_copy_stream = None
    talker._enable_vae_cuda_graph = False
    talker._enable_cfm_cuda_graph = False
    talker._enable_cfm_prealloc_output = False
    talker._enable_batched_cfm = True
    talker._deterministic_cfm_noise = False
    talker._cfm_buffers = None
    talker._last_audio_output_req_ids = []
    talker._batched_fsq_fusion_max_batch = 32
    # Added in VoxCPM2TalkerForConditionalGeneration.__init__; set to
    # default (False) to avoid AttributeError when test exercises forward
    # path that checks this flag.
    talker._enable_unified_decode_graph = False
    return talker


def _seed_cached_decode(talker, req_id: str):
    _, _RequestState, _ = _voxcpm2_talker_mod()
    state = _RequestState(request_id=req_id)
    state.prefill_completed = True
    state.decode_step_count = 5
    talker._active_states[req_id] = state
    return state


class _FakeStream:
    def __init__(self, device=None) -> None:
        self.waited: list[Any] = []

    def wait_event(self, event) -> None:
        self.waited.append(event)

    def wait_stream(self, stream) -> None:
        self.waited.append(stream)

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


class _FakeEvent:
    def __init__(self) -> None:
        self.recorded_on: Any = "unrecorded"

    def record(self, stream=None) -> None:
        self.recorded_on = stream

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


class _FakeDeviceModule:
    """Stands in for ``torch.cuda`` / ``torch.npu`` so the async host-copy paths run on CPU tensors."""

    Stream = _FakeStream
    Event = _FakeEvent

    def __init__(self) -> None:
        self.current = _FakeStream()
        self.entered: list[_FakeStream] = []

    def current_stream(self, device=None) -> _FakeStream:
        return self.current

    @contextlib.contextmanager
    def stream(self, stream: _FakeStream):
        self.entered.append(stream)
        yield


def _use_async_host_copies(monkeypatch):
    """Report an NPU platform whose device is the CPU, and record how host copies are made."""
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_type", "cpu")
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    device_module = _FakeDeviceModule()
    monkeypatch.setattr(torch, "get_device_module", lambda device=None: device_module)
    calls = SimpleNamespace(pinned=[], non_blocking=[], record_stream=[])
    empty, copy_ = torch.empty, torch.Tensor.copy_

    def recording_empty(*args, pin_memory=False, **kwargs):
        calls.pinned.append(pin_memory)
        return empty(*args, **kwargs)

    def recording_copy(self, src, non_blocking=False):
        calls.non_blocking.append(non_blocking)
        return copy_(self, src, non_blocking)

    monkeypatch.setattr(torch, "empty", recording_empty)
    monkeypatch.setattr(torch.Tensor, "copy_", recording_copy)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: calls.record_stream.append(stream))
    return device_module, calls


class TestStateEvictionContract:
    @pytest.mark.cpu
    def test_eager_optimizations_do_not_require_torch_inductor(self, monkeypatch) -> None:
        from vllm_omni.model_executor.models.voxcpm2 import voxcpm2_talker as tk

        class FakeEstimator:
            pass

        class FakeFeatDecoder:
            def __init__(self, estimator) -> None:
                self.estimator = estimator
                self.mean_mode = False

        class FakeTTS:
            def __init__(self, estimator) -> None:
                self.feat_decoder = FakeFeatDecoder(estimator)

        talker = _make_bare_talker()
        estimator = FakeEstimator()
        talker._tts = FakeTTS(estimator)
        _, _, RuntimeConfig = _voxcpm2_talker_mod()
        talker._runtime_config = RuntimeConfig()
        talker._enable_torch_compile = False

        applied: list[str] = []

        def install_qkv(*_args, **_kwargs) -> int:
            applied.append("qkv")
            return 12

        def install_mlp(*_args, **_kwargs) -> int:
            applied.append("mlp")
            return 12

        def install_zero_dt(*_args, **_kwargs) -> bool:
            applied.append("zero_dt")
            return True

        monkeypatch.setattr(
            tk,
            "_install_locdit_fused_qkv",
            install_qkv,
        )
        monkeypatch.setattr(
            tk,
            "_install_locdit_fused_mlp",
            install_mlp,
        )
        monkeypatch.setattr(
            tk,
            "_install_locdit_zero_dt_cache",
            install_zero_dt,
        )

        talker._setup_execution_optimizations()

        assert applied == ["qkv", "mlp", "zero_dt"]
        assert talker._eager_optimizations_applied is True
        assert not hasattr(estimator, "_compiled")

    @pytest.mark.cpu
    def test_profiler_drops_invalid_accelerator_graph_events(self, monkeypatch) -> None:
        from vllm_omni.model_executor.models.voxcpm2 import voxcpm2_talker as tk

        timer = tk._PerfTimer(enabled=False)
        timer._enabled = True

        class InvalidEvent:
            def elapsed_time(self, _end) -> float:
                raise RuntimeError("event recorder null")

        timer._pairs.append(("captured", InvalidEvent(), object()))
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

        assert timer.breakdown() == ""
        assert timer._pairs == []

    @pytest.mark.cpu
    def test_profiler_disables_device_without_timing_events(self, monkeypatch) -> None:
        from vllm_omni.model_executor.models.voxcpm2 import voxcpm2_talker as tk

        class DeviceWithoutEvents:
            pass

        monkeypatch.setattr(
            torch,
            "get_device_module",
            lambda _device: DeviceWithoutEvents(),
        )

        timer = tk._PerfTimer(enabled=True)
        timer.start("cpu")

        assert timer._enabled is False
        assert timer._device_module is None
        assert timer._starts == {}

    @pytest.mark.cpu
    def test_runtime_config_normalizes_mutually_exclusive_paths(self) -> None:
        _, _, RuntimeConfig = _voxcpm2_talker_mod()

        cfg = RuntimeConfig(
            enable_batched_cfm=True,
            enable_cfm_cuda_graph=True,
            enable_cfm_prealloc_output=True,
            enable_batched_vae_decode=True,
            enable_delayed_audio_copy=True,
        )._normalized()

        assert cfg.enable_batched_cfm is True
        assert cfg.enable_cfm_cuda_graph is False
        assert cfg.enable_cfm_prealloc_output is False
        # The legacy batched VAE decoder is resolved by the talker against the
        # actual graph condition and the delayed-copy incompatibility, so the
        # config keeps the configured value (see the talker wiring tests).
        assert cfg.enable_batched_vae_decode is True
        assert cfg.enable_delayed_audio_copy is True

    @pytest.mark.cpu
    def test_pending_requests_is_not_used_for_eviction(self) -> None:
        talker = _make_bare_talker()

        cached_ids = [f"req-{i}" for i in range(4)]
        for rid in cached_ids:
            _seed_cached_decode(talker, rid)

        walked_so_far = ["req-new", cached_ids[0], cached_ids[1]]
        talker._pending_requests = [(rid, False, None, 0) for rid in walked_so_far]

        for rid in cached_ids:
            assert rid in talker._active_states
            assert talker._active_states[rid].prefill_completed is True

    @pytest.mark.cpu
    def test_compute_logits_does_not_sync_stop_bool_on_default_path(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker.config = SimpleNamespace(vocab_size=4)
        state = RState(request_id="req", precomputed_stop_logits=torch.tensor([[0.0, 1.0]]))
        talker._active_states["req"] = state
        talker._results_queue = [("req", state.precomputed_stop_logits)]

        logits = talker.compute_logits(torch.zeros(1, 1))

        assert logits[0, 0] == 0.0
        assert logits[0, 1] == 1.0
        assert state.is_stopping is False
        assert state.precomputed_stop_logits is None
        assert state.precomputed_is_stopping is None

    @pytest.mark.cpu
    def test_compute_logits_reuses_cached_stop_bool_from_sparse_audio_path(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker.config = SimpleNamespace(vocab_size=4)
        state = RState(
            request_id="req",
            precomputed_stop_logits=torch.tensor([[0.0, 1.0]]),
            precomputed_is_stopping=True,
        )
        talker._active_states["req"] = state
        talker._results_queue = [("req", state.precomputed_stop_logits)]

        logits = talker.compute_logits(torch.zeros(1, 1))

        assert logits[0, 0] == 0.0
        assert logits[0, 1] == 1.0
        assert state.is_stopping is True
        assert state.precomputed_stop_logits is None
        assert state.precomputed_is_stopping is None

    @pytest.mark.cpu
    def test_stop_precompute_reads_synchronously_without_cuda_or_npu(self, monkeypatch) -> None:
        from vllm_omni.platforms import current_omni_platform

        monkeypatch.setattr(current_omni_platform, "device_type", "cpu")
        monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._vae_decode_every = 3
        states = [
            RState(request_id="stop", precomputed_stop_logits=torch.tensor([[0.0, 1.0]])),
            RState(request_id="keep", precomputed_stop_logits=torch.tensor([[1.0, 0.0]])),
        ]

        talker._precompute_stop_flags_for_audio_collect(states)

        assert getattr(talker, "_stop_mask_stream", None) is None
        assert [state.pending_stop_mask_event for state in states] == [None, None]
        assert talker._should_stop_from_cached_logits(states[0]) is True
        assert talker._should_stop_from_cached_logits(states[1]) is False

    @pytest.mark.cpu
    @pytest.mark.parametrize(
        ("device_type", "is_npu", "expected"),
        [("cuda", False, True), ("npu", True, True), ("mps", False, False), ("xpu", False, False)],
    )
    def test_only_cuda_and_npu_copy_to_host_asynchronously(self, monkeypatch, device_type, is_npu, expected) -> None:
        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import _platform_copies_to_host_async
        from vllm_omni.platforms import current_omni_platform

        monkeypatch.setattr(current_omni_platform, "device_type", device_type)
        monkeypatch.setattr(current_omni_platform, "is_npu", lambda: is_npu)

        assert _platform_copies_to_host_async() is expected

    @pytest.mark.cpu
    @pytest.mark.parametrize(
        ("device_type", "is_npu", "expected"),
        [
            ("cuda", False, True),
            ("npu", True, True),
            ("xpu", False, True),
            ("musa", False, True),
            ("mps", False, False),
            ("cpu", False, False),
        ],
    )
    def test_stop_mask_side_stream_platforms(self, monkeypatch, device_type, is_npu, expected) -> None:
        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import _platform_uses_stop_mask_side_stream
        from vllm_omni.platforms import current_omni_platform

        monkeypatch.setattr(current_omni_platform, "device_type", device_type)
        monkeypatch.setattr(current_omni_platform, "is_npu", lambda: is_npu)

        assert _platform_uses_stop_mask_side_stream() is expected

    @pytest.mark.cpu
    def test_stop_precompute_uses_side_stream_and_pinned_copy_on_cuda_or_npu(self, monkeypatch) -> None:
        device_module, calls = _use_async_host_copies(monkeypatch)
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._vae_decode_every = 3
        states = [
            RState(request_id="stop", precomputed_stop_logits=torch.tensor([[0.0, 1.0]])),
            RState(request_id="keep", precomputed_stop_logits=torch.tensor([[1.0, 0.0]])),
        ]

        talker._precompute_stop_flags_for_audio_collect(states)

        side_stream = talker._stop_mask_stream
        copy_done = states[0].pending_stop_mask_event
        assert isinstance(side_stream, _FakeStream)
        assert device_module.entered == [side_stream]
        # The side stream waits on a fork event recorded on the current stream
        # before it reads the stop logits.
        (fork,) = side_stream.waited
        assert isinstance(fork, _FakeEvent)
        assert fork.recorded_on is None
        assert fork is not copy_done
        assert calls.record_stream == [side_stream, side_stream]
        assert calls.pinned == [True]
        assert calls.non_blocking == [True]
        assert [state.pending_stop_mask_event for state in states] == [copy_done, copy_done]
        assert copy_done.recorded_on is side_stream
        assert talker._should_stop_from_cached_logits(states[0]) is True
        assert talker._should_stop_from_cached_logits(states[1]) is False

    @pytest.mark.cpu
    def test_stop_precompute_uses_side_stream_with_blocking_copy_on_xpu_or_musa(self, monkeypatch) -> None:
        from vllm_omni.model_executor.models.voxcpm2 import voxcpm2_talker
        from vllm_omni.platforms import current_omni_platform

        device_module, calls = _use_async_host_copies(monkeypatch)
        # CPU tensors stand in for XPU/MUSA ones: side stream, no pinned copy.
        monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
        monkeypatch.setattr(voxcpm2_talker, "_platform_uses_stop_mask_side_stream", lambda: True)
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._vae_decode_every = 3
        states = [
            RState(request_id="stop", precomputed_stop_logits=torch.tensor([[0.0, 1.0]])),
            RState(request_id="keep", precomputed_stop_logits=torch.tensor([[1.0, 0.0]])),
        ]

        talker._precompute_stop_flags_for_audio_collect(states)

        side_stream = talker._stop_mask_stream
        copy_done = states[0].pending_stop_mask_event
        assert isinstance(side_stream, _FakeStream)
        assert device_module.entered == [side_stream]
        (fork,) = side_stream.waited
        assert fork.recorded_on is None
        assert fork is not copy_done
        assert calls.pinned == [False]
        assert calls.non_blocking == [False]
        assert copy_done.recorded_on is side_stream
        assert talker._should_stop_from_cached_logits(states[0]) is True
        assert talker._should_stop_from_cached_logits(states[1]) is False

    @hardware_test(res={"cuda": "L4", "xpu": "B60"}, num_cards=1)
    def test_batched_stop_precompute_sets_audio_collect_cache(self) -> None:
        if not DEVICE_MODULE.is_available():
            pytest.skip("CUDA is required to exercise batched stop D2H precompute")

        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._audio_emit_every = 2
        states = [
            RState(request_id="stop", precomputed_stop_logits=torch.tensor([[0.0, 1.0]], device=DEVICE_TYPE)),
            RState(request_id="keep", precomputed_stop_logits=torch.tensor([[1.0, 0.0]], device=DEVICE_TYPE)),
        ]

        talker._precompute_stop_flags_for_audio_collect(states)

        # Async contract: the comparison result is staged in pinned memory
        # and resolved lazily through the event-synchronized latch; nothing
        # is latched until a consumer reads it.
        assert states[0].pending_stop_mask_cpu is not None
        assert states[0].pending_stop_mask_event is not None
        assert states[0].precomputed_is_stopping is None
        assert states[1].precomputed_is_stopping is None

        # Pin the synchronization semantics: wrap the recorded event in a
        # counting proxy. If the read path ever skips event.synchronize(),
        # the assertions below fail.
        class _RecordingEvent:
            def __init__(self, inner):
                self._inner = inner
                self.sync_calls = 0

            def synchronize(self):
                self.sync_calls += 1
                self._inner.synchronize()

        recorder = _RecordingEvent(states[0].pending_stop_mask_event)
        states[0].pending_stop_mask_event = recorder
        recorder_keep = states[1].pending_stop_mask_event
        states[1].pending_stop_mask_event = _RecordingEvent(recorder_keep)

        # Resolving must latch the pinned bit, which after
        # event.synchronize() matches stop_logits[:, 1] > stop_logits[:, 0]
        # for each request.
        assert talker._should_stop_from_cached_logits(states[0]) is True
        assert recorder.sync_calls >= 1, "the pinned read must synchronize the copy event first"
        assert states[0].precomputed_is_stopping is True
        assert states[0].is_stopping is True
        assert talker._should_stop_from_cached_logits(states[1]) is False
        assert states[1].precomputed_is_stopping is False
        assert states[1].is_stopping is False

    @hardware_test(res={"cuda": "L4", "xpu": "B60"}, num_cards=1)
    def test_length_limit_discard_synchronizes_and_clears_pending(self) -> None:
        if not DEVICE_MODULE.is_available():
            pytest.skip("CUDA is required to exercise the stop-mask discard path")

        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._audio_emit_every = 2
        states = [
            RState(request_id="limit", precomputed_stop_logits=torch.tensor([[0.0, 1.0]], device=DEVICE_TYPE)),
        ]

        talker._precompute_stop_flags_for_audio_collect(states)
        assert states[0].pending_stop_mask_event is not None

        class _RecordingEvent:
            def __init__(self, inner):
                self._inner = inner
                self.sync_calls = 0

            def synchronize(self):
                self.sync_calls += 1
                self._inner.synchronize()

        recorder = _RecordingEvent(states[0].pending_stop_mask_event)
        states[0].pending_stop_mask_event = recorder

        # The length-limit short-circuit must DISCARD (synchronize + clear)
        # instead of resolving the pending copy: no in-flight DMA may
        # outlive its buffer on this path either.
        states[0].audio_length_limit_reached = True
        assert talker._should_stop_from_cached_logits(states[0]) is True
        assert recorder.sync_calls >= 1, "the discard must synchronize the in-flight copy first"
        assert states[0].pending_stop_mask_cpu is None
        assert states[0].pending_stop_mask_event is None
        assert states[0].precomputed_is_stopping is None, "the discard path must not latch a stop decision"

    @pytest.mark.cpu
    def test_on_requests_finished_defers_cleanup(self) -> None:
        talker = _make_bare_talker()
        _seed_cached_decode(talker, "req-A")
        _seed_cached_decode(talker, "req-B")

        talker.on_requests_finished({"req-A"})

        assert "req-A" in talker._active_states
        assert "req-A" in talker._deferred_cleanup_ids

    @pytest.mark.cpu
    def test_flush_deferred_cleanup_removes_only_finished(self) -> None:
        talker = _make_bare_talker()
        _seed_cached_decode(talker, "req-A")
        _seed_cached_decode(talker, "req-B")
        talker.on_requests_finished(["req-A"])

        talker._flush_deferred_cleanup()

        assert "req-A" not in talker._active_states
        assert "req-B" in talker._active_states
        assert talker._deferred_cleanup_ids == set()

    @pytest.mark.cpu
    def test_current_request_id_cleared_when_matching(self) -> None:
        talker = _make_bare_talker()
        _seed_cached_decode(talker, "req-A")
        talker._current_request_id = "req-A"

        talker.on_requests_finished({"req-A"})
        talker._flush_deferred_cleanup()

        assert talker._current_request_id is None

    @pytest.mark.cpu
    def test_current_request_id_preserved_when_not_finished(self) -> None:
        talker = _make_bare_talker()
        _seed_cached_decode(talker, "req-A")
        _seed_cached_decode(talker, "req-B")
        talker._current_request_id = "req-B"

        talker.on_requests_finished({"req-A"})
        talker._flush_deferred_cleanup()

        assert talker._current_request_id == "req-B"


class TestLeakWarnGuard:
    @pytest.mark.cpu
    def test_warn_fires_once_over_threshold(self, monkeypatch) -> None:
        from vllm_omni.model_executor.models.voxcpm2 import voxcpm2_talker as tk

        calls: list[str] = []

        def _capture(msg, *args, **kwargs):
            calls.append(msg % args if args else msg)

        monkeypatch.setattr(tk.logger, "warning", _capture)

        talker = _make_bare_talker()
        talker._active_state_warn_threshold = 3

        _, RState, _ = _voxcpm2_talker_mod()
        for i in range(4):
            talker._active_states[f"seed-{i}"] = RState(request_id=f"seed-{i}")

        talker._get_or_create_state("new-1")
        talker._get_or_create_state("new-2")

        leak_warnings = [m for m in calls if "cleanup path leak" in m]
        assert len(leak_warnings) == 1
        assert talker._active_state_warned is True


class _NoopPerf:
    def start(self, name: str) -> None:
        pass

    def stop(self, name: str) -> None:
        pass

    def reset(self) -> None:
        pass


class _FakeTTS:
    feat_decoder = SimpleNamespace(estimator=SimpleNamespace(_compiled=False))

    def fsq_layer(self, x: torch.Tensor) -> torch.Tensor:
        return x + 10

    def fusion_concat_proj(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return x[:, :half] * 2 + x[:, half:] * 3

    def feat_encoder(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def enc_to_lm_proj(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(1).mean(dim=1).repeat(1, 4)


class TestChunkedPrefillContract:
    @staticmethod
    def _make_talker(prompt_len: int = 30):
        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import _PrefillInputs

        class FakeTTS:
            def feat_encoder(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def enc_to_lm_proj(self, x: torch.Tensor) -> torch.Tensor:
                return x.squeeze(2)

            def stop_proj(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def stop_actn(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def stop_head(self, x: torch.Tensor) -> torch.Tensor:
                return x[:, :2]

            def lm_to_dit_proj(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def res_to_dit_proj(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class FakeScaffold:
            def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
                return input_ids.to(torch.float32).unsqueeze(-1).repeat(1, 1, 4)

        talker = _make_bare_talker()
        talker._tts = FakeTTS()
        talker.model = FakeScaffold()
        talker.config = SimpleNamespace(bos_token_id=-1, hidden_size=4)
        talker._side_dtype = torch.float32
        talker._get_multichar_zh_split = lambda: {}
        talker._perf = _NoopPerf()
        talker._enable_torch_compile = False
        talker._setup_execution_optimizations = lambda: None
        talker._setup_cfm_buffers = lambda: None
        talker._run_cfm_for_state = lambda *_args: torch.ones(1, 1, 4)

        text_token = torch.arange(prompt_len, dtype=torch.int32).unsqueeze(0)
        audio_feat = torch.zeros(1, prompt_len, 1, 4)
        text_mask = torch.ones(1, prompt_len, dtype=torch.int32)
        audio_mask = torch.zeros(1, prompt_len, dtype=torch.int32)
        talker._build_prefill_inputs = lambda *_args, **_kwargs: _PrefillInputs(
            text_token=text_token,
            audio_feat=audio_feat,
            text_mask=text_mask,
            audio_mask=audio_mask,
        )
        return talker

    @pytest.mark.cpu
    def test_preprocess_slices_full_embeddings_by_request_position(self) -> None:
        talker = self._make_talker()

        _, first, _ = talker.preprocess(
            input_ids=torch.ones(15, dtype=torch.int32),
            input_embeds=None,
            request_id="req",
            text_token_ids=[list(range(29))],
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
        )
        state = talker._active_states["req"]
        state.decode_step_count = 7

        _, second, _ = talker.preprocess(
            input_ids=torch.ones(15, dtype=torch.int32),
            input_embeds=None,
            request_id="req",
            text_token_ids=[list(range(29))],
            _omni_is_prefill=True,
            _omni_num_computed_tokens=15,
        )

        torch.testing.assert_close(first[:, 0], torch.arange(15, dtype=torch.float32))
        torch.testing.assert_close(second[:, 0], torch.arange(15, 30, dtype=torch.float32))
        assert state.decode_step_count == 7
        assert state.is_last_prefill_chunk is True

    @pytest.mark.cpu
    def test_prefill_cache_lifecycle_across_chunks(self) -> None:
        talker = self._make_talker()
        prompt_cache = {"mode": "reference", "ref_audio_feat": torch.ones(1)}
        build_calls = []

        def _build_prompt_cache(**_kwargs):
            build_calls.append(1)
            return prompt_cache

        talker._build_prompt_cache = _build_prompt_cache

        talker.preprocess(
            input_ids=torch.ones(15, dtype=torch.int32),
            input_embeds=None,
            request_id="req",
            text_token_ids=[list(range(29))],
            reference_audio="ref.wav",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
        )
        state = talker._active_states["req"]
        prefill_embeds = state.prefill_embeds
        prefill_masks = state.prefill_masks

        talker.preprocess(
            input_ids=torch.ones(15, dtype=torch.int32),
            input_embeds=None,
            request_id="req",
            text_token_ids=[list(range(29))],
            reference_audio="ref.wav",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=15,
        )

        assert build_calls == [1]
        assert state.prompt_cache is prompt_cache
        assert state.prefill_embeds is prefill_embeds
        assert state.prefill_masks is prefill_masks

        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import _PrefillResidualMeta

        talker._finish_prefill(
            state,
            _PrefillResidualMeta(
                lm_hidden=torch.ones(1, 4),
                prefix_feat_cond=torch.ones(1, 1, 4),
            ),
            res_out=torch.ones(1, 4),
            dev=torch.device("cpu"),
        )

        assert state.prefill_completed is True
        assert state.prompt_cache is None
        assert state.prefill_embeds is None
        assert state.prefill_masks is None
        assert talker._active_states["req"] is state

    @pytest.mark.cpu
    def test_single_token_tail_is_still_prefill(self) -> None:
        talker = self._make_talker()

        _, embeds, _ = talker.preprocess(
            input_ids=torch.ones(1, dtype=torch.int32),
            input_embeds=None,
            request_id="req",
            text_token_ids=[list(range(29))],
            _omni_is_prefill=True,
            _omni_num_computed_tokens=29,
        )
        is_last_prefill_chunk = talker._active_states["req"].is_last_prefill_chunk
        is_prefill = talker._pending_requests[-1][1]
        assert embeds.shape == (1, 4)
        assert embeds[0, 0] == 29
        assert is_prefill is True
        assert is_last_prefill_chunk is True


class TestDecodeBatchContract:
    @pytest.mark.cpu
    def test_forward_skip_pending_prefill_keeps_audio_queue_aligned(self) -> None:
        class FakeScaffold:
            def __call__(self, input_ids, positions, intermediate_tensors, inputs_embeds):
                return torch.zeros(input_ids.shape[0], 4)

        talker = _make_bare_talker()
        talker._perf = _NoopPerf()
        talker._tts = _FakeTTS()
        talker.model = FakeScaffold()
        talker._enable_cuda_graph = False
        talker._cuda_graph_warmup_steps = 0
        talker._cuda_graph_warmup_threshold = 3
        talker._max_cached_graphs = 4
        talker._scaffold_graphs = {}
        talker._residual_graphs = {}
        talker._pending_requests = [("req", False, None, 1)]

        out = talker.forward(
            torch.tensor([1]),
            torch.tensor([0]),
            inputs_embeds=torch.zeros(1, 4),
        )

        torch.testing.assert_close(out, torch.zeros(1, 4))
        assert talker._results_queue == [("req", None)]
        assert talker._audio_queue == [("req", None)]

    def _make_decode_talker(self) -> Any:
        talker = _make_bare_talker()
        talker._perf = _NoopPerf()
        talker._tts = _FakeTTS()
        talker._side_dtype = torch.float32
        talker._patch_size = 2
        talker._feat_dim = 3

        def dit_proj(lm_h: torch.Tensor, res_h: torch.Tensor) -> torch.Tensor:
            return lm_h + 2 * res_h

        def stop_fn(lm_h: torch.Tensor) -> torch.Tensor:
            return torch.stack([lm_h.sum(dim=1), -lm_h.sum(dim=1)], dim=1)

        def run_cfm(dit_h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            return dit_h[:, :1].view(-1, 1, 1) + cond.transpose(1, 2) * 0.1

        talker._dit_proj_fn = dit_proj
        talker._stop_fn = stop_fn
        talker._run_cfm = run_cfm
        talker._run_cfm_for_state = lambda _state, dit_h, cond: talker._run_cfm(dit_h, cond)
        return talker

    def _make_decode_state(self, request_id: str, offset: float):
        _, RState, _ = _voxcpm2_talker_mod()
        state = RState(request_id=request_id)
        state.curr_prefix_feat_cond = torch.arange(6, dtype=torch.float32).reshape(2, 3) + offset
        return state

    @pytest.mark.cpu
    def test_batched_fsq_fusion_matches_per_request_decode_prepare(self) -> None:
        seq_talker = self._make_decode_talker()
        batch_talker = self._make_decode_talker()
        seq_talker._max_decode_steps = 2000
        batch_talker._max_decode_steps = 2000

        seq_states = [self._make_decode_state("req-0", 0.0), self._make_decode_state("req-1", 10.0)]
        batch_states = [self._make_decode_state("req-0", 0.0), self._make_decode_state("req-1", 10.0)]
        for idx, (seq_state, batch_state) in enumerate(zip(seq_states, batch_states, strict=True)):
            prev = torch.full((1, 4), float(idx + 1))
            seq_state.prev_feat_embed = prev.clone()
            batch_state.prev_feat_embed = prev.clone()

        hiddens = [
            torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
            torch.tensor([[5.0, 6.0, 7.0, 8.0]]),
        ]

        expected = [
            seq_talker._prepare_residual_decode(state, hidden, torch.device("cpu"))
            for state, hidden in zip(seq_states, hiddens, strict=True)
        ]
        actual = batch_talker._prepare_residual_decode_batch(batch_states, hiddens, torch.device("cpu"))

        for (expected_res, expected_meta), (actual_res, actual_meta) in zip(expected, actual, strict=True):
            torch.testing.assert_close(actual_res, expected_res)
            torch.testing.assert_close(actual_meta.new_lm_hidden, expected_meta.new_lm_hidden)
        assert [state.decode_step_count for state in batch_states] == [1, 1]

    @pytest.mark.cpu
    def test_batch_decode_matches_per_request_state_updates(self) -> None:
        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
            _DecodeResidualMeta,
        )

        seq_talker = self._make_decode_talker()
        batch_talker = self._make_decode_talker()

        seq_states = [self._make_decode_state("req-0", 0.0), self._make_decode_state("req-1", 10.0)]
        batch_states = [self._make_decode_state("req-0", 0.0), self._make_decode_state("req-1", 10.0)]
        metas = [
            _DecodeResidualMeta(new_lm_hidden=torch.tensor([[1.0, 2.0, 3.0, 4.0]])),
            _DecodeResidualMeta(new_lm_hidden=torch.tensor([[5.0, 6.0, 7.0, 8.0]])),
        ]
        batch_out = torch.tensor([[0.5, 1.0, 1.5, 2.0], [2.5, 3.0, 3.5, 4.0]])

        for state, meta, res_out in zip(seq_states, metas, batch_out, strict=True):
            seq_talker._finish_decode(state, meta, res_out.unsqueeze(0))

        batch_talker._finish_decode_batch(
            [(state, False, meta) for state, meta in zip(batch_states, metas, strict=True)],
            batch_out,
        )

        for expected, actual in zip(seq_states, batch_states, strict=True):
            torch.testing.assert_close(actual.precomputed_stop_logits, expected.precomputed_stop_logits)
            torch.testing.assert_close(actual.curr_embed_for_next, expected.curr_embed_for_next)
            torch.testing.assert_close(actual.prev_feat_embed, expected.prev_feat_embed)
            torch.testing.assert_close(actual.curr_prefix_feat_cond, expected.curr_prefix_feat_cond)
            torch.testing.assert_close(actual.last_audio_patch_gpu, expected.last_audio_patch_gpu)

    @pytest.mark.cpu
    def test_batch_decode_preserves_per_request_cfm_rng_order(self) -> None:
        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
            _DecodeResidualMeta,
        )

        talker = self._make_decode_talker()
        talker._enable_batched_cfm = False
        states = [self._make_decode_state("req-0", 0.0), self._make_decode_state("req-1", 10.0)]
        metas = [
            _DecodeResidualMeta(new_lm_hidden=torch.tensor([[1.0, 2.0, 3.0, 4.0]])),
            _DecodeResidualMeta(new_lm_hidden=torch.tensor([[5.0, 6.0, 7.0, 8.0]])),
        ]
        batch_out = torch.tensor([[0.5, 1.0, 1.5, 2.0], [2.5, 3.0, 3.5, 4.0]])

        captured_noise: list[torch.Tensor] = []
        torch.manual_seed(1234)
        expected_noise = [torch.empty(1, 3, 2).normal_().detach().clone() for _ in states]

        def run_cfm(
            dit_h: torch.Tensor,
            cond: torch.Tensor,
        ) -> torch.Tensor:
            captured_noise.append(torch.empty(1, 3, 2).normal_().detach().clone())
            return dit_h[:, :1].view(-1, 1, 1) + cond.transpose(1, 2) * 0.1

        talker._run_cfm = run_cfm

        torch.manual_seed(1234)
        talker._finish_decode_batch(
            [(state, False, meta) for state, meta in zip(states, metas, strict=True)],
            batch_out,
        )

        assert len(captured_noise) == len(states)
        for actual, expected in zip(captured_noise, expected_noise, strict=True):
            torch.testing.assert_close(actual, expected)


class _FakeAudioVAE:
    decode_chunk_size = 2
    _compiled = False


class _FakeAudioTTS:
    audio_vae = _FakeAudioVAE()


class TestAudioEmitCoalescing:
    @pytest.mark.cpu
    def test_audio_emit_every_accumulates_gpu_chunks_without_changing_order(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._audio_emit_every = 2
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._perf = _NoopPerf()

        values = [torch.tensor([10.0, 11.0]), torch.tensor([99.0, 99.0, 20.0, 21.0])]

        def run_vae_decode(feat: torch.Tensor) -> torch.Tensor:
            return values.pop(0)

        talker._run_vae_decode = run_vae_decode
        state = RState(request_id="req")

        state.last_audio_patch_gpu = torch.tensor([[1.0]])
        assert talker._collect_audio(state) is None
        assert len(state.pending_audio_chunks_gpu) == 1

        state.last_audio_patch_gpu = torch.tensor([[2.0]])
        audio = talker._collect_audio(state)

        torch.testing.assert_close(audio, torch.tensor([10.0, 11.0, 20.0, 21.0]))
        assert state.pending_audio_chunks_gpu == []

    @pytest.mark.cpu
    def test_audio_emit_every_flushes_on_stop(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._audio_emit_every = 8
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._perf = _NoopPerf()
        talker._run_vae_decode = lambda feat: torch.tensor([3.0, 4.0])
        state = RState(request_id="req", precomputed_stop_logits=torch.tensor([[0.0, 1.0]]))

        state.last_audio_patch_gpu = torch.tensor([[1.0]])
        audio = talker._collect_audio(state)

        torch.testing.assert_close(audio, torch.tensor([3.0, 4.0]))
        assert state.pending_audio_chunks_gpu == []

    @pytest.mark.cpu
    def test_vae_decode_every_accumulates_latents_before_decode(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._vae_decode_every = 2
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._perf = _NoopPerf()

        seen_feats = []
        values = [torch.tensor([10.0, 11.0, 20.0, 21.0])]

        def run_vae_decode(feat: torch.Tensor) -> torch.Tensor:
            seen_feats.append(feat.detach().clone())
            return values.pop(0)

        talker._run_vae_decode = run_vae_decode
        state = RState(request_id="req")

        state.last_audio_patch_gpu = torch.tensor([[1.0]])
        assert talker._collect_audio(state) is None
        assert len(state.pending_vae_latents_gpu) == 1
        assert seen_feats == []

        state.last_audio_patch_gpu = torch.tensor([[2.0]])
        audio = talker._collect_audio(state)

        torch.testing.assert_close(audio, torch.tensor([10.0, 11.0, 20.0, 21.0]))
        assert state.pending_vae_latents_gpu == []
        torch.testing.assert_close(seen_feats[0].reshape(-1), torch.tensor([1.0, 2.0]))

    @pytest.mark.cpu
    def test_vae_decode_every_flushes_pending_latent_on_stop(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._vae_decode_every = 4
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._perf = _NoopPerf()
        talker._run_vae_decode = lambda feat: torch.tensor([7.0, 8.0])
        state = RState(request_id="req", precomputed_stop_logits=torch.tensor([[0.0, 1.0]]))

        state.last_audio_patch_gpu = torch.tensor([[1.0]])
        audio = talker._collect_audio(state)

        torch.testing.assert_close(audio, torch.tensor([7.0, 8.0]))
        assert state.pending_vae_latents_gpu == []
        assert state.is_stopping is True

    @pytest.mark.cpu
    def test_batched_vae_decode_collects_ready_requests_in_order(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._enable_batched_vae_decode = True
        talker._coalesce_audio_d2h = True
        talker._vae_decode_every = 2
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._perf = _NoopPerf()

        seen_feats: list[torch.Tensor] = []

        def run_vae_decode(feat: torch.Tensor) -> torch.Tensor:
            seen_feats.append(feat.detach().clone())
            # One output row per request. decode_chunk_size=2, and each ready
            # request has two new latent frames, so the full decoded length is 4.
            return torch.tensor(
                [
                    [[10.0, 11.0, 12.0, 13.0]],
                    [[20.0, 21.0, 22.0, 23.0]],
                ]
            )

        talker._run_vae_decode = run_vae_decode

        ready0 = RState(request_id="ready-0")
        ready0.pending_vae_latents_gpu.append(torch.tensor([[1.0]]))
        ready0.last_audio_patch_gpu = torch.tensor([[2.0]])

        pending = RState(request_id="pending")
        pending.last_audio_patch_gpu = torch.tensor([[99.0]])

        ready1 = RState(request_id="ready-1")
        ready1.pending_vae_latents_gpu.append(torch.tensor([[3.0]]))
        ready1.last_audio_patch_gpu = torch.tensor([[4.0]])

        outputs = talker._collect_audio_batch([ready0, pending, ready1])

        assert list(outputs) == ["ready-0", "pending", "ready-1"]
        torch.testing.assert_close(outputs["ready-0"], torch.tensor([10.0, 11.0, 12.0, 13.0]))
        assert outputs["pending"] is None
        torch.testing.assert_close(outputs["ready-1"], torch.tensor([20.0, 21.0, 22.0, 23.0]))
        assert len(seen_feats) == 1
        torch.testing.assert_close(seen_feats[0].reshape(2, -1), torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        assert pending.pending_vae_latents_gpu
        assert ready0.pending_vae_latents_gpu == []
        assert ready1.pending_vae_latents_gpu == []

    @pytest.mark.cpu
    def test_audio_emit_every_keeps_private_chunk_when_vae_output_storage_is_reused(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._audio_emit_every = 2
        talker._enable_vae_cuda_graph = True
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._perf = _NoopPerf()

        shared_output = torch.empty(4)
        values = [torch.tensor([10.0, 11.0, -1.0, -1.0]), torch.tensor([99.0, 99.0, 20.0, 21.0])]

        def run_vae_decode(feat: torch.Tensor) -> torch.Tensor:
            shared_output.copy_(values.pop(0))
            return shared_output

        talker._run_vae_decode = run_vae_decode
        state = RState(request_id="req")

        state.last_audio_patch_gpu = torch.tensor([[1.0]])
        assert talker._collect_audio(state) is None

        state.last_audio_patch_gpu = torch.tensor([[2.0]])
        audio = talker._collect_audio(state)

        torch.testing.assert_close(audio, torch.tensor([10.0, 11.0, 20.0, 21.0]))

    @pytest.mark.cpu
    def test_audio_emit_every_keeps_private_chunk_when_compiled_vae_reuses_storage(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._audio_emit_every = 2
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._tts.audio_vae._compiled = True
        talker._perf = _NoopPerf()

        shared_output = torch.empty(4)
        values = [torch.tensor([10.0, 11.0, -1.0, -1.0]), torch.tensor([99.0, 99.0, 20.0, 21.0])]

        def run_vae_decode(feat: torch.Tensor) -> torch.Tensor:
            shared_output.copy_(values.pop(0))
            return shared_output

        talker._run_vae_decode = run_vae_decode
        state = RState(request_id="req")

        state.last_audio_patch_gpu = torch.tensor([[1.0]])
        assert talker._collect_audio(state) is None

        state.last_audio_patch_gpu = torch.tensor([[2.0]])
        audio = talker._collect_audio(state)

        torch.testing.assert_close(audio, torch.tensor([10.0, 11.0, 20.0, 21.0]))

    @pytest.mark.cpu
    def test_delayed_audio_copy_reads_synchronously_without_cuda_or_npu(self, monkeypatch) -> None:
        from vllm_omni.platforms import current_omni_platform

        monkeypatch.setattr(current_omni_platform, "device_type", "cpu")
        monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        state = RState(request_id="req")

        talker._enqueue_delayed_audio_copy(state, torch.tensor([1.0, 2.0]))

        (copy,) = state.pending_audio_copies
        assert (copy.async_copy, copy.event, copy.source) == (False, None, None)
        assert talker._audio_copy_stream is None
        torch.testing.assert_close(copy.host, torch.tensor([1.0, 2.0]))

    @pytest.mark.cpu
    def test_delayed_audio_copy_uses_side_stream_and_pinned_copy_on_cuda_or_npu(self, monkeypatch) -> None:
        device_module, calls = _use_async_host_copies(monkeypatch)
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._tts = _FakeAudioTTS()
        talker._delayed_audio_copy_use_events = True
        state = RState(request_id="req")

        talker._enqueue_delayed_audio_copy(state, torch.tensor([1.0, 2.0]))

        (copy,) = state.pending_audio_copies
        copy_stream = talker._audio_copy_stream
        assert isinstance(copy_stream, _FakeStream)
        assert copy_stream.waited == [device_module.current]
        assert device_module.entered == [copy_stream]
        assert calls.pinned == [True]
        assert calls.non_blocking == [True]
        assert calls.record_stream == [copy_stream]
        assert copy.async_copy is True
        assert copy.source is not None
        assert copy.event.recorded_on is copy_stream
        torch.testing.assert_close(copy.host, torch.tensor([1.0, 2.0]))

    @pytest.mark.cpu
    def test_delayed_audio_copy_emits_previous_chunk_and_flushes_on_stop(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._enable_delayed_audio_copy = True
        talker._audio_emit_every = 1
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._perf = _NoopPerf()

        values = [
            torch.tensor([10.0, 11.0]),
            torch.tensor([99.0, 99.0, 20.0, 21.0]),
            torch.tensor([88.0, 88.0, 30.0, 31.0]),
        ]

        def run_vae_decode(feat: torch.Tensor) -> torch.Tensor:
            return values.pop(0)

        talker._run_vae_decode = run_vae_decode
        state = RState(request_id="req")

        state.last_audio_patch_gpu = torch.tensor([[1.0]])
        assert talker._collect_audio(state) is None
        assert len(state.pending_audio_copies) == 1

        state.last_audio_patch_gpu = torch.tensor([[2.0]])
        audio = talker._collect_audio(state)
        torch.testing.assert_close(audio, torch.tensor([10.0, 11.0]))
        assert len(state.pending_audio_copies) == 1

        state.precomputed_stop_logits = torch.tensor([[0.0, 1.0]])
        state.last_audio_patch_gpu = torch.tensor([[3.0]])
        audio = talker._collect_audio(state)
        torch.testing.assert_close(audio, torch.tensor([20.0, 21.0, 30.0, 31.0]))
        assert state.pending_audio_copies == []
        assert state.is_stopping is True

    @pytest.mark.cpu
    def test_delayed_audio_copy_flushes_on_forced_stop(self) -> None:
        _, RState, _ = _voxcpm2_talker_mod()
        talker = _make_bare_talker()
        talker._enable_delayed_audio_copy = True
        talker._audio_emit_every = 1
        talker._feat_dim = 1
        talker._n_decode_pad_frames = 1
        talker._device = torch.device("cpu")
        talker._tts = _FakeAudioTTS()
        talker._perf = _NoopPerf()

        values = [
            torch.tensor([10.0, 11.0]),
            torch.tensor([99.0, 99.0, 20.0, 21.0]),
        ]

        def run_vae_decode(feat: torch.Tensor) -> torch.Tensor:
            return values.pop(0)

        talker._run_vae_decode = run_vae_decode
        state = RState(request_id="req")

        state.last_audio_patch_gpu = torch.tensor([[1.0]])
        assert talker._collect_audio(state) is None

        state.is_stopping = True
        state.last_audio_patch_gpu = torch.tensor([[2.0]])
        audio = talker._collect_audio(state)

        torch.testing.assert_close(audio, torch.tensor([10.0, 11.0, 20.0, 21.0]))
        assert state.pending_audio_copies == []

    @pytest.mark.cpu
    def test_make_omni_output_uses_sparse_req_ids_for_deferred_chunks(self) -> None:
        talker = _make_bare_talker()
        talker._audio_emit_every = 4
        talker._sample_rate = 16000
        talker._last_audio_output_req_ids = ["req-0", "req-1", "req-2"]
        talker._audio_queue = [
            ("req-0", None),
            ("req-1", torch.tensor([1.0, 2.0])),
            ("req-2", None),
        ]

        out = talker.make_omni_output(torch.zeros(3, 1))

        audio = out.multimodal_outputs["model_outputs"]
        sr = out.multimodal_outputs["sr"]
        assert out.multimodal_outputs["meta"]["req_id"] == ["req-1"]
        assert out.multimodal_outputs["meta"]["sparse_audio"] == ["1"]
        assert len(audio) == 1
        torch.testing.assert_close(audio[0], torch.tensor([1.0, 2.0]))
        assert int(sr[0]) == 16000

    @pytest.mark.cpu
    def test_make_omni_output_emits_empty_sparse_marker_for_deferred_chunks(self) -> None:
        talker = _make_bare_talker()
        talker._audio_emit_every = 4
        talker._sample_rate = 16000
        talker._audio_queue = [("req-0", None), ("req-1", None)]

        out = talker.make_omni_output(torch.zeros(2, 1))

        assert out.multimodal_outputs["model_outputs"] == []
        assert out.multimodal_outputs["sr"] == []
        assert out.multimodal_outputs["meta"]["req_id"] == []
        assert out.multimodal_outputs["meta"]["sparse_audio"] == ["1"]

    @pytest.mark.cpu
    def test_make_omni_output_uses_sparse_req_ids_for_delayed_audio_copy(self) -> None:
        talker = _make_bare_talker()
        talker._enable_delayed_audio_copy = True
        talker._sample_rate = 16000
        talker._audio_queue = [
            ("req-0", None),
            ("req-1", torch.tensor([1.0, 2.0])),
            ("req-2", None),
        ]

        out = talker.make_omni_output(torch.zeros(3, 1))

        assert out.multimodal_outputs["meta"]["req_id"] == ["req-1"]
        assert out.multimodal_outputs["meta"]["sparse_audio"] == ["1"]
        assert len(out.multimodal_outputs["model_outputs"]) == 1
        torch.testing.assert_close(out.multimodal_outputs["model_outputs"][0], torch.tensor([1.0, 2.0]))

    @pytest.mark.cpu
    def test_make_omni_output_uses_sparse_req_ids_for_deferred_vae_decode(self) -> None:
        talker = _make_bare_talker()
        talker._vae_decode_every = 2
        talker._sample_rate = 16000
        talker._audio_queue = [
            ("req-0", None),
            ("req-1", torch.tensor([1.0, 2.0])),
            ("req-2", None),
        ]

        out = talker.make_omni_output(torch.zeros(3, 1))

        assert out.multimodal_outputs["meta"]["req_id"] == ["req-1"]
        assert out.multimodal_outputs["meta"]["sparse_audio"] == ["1"]
        assert len(out.multimodal_outputs["model_outputs"]) == 1
        torch.testing.assert_close(out.multimodal_outputs["model_outputs"][0], torch.tensor([1.0, 2.0]))

    @hardware_test(res={"cuda": "L4", "xpu": "B60"}, num_cards=1)
    def test_make_omni_output_coalesces_gpu_audio_to_cpu(self) -> None:
        if not DEVICE_MODULE.is_available():
            pytest.skip("CUDA is required to exercise D2H coalescing")
        talker = _make_bare_talker()
        talker._coalesce_audio_d2h = True
        talker._sample_rate = 16000
        talker._audio_queue = [
            ("req-0", torch.tensor([1.0, 2.0], device=DEVICE_TYPE)),
            ("req-1", torch.tensor([3.0], device=DEVICE_TYPE)),
        ]

        out = talker.make_omni_output(torch.zeros(2, 1))

        audio = out.multimodal_outputs["model_outputs"]
        assert len(audio) == 2
        assert all(not chunk.device.type == DEVICE_TYPE for chunk in audio)
        torch.testing.assert_close(audio[0], torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(audio[1], torch.tensor([3.0]))


@pytest.mark.parametrize(
    "tail_patches,batched,audio_emit_every,limit_source",
    [
        (1, False, 1, "request"),
        (2, False, 2, "model"),
        (1, True, 1, "request"),
        (2, True, 1, "model"),
        (1, True, 2, "request"),
        (2, True, 2, "model"),
    ],
)
@pytest.mark.cpu
def test_v1_length_limit_flushes_pending_patches(tail_patches, batched, audio_emit_every, limit_source) -> None:
    _, RState, _ = _voxcpm2_talker_mod()
    talker = _make_bare_talker()
    talker._vae_decode_every = 3
    talker._audio_emit_every = audio_emit_every
    talker._enable_batched_vae_decode = batched
    talker._feat_dim = 1
    talker._n_decode_pad_frames = 1
    talker._device = torch.device("cpu")
    talker._tts = _FakeAudioTTS()
    talker._perf = _NoopPerf()
    talker.config = SimpleNamespace(hidden_size=4)
    talker._side_dtype = torch.float32
    talker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=10 if limit_source == "model" else 100)
    )
    states = []
    for req_id, computed in (("ending", 8), ("running", 7)):
        state = RState(request_id=req_id, precomputed_is_stopping=False)
        state.pending_vae_latents_gpu = [torch.ones(1, 1) for _ in range(tail_patches - 1)]
        state.last_audio_patch_gpu = torch.ones(1, 1)
        talker._active_states[req_id] = state
        talker.preprocess(
            input_ids=torch.zeros(1, dtype=torch.long),
            input_embeds=None,
            request_id=req_id,
            _omni_is_prefill=False,
            _omni_num_computed_tokens=computed,
            _omni_prompt_len=5,
            _omni_max_tokens=5 if limit_source == "request" else 100,
        )
        states.append(state)
    calls = []

    def decode(feat):
        calls.append(feat.shape)
        return feat.repeat_interleave(2, dim=-1)

    talker._run_vae_decode = decode
    output = talker._collect_audio_batch(states)
    assert calls == [(1, 1, tail_patches)]
    torch.testing.assert_close(output["ending"], torch.ones(tail_patches * 2))
    assert output["running"] is None
    assert states[0].pending_vae_latents_gpu == []
    assert states[0].pending_audio_chunks_gpu == []
    assert len(states[1].pending_vae_latents_gpu) == tail_patches
    assert not states[0].is_stopping
