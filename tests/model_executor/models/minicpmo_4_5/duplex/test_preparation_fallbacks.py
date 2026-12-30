# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore, Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.config import supports_colocated_npu_duplex_preparation
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import stage0
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_zero_fbank import enable_zero_fbank
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.platforms.npu import ascend_warmup_patch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_unfinished_prefetch_is_discarded_and_falls_back():
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime._early_vision_frames_lock = Lock()
    key = ("session", 1, 2)
    future: Future[list[str] | None] = Future()
    another: Future[list[str] | None] = Future()
    discarded = Event()
    runtime._early_vision_frames = {
        key: (("frame",), future, discarded),
        ("other", 0, 0): (("other frame",), another, Event()),
    }

    assert runtime._take_early_vision_frames(key, ("different retry frame",)) is None
    assert not future.done()
    assert runtime._take_early_vision_frames(key, ("frame",)) is None
    assert discarded.is_set()
    assert not future.done()
    assert not another.done()
    assert key not in runtime._early_vision_frames


def test_running_prefetch_is_not_waited_on_and_ready_retry_is_reused():
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime._early_vision_frames_lock = Lock()
    key = ("session", 1, 2)
    slow: Future[list[str] | None] = Future()
    assert slow.set_running_or_notify_cancel()
    runtime._early_vision_frames = {key: (("frame",), slow, Event())}

    assert runtime._take_early_vision_frames(key, ("frame",)) is None
    assert not slow.done()
    ready: Future[list[str] | None] = Future()
    ready.set_result(["prepared"])
    runtime._early_vision_frames[key] = (("frame",), ready, Event())
    slow.set_result(["discarded"])
    assert runtime._take_early_vision_frames(key, ("frame",)) is ready
    assert ready.result() == ["prepared"]


def test_zero_fbank_rejects_unknown_and_incomplete_processors():
    class StreamingMelProcessorExact:
        pass

    assert not enable_zero_fbank(object())
    assert not enable_zero_fbank(StreamingMelProcessorExact())


def test_zero_fbank_qualification_exception_keeps_original_processor():
    class MiniCPMAAudioProcessor:
        sampling_rate = 16000
        n_fft = 400
        hop_length = 160
        n_samples = 480000
        dither = 0.0
        mel_filters = np.empty((201, 80))

    class StreamingMelProcessorExact:
        sample_rate = 16000
        feature_extractor = MiniCPMAAudioProcessor()

        def __copy__(self):
            raise RuntimeError("processor cannot be cloned")

    processor = StreamingMelProcessorExact()
    assert not enable_zero_fbank(processor)
    assert type(processor) is StreamingMelProcessorExact


@pytest.mark.parametrize(
    ("target", "field", "value"),
    [
        ("processor", "sample_rate", 8_000),
        ("extractor", "sampling_rate", 8_000),
        ("extractor", "hop_length", 80),
        ("extractor", "mel_filters", np.empty((201, 40))),
    ],
)
def test_zero_fbank_rechecks_layout_after_qualification(target, field, value):
    class MiniCPMAAudioProcessor:
        sampling_rate = 16_000
        n_fft = 400
        hop_length = 160
        n_samples = 480_000
        dither = 0.0
        mel_filters = np.empty((201, 80))

        def set_spac_log_norm(self, **kwargs):
            pass

    class StreamingMelProcessorExact:
        sample_rate = 16_000
        native_calls = 0

        def __init__(self):
            self.buffer = np.zeros(16_000, dtype=np.float32)
            self.feature_extractor = MiniCPMAAudioProcessor()

        def _extract_full(self):
            self.native_calls += 1
            fe = self.feature_extractor
            return torch.full((1, fe.mel_filters.shape[1], len(self.buffer) // fe.hop_length), -1.5)

    processor = StreamingMelProcessorExact()
    assert enable_zero_fbank(processor)
    processor._extract_full()
    assert processor.native_calls == 0
    setattr(processor if target == "processor" else processor.feature_extractor, field, value)
    processor._extract_full()
    assert processor.native_calls == 1


def test_discarded_queue_entries_hold_prefetch_capacity(monkeypatch):
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime._early_vision_frames_lock = Lock()
    runtime._early_vision_frames = {}
    runtime._early_vision_slots = BoundedSemaphore(2)
    runtime._vision_prefetch_workers = 2
    queued = []

    def submit(function, *args):
        pending: Future[list[str] | None] = Future()
        queued.append((function, args, pending))
        return pending

    monkeypatch.setattr(stage0, "_frame_preprocess_pool", lambda *args, **kwargs: SimpleNamespace(submit=submit))
    prep = Mock()
    runtime._prepare_vision_payload = prep

    def append(seq):
        runtime.prefetch_vision_cpu(
            {"duplex": {"data_plane": True, "session_id": "s", "seq": seq, "payload": {"video_frames": ["frame"]}}}
        )

    for seq in range(4):
        append(seq)
        assert runtime._take_early_vision_frames(("s", None, seq), ("frame",)) is None
    assert len(queued) == 2
    function, args, pending = queued[0]
    assert all(not item[2].done() for item in queued)
    pending.set_result(function(*args))
    prep.assert_not_called()
    append(4)
    assert len(queued) == 3


@pytest.mark.parametrize("group", ["/projects/vision/service", "/service"])
def test_cpu_budget_reads_v2_quota_in_subtree_mount(tmp_path, group):
    child = tmp_path / "service"
    child.mkdir()
    (tmp_path / "cpu.max").write_text("400000 100000", encoding="utf-8")
    (child / "cpu.max").write_text("200000 100000", encoding="utf-8")
    mount = f"31 18 0:29 /projects/vision {tmp_path.as_posix()} rw - cgroup2 cgroup rw"

    assert stage0._cgroup_cpu_budget(f"0::{group}", mount) == 2


def test_cpu_budget_respects_v1_parent_quota(tmp_path):
    child = tmp_path / "service"
    child.mkdir()
    (tmp_path / "cpu.cfs_quota_us").write_text("300000", encoding="utf-8")
    (tmp_path / "cpu.cfs_period_us").write_text("100000", encoding="utf-8")
    (child / "cpu.cfs_quota_us").write_text("-1", encoding="utf-8")
    (child / "cpu.cfs_period_us").write_text("100000", encoding="utf-8")
    mount = f"31 18 0:29 / {tmp_path.as_posix()} rw - cgroup cgroup rw,cpu,cpuacct"

    assert stage0._cgroup_cpu_budget("3:cpu,cpuacct:/service", mount) == 3


def test_cpu_budget_decodes_escaped_mount_paths(tmp_path):
    directory = tmp_path / "cgroup cpu"
    child = directory / "service"
    child.mkdir(parents=True)
    (child / "cpu.max").write_text("100000 100000", encoding="utf-8")
    mount_point = directory.as_posix().replace(" ", r"\040")
    mount = rf"31 18 0:29 /projects/vision\040cpu {mount_point} rw - cgroup2 cgroup rw"

    assert stage0._cgroup_cpu_budget("0::/projects/vision cpu/service", mount) == 1


@pytest.mark.parametrize(
    ("device", "supported"),
    [("Ascend910B1", True), ("910B1", True), ("Ascend910B2", False), ("Ascend910C", False), ("", False)],
)
def test_colocated_preparation_checks_worker_device(monkeypatch, device, supported):
    monkeypatch.setattr(ascend_warmup_patch, "_probe_soc_name", lambda: device)
    assert supports_colocated_npu_duplex_preparation() is supported


def test_clearing_session_preserves_neighbor_and_returns_slots(monkeypatch):
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime._early_vision_frames_lock = Lock()
    runtime._early_vision_frames = {}
    runtime._early_vision_slots = BoundedSemaphore(2)
    runtime._vision_prefetch_workers = 2
    runtime._carried_window_units = {}
    runtime._handed_window_units = {}
    runtime._replay_sources = {}
    runtime._replay_windows = {}
    runtime._prepare_vision_payload = list
    queued = []

    def submit(function, *args):
        future: Future[list[object] | None] = Future()
        queued.append((function, args, future))
        return future

    def append(session_id, epoch, frame):
        runtime.prefetch_vision_cpu(
            {
                "duplex": {
                    "data_plane": True,
                    "session_id": session_id,
                    "epoch": epoch,
                    "seq": 0,
                    "payload": {"video_frames": [frame]},
                }
            }
        )

    def finish(index):
        function, args, future = queued[index]
        future.set_result(function(*args))

    monkeypatch.setattr(stage0, "_frame_preprocess_pool", lambda *args, **kwargs: SimpleNamespace(submit=submit))
    append("s", 0, "old")
    append("neighbor", 0, "neighbor-frame")
    runtime.release_session_window("s")
    append("s", 1, "new")
    assert len(queued) == 2
    finish(0)
    assert runtime._take_early_vision_frames(("s", 0, 0), ("old",)) is None
    append("s", 1, "new")
    assert len(queued) == 3
    finish(1)
    finish(2)
    assert runtime._take_early_vision_frames(("neighbor", 0, 0), ("neighbor-frame",)).result() == ["neighbor-frame"]
    assert runtime._take_early_vision_frames(("s", 1, 0), ("new",)).result() == ["new"]
    assert runtime._early_vision_slots.acquire(blocking=False)
    assert runtime._early_vision_slots.acquire(blocking=False)


@pytest.mark.parametrize("membership", ["/", "/actual/service"])
def test_cpu_budget_prefers_direct_cgroup_mount(tmp_path, membership):
    actual = tmp_path / "main"
    group = actual / membership.lstrip("/")
    group.mkdir(parents=True)
    (group / "cpu.max").write_text("800000 100000", encoding="utf-8")
    other = tmp_path / "other"
    alias = other / membership.lstrip("/")
    alias.mkdir(parents=True)
    (alias / "cpu.max").write_text("100000 100000", encoding="utf-8")
    mounts = (
        f"31 18 0:29 / {actual.as_posix()} rw - cgroup2 cgroup rw\n"
        f"32 18 0:29 /other {other.as_posix()} rw - cgroup2 cgroup rw"
    )

    assert stage0._cgroup_cpu_budget(f"0::{membership}", mounts) == 8


def test_thread_start_failure_disables_prefetch_and_discards_queued_work(monkeypatch):
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime._early_vision_frames_lock = Lock()
    runtime._early_vision_frames = {}
    runtime._early_vision_slots = BoundedSemaphore(1)
    runtime._vision_prefetch_workers = 2
    runtime._prepare_vision_payload = Mock()
    queued = []

    def submit(function, *args):
        queued.append((function, args))
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(stage0, "_frame_preprocess_pool", lambda *args, **kwargs: SimpleNamespace(submit=submit))
    for seq in range(3):
        runtime.prefetch_vision_cpu(
            {"duplex": {"data_plane": True, "session_id": "s", "seq": seq, "payload": {"video_frames": ["frame"]}}}
        )

    assert runtime._vision_prefetch_workers == 0
    assert len(queued) == 1
    assert runtime._early_vision_slots.acquire(blocking=False)
    assert not runtime._early_vision_slots.acquire(blocking=False)
    function, args = queued[0]
    assert function(*args) is None
    runtime._prepare_vision_payload.assert_not_called()


def test_batch_vision_capture_failure_propagates():
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
    from vllm_omni.platforms.npu.graph_tools import NPUGraphCaptureError

    model = Mock(model_stage="llm")
    model._duplex_data_plane_helper.return_value.prefetch_vision.side_effect = NPUGraphCaptureError("restart")
    requests = {key: {"duplex": {"data_plane": True, "payload": {"video_frames": ["frame"]}}} for key in ("a", "b")}
    with pytest.raises(NPUGraphCaptureError):
        MiniCPMO45OmniForConditionalGeneration.preprocess_batch(
            model, req_ids=list(requests), model_intermediate_buffer=requests, device=torch.device("cpu")
        )


def test_grouped_vision_failure_retries_without_cached_graph():
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration as Thinker,
    )
    from vllm_omni.platforms.npu.graph_tools import NPUGraphCaptureError

    grouped = Mock(side_effect=RuntimeError("grouped matmul unavailable"))
    vision = SimpleNamespace(_grouped_vision_weights=object(), _encoder_graph=Mock())
    model = SimpleNamespace(vpm=vision, _colocated_npu_duplex=True, _fixed_grid_vision=grouped)
    model._disable_grouped_vision = lambda: Thinker._disable_grouped_vision(model)
    ordinary = Mock()
    model._vision_reference = lambda data: (vision._encoder_graph or ordinary)(data)
    assert Thinker.get_vision_hidden_states(model, {}) is ordinary.return_value
    grouped.assert_called_once()
    assert vision._grouped_vision_weights is None
    grouped.side_effect = NPUGraphCaptureError("restart")
    with pytest.raises(NPUGraphCaptureError):
        Thinker.get_vision_hidden_states(model, {})
    ordinary.assert_called_once()


def test_ingress_capacity_waits_for_dequeue_and_snapshot_failure_falls_back(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import duplex_ingress_fbank_prefetch as ingress

    monkeypatch.setattr(ingress, "MAX_QUEUED", 1)

    class StreamingMelProcessorExact(SimpleNamespace):
        def get_state(self):
            return {}

    extractor = SimpleNamespace(dither=0.0, filters=np.ones(2))
    mel = StreamingMelProcessorExact(feature_extractor=extractor, buffer=np.zeros(4))
    processor = SimpleNamespace(_streaming_mel_processor=mel, audio_processor=extractor)
    state = SimpleNamespace(
        session_id="s", streaming_processor=processor, audio_encoder_chunk_idx=1, audio_buffer=np.zeros(0)
    )
    runtime = SimpleNamespace(_streaming_chunk_size=lambda _: 16000, _decode_audio_payload=lambda _: np.zeros(0))
    gate = Event()
    with ThreadPoolExecutor(1) as pool:
        pool.submit(gate.wait, 5)
        prefetch = ingress.IngressFbankPrefetch(pool)

        def enqueue(seq):
            prefetch.publish(runtime, state, (0, seq - 1))
            prefetch.enqueue(runtime, ("s", 0, seq), {"audio": "AA=="})

        try:
            enqueue(1)
            worker = prefetch.pending["s", 0, 1].snapshot.fork
            assert worker.audio_processor is worker._streaming_mel_processor.feature_extractor
            assert not np.shares_memory(worker._streaming_mel_processor.buffer, mel.buffer)
            assert not np.shares_memory(worker.audio_processor.filters, extractor.filters)
            assert prefetch.take(state, (0, 1), processor, None, 1) is None
            enqueue(2)
            assert not prefetch.pending
        finally:
            gate.set()
        pool.submit(gate.wait).result(timeout=5)
        enqueue(3)
        prefetch.pending["s", 0, 3].work.result(timeout=5)
        probe = Mock(side_effect=RuntimeError("state unavailable"))
        monkeypatch.setattr(mel, "get_state", probe)
        assert prefetch.take(state, (0, 3), processor, None, 1) is None
        probe.assert_called_once()
        prefetch.publish(runtime, state, (0, 3))
        assert probe.call_count == 2
        assert not prefetch.pending and not prefetch.snapshots


@pytest.mark.parametrize("paging", [True, False])
def test_bf16_reload_retires_only_weight_dependent_graphs(paging):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration as Thinker,
    )

    vision = SimpleNamespace(_encoder_graph=object(), _grouped_vision_weights=object())
    thinker = SimpleNamespace(vpm=vision, _fixed_grid_runner=object())
    thinker._disable_grouped_vision = lambda: Thinker._disable_grouped_vision(thinker)
    model = SimpleNamespace(
        _colocated_npu_duplex=True, thinker=thinker, vllm_config=SimpleNamespace(lora_config=None, additional_config={})
    )
    helper = model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(
        _batched_audio_encoder_fn=Mock(), _whisper_paged_kv=paging
    )
    finalize = MiniCPMO45OmniForConditionalGeneration.process_weights_after_loading
    finalize(model)
    assert thinker._fixed_grid_runner is not None
    encoder = helper._batched_audio_encoder_fn
    finalize(model)
    assert MiniCPMO45Stage0DuplexRuntime._batched_audio_encoder(helper) is (None if paging else encoder)
    assert thinker._fixed_grid_runner is vision._encoder_graph is vision._grouped_vision_weights is None


def test_w8a8_warns_when_placement_is_ineligible(mocker):
    from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni as omni

    warn = mocker.patch.object(omni.logger, "warning_once")
    config = SimpleNamespace(additional_config={"enable_prefill_w8a8": False})
    model = SimpleNamespace(_colocated_npu_duplex=False, vllm_config=config, model_stage="llm")
    omni.MiniCPMO45OmniForConditionalGeneration.process_weights_after_loading(model)
    warn.assert_not_called()
    config.additional_config["enable_prefill_w8a8"] = True
    omni.MiniCPMO45OmniForConditionalGeneration.process_weights_after_loading(model)
    warn.assert_called_once()
    assert "enable_prefill_w8a8" in warn.call_args.args[0]


@pytest.mark.parametrize(("hit", "offset"), [(1, 1), (2, 1), (17, 1), (1, 2)])
@torch.inference_mode()
def test_fixed_grid_mismatch_retries_current_and_next_frame_with_stock_encoder(monkeypatch, hit, offset):
    import sys

    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration as Thinker,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        SiglipVisionConfig,
        SiglipVisionTransformer,
    )

    config = SiglipVisionConfig(
        hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14
    )
    vision = SiglipVisionTransformer(config).eval()
    model = SimpleNamespace(
        vpm=vision,
        _colocated_npu_duplex=True,
        training=False,
        vision_packed_encode=False,
        config=SimpleNamespace(vision_batch_size=1),
        resampler_max_frames=0,
        resampler=lambda hidden, sizes: hidden,
    )
    model._fixed_grid_vision = lambda data: Thinker._fixed_grid_vision(model, data)
    model._disable_grouped_vision = lambda: Thinker._disable_grouped_vision(model)
    # Simulate NPU eligibility and graph outputs, but run the ordinary SigLIP path on CPU.
    pixels = torch.zeros(3, 14, 14448)
    image = SimpleNamespace(
        device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=pixels.shape, unsqueeze=pixels.unsqueeze
    )
    data = {"pixel_values": [image], "tgt_sizes": torch.tensor([[24, 43]])}
    model._vision_reference = lambda data: Thinker._vision_reference(model, {**data, "pixel_values": [pixels]})
    stock = model._vision_reference(data)
    grouped = vision._encoder_graph = Mock(return_value=stock + 1)
    vision._grouped_vision_weights = object()
    runner = Mock(stats={"hits": hit})
    # A shared error in both optimized paths must still fail qualification.
    runner.run.return_value = (stock + offset,)
    if hit == 1:
        monkeypatch.setattr("vllm_omni.platforms.npu.graph_tools.NPUExactGraphRunner", Mock(return_value=runner))
        monkeypatch.setitem(
            sys.modules,
            "vllm_omni.platforms.npu.models.minicpmo_grouped_vision",
            SimpleNamespace(fixed_grid_body=Mock()),
        )
        monkeypatch.setattr(vision.embeddings, "layout_position_ids", lambda *_: torch.zeros(1032, dtype=torch.long))
    else:
        model._fixed_grid_runner = runner, Mock()

    current = Thinker.get_vision_hidden_states(model, data)
    following = Thinker.get_vision_hidden_states(model, data)
    assert runner.run.call_count == (2 if hit == 1 else 1)
    grouped.assert_not_called()
    assert model._fixed_grid_runner is vision._encoder_graph is vision._grouped_vision_weights is None
    assert torch.equal(current, stock)
    assert torch.equal(following, stock)
