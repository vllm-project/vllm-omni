# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import OrderedDict
from concurrent.futures import Future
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


def test_default_reference_is_private_and_invalidated():
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime.processor = SimpleNamespace(process_audio=lambda refs: refs[0])
    encode = Mock(side_effect=lambda samples: torch.from_numpy(samples).reshape(1, -1))
    runtime.stage_model = runtime.thinker = SimpleNamespace(get_audio_hidden_states=encode)
    runtime.clear_reference_cache()
    samples = np.array([1.0, 2.0], dtype=np.float32)
    state = stage0._MiniCPMO45Stage0SessionState(session_id="first")
    other = stage0._MiniCPMO45Stage0SessionState(session_id="second")
    expected = torch.tensor([[1.0, 2.0]])
    runtime._default_reference_embeddings(samples, state).zero_()
    runtime._default_reference_embeddings(samples.copy(), other).zero_()
    assert torch.equal(runtime._default_reference_embeddings(samples, state), expected)
    assert encode.call_count == 1
    runtime.clear_reference_cache()
    assert torch.equal(runtime._default_reference_embeddings(samples, state), expected)
    assert torch.equal(runtime._default_reference_embeddings(samples * 2, other), expected * 2)
    assert encode.call_count == 3

    runtime.processor = None
    runtime._stage_ref_audio_embeddings = Mock(return_value=expected)
    changed = samples * 2
    for session in (state, other):
        runtime._default_reference_embeddings(changed, session)
        runtime._stage_ref_audio_embeddings.assert_called_with(changed, state=session)
    assert runtime._stage_ref_audio_embeddings.call_count == 2


@pytest.mark.parametrize("context_caching", [False, True])
def test_prepare_session_context_reuses_default_reference_with_context_cache(context_caching):
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime._stage_runtime_ready = lambda: True
    runtime._require_special_token_ids = lambda: None
    runtime._encode_text = lambda text: [len(text)]
    runtime._embed_token = lambda token_id: torch.tensor([[float(token_id), 0.0]])
    runtime._as_2d_tensor = lambda tensor: tensor
    runtime.unit_token_id = 99
    runtime._cache_default_reference = True
    runtime._shared_context_cache = OrderedDict()
    runtime.clear_reference_cache()
    samples = np.array([1.0, 2.0], dtype=np.float32)
    runtime._decode_ref_audio_from_session_config = lambda _cfg: samples
    runtime.processor = SimpleNamespace(process_audio=lambda refs: refs[0])
    encode = Mock(side_effect=lambda audio: torch.from_numpy(audio).reshape(1, -1))
    runtime.stage_model = runtime.thinker = SimpleNamespace(get_audio_hidden_states=encode)

    first = stage0._MiniCPMO45Stage0SessionState(session_id="first")
    second = stage0._MiniCPMO45Stage0SessionState(session_id="second")
    third = stage0._MiniCPMO45Stage0SessionState(session_id="third")
    rt = {"duplex_default_reference": True, "duplex_context_caching": context_caching}
    runtime._prepare_session_context(first, {"instructions": "Prompt A"}, runtime_config=rt)
    runtime._prepare_session_context(second, {"instructions": "Prompt longer"}, runtime_config=rt)
    runtime._prepare_session_context(third, {"instructions": "Prompt A"}, runtime_config=rt)

    expected = torch.tensor([[1.0, 2.0]])
    assert encode.call_count == 1
    assert first.context_token_ids != second.context_token_ids
    assert third.context_token_ids == first.context_token_ids
    assert torch.equal(first.context_prefix_embeds[1], expected)
    assert torch.equal(second.context_prefix_embeds[1], expected)
    assert first.context_prefix_embeds[1].data_ptr() != second.context_prefix_embeds[1].data_ptr()
    assert len(runtime._shared_context_cache) == (2 if context_caching else 0)
    runtime.clear_reference_cache()
    assert runtime._default_reference is None
    assert not runtime._shared_context_cache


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
