# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for worker startup GC freezing."""

from __future__ import annotations

import gc
import threading
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import TypeVar, cast

import pytest
import torch
from vllm.config import VllmConfig

import vllm_omni.diffusion.worker.diffusion_worker as diffusion_worker_module
import vllm_omni.worker.gpu_ar_worker as gpu_ar_worker_module
import vllm_omni.worker.gpu_generation_worker as gpu_generation_worker_module
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.worker.gpu_ar_worker import GPUARWorker
from vllm_omni.worker.gpu_generation_worker import GPUGenerationWorker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_WorkerT = TypeVar("_WorkerT", GPUARWorker, GPUGenerationWorker)


@pytest.fixture
def restore_gc_freeze() -> Iterator[int]:
    """Unfreeze GC and yield the post-collect baseline count (immortal objects on Python 3.12)."""
    gc.unfreeze()
    gc.collect()
    try:
        yield gc.get_freeze_count()
    finally:
        gc.unfreeze()
        gc.collect()


class _CycleNode:
    def __init__(self) -> None:
        self.other: _CycleNode | None = None


def _make_cycle_pair() -> tuple[list[_CycleNode], weakref.ReferenceType[_CycleNode]]:
    a = _CycleNode()
    b = _CycleNode()
    a.other = b
    b.other = a
    return [a], weakref.ref(a)


@dataclass
class _FakeWorkerConfig:
    device_type: str = "cuda"
    device: torch.device = torch.device("cpu")
    seed: int = 0
    distributed_executor_backend: str = "uni"
    data_parallel_backend: str = "mp"
    nnodes_within_dp: int = 1
    data_parallel_rank_local: int = 0
    data_parallel_index: int = 0
    pipeline_parallel_size: int = 1
    tensor_parallel_size: int = 1
    local_world_size: int = 1
    assigned_physical_gpu_ids: list[int] | None = None
    enable_dbo: bool = False
    dtype: torch.dtype = torch.float16
    enable_extensible_kv_cache: bool = False
    kv_cache_memory_bytes: int = 0
    gpu_memory_utilization: float = 0.5
    model_stage: str = "thinker"
    stage_id: int = 0

    @property
    def device_config(self) -> _FakeWorkerConfig:
        return self

    @property
    def parallel_config(self) -> _FakeWorkerConfig:
        return self

    @property
    def model_config(self) -> _FakeWorkerConfig:
        return self

    @property
    def cache_config(self) -> _FakeWorkerConfig:
        return self


@dataclass
class _FakeDiffusionConfig:
    stage_id: int = 0
    diffusion_load_format: str = "default"
    engine_backend: str | None = None
    diffusion_model_runner_cls: str | None = None
    weight_backend: str | None = None
    quantization_config: object | None = None
    force_cutlass_fp8: bool = False


class _FakeRunner:
    def __init__(
        self,
        vllm_config: object = None,
        device: object = None,
        *,
        od_config: object = None,
        on_load: Callable[[], None] | None = None,
        on_profile: Callable[[], None] | None = None,
    ) -> None:
        self.vllm_config = vllm_config
        self.od_config = od_config
        self.device = device
        self.pipeline: object = object()
        self.model_memory_usage: int = 64
        self.profile_runs: int = 0
        self._on_load = on_load
        self._on_profile = on_profile

    def profile_run(self, _requests: object = None) -> None:
        self.profile_runs += 1
        if self._on_profile is not None:
            self._on_profile()

    def load_model(self, **_kwargs: object) -> None:
        if self._on_load is not None:
            self._on_load()


class _FakePlatform:
    dist_backend: str = "nccl"

    def logical_device_id_to_visible_device_id(self, local_rank: int) -> int:
        return local_rank

    def get_torch_device(self, _local_rank: int) -> torch.device:
        return torch.device("cpu")

    def check_if_supports_dtype(self, _dtype: torch.dtype) -> None:
        return None

    def synchronize(self) -> None:
        return None

    def empty_cache(self) -> None:
        return None

    def current_device(self) -> int:
        return 0


@dataclass
class _FakeMemorySnapshot:
    device: object
    free_memory: int = 1024


@dataclass
class _FakeProfileResult:
    non_kv_cache_memory: int = 256
    after_profile: _FakeMemorySnapshot = field(
        default_factory=lambda: _FakeMemorySnapshot(device="cpu", free_memory=768)
    )


def _build_gpu_worker(
    worker_cls: type[_WorkerT],
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    observed_counts: list[int],
) -> _WorkerT:
    platform = _FakePlatform()

    def capture_snapshot(device: torch.device) -> _FakeMemorySnapshot:
        observed_counts.append(gc.get_freeze_count())
        return _FakeMemorySnapshot(device=device)

    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 1)
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda _device: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(module, "current_omni_platform", platform)
    monkeypatch.setattr(module, "current_platform", platform)
    monkeypatch.setattr(module, "init_worker_distributed_environment", lambda *_args: None)
    monkeypatch.setattr(module, "set_random_seed", lambda _seed: None)
    monkeypatch.setattr(module, "MemorySnapshot", capture_snapshot)
    monkeypatch.setattr(module, "request_memory_tolerant", lambda _snap, _cfg: 512)
    monkeypatch.setattr(module, "init_workspace_manager", lambda _device, _ubatches: None)
    monkeypatch.setattr(module, "report_usage_stats", lambda _cfg: None)

    cfg = _FakeWorkerConfig()
    worker = object.__new__(worker_cls)
    for attr, value in (
        ("vllm_config", cfg),
        ("device_config", cfg),
        ("parallel_config", cfg),
        ("model_config", cfg),
        ("cache_config", cfg),
        ("rank", 0),
        ("local_rank", 0),
        ("distributed_init_method", "env://"),
        ("model_runner_cls", _FakeRunner),
    ):
        setattr(worker, attr, value)
    return worker


def test_gpu_ar_worker_init_device_freezes_startup_heap(
    monkeypatch: pytest.MonkeyPatch,
    restore_gc_freeze: int,
) -> None:
    """GPUARWorker.init_device freezes the startup heap before memory snapshotting."""
    from vllm_omni.distributed.weight_sharing import worker_session

    observed_counts: list[int] = []
    worker = _build_gpu_worker(GPUARWorker, monkeypatch, gpu_ar_worker_module, observed_counts)
    monkeypatch.setattr(worker_session, "resolve_worker_sharing", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(worker_session, "sharing_memory_request", lambda *_args, **_kwargs: None)

    worker.init_device()

    assert observed_counts and observed_counts[0] > restore_gc_freeze
    assert worker.requested_memory == 512
    assert gc.get_freeze_count() > restore_gc_freeze


def test_gpu_generation_worker_freezes_at_init_and_refreezes_after_warmup(
    monkeypatch: pytest.MonkeyPatch,
    restore_gc_freeze: int,
) -> None:
    """GPUGenerationWorker freezes at init, collects cycles on warmup unfreeze, and refreezes."""
    observed_counts: list[int] = []
    debug_counts: list[int] = []
    worker = _build_gpu_worker(GPUGenerationWorker, monkeypatch, gpu_generation_worker_module, observed_counts)
    monkeypatch.setattr(
        gpu_generation_worker_module,
        "maybe_attach_gc_debug_callback",
        lambda: debug_counts.append(gc.get_freeze_count()),
    )

    holder, dead_ref = _make_cycle_pair()
    worker.init_device()
    assert observed_counts and observed_counts[0] > restore_gc_freeze

    del holder
    gc.collect()
    assert dead_ref() is not None

    aux_calls: list[str] = []
    monkeypatch.setattr(worker, "_capture_auxiliary_graphs", lambda: aux_calls.append("aux"))
    times = worker.compile_or_warm_up_model()

    assert dead_ref() is None
    assert aux_calls == ["aux"]
    assert times.encoder == 0.0 and times.language_model >= 0.0
    assert debug_counts and debug_counts[0] > restore_gc_freeze
    assert gc.get_freeze_count() > restore_gc_freeze


def test_xpu_generation_worker_refreezes_after_warmup(
    monkeypatch: pytest.MonkeyPatch,
    restore_gc_freeze: int,
) -> None:
    """XPUGenerationWorker.compile_or_warm_up_model unfreezes, collects cycles, and refreezes."""
    from vllm.utils.gc_utils import freeze_gc_heap

    module = pytest.importorskip("vllm_omni.platforms.xpu.worker.xpu_generation_worker")
    debug_counts: list[int] = []
    monkeypatch.setattr(
        module,
        "maybe_attach_gc_debug_callback",
        lambda: debug_counts.append(gc.get_freeze_count()),
    )

    worker = object.__new__(module.XPUGenerationWorker)
    runner = _FakeRunner()
    setattr(worker, "model_runner", runner)
    monkeypatch.setattr(worker, "_capture_auxiliary_graphs", lambda: None)

    holder, dead_ref = _make_cycle_pair()
    freeze_gc_heap()
    del holder
    gc.collect()
    assert dead_ref() is not None

    times = worker.compile_or_warm_up_model()

    assert dead_ref() is None
    assert runner.profile_runs == 1
    assert times.encoder == 0.0 and times.language_model >= 0.0
    assert debug_counts and debug_counts[0] > restore_gc_freeze
    assert gc.get_freeze_count() > restore_gc_freeze


def test_diffusion_startup_gc_scope_nestable_concurrent_and_safe_on_errors(
    restore_gc_freeze: int,
) -> None:
    """_freeze_gc_during_startup handles nesting, concurrency, cycle release, and BaseException."""
    from vllm_omni.diffusion.worker.diffusion_worker import _freeze_gc_during_startup

    holder, dead_ref = _make_cycle_pair()
    with _freeze_gc_during_startup():
        assert gc.get_freeze_count() > restore_gc_freeze
        del holder
        gc.collect()
        assert dead_ref() is not None
        with _freeze_gc_during_startup():
            assert gc.get_freeze_count() > restore_gc_freeze
        assert gc.get_freeze_count() > restore_gc_freeze
    assert gc.get_freeze_count() == 0
    gc.collect()
    assert dead_ref() is None

    first_entered = threading.Event()
    second_entered = threading.Event()
    first_exited = threading.Event()

    def first_worker() -> None:
        try:
            with _freeze_gc_during_startup():
                assert gc.get_freeze_count() > restore_gc_freeze
                first_entered.set()
                assert second_entered.wait(timeout=5.0)
        finally:
            first_entered.set()
            first_exited.set()

    def second_worker() -> None:
        try:
            assert first_entered.wait(timeout=5.0)
            with _freeze_gc_during_startup():
                assert gc.get_freeze_count() > restore_gc_freeze
                second_entered.set()
                assert first_exited.wait(timeout=5.0)
                assert gc.get_freeze_count() > restore_gc_freeze
        finally:
            second_entered.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(first_worker)
        f2 = pool.submit(second_worker)
        f1.result(timeout=10.0)
        f2.result(timeout=10.0)
    assert gc.get_freeze_count() == 0

    with pytest.raises(SystemExit):
        with _freeze_gc_during_startup():
            assert gc.get_freeze_count() > restore_gc_freeze
            raise SystemExit(1)
    assert gc.get_freeze_count() == 0


def test_diffusion_startup_gc_scope_preserves_prior_colocated_worker_freeze(
    restore_gc_freeze: int,
) -> None:
    """Prior uni-host AR/generation freezes stay intact while new diffusion cycles remain collectable."""
    from vllm.utils.gc_utils import freeze_gc_heap

    from vllm_omni.diffusion.worker.diffusion_worker import (
        _freeze_gc_during_startup,
        _is_gc_object_frozen,
    )

    ar_holder, ar_ref = _make_cycle_pair()
    freeze_gc_heap()
    frozen_by_ar = gc.get_freeze_count()
    assert frozen_by_ar > restore_gc_freeze
    assert _is_gc_object_frozen(gc.__dict__)

    with _freeze_gc_during_startup():
        diff_holder, diff_ref = _make_cycle_pair()
        with _freeze_gc_during_startup():
            assert _is_gc_object_frozen(gc.__dict__)

    assert _is_gc_object_frozen(gc.__dict__)
    assert gc.get_freeze_count() >= frozen_by_ar

    with pytest.raises(RuntimeError, match="diffusion init failed"):
        with _freeze_gc_during_startup():
            raise RuntimeError("diffusion init failed")
    assert _is_gc_object_frozen(gc.__dict__)

    del ar_holder
    del diff_holder
    gc.collect()
    assert ar_ref() is not None
    assert diff_ref() is None

    gc.unfreeze()
    gc.collect()
    assert ar_ref() is None
    assert not _is_gc_object_frozen(gc.__dict__)


def test_diffusion_startup_gc_scope_preserves_concurrent_freeze_and_interrupted_exit(
    monkeypatch: pytest.MonkeyPatch,
    restore_gc_freeze: int,
) -> None:
    """Concurrent uni-host freezes stay intact and interrupted exit checks still unfreeze owned scopes."""
    from vllm.utils.gc_utils import freeze_gc_heap

    from vllm_omni.diffusion.worker.diffusion_worker import (
        _freeze_gc_during_startup,
        _is_gc_object_frozen,
    )

    del restore_gc_freeze
    with _freeze_gc_during_startup():
        gc.unfreeze()
        concurrent_ar_holder, concurrent_ar_ref = _make_cycle_pair()
        freeze_gc_heap()
        del concurrent_ar_holder

    assert _is_gc_object_frozen(gc.__dict__)
    gc.collect()
    assert concurrent_ar_ref() is not None

    gc.unfreeze()
    gc.collect()
    assert concurrent_ar_ref() is None

    real_is_frozen = diffusion_worker_module._is_gc_object_frozen
    calls = 0

    def interrupt_on_exit_probe(target: object) -> bool:
        nonlocal calls
        calls += 1
        if target is not gc.__dict__:
            raise KeyboardInterrupt("interrupted during exit probe")
        return real_is_frozen(target)

    monkeypatch.setattr(diffusion_worker_module, "_is_gc_object_frozen", interrupt_on_exit_probe)
    with pytest.raises(KeyboardInterrupt, match="interrupted during exit probe"):
        with _freeze_gc_during_startup():
            entry_checks = calls
    assert entry_checks == 1
    assert gc.get_freeze_count() == 0
    assert not real_is_frozen(gc.__dict__)


@pytest.mark.parametrize("fail_during_init", [False, True])
def test_diffusion_worker_init_scopes_gc_freeze_across_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
    restore_gc_freeze: int,
    fail_during_init: bool,
) -> None:
    """DiffusionWorker.__init__ freezes during startup and always unfreezes on return or error."""
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    observed_counts: list[int] = []

    def fake_init_device(self: DiffusionWorker) -> None:
        observed_counts.append(gc.get_freeze_count())
        if fail_during_init:
            raise RuntimeError("boom during init_device")
        self.device = torch.device("cpu")
        self.vllm_config = cast(VllmConfig, _FakeWorkerConfig())

    def fake_load_model(self: DiffusionWorker, **_kwargs: object) -> None:
        observed_counts.append(gc.get_freeze_count())

    monkeypatch.setattr(diffusion_worker_module, "parse_weight_stack", lambda _wb: ())
    monkeypatch.setattr(diffusion_worker_module, "set_process_weight_stack", lambda _stack, owner: not fail_during_init)
    monkeypatch.setattr(diffusion_worker_module, "clear_process_weight_stack", lambda **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(diffusion_worker_module, "model_parallel_is_initialized", lambda: False)
    monkeypatch.setattr(diffusion_worker_module, "set_current_vllm_config", lambda _cfg: nullcontext())
    monkeypatch.setattr(DiffusionEngine, "resolve_model_runner_class", staticmethod(lambda **_kwargs: _FakeRunner))
    monkeypatch.setattr(DiffusionWorker, "init_device", fake_init_device)
    monkeypatch.setattr(DiffusionWorker, "_create_profiler", lambda _self: None)
    monkeypatch.setattr(DiffusionWorker, "load_model", fake_load_model)
    monkeypatch.setattr(DiffusionWorker, "_init_weight_transfer_engine", lambda _self: None)
    monkeypatch.setattr(DiffusionWorker, "init_lora_manager", lambda _self: None)

    od_config = cast(OmniDiffusionConfig, _FakeDiffusionConfig())
    if fail_during_init:
        with pytest.raises(RuntimeError, match="boom during init_device"):
            DiffusionWorker(local_rank=0, rank=0, od_config=od_config)
        assert observed_counts and observed_counts[0] > restore_gc_freeze
        assert gc.get_freeze_count() == 0
    else:
        DiffusionWorker(local_rank=0, rank=0, od_config=od_config)
        assert len(observed_counts) == 2 and all(count > restore_gc_freeze for count in observed_counts)
        assert gc.get_freeze_count() == 0


def test_diffusion_worker_load_model_and_kv_profiling_scope_freeze(
    monkeypatch: pytest.MonkeyPatch,
    restore_gc_freeze: int,
) -> None:
    """DiffusionWorker.load_model and determine_available_kv_memory freeze only within their scope."""
    from vllm_omni.distributed.weight_sharing import worker_session

    load_counts: list[int] = []
    profile_counts: list[int] = []
    platform = _FakePlatform()

    @contextmanager
    def fake_memory_profiling(_snap: object, weights_memory: int = 0) -> Iterator[_FakeProfileResult]:
        del weights_memory
        profile_counts.append(gc.get_freeze_count())
        yield _FakeProfileResult()

    monkeypatch.setattr(diffusion_worker_module, "current_omni_platform", platform)
    monkeypatch.setattr(diffusion_worker_module, "_flashinfer_autotune_wanted", lambda _cfg: False)
    monkeypatch.setattr(diffusion_worker_module, "set_forward_context", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(diffusion_worker_module, "set_current_vllm_config", lambda _cfg: nullcontext())
    monkeypatch.setattr(diffusion_worker_module, "is_unified", lambda _cfg: False)
    monkeypatch.setattr(diffusion_worker_module, "get_process_gpu_memory", lambda _rank: None)
    monkeypatch.setattr(worker_session, "install_runner_session", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diffusion_worker_module, "memory_profiling", fake_memory_profiling)
    monkeypatch.setattr(
        diffusion_worker_module,
        "_run_and_gather_rank_values",
        lambda _label, fn: [fn()],
    )

    worker = object.__new__(DiffusionWorker)
    runner = _FakeRunner(
        on_load=lambda: load_counts.append(gc.get_freeze_count()),
        on_profile=lambda: profile_counts.append(gc.get_freeze_count()),
    )
    for attr, value in (
        ("rank", 0),
        ("local_rank", 0),
        ("od_config", _FakeDiffusionConfig()),
        ("vllm_config", _FakeWorkerConfig()),
        ("model_runner", runner),
        ("lora_manager", None),
        ("init_snapshot", _FakeMemorySnapshot(device="cpu", free_memory=1024)),
        ("requested_memory", 512),
    ):
        setattr(worker, attr, value)
    monkeypatch.setattr(worker, "_maybe_get_memory_pool_context", lambda _tag: nullcontext())
    monkeypatch.setattr(worker, "init_lora_manager", lambda: None)

    worker.load_model()
    assert load_counts and load_counts[0] > restore_gc_freeze
    assert gc.get_freeze_count() == 0

    budgets = worker.determine_available_kv_memory([])
    assert budgets == [256]
    assert len(profile_counts) == 2 and all(count > restore_gc_freeze for count in profile_counts)
    assert gc.get_freeze_count() == 0
