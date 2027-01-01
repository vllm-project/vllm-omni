# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for unified worker and model-runner dispatch (RFC 01-6)."""

from __future__ import annotations

import gc
import weakref
from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.weight_management.fakes import FakeMemoryPools, FakeRuntimeFactory, install_runtime
from vllm_omni.diffusion.data import CuMemTag, OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import LifecycleError
from vllm_omni.diffusion.weight_management.interfaces import LoadState
from vllm_omni.diffusion.weight_management.startup import WeightBackend, process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_runner(od_config: OmniDiffusionConfig):
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    runner = object.__new__(DiffusionModelRunner)
    runner.vllm_config = SimpleNamespace()
    runner.od_config = od_config
    runner.device = torch.device("cpu")
    runner.pipeline = None
    runner.weight_runtime = None
    runner.cache_backend = None
    runner.offload_backend = None
    runner.prompt_embed_cache = None
    runner._interaction_coordinator = None
    runner.model_memory_usage = 0
    runner._validate_service_attention_schedule = lambda: None
    return runner


def test_runner_unified_load_installs_services_and_rejects_reload_without_close(monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_mod

    monkeypatch.setattr(runner_mod.current_omni_platform, "init_diffusion_model_runner_runtime", lambda **kw: None)
    monkeypatch.setattr(runner_mod.current_omni_platform, "supports_torch_inductor", lambda: False)
    monkeypatch.setattr(runner_mod, "get_cache_backend", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod.InteractionCoordinator, "build", lambda pipeline, cfg: SimpleNamespace(p=pipeline))

    monkeypatch.setattr(runner_mod, "install_prompt_embed_cache", lambda *a, **kw: pytest.fail("cache disabled"))
    od_config = OmniDiffusionConfig(weight_backend="unified", enable_prompt_embed_cache="false")
    runner = _make_runner(od_config)
    factory = FakeRuntimeFactory()
    pools = FakeMemoryPools()

    install_runtime(monkeypatch, factory)

    runner.load_model(memory_pools=pools)
    assert runner.weight_runtime is not None
    assert runner.weight_runtime.state is LoadState.IN_SERVICE
    assert runner.pipeline is runner.weight_runtime.model
    assert runner.offload_backend is None
    assert runner._interaction_coordinator is not None

    with pytest.raises(LifecycleError, match="closed before reloading"):
        runner.load_model(memory_pools=pools)

    pipeline = weakref.ref(runner.pipeline)
    runner.close_weight_runtime()
    assert runner.weight_runtime is None
    assert runner.pipeline is None
    assert runner._interaction_coordinator is None
    gc.collect()
    assert pipeline() is None
    assert factory.offloader is not None and factory.offloader.slot_closed == 1
    runner.close_weight_runtime()
    assert factory.offloader.slot_closed == 1


@pytest.mark.parametrize("backend", ["legacy", "unified"])
@pytest.mark.parametrize("preview", [False, True])
def test_magi2_rejects_strategy_without_operation_inventory(monkeypatch, backend, preview):
    from tests.diffusion.weight_management.fakes import FakeLoader
    from vllm_omni.diffusion.data import AttentionConfig
    from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import Magi2Pipeline
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_mod

    cls = Magi2Pipeline if preview else Magi2VideoPipeline
    pipeline = cls.__new__(cls)
    torch.nn.Module.__init__(pipeline)
    config = OmniDiffusionConfig(
        weight_backend=backend,
        model_class_name=cls.__name__,
        enforce_eager=True,
        diffusion_attention_config=AttentionConfig(presets={"base": "FLASH_ATTN"}, layout={"default": "base"}),
    )
    assert config.diffusion_attention_config.strategy is not None
    monkeypatch.setattr(runner_mod.current_omni_platform, "init_diffusion_model_runner_runtime", lambda **kw: None)
    monkeypatch.setattr(
        runner_mod, "DiffusersPipelineLoader", lambda *a, **kw: SimpleNamespace(load_model=lambda **kw: pipeline)
    )
    install_runtime(monkeypatch, FakeRuntimeFactory())
    monkeypatch.setattr(FakeLoader, "build_structure", lambda self: (pipeline, None))
    with pytest.raises((RuntimeError, ValueError), match="attention_strategy_components"):
        _make_runner(config).load_model(memory_pools=FakeMemoryPools())


@pytest.mark.parametrize("compiled", [True, False])
def test_unified_strategy_requires_compiled_forward_bank(monkeypatch, compiled):
    from unittest.mock import Mock

    from tests.diffusion.weight_management.fakes import FakeLoader, make_startup_context, run_startup
    from vllm_omni.diffusion.attention.strategy import AttentionOperation
    from vllm_omni.diffusion.data import AttentionConfig

    ctx = make_startup_context(compile_enabled=True)
    ctx.od_config.diffusion_attention_config = AttentionConfig(
        presets={"base": "FLASH_ATTN"}, layout={"default": "base"}
    )
    ctx.od_config.enforce_eager = False
    ctx.od_config.diffusion_compile_dynamic = True
    ctx.od_config.diffusion_compile_granularity = "regional"
    op = AttentionOperation("self.0", 0, "self", None, component="0")
    runner = SimpleNamespace(plan=SimpleNamespace(operations=[op]), compile=Mock(), compiled=compiled)
    build = FakeLoader.build_structure

    def build_with_strategy(loader):
        model, catalog = build(loader)
        model.attention_strategy_components = ("0",)
        model[0]._attention_strategy_runner = runner
        return model, catalog

    monkeypatch.setattr(FakeLoader, "build_structure", build_with_strategy)
    if compiled:
        run_startup(ctx, FakeRuntimeFactory()).close()
    else:
        with pytest.raises(ValueError, match="configured compilation mode"):
            run_startup(ctx, FakeRuntimeFactory())
    runner.compile.assert_called_once_with(dynamic=True, granularity="regional")


def test_runner_legacy_load_keeps_existing_call_sequence(monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_mod

    calls: list[str] = []
    fake_pipeline = SimpleNamespace(setup_compile=lambda: calls.append("setup_compile"))

    class _FakeLegacyLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load_model(self, **kwargs):
            calls.append("legacy.load_model")
            return fake_pipeline

    monkeypatch.setattr(runner_mod.current_omni_platform, "init_diffusion_model_runner_runtime", lambda **kw: None)
    monkeypatch.setattr(runner_mod.current_omni_platform, "supports_torch_inductor", lambda: True)
    monkeypatch.setattr(runner_mod, "DiffusersPipelineLoader", _FakeLegacyLoader)

    def enable_backend(cfg, pipe, device):
        calls.append("enable_offload_backend")
        return pipe, "legacy-backend"

    monkeypatch.setattr(runner_mod, "enable_offload_backend", enable_backend)
    monkeypatch.setattr(runner_mod, "get_cache_backend", lambda *a, **kw: None)
    monkeypatch.setattr(runner_mod.InteractionCoordinator, "build", lambda p, c: None)

    od_config = OmniDiffusionConfig(weight_backend="legacy", enforce_eager=False)
    runner = _make_runner(od_config)
    runner.load_model()

    assert calls == ["legacy.load_model", "enable_offload_backend", "setup_compile"]
    assert runner.pipeline is fake_pipeline
    assert runner.offload_backend == "legacy-backend"
    assert runner.weight_runtime is None


def test_worker_unified_shutdown_order_and_reinit(monkeypatch):
    from vllm_omni.diffusion.weight_management import group as group_mod
    from vllm_omni.diffusion.worker import diffusion_worker as worker_mod

    events: list[str] = []
    monkeypatch.setattr(worker_mod.DiffusionWorker, "init_device", lambda self: None)
    monkeypatch.setattr(worker_mod.DiffusionWorker, "_create_profiler", lambda self: None)
    monkeypatch.setattr(worker_mod.DiffusionWorker, "init_lora_manager", lambda self: events.append("init_lora"))
    monkeypatch.setattr(worker_mod, "destroy_distributed_env", lambda: events.append("destroy_distributed_env"))
    monkeypatch.setattr(group_mod, "destroy_allgather_groups", lambda: events.append("destroy_allgather_groups"))
    monkeypatch.setattr(worker_mod.current_omni_platform, "empty_cache", lambda: None)

    runner_stub = SimpleNamespace(
        offload_backend=None,
        kv_transfer_manager=None,
        pipeline="initial",
        close_weight_runtime=lambda: events.append("close_weight_runtime"),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.diffusion_engine.resolve_obj_by_qualname", lambda name: lambda **kw: runner_stub
    )

    od_config = OmniDiffusionConfig(
        stage_id=0,
        weight_backend="unified",
        diffusion_model_runner_cls="test.Runner",
    )
    worker = worker_mod.DiffusionWorker(0, 0, od_config, skip_load_model=True)
    assert process_weight_backend() is WeightBackend.UNIFIED

    worker.lora_manager = SimpleNamespace(close=lambda: events.append("close_lora"))
    monkeypatch.setattr(worker, "load_model", lambda **kw: events.append(f"load:{kw['load_format']}"))
    monkeypatch.setattr(worker, "_init_weight_transfer_engine", lambda: None)
    worker_mod.CustomPipelineWorkerExtension.re_init_pipeline(worker, {"pipeline_class": "my.CustomPipeline"})
    assert events[:4] == ["close_lora", "close_weight_runtime", "load:custom_pipeline", "init_lora"]

    events.clear()
    worker.shutdown()
    assert events == ["close_weight_runtime", "destroy_allgather_groups", "destroy_distributed_env"]
    assert process_weight_backend() is WeightBackend.LEGACY


def test_worker_unified_sleep_wake_hooks_and_weight_slots_tag(monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_worker as worker_mod

    assert CuMemTag.WEIGHT_SLOTS.value == "weight_slots"

    events: list[object] = []

    class _FakeAllocator:
        def get_current_usage(self) -> int:
            return 0

        def use_memory_pool(self, tag: str):
            events.append(("pool", tag))
            return nullcontext()

        def sleep(self, offload_tags=()):
            events.append(("sleep", offload_tags))

        def wake_up(self, tags=None):
            events.append(("wake_up", list(tags) if tags is not None else None))

    fake_alloc = _FakeAllocator()
    monkeypatch.setattr(worker_mod, "_get_mem_allocator_instance", lambda: fake_alloc)
    monkeypatch.setattr(worker_mod.current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(worker_mod.current_omni_platform, "empty_cache", lambda: None)
    monkeypatch.setattr(worker_mod.current_omni_platform, "get_free_memory", lambda *a: 1024)
    monkeypatch.setattr(worker_mod.current_omni_platform, "get_device_total_memory", lambda: 2048)

    worker = object.__new__(worker_mod.DiffusionWorker)
    worker.rank = 0
    worker.device = torch.device("cpu")
    worker.od_config = OmniDiffusionConfig(weight_backend="unified", enable_sleep_mode=True)
    worker._owns_sleep_pool = False
    worker._sleep_saved_buffers = {}
    runtime = SimpleNamespace(
        before_sleep=lambda: events.append("before_sleep"),
        after_wake=lambda: events.append("after_wake"),
    )
    worker.model_runner = SimpleNamespace(
        weight_runtime=SimpleNamespace(runtime=runtime),
        pipeline=None,
        _kv_receive_progress=None,
        refresh_diffusion_kv_block_table_layout=lambda: None,
    )

    pools = worker._build_unified_memory_pools()
    assert worker._owns_sleep_pool is True
    with pools.weights(), pools.slots():
        pass
    assert events[:2] == [("pool", "weights"), ("pool", "weight_slots")]

    events.clear()
    worker.sleep(level=1)
    assert events == ["before_sleep", ("sleep", ("weights",))]

    events.clear()
    worker.wake_up(tags=["weights"])
    assert events == [("wake_up", ["weights", "weight_slots"]), "after_wake"]

    events.clear()
    worker.wake_up(tags=["kv_cache"])
    assert events == [("wake_up", ["kv_cache"]), "after_wake"]

    events.clear()
    worker.wake_up(tags=None)
    assert events == [("wake_up", None), "after_wake"]


def test_ar_runner_forwards_memory_pools(monkeypatch):
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
    from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner

    runner = object.__new__(ARDiffusionModelRunner)
    runner.pipeline = None
    calls = []
    monkeypatch.setattr(DiffusionModelRunner, "load_model", lambda self, **kwargs: calls.append(kwargs))
    pools = FakeMemoryPools()
    runner.load_model(memory_pools=pools)
    assert calls[0]["memory_pools"] is pools


def test_ar_reload_releases_old_session_and_pipeline():
    from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner

    runner = object.__new__(ARDiffusionModelRunner)
    runner._sessions = OrderedDict()
    runner._stepwise_chunk_started = {}
    runner._new_session_state = lambda session_id: SimpleNamespace(release_history=lambda sid: None)
    closed = []
    states = []
    for generation in range(2):
        runner.pipeline = runner._ar_diffusion_capability = SimpleNamespace(
            close_ar_diffusion_session=lambda sid, gen=generation: closed.append((gen, sid))
        )
        runner._ar_diffusion_noisy_kv_capability = runner.pipeline
        runner.kv_cache = object()
        runner.noisy_kv_cache = None
        runner._session_capacity = 1
        states.append(runner._get_or_create_session("default"))
        runner.close_weight_runtime()
        assert runner.kv_cache is runner._ar_diffusion_capability is runner._ar_diffusion_noisy_kv_capability is None
        assert not runner._sessions
    assert states[0] is not states[1]
    assert closed == [(0, "default"), (1, "default")]
