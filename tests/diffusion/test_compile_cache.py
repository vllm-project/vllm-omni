# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Diffusion persistent compile cache and opt-in mega-cache."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import vllm_omni.diffusion.compile_cache as cc_mod
from vllm_omni.diffusion.compile_cache import (
    DiffusionCompileCacheManager,
    compute_diffusion_compile_cache_key,
)
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_od_config(**overrides) -> OmniDiffusionConfig:
    defaults = {
        "model": "test-org/test-diffusion-model",
        "model_class_name": "TestDiffusionPipeline",
        "dtype": torch.bfloat16,
        "enforce_eager": False,
        "diffusion_compile_granularity": "regional",
        "diffusion_compile_dynamic": True,
        "parallel_config": DiffusionParallelConfig(),
    }
    defaults.update(overrides)
    return OmniDiffusionConfig(**defaults)


@pytest.fixture(autouse=True)
def _reset_cache_ownership(monkeypatch):
    monkeypatch.setattr(cc_mod, "_last_assigned_inductor_dir", None)
    monkeypatch.setattr(cc_mod, "_last_assigned_triton_dir", None)
    monkeypatch.setattr(cc_mod, "_process_mega_cache_exported", False)
    for var in (
        "VLLM_CACHE_ROOT",
        "VLLM_DISABLE_COMPILE_CACHE",
        "VLLM_OMNI_DISABLE_DIFFUSION_COMPILE_CACHE",
        "VLLM_OMNI_DIFFUSION_MEGA_CACHE",
        "VLLM_OMNI_DIFFUSION_MEGA_CACHE_DIR",
        "VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
    ):
        monkeypatch.delenv(var, raising=False)


def test_compile_cache_key_deterministic_and_sensitive():
    cfg_a = _make_od_config()
    cfg_b = _make_od_config()
    key_a = compute_diffusion_compile_cache_key(cfg_a, rank=0, world_size=1, device=torch.device("cpu"))
    key_b = compute_diffusion_compile_cache_key(cfg_b, rank=0, world_size=1, device=torch.device("cpu"))
    assert key_a == key_b
    assert len(key_a) == 16

    # Distinct compile, topology, adapter, offload, revision, and rank choices must diverge.
    variants = [
        _make_od_config(revision="rev-2"),
        _make_od_config(diffusion_compile_granularity="full"),
        _make_od_config(diffusion_compile_dynamic=False),
        _make_od_config(diffusion_use_graph=True),
        _make_od_config(enable_cpu_offload=True),
        _make_od_config(lora_path="/tmp/lora-a", lora_scale=0.5),
        _make_od_config(additional_config={"custom_kernel_flag": True}),
        _make_od_config(parallel_config=DiffusionParallelConfig(ulysses_degree=2)),
    ]
    for variant in variants:
        assert compute_diffusion_compile_cache_key(variant, rank=0, world_size=1, device=torch.device("cpu")) != key_a

    # Different ranks must produce distinct keys by default.
    assert compute_diffusion_compile_cache_key(cfg_a, rank=1, world_size=2, device=torch.device("cpu")) != key_a


def test_initialize_redirects_local_caches_and_respects_caller_overrides(tmp_path, monkeypatch):
    cache_root = tmp_path / "vllm_cache"
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(cache_root))

    cfg = _make_od_config()
    mgr = DiffusionCompileCacheManager(cfg, rank=0, world_size=1, device=torch.device("cpu"))
    mgr.initialize()

    assert mgr.enabled is True
    assert mgr.cache_key is not None
    assert mgr.inductor_dir_overridden is False
    assert mgr.triton_dir_overridden is False
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == mgr.inductor_cache_dir
    assert os.environ["TRITON_CACHE_DIR"] == mgr.triton_cache_dir
    assert mgr.inductor_cache_dir.startswith(str(cache_root / "diffusion_compile_cache" / mgr.cache_key / "rank0"))
    assert os.path.isdir(mgr.inductor_cache_dir)
    assert os.path.isdir(mgr.triton_cache_dir)

    # A second in-process manager for a different model updates owned dirs cleanly.
    cfg2 = _make_od_config(model="test-org/other-model")
    mgr2 = DiffusionCompileCacheManager(cfg2, rank=0, world_size=1, device=torch.device("cpu"))
    mgr2.initialize()
    assert mgr2.cache_key != mgr.cache_key
    assert mgr2.inductor_dir_overridden is False
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == mgr2.inductor_cache_dir

    # Explicit caller overrides must be respected and never clobbered.
    custom_inductor = str(tmp_path / "custom_inductor")
    custom_triton = str(tmp_path / "custom_triton")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", custom_inductor)
    monkeypatch.setenv("TRITON_CACHE_DIR", custom_triton)
    mgr3 = DiffusionCompileCacheManager(cfg, rank=0, world_size=1, device=torch.device("cpu"))
    mgr3.initialize()
    assert mgr3.inductor_dir_overridden is True
    assert mgr3.triton_dir_overridden is True
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == custom_inductor
    assert os.environ["TRITON_CACHE_DIR"] == custom_triton


def test_disabled_compile_cache_and_eager_mode_are_noops(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")
    mgr = DiffusionCompileCacheManager(_make_od_config(), rank=0, world_size=1, device=torch.device("cpu"))
    mgr.initialize()
    assert mgr.enabled is False
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ
    assert mgr.maybe_save_mega_cache() is False

    monkeypatch.delenv("VLLM_DISABLE_COMPILE_CACHE")
    eager_mgr = DiffusionCompileCacheManager(
        _make_od_config(enforce_eager=True), rank=0, world_size=1, device=torch.device("cpu")
    )
    eager_mgr.initialize()
    assert eager_mgr.enabled is False
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ


def test_mega_cache_one_shot_export_import_prevents_double_save_and_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm_cache"))
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_MEGA_CACHE", "1")
    mega_dir = tmp_path / "mega_blobs"
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_MEGA_CACHE_DIR", str(mega_dir))

    save_calls = []
    load_calls = []

    def _fake_save():
        save_calls.append(1)
        return b"FAKE_MEGA_BLOB_V1", SimpleNamespace(inductor_artifacts=["a1", "a2"])

    def _fake_load(blob: bytes):
        load_calls.append(blob)
        return SimpleNamespace(inductor_artifacts=["a1", "a2"])

    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", _fake_save)
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", _fake_load)

    cfg = _make_od_config()
    # Process 1 (cold): no blob exists -> saves ONCE; second save call is a strict no-op.
    cold_mgr = DiffusionCompileCacheManager(cfg, rank=0, world_size=1, device=torch.device("cpu"))
    cold_mgr.initialize()
    assert cold_mgr.mega_cache_blob_loaded is False
    assert cold_mgr.maybe_save_mega_cache() is True
    assert cold_mgr.maybe_save_mega_cache() is False  # Never double-save in one process!
    assert len(save_calls) == 1
    assert cold_mgr.mega_cache_path is not None
    assert os.path.isfile(cold_mgr.mega_cache_path)
    assert cold_mgr.mega_cache_saved_bytes == len(b"FAKE_MEGA_BLOB_V1")
    assert cold_mgr.mega_cache_saved_artifacts == {"inductor_artifacts": 2}

    # Process 2 (warm): loads existing blob -> NEVER overwrites it on save.
    monkeypatch.setattr(cc_mod, "_process_mega_cache_exported", False)
    warm_mgr = DiffusionCompileCacheManager(cfg, rank=0, world_size=1, device=torch.device("cpu"))
    warm_mgr.initialize()
    assert warm_mgr.mega_cache_blob_loaded is True
    assert warm_mgr.mega_cache_loaded_artifacts == {"inductor_artifacts": 2}
    assert load_calls == [b"FAKE_MEGA_BLOB_V1"]
    assert warm_mgr.maybe_save_mega_cache() is False
    assert len(save_calls) == 1  # Still 1; loaded blob was never re-serialized or clobbered.


def test_mega_cache_single_shot_enforced_process_wide_across_managers(tmp_path, monkeypatch):
    """Two sequential managers with different cache keys in one process must not call save_cache_artifacts twice."""
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm_cache"))
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_MEGA_CACHE", "1")

    save_calls = []

    def _fake_save():
        save_calls.append(1)
        return b"BLOB_1", SimpleNamespace(inductor_artifacts=["a1"])

    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", _fake_save)

    mgr1 = DiffusionCompileCacheManager(
        _make_od_config(model="org/model-a"), rank=0, world_size=1, device=torch.device("cpu")
    )
    mgr1.initialize()
    assert mgr1.maybe_save_mega_cache() is True

    mgr2 = DiffusionCompileCacheManager(
        _make_od_config(model="org/model-b"), rank=0, world_size=1, device=torch.device("cpu")
    )
    mgr2.initialize()
    assert mgr2.maybe_save_mega_cache() is False
    assert len(save_calls) == 1
    assert mgr2.mega_cache_path is not None
    assert not os.path.exists(mgr2.mega_cache_path)


def test_mega_cache_require_flag_fails_fast_on_missing_or_corrupt_blob(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm_cache"))
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_MEGA_CACHE", "1")
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE", "1")

    cfg = _make_od_config()
    mgr = DiffusionCompileCacheManager(cfg, rank=0, world_size=1, device=torch.device("cpu"))
    with pytest.raises(FileNotFoundError, match="Required diffusion mega-cache blob not found"):
        mgr.initialize()

    # Write corrupt bytes at the expected path -> must raise RuntimeError when required.
    assert mgr.mega_cache_path is not None
    os.makedirs(os.path.dirname(mgr.mega_cache_path), exist_ok=True)
    with open(mgr.mega_cache_path, "wb") as f:
        f.write(b"not-a-valid-torch-cache-blob")

    mgr2 = DiffusionCompileCacheManager(cfg, rank=0, world_size=1, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="Failed to load required diffusion mega-cache blob"):
        mgr2.initialize()


def test_real_torch_compile_mega_cache_roundtrip_on_cpu(tmp_path, monkeypatch):
    """Verify real PyTorch save_cache_artifacts -> load_cache_artifacts roundtrip."""
    from torch.compiler._cache import CacheArtifactManager

    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm_cache"))
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_MEGA_CACHE", "1")

    class _TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.linear(x))

    cfg = _make_od_config(model="test-org/real-cpu-compile")

    with CacheArtifactManager.with_fresh_cache():
        cold_mgr = DiffusionCompileCacheManager(cfg, rank=0, world_size=1, device=torch.device("cpu"))
        cold_mgr.initialize()

        mod = torch.compile(_TinyBlock())
        out_cold = mod(torch.randn(2, 8))
        assert out_cold.shape == (2, 8)

        saved = cold_mgr.maybe_save_mega_cache()
        assert saved is True
        assert cold_mgr.mega_cache_path is not None
        assert os.path.isfile(cold_mgr.mega_cache_path)
        assert cold_mgr.mega_cache_saved_bytes > 0

    # Reload into a completely clean inductor dir with only the exported blob.
    monkeypatch.setattr(cc_mod, "_process_mega_cache_exported", False)
    empty_inductor = tmp_path / "fresh_empty_inductor"
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(empty_inductor))
    with CacheArtifactManager.with_fresh_cache():
        warm_mgr = DiffusionCompileCacheManager(cfg, rank=0, world_size=1, device=torch.device("cpu"))
        warm_mgr.initialize()
        assert warm_mgr.mega_cache_blob_loaded is True
        assert sum(warm_mgr.mega_cache_loaded_artifacts.values()) > 0
        # Confirm it will not re-save/clobber after load.
        assert warm_mgr.maybe_save_mega_cache() is False


def test_diffusion_engine_run_startup_warmup_always_finalizes_compile_cache_and_metrics(monkeypatch):
    """Ensure run_startup_warmup saves mega-cache even when Helios profiles are absent,
    and collect_startup_metrics computes critical-path maxima."""
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_MEGA_CACHE", "1")
    engine = object.__new__(DiffusionEngine)
    engine.od_config = _make_od_config(additional_config={})
    engine.startup_metrics = {"engine_init_time_s": 1.25}
    engine._last_dummy_run_skipped = False

    rpc_calls: list[str] = []

    def _dummy_run():
        engine._last_dummy_run_skipped = False

    def _collective_rpc(method: str, *args, **kwargs):
        rpc_calls.append(method)
        if method == "save_compile_cache":
            return [True, True]
        if method == "get_startup_metrics":
            return [
                {"rank": 0, "model_load_time_s": 2.0, "compile_setup_time_s": 0.1, "compile_applied": True},
                {"rank": 1, "model_load_time_s": 3.5, "compile_setup_time_s": 0.2, "compile_applied": True},
            ]
        return []

    engine._dummy_run = _dummy_run
    engine.collective_rpc = _collective_rpc

    engine.run_startup_warmup()
    engine.collect_startup_metrics()

    assert rpc_calls == ["save_compile_cache", "get_startup_metrics"]
    assert engine.startup_metrics["engine_init_time_s"] == pytest.approx(1.25)
    assert engine.startup_metrics["max_model_load_time_s"] == pytest.approx(3.5)
    assert engine.startup_metrics["max_compile_setup_time_s"] == pytest.approx(0.2)
    assert engine.startup_metrics["any_compile_applied"] is True
    assert engine.startup_metrics["warmup_skipped"] is False
    assert "compile_cache_save_time_s" in engine.startup_metrics
    assert engine.startup_metrics["total_startup_time_s"] >= 1.25
    assert len(engine.startup_metrics["worker_metrics"]) == 2


def test_compile_applied_distinguishes_eager_setup_compile_from_wrapped_modules(monkeypatch):
    """Intentionally eager setup_compile() (like MiniMax-H3) must report compile_applied=False."""
    import vllm_omni.diffusion.worker.diffusion_model_runner as runner_mod
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    class _EagerPipeline(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = nn.Linear(4, 4)

        def setup_compile(self) -> None:
            # Intentionally keeps transformer eager.
            return None

    class _CompiledPipeline(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = nn.Linear(4, 4)

        def setup_compile(self) -> None:
            orig = self.transformer.forward
            self.transformer.forward = lambda x: orig(x)

    def _run_compile_block(pipeline_cls):
        runner = object.__new__(DiffusionModelRunner)
        runner.od_config = _make_od_config(enforce_eager=False)
        runner.vllm_config = SimpleNamespace(load_config=None)
        runner.device = torch.device("cpu")
        runner.pipeline = None
        runner.cache_backend = None
        runner.offload_backend = None
        runner.prompt_embed_cache = None
        runner._interaction_coordinator = None
        runner._weight_share_backend = None
        runner.model_memory_usage = 0
        runner.model_load_time_s = 0.0
        runner.compile_setup_time_s = 0.0
        runner.compile_setup_completed = False
        runner.compiled_modules_count = 0
        runner.compile_applied = False

        monkeypatch.setattr(runner, "_require_attention_schedule_pipeline", lambda _lf: None)
        monkeypatch.setattr(runner, "_validate_service_attention_schedule", lambda: None)
        monkeypatch.setattr(runner_mod.current_omni_platform, "init_diffusion_model_runner_runtime", lambda **_: None)
        monkeypatch.setattr(runner_mod.current_omni_platform, "supports_torch_inductor", lambda: True)
        monkeypatch.setattr(runner_mod, "warn_if_denoise_graph_unsupported", lambda *_: None)
        monkeypatch.setattr(runner_mod, "enable_offload_backend", lambda _cfg, pipe, device=None: (pipe, None))
        monkeypatch.setattr(runner_mod, "get_cache_backend", lambda *_: None)
        monkeypatch.setattr(runner_mod.InteractionCoordinator, "build", lambda *_: None)

        class _FakeLoader:
            def __init__(self, *_args, **_kwargs):
                pass

            def load_model(self, **_kwargs):
                return pipeline_cls()

        class _FakeMemProf:
            consumed_memory = 0

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        monkeypatch.setattr(runner_mod, "DiffusersPipelineLoader", _FakeLoader)
        monkeypatch.setattr(runner_mod, "DeviceMemoryProfiler", _FakeMemProf)
        runner.load_model()
        return runner

    eager_runner = _run_compile_block(_EagerPipeline)
    assert eager_runner.compile_setup_completed is True
    assert eager_runner.compiled_modules_count == 0
    assert eager_runner.compile_applied is False

    compiled_runner = _run_compile_block(_CompiledPipeline)
    assert compiled_runner.compile_setup_completed is True
    assert compiled_runner.compiled_modules_count == 1
    assert compiled_runner.compile_applied is True


def test_shared_triton_cache_across_ranks_and_device_index_fingerprint(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Same-host ranks share TRITON_CACHE_DIR while keeping Inductor dirs per-rank,
    and device_index is forwarded to platform device queries."""
    from vllm.platforms import current_platform

    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    queried_indices: list[int] = []

    def _fake_device_name(device_id: int = 0) -> str:
        queried_indices.append(device_id)
        return "GPU-A" if device_id < 2 else "GPU-B"

    def _fake_device_cap(device_id: int = 0) -> tuple[int, int]:
        return (10, 0) if device_id < 2 else (9, 0)

    monkeypatch.setattr(current_platform, "get_device_name", _fake_device_name)
    monkeypatch.setattr(current_platform, "get_device_capability", _fake_device_cap)

    cfg = _make_od_config()
    m0 = DiffusionCompileCacheManager(cfg, rank=0, world_size=2, device=torch.device("cuda", 0))
    m0.initialize()
    m1 = DiffusionCompileCacheManager(cfg, rank=1, world_size=2, device=torch.device("cuda", 1))
    m1.initialize()
    m2 = DiffusionCompileCacheManager(cfg, rank=2, world_size=3, device=torch.device("cuda", 2))
    m2.initialize()

    assert 0 in queried_indices and 1 in queried_indices and 2 in queried_indices
    assert m0.inductor_cache_dir != m1.inductor_cache_dir
    assert m0.triton_cache_dir == m1.triton_cache_dir
    assert m0.triton_cache_dir != m2.triton_cache_dir


def test_atomic_exclusive_publish_and_precompile_artifacts_telemetry(tmp_path, monkeypatch: pytest.MonkeyPatch):
    import errno
    import types

    from vllm_omni.diffusion.compile_cache import _atomic_write_bytes_exclusive, _summarize_cache_info

    target = tmp_path / "mega.bin"
    assert _atomic_write_bytes_exclusive(str(target), b"first") is True
    assert _atomic_write_bytes_exclusive(str(target), b"second") is False
    assert target.read_bytes() == b"first"

    # Hard-link-unsupported fallback uses an exclusive lockfile and does not clobber.
    fallback_target = tmp_path / "fallback.bin"
    monkeypatch.setattr(os, "link", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "unsupported")))
    assert _atomic_write_bytes_exclusive(str(fallback_target), b"win") is True
    assert _atomic_write_bytes_exclusive(str(fallback_target), b"lose") is False
    assert fallback_target.read_bytes() == b"win"

    # Unexpected OSError (e.g., ENOSPC) is propagated rather than swallowed into fallback.
    enospc_target = tmp_path / "enospc.bin"
    monkeypatch.setattr(os, "link", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "no space")))
    with pytest.raises(OSError):
        _atomic_write_bytes_exclusive(str(enospc_target), b"x")

    fake_info = types.SimpleNamespace(inductor_artifacts=["a"], precompile_artifacts=["p1", "p2"])
    assert _summarize_cache_info(fake_info) == {"inductor_artifacts": 1, "precompile_artifacts": 2}


def test_failed_mega_cache_publish_still_sets_process_wide_guard(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """If save_cache_artifacts succeeds but disk write fails (e.g. ENOSPC), a second manager
    must not call save_cache_artifacts() again in the same process."""
    import errno

    from vllm_omni.diffusion import compile_cache as cc

    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_MEGA_CACHE", "1")
    save_calls = []

    def _fake_save():
        save_calls.append(1)
        return b"blob", None

    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", _fake_save)
    monkeypatch.setattr(
        cc,
        "_atomic_write_bytes_exclusive",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "no space")),
    )

    cfg1 = _make_od_config(model="org/model-a")
    m1 = DiffusionCompileCacheManager(cfg1, rank=0, world_size=1, device=torch.device("cpu"))
    m1.initialize()
    assert m1.maybe_save_mega_cache() is False
    assert len(save_calls) == 1

    cfg2 = _make_od_config(model="org/model-b")
    m2 = DiffusionCompileCacheManager(cfg2, rank=0, world_size=1, device=torch.device("cpu"))
    m2.initialize()
    assert m2.maybe_save_mega_cache() is False
    assert len(save_calls) == 1
