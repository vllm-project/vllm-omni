# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("available", [False, True])
def test_dense_flash_capability_tracks_mindiesd(monkeypatch, available):
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu import _310p
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    monkeypatch.setattr(_310p, "is_310p", lambda device=None: False)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "mindiesd" and available else None,
    )

    assert NPUOmniPlatform.supports_diffusion_dense_flash_attention() is available


def test_dense_flash_capability_disabled_on_310p(monkeypatch):
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu import _310p
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    monkeypatch.setattr(_310p, "is_310p", lambda device=None: True)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "mindiesd" else None,
    )

    assert NPUOmniPlatform.supports_diffusion_dense_flash_attention() is False


def test_paged_config_uses_ascend_kernel_block_size() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

    from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=16))
    NPUOmniPlatform.configure_diffusion_vllm_config(
        vllm_config,
        SimpleNamespace(diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER),
    )

    assert vllm_config.cache_config.block_size == AscendAttentionBackend.get_supported_kernel_block_sizes()[0]


def test_strict_ulysses_paged_backend_bypasses_ascend_pcp() -> None:
    pytest.importorskip("vllm_ascend")
    from vllm_ascend.attention.attention_v1 import (
        AscendAttentionBackend,
        AscendAttentionBackendImpl,
        AscendAttentionMetadataBuilder,
    )

    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    assert (
        NPUOmniPlatform.get_diffusion_paged_kv_attn_backend(
            AscendAttentionBackend,
            ulysses_degree=1,
        )
        is AscendAttentionBackend
    )
    backend = NPUOmniPlatform.get_diffusion_paged_kv_attn_backend(
        AscendAttentionBackend,
        ulysses_degree=2,
    )
    assert backend.get_impl_cls() is AscendAttentionBackendImpl
    assert backend.get_builder_cls() is AscendAttentionMetadataBuilder


def _load_npu_platform_cls(monkeypatch: pytest.MonkeyPatch):
    if importlib.util.find_spec("vllm_ascend") is not None:
        from vllm_omni.platforms.npu.platform import NPUOmniPlatform

        return NPUOmniPlatform
    fake_ascend = ModuleType("vllm_ascend")
    monkeypatch.setattr(fake_ascend, "__path__", [], raising=False)
    fake_ascend_platform = ModuleType("vllm_ascend.platform")
    monkeypatch.setattr(fake_ascend_platform, "NPUPlatform", object, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_ascend", fake_ascend)
    monkeypatch.setitem(sys.modules, "vllm_ascend.platform", fake_ascend_platform)
    source = Path(__file__).resolve().parents[3] / "vllm_omni/platforms/npu/platform.py"
    spec = importlib.util.spec_from_file_location("_test_npu_platform_triton_cache", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NPUOmniPlatform


def _load_npu_worker_base_cls(monkeypatch: pytest.MonkeyPatch):
    if importlib.util.find_spec("vllm_ascend") is not None:
        from vllm_omni.platforms.npu.worker.base import NPUWorker, OmniNPUWorkerBase

        return NPUWorker, OmniNPUWorkerBase
    fake_ascend_worker = ModuleType("vllm_ascend.worker.worker")
    base_cls = type("NPUWorker", (), {})
    monkeypatch.setattr(fake_ascend_worker, "NPUWorker", base_cls, raising=False)
    fake_soc = ModuleType("vllm_omni.platforms.npu._310p")
    monkeypatch.setattr(fake_soc, "is_310p", lambda: False, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.worker", fake_ascend_worker)
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu._310p", fake_soc)
    source = Path(__file__).resolve().parents[3] / "vllm_omni/platforms/npu/worker/base.py"
    spec = importlib.util.spec_from_file_location("_test_npu_worker_base_triton_cache", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return base_cls, module.OmniNPUWorkerBase


def test_isolate_triton_cache_dir_noop_for_single_rank_or_unset(monkeypatch, tmp_path):
    from vllm_omni.platforms.npu import isolate_npu_triton_cache_dir

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    assert isolate_npu_triton_cache_dir() is None
    assert "TRITON_CACHE_DIR" not in os.environ

    preset = str(tmp_path / "shared")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", preset)
    assert isolate_npu_triton_cache_dir() is None
    assert os.environ["TRITON_CACHE_DIR"] == preset


def test_isolate_triton_cache_dir_defaults_per_rank(monkeypatch):
    from vllm_omni.platforms.npu import isolate_npu_triton_cache_dir

    expected_base = os.path.join(os.path.expanduser("~"), ".triton", "cache")
    results: list[str | None] = []
    for rank in (0, 1):
        monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("WORLD_SIZE", "2")
        result = isolate_npu_triton_cache_dir()
        assert result == os.path.join(expected_base, f"rank_{rank}")
        assert os.environ["TRITON_CACHE_DIR"] == result
        results.append(result)
    assert results[0] != results[1]


def test_isolate_triton_cache_dir_preserves_custom_base(monkeypatch, tmp_path):
    from vllm_omni.platforms.npu import isolate_npu_triton_cache_dir

    custom_base = str(tmp_path / "custom")
    monkeypatch.setenv("TRITON_CACHE_DIR", custom_base)
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")

    result = isolate_npu_triton_cache_dir()

    expected = os.path.join(custom_base, "rank_2")
    assert result == expected
    assert os.environ["TRITON_CACHE_DIR"] == expected


def test_isolate_triton_cache_dir_is_idempotent(monkeypatch, tmp_path):
    from vllm_omni.platforms.npu import isolate_npu_triton_cache_dir

    custom_base = str(tmp_path / "custom")
    monkeypatch.setenv("TRITON_CACHE_DIR", custom_base)

    first = isolate_npu_triton_cache_dir(rank=2, world_size=4)
    second = isolate_npu_triton_cache_dir(rank=2, world_size=4)

    expected = os.path.join(custom_base, "rank_2")
    assert first == expected
    assert second == expected
    assert os.environ["TRITON_CACHE_DIR"] == expected

    pre_isolated = f"{expected}{os.sep}"
    monkeypatch.setenv("TRITON_CACHE_DIR", pre_isolated)
    assert isolate_npu_triton_cache_dir(rank=2, world_size=4) == pre_isolated
    assert os.environ["TRITON_CACHE_DIR"] == pre_isolated


@pytest.mark.parametrize(
    ("rank_env", "world_size_env"),
    [
        ("abc", "2"),
        ("-1", "2"),
        (None, "2"),
        ("0", "abc"),
        ("0", "0"),
        ("0", "-2"),
    ],
)
def test_isolate_triton_cache_dir_ignores_invalid_env_values(monkeypatch, tmp_path, rank_env, world_size_env):
    from vllm_omni.platforms.npu import isolate_npu_triton_cache_dir

    preset = str(tmp_path / "preset")
    monkeypatch.setenv("TRITON_CACHE_DIR", preset)
    if rank_env is None:
        monkeypatch.delenv("RANK", raising=False)
    else:
        monkeypatch.setenv("RANK", rank_env)
    monkeypatch.setenv("WORLD_SIZE", world_size_env)

    assert isolate_npu_triton_cache_dir() is None
    assert os.environ["TRITON_CACHE_DIR"] == preset


def test_isolate_triton_cache_dir_explicit_args_override_env(monkeypatch, tmp_path):
    from vllm_omni.platforms.npu import isolate_npu_triton_cache_dir

    base = str(tmp_path / "base")
    monkeypatch.setenv("TRITON_CACHE_DIR", base)
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")

    assert isolate_npu_triton_cache_dir(rank=0, world_size=1) is None
    assert os.environ["TRITON_CACHE_DIR"] == base

    expected = os.path.join(base, "rank_0")
    assert isolate_npu_triton_cache_dir(rank=0, world_size=2) == expected
    assert os.environ["TRITON_CACHE_DIR"] == expected

    assert isolate_npu_triton_cache_dir(rank=True, world_size=2) is None
    assert isolate_npu_triton_cache_dir(rank=0, world_size=True) is None


def test_init_diffusion_worker_vllm_config_isolates_triton_cache_before_ascend_init(monkeypatch, tmp_path):
    platform_cls = _load_npu_platform_cls(monkeypatch)
    base = str(tmp_path / "diffusion_cache")
    expected = os.path.join(base, "rank_1")
    monkeypatch.setenv("TRITON_CACHE_DIR", base)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")

    events: list[tuple[str, str | None]] = []
    fake_utils = ModuleType("vllm_ascend.utils")
    monkeypatch.setattr(
        fake_utils,
        "adapt_patch",
        lambda: events.append(("adapt_patch", os.environ.get("TRITON_CACHE_DIR"))),
        raising=False,
    )
    fake_ascend_config = ModuleType("vllm_ascend.ascend_config")
    monkeypatch.setattr(
        fake_ascend_config,
        "init_ascend_config",
        lambda _cfg: events.append(("init_ascend_config", os.environ.get("TRITON_CACHE_DIR"))),
        raising=False,
    )
    fake_lora = ModuleType("vllm_ascend.lora")
    monkeypatch.setattr(fake_lora, "__path__", [], raising=False)
    fake_lora_utils = ModuleType("vllm_ascend.lora.utils")
    monkeypatch.setattr(
        fake_lora_utils,
        "refresh_all_lora_classes",
        lambda: events.append(("refresh_all_lora_classes", os.environ.get("TRITON_CACHE_DIR"))),
        raising=False,
    )
    for module in (fake_utils, fake_ascend_config, fake_lora, fake_lora_utils):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    platform_cls.init_diffusion_worker_vllm_config(SimpleNamespace())

    assert os.environ["TRITON_CACHE_DIR"] == expected
    assert events == [
        ("adapt_patch", expected),
        ("init_ascend_config", expected),
        ("refresh_all_lora_classes", expected),
    ]


@pytest.mark.parametrize(
    ("rank", "world_size", "world_size_across_dp", "dp_rank", "expected_suffix"),
    [
        (1, 2, 2, 0, "rank_1"),
        (0, 1, 2, 1, "rank_1"),
        (0, 1, 1, 0, None),
    ],
)
def test_omni_npu_worker_base_isolates_triton_cache_dir(
    monkeypatch,
    tmp_path,
    rank,
    world_size,
    world_size_across_dp,
    dp_rank,
    expected_suffix,
):
    base_cls, worker_cls = _load_npu_worker_base_cls(monkeypatch)
    cache_base = str(tmp_path / "worker_cache")
    monkeypatch.setenv("TRITON_CACHE_DIR", cache_base)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    parallel_config = SimpleNamespace(
        world_size=world_size,
        world_size_across_dp=world_size_across_dp,
        data_parallel_rank=dp_rank,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(),
        profiler_config=None,
        parallel_config=parallel_config,
    )

    def init_upstream(worker):
        worker.vllm_config = config
        worker.rank = rank
        worker.local_rank = rank

    monkeypatch.setattr(base_cls, "__init__", init_upstream, raising=False)
    worker_cls()

    expected = os.path.join(cache_base, expected_suffix) if expected_suffix else cache_base
    assert os.environ["TRITON_CACHE_DIR"] == expected
