# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext

import pytest

from tests.helpers import clean

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_GIB = 2**30


def _patch_wait_platform(mocker, monkeypatch, *, queried: list[int], mem_get_info):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    monkeypatch.setattr(clean.current_omni_platform, "device_control_env_var", "CUDA_VISIBLE_DEVICES")

    def fake_device(idx):
        queried.append(idx)
        return nullcontext()

    mocker.patch.object(clean.current_omni_platform, "device", side_effect=fake_device)
    mocker.patch.object(clean.current_omni_platform, "mem_get_info", side_effect=mem_get_info)
    mocker.patch.object(clean.current_omni_platform, "empty_cache")
    mocker.patch.object(clean.time, "sleep")


def test_wait_queries_logical_ordinals_when_visible_set_is_physical(mocker, monkeypatch):
    """#6523 kept a physical remap after switching off NVML; device(4) is invalid."""
    queried: list[int] = []

    def mem_get_info():
        return (99 * _GIB, 100 * _GIB)

    _patch_wait_platform(mocker, monkeypatch, queried=queried, mem_get_info=mem_get_info)
    monkeypatch.setattr(clean, "_whisper_vram_allowance", lambda: (0.0, None))

    clean.wait_for_gpu_memory_to_clear(devices=[0, 1], threshold_ratio=0.05, timeout_s=1)

    assert queried == [0, 1]
    assert 4 not in queried
    assert 5 not in queried


def test_wait_matches_whisper_on_physical_id_not_logical(mocker, monkeypatch):
    queried: list[int] = []

    def mem_get_info():
        logical = queried[-1]
        if logical == 0:
            return (99 * _GIB, 100 * _GIB)
        return (50 * _GIB, 100 * _GIB)

    _patch_wait_platform(mocker, monkeypatch, queried=queried, mem_get_info=mem_get_info)
    # logical 1 → physical 5; without physical matching this 50% used card fails 15%.
    monkeypatch.setattr(clean, "_whisper_vram_allowance", lambda: (40.0, 5))

    clean.wait_for_gpu_memory_to_clear(devices=[0, 1], threshold_ratio=0.15, timeout_s=1)

    assert queried == [0, 1]


def test_empty_device_cache_skips_non_callable_empty_cache(monkeypatch):
    """#12354: Unspecified platform resolves empty_cache to None via __getattr__."""
    monkeypatch.setattr(clean.current_omni_platform, "empty_cache", None)

    clean._empty_device_cache()  # must not raise TypeError


def test_empty_device_cache_calls_platform_empty_cache(mocker, monkeypatch):
    empty_cache = mocker.Mock()
    monkeypatch.setattr(clean.current_omni_platform, "empty_cache", empty_cache)

    clean._empty_device_cache()

    empty_cache.assert_called_once_with()


def test_cleanup_skips_memory_wait_when_platform_has_no_devices(mocker, monkeypatch):
    """#12354: UnspecifiedOmniPlatform.get_device_count() is 0, so cleanup
    must not wait on device(0) even though the inherited device_count()
    falls back to torch.cpu.device_count() == 1."""
    import sys
    import types

    fake_envs = types.SimpleNamespace(disable_envs_cache=mocker.Mock())
    fake_parallel_state = types.SimpleNamespace(
        destroy_distributed_environment=mocker.Mock(),
        destroy_model_parallel=mocker.Mock(),
    )
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.envs = fake_envs
    fake_distributed = types.ModuleType("vllm.distributed")
    fake_distributed.parallel_state = fake_parallel_state
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_distributed)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", fake_parallel_state)

    platform = clean.current_omni_platform
    monkeypatch.setattr(platform, "is_rocm", lambda: False)
    monkeypatch.setattr(platform, "is_cpu", lambda: True)
    monkeypatch.setattr(platform, "is_available", lambda: False)
    monkeypatch.setattr(platform, "get_device_count", lambda: 0)
    monkeypatch.setattr(platform, "device_count", lambda: 1)
    wait = mocker.patch.object(clean, "wait_for_gpu_memory_to_clear")

    clean.cleanup_test_environment()

    wait.assert_not_called()
