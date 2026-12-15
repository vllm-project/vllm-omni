# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.offloader import block_cache
from vllm_omni.diffusion.offloader.block_cache import BlockCache

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

GiB = 1 << 30


@pytest.mark.parametrize("free, expected", [(8, 2), (1, 1)])
def test_device_headroom_respects_process_limit_and_free_memory(monkeypatch, free, expected):
    monkeypatch.setattr(block_cache.current_omni_platform, "get_device_memory", lambda _: (free * GiB, 16 * GiB))
    cuda = SimpleNamespace(get_per_process_memory_fraction=lambda _: 0.5)
    monkeypatch.setattr(torch, "get_device_module", lambda _: cuda)
    assert block_cache._device_headroom(torch.device("cuda"), 6 * GiB) == expected * GiB


def test_budget_reserves_workspace_without_counting_live_kv_twice(monkeypatch):
    # 6 GiB live (including 2 GiB cached weights), 4 GiB temporary peak.
    # Only 1 GiB of that workspace is still in the allocator pool.
    monkeypatch.setattr(block_cache, "_available_ram", lambda: 3 * GiB)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: 6 * GiB)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda _: 10 * GiB)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: 7 * GiB)
    monkeypatch.setattr(block_cache, "_device_headroom", lambda device, reserved: 8 * GiB)
    cache = BlockCache([GiB] * 12, torch.device("cuda"))
    assert cache.budget(GiB, 2 * GiB) == (3 * GiB, 5 * GiB)

    # A larger live set reduces the released workspace, not the historical peak.
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: 9 * GiB)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: 9 * GiB)
    assert cache.budget(GiB, 2 * GiB) == (3 * GiB, 4 * GiB)


@pytest.mark.parametrize("reserved", [13, 14])
def test_gpu_budget_recovers_after_cache_eviction(monkeypatch, reserved):
    cache = BlockCache([GiB] * 6, torch.device("cuda"))
    cuda = SimpleNamespace(get_per_process_memory_fraction=lambda _: 1.0)
    monkeypatch.setattr(torch, "get_device_module", lambda _: cuda)
    monkeypatch.setattr(block_cache, "_available_ram", lambda: 0)

    def budget(cached, live, pool, free, peak):
        monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: live * GiB)
        monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: pool * GiB)
        monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda _: peak * GiB)
        monkeypatch.setattr(block_cache.current_omni_platform, "get_device_memory", lambda _: (free * GiB, 16 * GiB))
        return cache.budget(0, cached * GiB)[1]

    assert budget(0, 4, 8, 8, 8) == 6 * GiB
    assert budget(6, 10, 14, 2, 14) == 6 * GiB
    assert budget(6, 10, 14, 1, 14) == 5 * GiB
    # The allocator may release the evicted block or keep it in its pool.
    assert budget(5, 9, reserved, 15 - reserved, 14) == 5 * GiB
    assert budget(5, 9, reserved, 16 - reserved, 14) == 6 * GiB
    assert cache.workspace == 4 * GiB


def test_memory_pressure_only_disables_extra_cache(monkeypatch):
    monkeypatch.setattr(block_cache, "_available_ram", lambda: 0)
    monkeypatch.setattr(block_cache, "_device_headroom", lambda device, reserved: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: GiB)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: GiB)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda _: GiB)
    cache = BlockCache([GiB] * 4, torch.device("cuda"))
    assert cache.budget(0, 0) == (0, 0)


def test_actual_allocation_cost_is_used_before_admitting_a_block(monkeypatch):
    cache = BlockCache([516] * 2, torch.device("cpu"))
    monkeypatch.setattr(cache, "budget", lambda ram, gpu: (0, 1700))
    # Each allocation costs 1024 bytes. Only the first one may stay resident.
    usage = iter([0, 1024, 1024, 2048])
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: next(usage))
    cache.begin_step(1, 3)
    assert len(cache.gpu) == 1
    assert sum(cache.gpu_sizes[i] for i in cache.gpu) == 1024


@pytest.mark.parametrize(
    "ram_budget, allocation, expected",
    [(8, 4, {1, 2}), (10, 4, {1}), (14, 4, set()), (8, 8, {2})],
)
def test_promotions_only_free_needed_ram(monkeypatch, ram_budget, allocation, expected):
    cache = BlockCache([8, 4, 2], torch.device("cpu"))
    cache.ram = {1: torch.empty(2, dtype=torch.bfloat16), 2: torch.empty(1, dtype=torch.bfloat16)}
    monkeypatch.setattr(cache, "budget", lambda ram, gpu: (ram_budget, 6))
    # If the 4-byte block rounds up past the GPU budget, it must stay in RAM.
    usage = iter([0, allocation, 0, 2])
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: next(usage))
    cache.begin_step(1, 2)
    assert cache.promotions_for_space() == expected
    assert cache.ram.keys() == {1, 2}
