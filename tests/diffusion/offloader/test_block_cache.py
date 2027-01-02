# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.offloader import block_cache
from vllm_omni.diffusion.offloader.block_cache import BlockCache

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

GiB = 1 << 30


@pytest.fixture
def worker_cgroup(tmp_path, monkeypatch):
    root = tmp_path / "cgroup v2"
    worker = root / "job" / "worker"
    worker.mkdir(parents=True)
    (tmp_path / "cgroup").write_text("0::/job/worker\n")
    point = root.as_posix().replace(" ", r"\040")
    (tmp_path / "mountinfo").write_text(f"31 18 0:29 / {point} rw - cgroup2 cgroup rw\n", encoding="utf-8")
    (root / "memory.max").write_text("max")
    (worker.parent / "memory.max").write_text(str(16 * GiB))
    (worker.parent / "memory.current").write_text(str(10 * GiB))
    (worker / "memory.max").write_text(str(8 * GiB))
    (worker / "memory.current").write_text(str(6 * GiB))
    monkeypatch.setattr(block_cache, "_PROC_SELF", tmp_path)
    monkeypatch.setattr(block_cache.psutil, "virtual_memory", lambda: SimpleNamespace(available=24 * GiB))
    return worker


def test_available_ram_tracks_worker_and_ancestor_headroom(worker_cgroup):
    assert block_cache._available_ram() == 2 * GiB

    (worker_cgroup.parent / "memory.current").write_text(str(15 * GiB))
    assert block_cache._available_ram() == GiB

    (worker_cgroup.parent / "memory.current").write_text(str(17 * GiB))
    assert block_cache._available_ram() == -GiB


def test_available_ram_respects_host_at_hierarchy_root(worker_cgroup):
    (worker_cgroup / "memory.max").write_text("max")
    (worker_cgroup.parent / "memory.max").write_text("max")
    root = worker_cgroup.parent.parent
    (root / "memory.max").unlink()
    (root / "cgroup.controllers").write_text("cpu memory io\n")
    assert block_cache._available_ram() == 24 * GiB


def test_available_ram_includes_namespace_root(worker_cgroup):
    root = worker_cgroup.parent.parent
    (root / "memory.max").write_text(str(20 * GiB))
    (root / "memory.current").write_text(str(19 * GiB))
    assert block_cache._available_ram() == GiB


@pytest.mark.parametrize("group", ["0::/../worker", "1:memory:/job/worker"])
def test_unresolved_worker_cgroup_disables_caching(worker_cgroup, tmp_path, group):
    (tmp_path / "cgroup").write_text(group)
    assert block_cache._available_ram() is None


def test_subtree_mount_with_hidden_ancestors_disables_caching(worker_cgroup, tmp_path):
    (tmp_path / "cgroup").write_text("0::/tenant/slice/job/worker")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(mounts.read_text(encoding="utf-8").replace(" / ", " /tenant/slice "), encoding="utf-8")
    assert block_cache._available_ram() is None


def test_unresolved_cgroup_drops_existing_cache(worker_cgroup):
    (worker_cgroup.parent / "memory.current").unlink()
    cache = BlockCache([2 * GiB, GiB], torch.device("cpu"))
    cache.ram[0] = torch.empty(0)
    cache.gpu[1] = torch.empty(0)
    cache.ready.add(1)
    cache.begin_step(1, 2)
    assert not cache.ram and not cache.ram_targets
    assert not cache.gpu and not cache.ready
    staging = torch.empty(1)
    source, missing = cache.host_buffer(0, staging)
    assert source is staging and missing


@pytest.mark.parametrize("free, expected", [(8, 2), (1, 1)])
def test_device_headroom_respects_process_limit_and_free_memory(monkeypatch, free, expected):
    monkeypatch.setattr(block_cache.current_omni_platform, "get_device_memory", lambda _: (free * GiB, 16 * GiB))
    cuda = SimpleNamespace(get_per_process_memory_fraction=lambda _: 0.5)
    monkeypatch.setattr(torch, "get_device_module", lambda _: cuda)
    assert block_cache._device_headroom(torch.device("cuda"), 6 * GiB) == expected * GiB


def test_budget_reserves_workspace_without_counting_live_kv_twice(monkeypatch):
    monkeypatch.setattr(block_cache, "_available_ram", lambda: 3 * GiB)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: 6 * GiB)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda _: 10 * GiB)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: 7 * GiB)
    monkeypatch.setattr(block_cache, "_device_headroom", lambda device, reserved: 8 * GiB)
    cache = BlockCache([GiB] * 12, torch.device("cuda"))
    assert cache.budget(GiB, 2 * GiB) == (0, 5 * GiB)

    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: 9 * GiB)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: 9 * GiB)
    assert cache.budget(GiB, 2 * GiB) == (0, 4 * GiB)


@pytest.mark.parametrize(
    ("available", "cached_ram", "expected"),
    [(4 * GiB - 1, 0, 0), (4 * GiB, 0, 0), (4 * GiB + 1, 0, 1), (3 * GiB, 2 * GiB, GiB), (-GiB, 6 * GiB, GiB)],
)
def test_budget_reserves_four_gib_of_host_headroom(monkeypatch, available, cached_ram, expected):
    monkeypatch.setattr(block_cache, "_available_ram", lambda: available)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: GiB)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: GiB)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda _: GiB)
    monkeypatch.setattr(block_cache, "_device_headroom", lambda device, reserved: 8 * GiB)
    cache = BlockCache([GiB] * 6, torch.device("cuda"), workspace=0)
    assert cache.budget(cached_ram, 0) == (expected, 6 * GiB)


def test_second_pass_excludes_released_weights_from_request_peak(monkeypatch):
    device = torch.device("cuda")
    sizes = [GiB] * 6
    memory = SimpleNamespace(live=4, reserved=8, free=8, peak=8)
    monkeypatch.setattr(block_cache, "_available_ram", lambda: 0)
    monkeypatch.setattr(block_cache, "_device_headroom", lambda device, reserved: memory.free * GiB)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: memory.live * GiB)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: memory.reserved * GiB)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda _: memory.peak * GiB)

    def unexpected_reset(*args, **kwargs):
        pytest.fail("The runner owns the request peak")

    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", unexpected_reset)
    first = BlockCache(sizes, device)
    assert first.budget(0, 0)[1] == 6 * GiB
    memory.live, memory.reserved, memory.free, memory.peak = 10, 14, 2, 14
    assert first.budget(0, 6 * GiB)[1] == 6 * GiB
    assert first.workspace == 4 * GiB

    memory.live, memory.reserved, memory.free = 4, 8, 8
    second = BlockCache(sizes, device, workspace=first.workspace)
    assert second.budget(0, 0)[1] == 6 * GiB
    assert second.workspace == 4 * GiB
    memory.free = 6
    assert second.budget(0, 0)[1] == 4 * GiB
    memory.free, memory.reserved = 6, 10
    assert second.budget(0, 0)[1] == 4 * GiB

    memory.live, memory.reserved, memory.free, memory.peak = 8, 10, 6, 15
    assert second.budget(0, 4 * GiB)[1] == 3 * GiB
    assert second.workspace == 7 * GiB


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
    usage = iter([0, 1024, 1024, 2048])
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: next(usage))
    cache.begin_step(1, 3)
    assert len(cache.gpu) == 1
    assert sum(cache.gpu_sizes[i] for i in cache.gpu) == 1024


@pytest.mark.parametrize("measured", [0, -512])
def test_non_positive_allocation_delta_still_evicts_on_zero_budget(monkeypatch, measured):
    cache = BlockCache([128] * 4, torch.device("cpu"))
    monkeypatch.setattr(cache, "budget", lambda ram, gpu: (0, 1 << 20))
    usage = iter([1024, 1024 + measured] * 4)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: next(usage))
    cache.begin_step(1, 3)
    assert cache.gpu.keys() == {0, 1, 2, 3}
    assert all(cache.gpu_sizes[i] == 128 for i in cache.gpu)
    cache.ready.update(cache.gpu)

    monkeypatch.setattr(cache, "budget", lambda ram, gpu: (0, 0))
    cache.begin_step(2, 1)
    assert not cache.gpu and not cache.ready


def test_short_positive_allocation_delta_uses_the_logical_block_size(monkeypatch):
    cache = BlockCache([1024], torch.device("cpu"))
    monkeypatch.setattr(cache, "budget", lambda ram, gpu: (0, 1 << 20))
    usage = iter([4096, 4608])
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: next(usage))
    cache.begin_step(1, 2)
    assert cache.gpu_sizes[0] == 1024
    assert cache.gpu.keys() == {0}


@pytest.mark.parametrize(
    "ram_budget, allocation, expected",
    [(8, 4, {1, 2}), (10, 4, {1}), (14, 4, set()), (8, 8, {2})],
)
def test_promotions_only_free_needed_ram(monkeypatch, ram_budget, allocation, expected):
    cache = BlockCache([8, 4, 2], torch.device("cpu"))
    cache.ram = {1: torch.empty(2, dtype=torch.bfloat16), 2: torch.empty(1, dtype=torch.bfloat16)}
    monkeypatch.setattr(cache, "budget", lambda ram, gpu: (ram_budget, 6))
    usage = iter([0, allocation, 0, 2])
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: next(usage))
    cache.begin_step(1, 2)
    assert cache.promotions_for_space() == expected
    assert cache.ram.keys() == {1, 2}
