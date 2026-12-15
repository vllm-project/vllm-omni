# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Denoise-scoped host and device storage for streamed BF16 DiT blocks."""

from pathlib import Path

import psutil
import torch

from vllm_omni.platforms import current_omni_platform

from .block_cache_planner import plan_step

_GIB = 1 << 30


def _available_ram() -> int:
    available = psutil.virtual_memory().available
    # In a container psutil can report host-wide availability.
    root = Path("/sys/fs/cgroup")
    if (root / "memory.max").is_file():
        limit = (root / "memory.max").read_text().strip()
        if limit != "max":
            available = min(available, int(limit) - int((root / "memory.current").read_text()))
    return available


def _device_headroom(device: torch.device, reserved: int) -> int:
    free, total = current_omni_platform.get_device_memory(device)
    fraction = torch.get_device_module(device).get_per_process_memory_fraction(device)
    return min(free, int(total * fraction) - reserved)


class BlockCache:
    """Keep raw host blocks and converted device blocks across one denoise pass."""

    def __init__(self, sizes: list[int], device: torch.device):
        self.device = device
        self.sizes = sizes
        self.gpu_sizes = sizes.copy()
        self.ram: dict[int, torch.Tensor] = {}
        self.gpu: dict[int, torch.Tensor] = {}
        self.ready: set[int] = set()
        self.workspace = 0
        self._peak_allocated = 0
        self._peak_without_cache = 0

    def budget(self, ram_bytes: int, gpu_bytes: int) -> tuple[int, int]:
        reserved = torch.accelerator.memory_reserved(self.device)
        live = torch.accelerator.memory_allocated(self.device)
        peak = torch.accelerator.max_memory_allocated(self.device)
        # The runner owns the request peak. Remove the weights that were resident
        # when it rose so later evictions cannot inflate the workspace estimate.
        if peak > self._peak_allocated:
            self._peak_allocated = peak
            self._peak_without_cache = peak - gpu_bytes
        self.workspace = max(self.workspace, self._peak_without_cache - (live - gpu_bytes))
        # Both released workspace and evicted weights can remain in the pool.
        reusable = min(peak - live, reserved - live)
        ram = ram_bytes + _available_ram() - _GIB
        gpu = gpu_bytes + _device_headroom(self.device, reserved) - 2 * _GIB
        return max(0, ram), max(0, gpu - (self.workspace - reusable))

    def begin_step(self, step: int, remaining: int) -> None:
        ram_budget, gpu_budget = self.budget(
            sum(self.sizes[i] for i in self.ram), sum(self.gpu_sizes[i] for i in self.gpu)
        )
        plan = plan_step(
            self.sizes,
            self.gpu_sizes,
            step=step,
            remaining=remaining,
            ram_budget=ram_budget,
            gpu_budget=gpu_budget,
            ram_ready=self.ram,
            gpu_ready=self.ready,
        )
        self.ram = {i: self.ram[i] for i in plan.keep_ram}
        self.ram_targets = plan.ram
        self.ram_free = ram_budget - sum(self.sizes[i] for i in self.ram)
        self.ready.intersection_update(plan.gpu)
        self.gpu = {i: self.gpu[i] for i in self.ready}
        gpu_budget -= sum(self.gpu_sizes[i] for i in self.gpu)
        # Allocate before model execution so activation allocations cannot
        # distort the measured cost of a new block.
        for i in sorted(plan.gpu - self.ready):
            if self.gpu_sizes[i] > gpu_budget:
                continue
            before = torch.accelerator.memory_allocated(self.device)
            weights = torch.empty(self.sizes[i] // 2, dtype=torch.bfloat16, device=self.device)
            self.gpu_sizes[i] = torch.accelerator.memory_allocated(self.device) - before
            if self.gpu_sizes[i] <= gpu_budget:
                self.gpu[i] = weights
                gpu_budget -= self.gpu_sizes[i]
            del weights

    def promotions_for_space(self) -> set[int]:
        """Move only enough RAM hits to make room for the incoming blocks."""
        # Only blocks with an actual device allocation can release their RAM source.
        sources = self.ram.keys() & self.gpu.keys()
        if not sources:
            return set()
        needed = sum(self.sizes[i] for i in self.ram_targets - self.ram.keys()) - self.ram_free
        promote = set()
        for i in sorted(sources, key=self.sizes.__getitem__, reverse=True):
            if needed <= 0:
                break
            promote.add(i)
            needed -= self.sizes[i]
        return promote

    def host_buffer(self, index: int, staging: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Return the source for this upload and whether it needs a checkpoint read."""
        if index in self.ram:
            if index in self.gpu:
                # The single reader copies this source to staging before reserving the next block.
                self.ram_free += self.sizes[index]
                return self.ram.pop(index), False
            return self.ram[index], False
        if index in self.ram_targets and self.sizes[index] <= self.ram_free:
            self.ram_free -= self.sizes[index]
            self.ram[index] = torch.empty_like(staging, pin_memory=False)
            return self.ram[index], True
        return staging, True
