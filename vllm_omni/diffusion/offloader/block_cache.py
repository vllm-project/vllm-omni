# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Denoise-scoped host and device storage for streamed BF16 DiT blocks."""

from pathlib import Path, PurePosixPath

import psutil
import regex as re
import torch

from vllm_omni.platforms import current_omni_platform

from .block_cache_planner import plan_step

_GIB = 1 << 30
_PROC_SELF = Path("/proc/self")


def _cgroup2_mount() -> Path | None:
    with (_PROC_SELF / "mountinfo").open(encoding="utf-8") as mounts:
        for line in mounts:
            fields, _, fs = line.partition(" - ")
            if not fs.startswith("cgroup2 "):
                continue
            root, point = fields.split()[3:5]
            if root == "/":
                return Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), point))
    return None


def _available_ram() -> int | None:
    """Return signed headroom, or None if the worker's limits cannot be resolved."""
    try:
        groups = (_PROC_SELF / "cgroup").read_text(encoding="utf-8").splitlines()
        (group,) = (PurePosixPath(line[3:]) for line in groups if line.startswith("0::"))
        root = _cgroup2_mount()
        if root is None or ".." in group.parts:
            return None

        available = psutil.virtual_memory().available
        directory = root.joinpath(*group.relative_to("/").parts)
        while True:
            try:
                limit = (directory / "memory.max").read_text().strip()
            except FileNotFoundError:
                if directory == root and "memory" in (root / "cgroup.controllers").read_text().split():
                    return available
                return None
            if limit != "max":
                current = (directory / "memory.current").read_text().strip()
                if not limit.isdecimal() or not current.isdecimal():
                    return None
                available = min(available, int(limit) - int(current))
            if directory == root:
                return available
            directory = directory.parent
    except (OSError, ValueError):
        return None


def _device_headroom(device: torch.device, reserved: int) -> int:
    free, total = current_omni_platform.get_device_memory(device)
    fraction = torch.get_device_module(device).get_per_process_memory_fraction(device)
    return min(free, int(total * fraction) - reserved)


class BlockCache:
    """Keep raw host blocks and converted device blocks across one denoise pass."""

    def __init__(
        self, sizes: list[int], device: torch.device, *, workspace: int | None = None, host_workspace: int = 0
    ):
        self.device = device
        self.sizes = sizes
        self.gpu_sizes = sizes.copy()
        self.ram: dict[int, torch.Tensor] = {}
        self.gpu: dict[int, torch.Tensor] = {}
        self.ready: set[int] = set()
        self.workspace = workspace
        self.host_workspace = host_workspace
        self._peak_allocated: int | None = 0 if workspace is None else None
        self._peak_without_cache = 0
        self._peak_gpu_bytes = 0

    def budget(self, ram_bytes: int, gpu_bytes: int) -> tuple[int, int]:
        available = _available_ram()
        if available is None:
            return 0, 0
        reserved = torch.accelerator.memory_reserved(self.device)
        live = torch.accelerator.memory_allocated(self.device)
        peak = torch.accelerator.max_memory_allocated(self.device)
        if self._peak_allocated is None:
            self._peak_allocated = peak
        elif peak > self._peak_allocated:
            self._peak_allocated = peak
            self._peak_without_cache = peak - gpu_bytes
        workspace = max(self.workspace or 0, self._peak_without_cache - (live - gpu_bytes))
        self.workspace = workspace
        self._peak_gpu_bytes = max(self._peak_gpu_bytes, gpu_bytes)
        reusable = min(peak - live, reserved - live, workspace + self._peak_gpu_bytes - gpu_bytes)
        ram = ram_bytes + available - _GIB - self.host_workspace
        gpu = gpu_bytes + _device_headroom(self.device, reserved) - 2 * _GIB
        return max(0, ram), max(0, gpu - (workspace - reusable))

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
        for i in sorted(plan.gpu - self.ready):
            if self.gpu_sizes[i] > gpu_budget:
                continue
            before = torch.accelerator.memory_allocated(self.device)
            weights = torch.empty(self.sizes[i] // 2, dtype=torch.bfloat16, device=self.device)
            measured = torch.accelerator.memory_allocated(self.device) - before
            # Allocator stats can report a non-positive delta when a concurrent
            # free lands during the sample, or when the sample misses the new
            # block. A zero size would then survive a zero GPU budget, because
            # the planner treats every non-positive cost as free.
            self.gpu_sizes[i] = max(measured, self.sizes[i])
            if self.gpu_sizes[i] <= gpu_budget:
                self.gpu[i] = weights
                gpu_budget -= self.gpu_sizes[i]
            del weights

    def promotions_for_space(self) -> set[int]:
        """Move only enough RAM hits to make room for the incoming blocks."""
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
                self.ram_free += self.sizes[index]
                return self.ram.pop(index), False
            return self.ram[index], False
        if index in self.ram_targets and self.sizes[index] <= self.ram_free:
            self.ram_free -= self.sizes[index]
            self.ram[index] = torch.empty_like(staging, pin_memory=False)
            return self.ram[index], True
        return staging, True
