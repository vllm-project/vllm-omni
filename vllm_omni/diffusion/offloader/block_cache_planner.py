# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Plan DiT weight residency at denoising step boundaries."""

from collections.abc import Iterable, Sequence
from itertools import accumulate
from typing import NamedTuple


class StepPlan(NamedTuple):
    """Target GPU and RAM blocks plus RAM sources to retain until upload."""

    gpu: set[int]
    ram: set[int]
    keep_ram: set[int]


def _select(candidates: Iterable[int], sizes: Sequence[int], budget: int) -> set[int]:
    """Spread the largest affordable number of blocks across the execution order."""
    ids = sorted(candidates)
    costs = sorted(sizes[i] for i in ids)
    count = sum(total <= budget for total in accumulate(costs))
    if not count:
        return set()
    if count == len(ids):
        return set(ids)

    targets = [(2 * j + 1) * len(ids) // (2 * count) for j in range(count)]
    if costs[0] == costs[-1]:
        return {ids[pos] for pos in targets}

    selected: set[int] = set()
    for j, target in enumerate(targets):
        # Reserve the cheapest remaining blocks before choosing the nearest affordable one.
        limit = budget - sum(costs[: count - j - 1])
        _, chosen = min((abs(pos - target), i) for pos, i in enumerate(ids) if i not in selected and sizes[i] <= limit)
        selected.add(chosen)
        costs.remove(sizes[chosen])
        budget -= sizes[chosen]
    return selected


def plan_step(
    ram_sizes: Sequence[int],
    gpu_sizes: Sequence[int],
    *,
    step: int,
    remaining: int,
    ram_budget: int,
    gpu_budget: int,
    ram_ready: Iterable[int] = (),
    gpu_ready: Iterable[int] = (),
) -> StepPlan:
    """Plan from per-block byte costs. Step is zero-based and remaining includes this step."""
    gpu = _select(gpu_ready, gpu_sizes, gpu_budget)
    keep_ram = _select(set(ram_ready) - gpu, ram_sizes, ram_budget)
    if remaining == 1:
        return StepPlan(gpu, keep_ram, keep_ram)

    blocks = set(range(len(ram_sizes)))
    # After the first step measures workspace, prioritize disk misses over RAM promotions.
    if step > 0:
        gpu_budget -= sum(gpu_sizes[i] for i in gpu)
        for candidates in (blocks - gpu - keep_ram, keep_ram):
            picked = _select(candidates, gpu_sizes, gpu_budget)
            gpu.update(picked)
            gpu_budget -= sum(gpu_sizes[i] for i in picked)

    ram = keep_ram - gpu
    ram_budget -= sum(ram_sizes[i] for i in ram)
    ram.update(_select(blocks - gpu - ram, ram_sizes, ram_budget))
    return StepPlan(gpu, ram, keep_ram)
