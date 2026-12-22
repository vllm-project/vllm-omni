# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.diffusion.offloader.block_cache_planner import StepPlan, plan_step

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def test_first_step_spreads_ram_blocks_and_leaves_gpu_for_workspace():
    sizes = [4] * 6
    plan = plan_step(sizes, sizes, step=0, remaining=3, ram_budget=8, gpu_budget=24)
    assert plan == StepPlan(gpu=set(), ram={1, 4}, keep_ram=set())


def test_first_step_reserves_space_for_smaller_blocks():
    sizes = [6, 4, 4]
    plan = plan_step(sizes, sizes, step=0, remaining=3, ram_budget=8, gpu_budget=0)
    assert plan.ram == {1, 2}


@pytest.mark.parametrize("remaining, budget", [(3, 2), (1, 6)])
def test_steady_budget_and_last_step_reuse_only_existing_blocks(remaining, budget):
    sizes = [1] * 6
    plan = plan_step(
        sizes,
        sizes,
        step=2,
        remaining=remaining,
        ram_budget=budget,
        gpu_budget=budget,
        ram_ready={0, 1},
        gpu_ready={2, 3},
    )
    assert plan == StepPlan(gpu={2, 3}, ram={0, 1}, keep_ram={0, 1})


def test_growing_ram_budget_preserves_existing_hits():
    sizes = [1] * 6
    plan = plan_step(sizes, sizes, step=2, remaining=4, ram_budget=2, gpu_budget=2, ram_ready={3}, gpu_ready={1, 4})
    assert plan == StepPlan(gpu={1, 4}, ram={2, 3}, keep_ram={3})


def test_gpu_admits_uncached_blocks_before_promoting_ram_hits():
    sizes = [1] * 4
    plan = plan_step(sizes, sizes, step=1, remaining=2, ram_budget=2, gpu_budget=2, ram_ready={0, 1}, gpu_ready={2})
    assert plan == StepPlan(gpu={2, 3}, ram={0, 1}, keep_ram={0, 1})


@pytest.mark.parametrize("budget, kept", [(0, set()), (12, {0, 1}), (24, {0, 1, 2})])
def test_promotion_keeps_only_the_ram_sources_that_still_fit(budget, kept):
    sizes = [4, 8, 12]
    plan = plan_step(sizes, sizes, step=1, remaining=2, ram_budget=budget, gpu_budget=24, ram_ready={0, 1, 2})
    assert plan == StepPlan(gpu={0, 1, 2}, ram=set(), keep_ram=kept)


def test_shrinking_budgets_use_separate_ram_and_gpu_allocation_sizes():
    plan = plan_step(
        [3, 7, 3, 4, 6],
        [4, 8, 4, 4, 8],
        step=3,
        remaining=2,
        ram_budget=6,
        gpu_budget=8,
        ram_ready={3, 4},
        gpu_ready={0, 1, 2},
    )
    assert plan == StepPlan(gpu={0, 2}, ram={4}, keep_ram={4})
