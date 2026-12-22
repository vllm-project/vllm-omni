# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from vllm.distributed.utils import init_gloo_process_group

from vllm_omni.diffusion.distributed.dp_pass_plan import DenoiserPass, PassSlot, agree_pass_plan, build_pass_plan

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.parallel]


def test_pass_plan_preserves_slot_order_and_block_union():
    first = DenoiserPass(4, 8, 12)
    second = DenoiserPass(0, 2, 10)
    third = DenoiserPass(1, 6, 9)
    fourth = DenoiserPass(4, 5, 8)
    fifth = DenoiserPass(8, 9, 0)

    plan = build_pass_plan(((first, second), (), (third, fourth), (fifth,)))
    assert plan == (
        PassSlot(((1, 9),), (first, None, third, fifth)),
        PassSlot(((0, 2), (4, 5)), (second, None, fourth, None)),
    )
    assert plan[0].token_counts_at(4) == (12, 0, 9, 0)
    assert plan[0].token_counts_at(6) == (12, 0, 0, 0)
    assert plan[0].token_counts_at(8) == (0, 0, 0, 0)
    assert plan[1].token_counts_at(2) == (0, 0, 0, 0)
    assert build_pass_plan(((), (), ())) == ()
    assert build_pass_plan(()) == ()


@pytest.mark.parametrize("start,end,tokens", [(-1, 1, 1), (1, 1, 1), (2, 1, 1), (0, 1, -1)])
def test_invalid_pass(start, end, tokens):
    with pytest.raises(ValueError):
        DenoiserPass(start, end, tokens)


def _run_pass_plan(rank: int, rendezvous: str) -> None:
    world_size = 3
    store = dist.PrefixStore("plan", dist.FileStore(rendezvous, world_size))
    group = init_gloo_process_group(store, rank, world_size, timedelta(seconds=15))
    assert not dist.is_initialized()

    full = DenoiserPass(0, 5, 3)
    guidance = DenoiserPass(1, 3, 4)
    partial = DenoiserPass(4, 7, 7)
    separate = DenoiserPass(4, 5, 2)
    early = DenoiserPass(0, 2, 11)
    middle = DenoiserPass(2, 4, 13)
    late = DenoiserPass(6, 8, 17)
    empty_middle = DenoiserPass(2, 4, 0)
    rounds = (
        (
            ((full, guidance), (), ()),
            (PassSlot(((0, 5),), (full, None, None)), PassSlot(((1, 3),), (guidance, None, None))),
        ),
        (
            ((full, guidance), (partial, separate), ()),
            (PassSlot(((0, 7),), (full, partial, None)), PassSlot(((1, 3), (4, 5)), (guidance, separate, None))),
        ),
        (
            ((full,), (partial, separate), ()),
            (PassSlot(((0, 7),), (full, partial, None)), PassSlot(((4, 5),), (None, separate, None))),
        ),
        (((), (partial,), ()), (PassSlot(((4, 7),), (None, partial, None)),)),
        (((), (), ()), ()),
        (
            ((early, middle, late), (late, middle, early), (empty_middle,)),
            (
                PassSlot(((0, 4), (6, 8)), (early, late, empty_middle)),
                PassSlot(((2, 4),), (middle, middle, None)),
                PassSlot(((0, 2), (6, 8)), (late, early, None)),
            ),
        ),
    )
    for local_plans, expected in rounds:
        local_plan = local_plans[rank]
        plan = agree_pass_plan(local_plan, group)
        assert plan == expected

        for index, slot in enumerate(plan):
            local_pass = local_plan[index] if index < len(local_plan) else None
            for start, end in slot.block_ranges:
                for block in range(start, end):
                    tokens = (
                        local_pass.num_tokens
                        if local_pass is not None and local_pass.start_block <= block < local_pass.end_block
                        else 0
                    )
                    value = torch.tensor([tokens])
                    gathered = [torch.empty_like(value) for _ in range(world_size)]
                    group.allgather([gathered], [value]).wait()
                    assert tuple(part.item() for part in gathered) == slot.token_counts_at(block)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_pass_plan_agreement_gloo(tmp_path):
    context = torch.multiprocessing.spawn(
        _run_pass_plan, args=(str(tmp_path / "plan-rendezvous"),), nprocs=3, join=False
    )
    try:
        deadline = time.monotonic() + 60
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("Pass-plan agreement did not finish")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_pass_plan_single_rank(tmp_path):
    store = dist.PrefixStore("plan", dist.FileStore(str(tmp_path / "single-rank"), 1))
    group = init_gloo_process_group(store, 0, 1, timedelta(seconds=5))
    local_pass = DenoiserPass(1, 3, 8)
    assert agree_pass_plan((local_pass,), group) == (PassSlot(((1, 3),), (local_pass,)),)
    assert agree_pass_plan((), group) == ()
