# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for ``init_subgroup`` and ``NonMemberGroupCoordinator``."""

from __future__ import annotations

import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.distributed import parallel_state as omni_parallel_state
from vllm_omni.diffusion.distributed.group_coordinator import (
    GroupCoordinator,
    NonMemberGroupCoordinator,
    PipelineGroupCoordinator,
)
from vllm_omni.diffusion.distributed.parallel_state import init_subgroup

pytestmark = [pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.core_model, pytest.mark.cpu]


def _record_new_group(calls: list[tuple[list[int], str]]):
    def _fake_new_group(ranks, *args, backend=None, **kwargs):
        resolved_backend = backend if backend is not None else (args[0] if args else "")
        calls.append((list(ranks), str(resolved_backend)))
        return SimpleNamespace(ranks=list(ranks), backend=resolved_backend)

    return _fake_new_group


@pytest.mark.parametrize(
    ("bad_ranks", "match"),
    [
        ([], "non-empty"),
        ([2, 0], "unique and sorted in ascending order"),
        ([0, 0], "unique and sorted in ascending order"),
        ([-1, 0], "non-negative integers"),
    ],
)
def test_init_subgroup_rejects_invalid_ranks(monkeypatch, bad_ranks, match):
    calls: list[tuple[list[int], str]] = []
    monkeypatch.setattr(dist, "new_group", _record_new_group(calls))
    with pytest.raises(ValueError, match=match):
        init_subgroup(ranks=bad_ranks, local_rank=0, backend="gloo")
    assert calls == []


def test_init_subgroup_matches_new_group_order_between_member_and_non_member(monkeypatch):
    monkeypatch.setattr(
        omni_parallel_state.current_omni_platform,
        "get_torch_device",
        lambda _local_rank: torch.device("cpu"),
    )

    recorded_by_rank: dict[int, list[tuple[list[int], str]]] = {}
    groups_by_rank: dict[int, GroupCoordinator | NonMemberGroupCoordinator] = {}

    for rank in range(4):
        calls: list[tuple[list[int], str]] = []
        monkeypatch.setattr(dist, "get_rank", lambda _r=rank: _r)
        monkeypatch.setattr(dist, "new_group", _record_new_group(calls))

        group = init_subgroup(ranks=[0, 1], local_rank=rank, backend="hccl")
        recorded_by_rank[rank] = calls
        groups_by_rank[rank] = group

    # Every rank must invoke the exact same new_group sequence to avoid deadlocks.
    expected_calls = [([0, 1], "hccl"), ([0, 1], "gloo")]
    for rank in range(4):
        assert recorded_by_rank[rank] == expected_calls

    for rank in (0, 1):
        group = groups_by_rank[rank]
        assert isinstance(group, GroupCoordinator)
        assert group.is_member is True
        assert group.ranks == [0, 1]
        assert group.world_size == 2
        assert group.rank_in_group == rank
        assert group.device_group is not None
        assert group.cpu_group is not None

    for rank in (2, 3):
        group = groups_by_rank[rank]
        assert isinstance(group, NonMemberGroupCoordinator)
        assert group.is_member is False
        assert group.ranks == [0, 1]
        assert group.world_size == 2
        assert group.rank_in_group == -1
        with pytest.raises(RuntimeError, match="device_group is unavailable"):
            _ = group.device_group
        with pytest.raises(RuntimeError, match="cpu_group is unavailable"):
            _ = group.cpu_group
        assert group.first_rank == 0
        assert group.last_rank == 1
        assert group.is_first_rank is False
        assert group.is_last_rank is False
        group.destroy()


@pytest.mark.parametrize("op_name", ["all_reduce", "all_gather", "broadcast", "barrier", "send", "recv"])
def test_non_member_coordinator_rejects_collectives(monkeypatch, op_name):
    monkeypatch.setattr(dist, "get_rank", lambda: 3)
    monkeypatch.setattr(
        omni_parallel_state.current_omni_platform,
        "get_torch_device",
        lambda _local_rank: torch.device("cpu"),
    )

    group = NonMemberGroupCoordinator(ranks=[0, 1], local_rank=3)
    with pytest.raises(RuntimeError, match="not a member of subgroup"):
        getattr(group, op_name)(torch.zeros(1))

    with pytest.raises(AttributeError):
        _ = group.does_not_exist


def test_pipeline_group_coordinator_exposes_is_member(monkeypatch):
    calls: list[tuple[list[int], str]] = []
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "new_group", _record_new_group(calls))
    monkeypatch.setattr(
        omni_parallel_state.current_omni_platform,
        "get_torch_device",
        lambda _local_rank: torch.device("cpu"),
    )

    pp = PipelineGroupCoordinator(group_ranks=[[0, 1]], local_rank=0, torch_distributed_backend="gloo")
    assert pp.is_member is True


def test_minimax_h3_build_text_encoder_group_delegates_to_init_subgroup(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3

    seen: list[tuple[list[int], int, str]] = []
    sentinel = object()

    def _fake_init_subgroup(ranks: list[int], local_rank: int, backend: str):
        seen.append((list(ranks), local_rank, backend))
        return sentinel

    monkeypatch.setattr(pipeline_minimax_h3, "init_subgroup", _fake_init_subgroup)
    monkeypatch.setattr(pipeline_minimax_h3.envs, "LOCAL_RANK", 2)
    monkeypatch.setattr(pipeline_minimax_h3.current_omni_platform, "dist_backend", "gloo")

    dummy = SimpleNamespace(_dit_rank=2)

    single = pipeline_minimax_h3.MiniMaxH3Pipeline._build_text_encoder_group(dummy, 1)
    assert isinstance(single, pipeline_minimax_h3._SingleRankEncoderGroup)
    assert single.rank_in_group == -1
    assert single.is_member is False
    assert seen == []

    partial = pipeline_minimax_h3.MiniMaxH3Pipeline._build_text_encoder_group(dummy, 2)
    assert partial is sentinel
    assert seen == [([0, 1], 2, "gloo")]


def _gloo_subgroup_worker(rank: int, world_size: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    omni_parallel_state.current_omni_platform.get_torch_device = lambda _lr: torch.device("cpu")
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        subgroup_ranks = [1, 3]
        group = init_subgroup(ranks=subgroup_ranks, local_rank=rank, backend="gloo")
        if rank in subgroup_ranks:
            assert isinstance(group, GroupCoordinator)
            assert group.is_member is True
            assert group.ranks == subgroup_ranks
            assert group.rank == rank
            assert group.rank_in_group == subgroup_ranks.index(rank)
            assert dist.get_rank(group.device_group) == subgroup_ranks.index(rank)
            assert group.first_rank == 1
            assert group.last_rank == 3
            reduced = group.all_reduce(torch.tensor([rank + 1], dtype=torch.int64))
            assert int(reduced.item()) == 6
        else:
            assert isinstance(group, NonMemberGroupCoordinator)
            assert group.is_member is False
            assert group.ranks == subgroup_ranks
            assert group.rank_in_group == -1
            assert group.first_rank == 1
            assert group.last_rank == 3
            with pytest.raises(RuntimeError, match="device_group is unavailable"):
                _ = group.device_group
            with pytest.raises(RuntimeError, match="cpu_group is unavailable"):
                _ = group.cpu_group
            with pytest.raises(RuntimeError, match="not a member of subgroup"):
                group.all_reduce(torch.tensor([1], dtype=torch.int64))
        dist.barrier()
        group.destroy()
    finally:
        dist.destroy_process_group()


def test_init_subgroup_four_rank_gloo(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is not available")
    rendezvous = (tmp_path / "rendezvous").as_uri()
    ctx = mp.spawn(_gloo_subgroup_worker, args=(4, rendezvous), nprocs=4, join=False)
    deadline = time.monotonic() + 90.0
    while not ctx.join(timeout=1.0):
        if time.monotonic() >= deadline:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.terminate()
            for proc in ctx.processes:
                proc.join(timeout=5.0)
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=5.0)
            pytest.fail("Timed out waiting for 4-rank Gloo init_subgroup workers")
