# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for SP subgroup construction for diffusion parallel state."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import vllm.distributed.parallel_state as vllm_parallel_state
from vllm.utils.network_utils import get_file_store_init_method

from vllm_omni.diffusion.distributed import parallel_state as omni_parallel_state
from vllm_omni.diffusion.distributed.parallel_state import (
    RankGenerator,
    build_ulysses_allgather_rank_groups,
    set_seq_parallel_pg,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.core_model, pytest.mark.cpu]


def ensure_parallel_state_initialized():
    """Ensure torch distributed is initialized and that all world / count vars are set."""
    assert torch.distributed.is_initialized()
    assert omni_parallel_state._WORLD is not None
    assert vllm_parallel_state._WORLD is not None
    assert vllm_parallel_state._NODE_COUNT is not None


def ensure_parallel_state_not_initialized():
    """Ensure torch distributed is not initialized and that all world / count vars are unset."""
    assert not torch.distributed.is_initialized()
    assert omni_parallel_state._WORLD is None
    assert vllm_parallel_state._WORLD is None
    assert vllm_parallel_state._NODE_COUNT is None


def test_omni_manages_vllm_distributed_state(monkeypatch):
    """Verify Omni initializes and tears down vLLM's distributed state properly.

    This is a regression test for ensuring vLLM Omni also sets up vLLM's vars correctly
    to avoid potential misalignment in cases where Omni uses vLLM's native coordinator,
    e.g., MoE + diffusion.
    """
    ensure_parallel_state_not_initialized()
    monkeypatch.setattr(omni_parallel_state.current_omni_platform, "get_device_count", lambda: 1)
    monkeypatch.setattr(omni_parallel_state.current_omni_platform, "set_device", lambda _device: None)
    omni_parallel_state.init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=get_file_store_init_method(),
        backend="gloo",
    )
    try:
        ensure_parallel_state_initialized()
    finally:
        omni_parallel_state.destroy_distributed_env()
    ensure_parallel_state_not_initialized()


def _fake_new_group_factory(created_groups: list[SimpleNamespace]):
    def _fake_new_group(ranks, *args, **kwargs):
        group = SimpleNamespace(ranks=list(ranks), kwargs=kwargs)
        created_groups.append(group)
        return group

    return _fake_new_group


@pytest.fixture
def hccl_mode(request, monkeypatch):
    monkeypatch.setattr(omni_parallel_state.current_omni_platform, "is_npu", lambda: True)
    options = SimpleNamespace(Options=lambda: SimpleNamespace(hccl_config={}))
    extension = SimpleNamespace(_C=SimpleNamespace(_distributed_c10d=SimpleNamespace(ProcessGroupHCCL=options)))
    monkeypatch.setitem(sys.modules, "torch_npu", extension)
    return request.param


@pytest.mark.cpu
@pytest.mark.parametrize(
    "rank, expected_ulysses, expected_ring",
    [
        (0, [0, 2], [0]),
        (1, [1, 3], [1]),
        (2, [0, 2], [2]),
        (3, [1, 3], [3]),
    ],
)
def test_set_seq_parallel_pg_uses_explicit_sp_groups(rank, expected_ulysses, expected_ring, monkeypatch):
    created_groups: list[SimpleNamespace] = []
    monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group_factory(created_groups))

    # tp=2, sp=2 -> SP groups are non-contiguous: [0,2] and [1,3]
    sp_group_ranks = RankGenerator(2, 2, 1, 1, 1, "tp-sp-pp-cfg-dp").get_ranks("sp")

    ulysses_pg, ring_pg, allgather_pg = set_seq_parallel_pg(
        sp_ulysses_degree=2,
        sp_ring_degree=1,
        rank=rank,
        world_size=4,
        sp_group_ranks=sp_group_ranks,
    )

    assert ulysses_pg.ranks == expected_ulysses
    assert ring_pg.ranks == expected_ring
    assert allgather_pg.ranks == [rank]


@pytest.mark.cpu
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_set_seq_parallel_pg_builds_independent_allgather_group(rank, monkeypatch):
    created_groups: list[SimpleNamespace] = []
    monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group_factory(created_groups))
    sp_group_ranks = [[0, 2], [1, 3]]

    ulysses_pg, ring_pg, allgather_pg = set_seq_parallel_pg(
        sp_ulysses_degree=1,
        sp_ring_degree=1,
        sp_allgather_degree=2,
        rank=rank,
        world_size=4,
        sp_group_ranks=sp_group_ranks,
    )

    assert ulysses_pg.ranks == [rank]
    assert ring_pg.ranks == [rank]
    assert allgather_pg.ranks == ([0, 2] if rank % 2 == 0 else [1, 3])


@pytest.mark.cpu
@pytest.mark.parametrize("hccl_mode", [None, 2, 3], indirect=True)
@pytest.mark.parametrize(
    "rank, expected_ulysses, expected_allgather, expected_ring",
    [
        (0, [0, 1], [0, 2], [0]),
        (1, [0, 1], [1, 3], [1]),
        (2, [2, 3], [0, 2], [2]),
        (3, [2, 3], [1, 3], [3]),
    ],
)
def test_set_seq_parallel_pg_builds_orthogonal_ulysses_allgather_groups(
    rank, expected_ulysses, expected_allgather, expected_ring, monkeypatch, hccl_mode
):
    """Ulysses x AllGather-KV: contiguous Ulysses blocks + stride-U AllGather groups."""
    created_groups: list[SimpleNamespace] = []
    monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group_factory(created_groups))

    ulysses_pg, ring_pg, allgather_pg = set_seq_parallel_pg(
        sp_ulysses_degree=2,
        sp_ring_degree=1,
        sp_allgather_degree=2,
        rank=rank,
        world_size=4,
        sp_group_ranks=[[0, 1, 2, 3]],
        hccl_expansion_mode=hccl_mode,
    )

    assert ulysses_pg.ranks == expected_ulysses
    assert allgather_pg.ranks == expected_allgather
    assert ring_pg.ranks == expected_ring
    communication = [g for g in created_groups if len(g.ranks) > 1]
    if hccl_mode is None:
        assert all(not g.kwargs for g in created_groups)
    else:
        assert all(g.kwargs["backend"] == "hccl" for g in communication)
        assert all(g.kwargs["pg_options"].hccl_config == {"hccl_op_expansion_mode": hccl_mode} for g in communication)
        assert len({id(g.kwargs["pg_options"]) for g in communication}) == len(communication)


@pytest.mark.parametrize("mode,npu", [(1, True), (2, False)])
def test_invalid_hccl_mode_rejects_before_creating_groups(monkeypatch, mode, npu):
    created: list[SimpleNamespace] = []
    monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group_factory(created))
    monkeypatch.setattr(omni_parallel_state.current_omni_platform, "is_npu", lambda: npu)
    with pytest.raises(ValueError, match="requires NPU"):
        set_seq_parallel_pg(8, 1, 0, 16, sp_allgather_degree=2, hccl_expansion_mode=mode)
    assert not created


@pytest.mark.cpu
@pytest.mark.parametrize(("ulysses", "allgather"), [(2, 2), (4, 2), (2, 4), (4, 4), (1, 4), (4, 1)])
def test_build_ulysses_allgather_rank_groups_is_orthogonal(ulysses: int, allgather: int):
    """Every Ulysses group must intersect every AllGather group in exactly one rank.

    That orthogonality plus "Ulysses groups are contiguous" is what makes the
    composed transform reproduce the single-rank sequence order.
    """
    sp_size = ulysses * allgather
    sp_group_ranks = [list(range(sp_size))]

    ulysses_groups, allgather_groups = build_ulysses_allgather_rank_groups(sp_group_ranks, ulysses, allgather)

    assert len(ulysses_groups) == allgather
    assert len(allgather_groups) == ulysses
    assert all(len(g) == ulysses for g in ulysses_groups)
    assert all(len(g) == allgather for g in allgather_groups)

    # Orthogonal and covering: each Ulysses group meets each AllGather group in
    # exactly one rank, and the Ulysses groups tile the SP group in order.
    assert sorted(r for g in ulysses_groups for r in g) == list(range(sp_size))
    assert ulysses_groups == [list(range(i * ulysses, (i + 1) * ulysses)) for i in range(allgather)]
    for u_group in ulysses_groups:
        for a_group in allgather_groups:
            assert len(set(u_group) & set(a_group)) == 1

    # allgather_rank is the index inside the AllGather group, and it must match
    # p // U so that concatenating a region per allgather_rank rebuilds the
    # global sequence in order.
    for a_group in allgather_groups:
        for position, p in enumerate(a_group):
            assert p // ulysses == position


@pytest.mark.cpu
@pytest.mark.parametrize("rank", [0, 1, 2, 3, 4, 5, 6, 7])
def test_orthogonal_groups_span_non_contiguous_sp_group(rank, monkeypatch):
    """SP groups need not be contiguous in global rank (tp=2, sp=4 -> [0,2,4,6])."""
    created_groups: list[SimpleNamespace] = []
    monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group_factory(created_groups))

    ulysses_pg, _, allgather_pg = set_seq_parallel_pg(
        sp_ulysses_degree=2,
        sp_ring_degree=1,
        sp_allgather_degree=2,
        rank=rank,
        world_size=8,
        sp_group_ranks=[[0, 2, 4, 6], [1, 3, 5, 7]],
    )

    offset = rank % 2
    local = [offset, offset + 2, offset + 4, offset + 6]
    position = local.index(rank)
    assert ulysses_pg.ranks == local[(position // 2) * 2 : (position // 2 + 1) * 2]
    assert allgather_pg.ranks == local[position % 2 :: 2]


@pytest.mark.cpu
def test_set_seq_parallel_pg_rejects_allgather_composed_with_ring(monkeypatch):
    created_groups: list[SimpleNamespace] = []
    monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group_factory(created_groups))

    with pytest.raises(ValueError, match="cannot be composed with Ring"):
        set_seq_parallel_pg(
            sp_ulysses_degree=2,
            sp_ring_degree=2,
            sp_allgather_degree=2,
            rank=0,
            world_size=8,
        )


@pytest.mark.cpu
def test_set_seq_parallel_pg_validates_sp_group_ranks(monkeypatch):
    created_groups: list[SimpleNamespace] = []
    monkeypatch.setattr(torch.distributed, "new_group", _fake_new_group_factory(created_groups))

    # world_size=4, sp_size=2 -> expect 2 groups, provide 1 to trigger validation
    with pytest.raises(ValueError, match="Invalid sp_group_ranks"):
        set_seq_parallel_pg(
            sp_ulysses_degree=2,
            sp_ring_degree=1,
            rank=0,
            world_size=4,
            sp_group_ranks=[[0, 2]],
        )


@pytest.mark.parametrize("rank", [1, 3])
def test_tensor_dict_broadcast_preserves_subgroup_source(rank, monkeypatch):
    from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator, TensorMetadata

    coordinator = object.__new__(GroupCoordinator)
    coordinator.rank = rank
    coordinator.ranks = [1, 3]
    coordinator.rank_in_group = [1, 3].index(rank)
    coordinator.world_size = 2
    coordinator.device_group = object()
    coordinator.cpu_group = object()
    metadata = [("payload", TensorMetadata("cpu", torch.float32, (2,)))]
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def broadcast_object(value, src):
        assert src == 0
        return metadata

    def broadcast(tensor, src, group, async_op):
        assert src == 1
        assert group is coordinator.cpu_group
        assert async_op
        tensor.fill_(7)
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(coordinator, "broadcast_object", broadcast_object)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    result = coordinator.broadcast_tensor_dict({"payload": torch.full((2,), 7.0)} if rank == 1 else None)
    assert torch.equal(result["payload"], torch.full((2,), 7.0))


@pytest.mark.parametrize("mode,chunks,a5", [(None, 7, True), (2, 7, True), (3, 0, True), (3, 7, True), (3, 7, False)])
def test_a5_aiv_native_overlap_is_rejected_before_group_creation(monkeypatch, mode, chunks, a5):
    from vllm_omni.platforms import npu

    monkeypatch.setattr(omni_parallel_state.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(npu, "is_a5", lambda _device: a5)
    if mode == 3 and chunks > 0 and a5:
        with pytest.raises(ValueError, match="not performance-qualified"):
            omni_parallel_state.validate_hccl_overlap_config(mode, chunks, torch.device("cpu"))
    else:
        omni_parallel_state.validate_hccl_overlap_config(mode, chunks, torch.device("cpu"))


def test_warmup_device_communicators_covers_all_omni_and_vllm_groups(monkeypatch):
    groups = {
        "world": object(),
        "dp": object(),
        "pp": object(),
        "pp_direction": object(),
        "pp_skip": object(),
        "sp": object(),
        "ulysses": object(),
        "ring": object(),
        "allgather": object(),
        "vllm_dp": object(),
        "vllm_pcp": object(),
        "vllm_tp": object(),
    }
    monkeypatch.setattr(omni_parallel_state, "_WORLD", SimpleNamespace(device_group=groups["world"], local_rank=0))
    monkeypatch.setattr(omni_parallel_state, "_DP", SimpleNamespace(device_group=groups["dp"]))
    monkeypatch.setattr(omni_parallel_state, "_CFG", None)
    monkeypatch.setattr(
        omni_parallel_state,
        "_PP",
        SimpleNamespace(
            device_group=groups["pp"],
            device_groups=[groups["pp"], groups["pp_direction"]],
            skip_device_group=groups["pp_skip"],
        ),
    )
    monkeypatch.setattr(
        omni_parallel_state,
        "_SP",
        SimpleNamespace(
            device_group=groups["sp"],
            ulysses_group=groups["ulysses"],
            ring_group=groups["ring"],
            allgather_group=groups["allgather"],
        ),
    )
    monkeypatch.setattr(omni_parallel_state, "_FS", None)
    monkeypatch.setattr(omni_parallel_state, "_HSDP_REPLICATE", None)
    monkeypatch.setattr(vllm_parallel_state, "_DP", SimpleNamespace(device_group=groups["vllm_dp"]))
    monkeypatch.setattr(vllm_parallel_state, "_PP", omni_parallel_state._PP)
    monkeypatch.setattr(vllm_parallel_state, "_PCP", SimpleNamespace(device_group=groups["vllm_pcp"]))
    monkeypatch.setattr(vllm_parallel_state, "_TP", SimpleNamespace(device_group=groups["vllm_tp"]))
    monkeypatch.setattr(vllm_parallel_state, "_EP", None)

    sized = []
    singleton_groups = {groups[name] for name in ("ulysses", "ring", "allgather")}

    def get_world_size(group):
        sized.append(group)
        return 1 if group in singleton_groups else 2

    reduced = []
    monkeypatch.setattr(torch.distributed, "get_world_size", get_world_size)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda _probe, group: reduced.append(group))
    monkeypatch.setattr(
        omni_parallel_state.current_omni_platform, "get_torch_device", lambda _rank: torch.device("cpu")
    )
    monkeypatch.setattr(omni_parallel_state.current_omni_platform, "synchronize", lambda: None)

    omni_parallel_state.warmup_device_communicators()

    assert sized == [
        groups["world"],
        groups["dp"],
        groups["pp"],
        groups["pp_direction"],
        groups["pp_skip"],
        groups["sp"],
        groups["ulysses"],
        groups["ring"],
        groups["allgather"],
        groups["vllm_dp"],
        groups["vllm_pcp"],
        groups["vllm_tp"],
    ]
    assert reduced == [
        groups["world"],
        groups["dp"],
        groups["pp"],
        groups["pp_direction"],
        groups["pp_skip"],
        groups["sp"],
        groups["vllm_dp"],
        groups["vllm_pcp"],
        groups["vllm_tp"],
    ]


def test_destroy_model_parallel_releases_ring_relays(monkeypatch):
    released = []
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.distributed.a2a_permute",
        SimpleNamespace(clear_a2a_permute_workspaces=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.diffusion.distributed.ring_pull_comm",
        SimpleNamespace(release_all=lambda: released.append(True)),
    )
    for name in ("_DP", "_CFG", "_SP", "_PP", "_FS", "_HSDP_REPLICATE", "_TEXT_ENCODER_TP"):
        monkeypatch.setattr(omni_parallel_state, name, None)
    for name in ("_DP", "_PCP", "_TP", "_EP", "_PP"):
        monkeypatch.setattr(vllm_parallel_state, name, None)

    omni_parallel_state.destroy_model_parallel()

    assert released == [True]
