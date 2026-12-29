# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Collective producers form complete cohorts across distinct content sharing sets."""

import pytest

from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.host.assignment import select_collective_producers

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_exact_cover_rotates_whole_tp_tiles_without_mixing_statistics():
    """Two disjoint quant layers can use different complete producer TP groups."""
    tiles = ((0, 1), (2, 3))
    shares = ((0, 2), (1, 3))
    assert select_collective_producers(tiles, shares) == (0, 1)
    assert select_collective_producers(tiles, shares, rotation=1) == (2, 3)


def test_private_or_resident_materializers_force_their_complete_tile():
    """A rank with device output cannot be treated as a host waiter."""
    assert select_collective_producers(((0, 1), (2, 3)), ((1, 3),), forced=frozenset({2})) == (2, 3)


@pytest.mark.parametrize("winner", [(0, 2), (1, 3)])
def test_crossed_two_tp_two_replica_elections_fail_closed(winner):
    """Independent replica winners need coupled election before either can quantize."""
    forbidden = frozenset(set(range(4)) - set(winner))
    with pytest.raises(PreflightError, match="no coherent"):
        select_collective_producers(((0, 1), (2, 3)), (winner,), forbidden=forbidden)


def test_remote_tp_tile_never_contributes_dummy_values_to_real_statistics():
    """A complete remote tile remains unselected while another produces both shards."""
    assert select_collective_producers(
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        forbidden=frozenset({0, 1}),
    ) == (2, 3)


def test_incompatible_forced_materializers_reject_duplicate_sharing_outputs():
    """Two forced TP tiles cannot each write a single shared final output."""
    with pytest.raises(PreflightError, match="no coherent"):
        select_collective_producers(((0, 1), (2, 3)), ((0, 2),), forced=frozenset({0, 3}))


def confirmed_inputs(*, local=True):
    """Supply two real content sharing sets and independent TP cohorts."""
    from dataclasses import replace

    from tests.diffusion.weight_management.host.test_share_plan import topology
    from vllm_omni.diffusion.weight_management.host.election import ElectionRecord
    from vllm_omni.diffusion.weight_management.host.layout import HostDemand
    from vllm_omni.diffusion.weight_management.host.share import build_share_plan
    from vllm_omni.diffusion.weight_management.interfaces import ParallelCoordinate, RankCoordinates, RankFingerprints
    from vllm_omni.diffusion.weight_management.loader.manifest import WriteGroup

    one = ParallelCoordinate(1, 0)
    coordinates = tuple(
        RankCoordinates(
            ParallelCoordinate(2, rank % 2), ParallelCoordinate(2, rank // 2), one, one, one, one, one, None, None
        )
        for rank in range(4)
    )
    topo = replace(topology(4), coordinates=coordinates, replica_startup_id="c" * 32)
    group = WriteGroup("layer", ("layer.weight", "layer.scale"), "tp")
    fingerprints = tuple(
        RankFingerprints(
            rank,
            {"dit": f"tp{rank % 2}"},
            "b" * 32,
            {},
            (group,),
            group.tensors if local else (),
        )
        for rank in range(4)
    )
    plan = build_share_plan(topo, fingerprints)
    records = tuple(
        ElectionRecord(
            rank,
            "writer" if plan.set_for(rank).representative == rank else "none",
            plan.set_for(rank).share_fingerprint,
            100,
            0,
            False,
            100,
            1000,
            HostDemand(100, 0, 0, 0, 0),
            None,
            plan.cohorts[0].digest if plan.cohorts else "",
            topo.replica_startup_id if plan.cohorts else "",
        )
        for rank in range(4)
    )
    return topo, plan, records, fingerprints


def test_confirmed_metadata_distinguishes_shared_and_resident_quantization():
    """Resident outputs stay active on every rank despite unrelated shared host roles."""
    from vllm_omni.diffusion.weight_management.host.assignment import assign_collective_groups

    assert assign_collective_groups(*confirmed_inputs()) == {"layer": (0, 1)}
    assert assign_collective_groups(*confirmed_inputs(local=False)) == {"layer": (0, 1, 2, 3)}


@pytest.mark.parametrize("mode", ["missing", "mixed_targets", "crossed_election"])
def test_confirmed_metadata_rejects_partial_tiles_and_crossed_elections(mode):
    """Unavailable cohort production fails before any output destination is allocated."""
    from dataclasses import replace

    from vllm_omni.diffusion.weight_management.host.assignment import assign_collective_groups

    topo, plan, records, fingerprints = confirmed_inputs()
    if mode == "missing":
        fingerprints = (*fingerprints[:3], replace(fingerprints[3], write_groups=()))
    elif mode == "mixed_targets":
        fingerprints = (replace(fingerprints[0], local_host_tensors=("layer.weight",)), *fingerprints[1:])
    else:
        records = (records[0], replace(records[1], outcome="remote"), *records[2:])
    from vllm_omni.diffusion.weight_management.errors import LifecycleError

    with pytest.raises((PreflightError, LifecycleError)):
        assign_collective_groups(topo, plan, records, fingerprints)
