# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""TP dependencies determine sharing identity, eligibility and common anchors."""

from dataclasses import replace

import pytest

from tests.diffusion.weight_management.host.test_share_plan import topology
from vllm_omni.diffusion.weight_management.host.share import build_share_plan
from vllm_omni.diffusion.weight_management.interfaces import ParallelCoordinate, RankCoordinates, RankFingerprints
from vllm_omni.diffusion.weight_management.loader import WriteGroup

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def inputs(copies=1):
    """Represent distinct TP slices repeated over independent SP tiles."""
    one = ParallelCoordinate(1, 0)
    topo = replace(
        topology(2 * copies),
        coordinates=tuple(
            RankCoordinates(
                ParallelCoordinate(2, rank % 2),
                ParallelCoordinate(copies, rank // 2),
                one,
                one,
                one,
                one,
                one,
                None,
                None,
            )
            for rank in range(2 * copies)
        ),
    )
    groups = (WriteGroup("layer", ("dit.weight", "dit.scale"), "tp"),)
    fps = tuple(
        RankFingerprints(rank, {"dit": f"source{rank % 2}"}, "b" * 32, {}, groups, groups[0].tensors)
        for rank in range(2 * copies)
    )
    return topo, fps


def test_duplicate_independent_tiles_have_one_identical_anchor_contract():
    """Changing SP multiplicity preserves physical and semantic sharing contracts."""
    plans = [build_share_plan(*inputs(copies)) for copies in (1, 2, 3)]
    assert all(len(plan.cohorts) == 1 for plan in plans)
    assert len({plan.cohorts[0].digest for plan in plans}) == 1
    assert len({plan.cohorts[0].socket_name for plan in plans}) == 1
    assert len(plans[0].cohorts[0].socket_name) < 108


def test_changed_peer_input_changes_local_sharing_identity_only():
    """A peer's source can change a TP MAX result despite equal local input."""
    topo, fps = inputs()
    original = build_share_plan(topo, fps)
    changed = build_share_plan(topo, (fps[0], replace(fps[1], content_identities={"dit": "different"})))
    assert original.set_for(0).share_fingerprint != changed.set_for(0).share_fingerprint
    assert fps[0].plan_fingerprint == "b" * 32


def test_forced_private_closure_removes_whole_coupled_sets_only():
    """A forced materializer disables all connected shared rank files before IPC."""
    topo, fps = inputs(2)
    fps = (replace(fps[0], plan_fingerprint="b" * 32 + "/private"), *fps[1:])
    plan = build_share_plan(topo, fps)
    assert plan.sets == ()
    assert plan.cohorts == ()
    assert all("TP" in reason for reason in plan.private_reasons[1:])


def test_all_nonlocal_collective_does_not_disable_unrelated_host_sets():
    """Collectives without any local output do not couple unrelated host storage."""
    topo, fps = inputs(2)
    plan = build_share_plan(topo, tuple(replace(fp, local_host_tensors=("dit.unrelated",)) for fp in fps))
    assert len(plan.sets) == 2
    assert plan.cohorts == ()


@pytest.mark.parametrize("axis", ["sp", "cfg", "dp"])
def test_independent_axis_duplicate_counts_do_not_enter_contract(axis):
    """SP, CFG and DP copies are multiplicity, while TP rank remains semantic."""
    plans = []
    for copies in (1, 2, 3):
        topo, fps = inputs(copies)
        coordinates = []
        for rank, coordinate in enumerate(topo.coordinates):
            coordinate = replace(coordinate, sp=ParallelCoordinate(1, 0))
            coordinates.append(replace(coordinate, **{axis: ParallelCoordinate(copies, rank // 2)}))
        plans.append(build_share_plan(replace(topo, coordinates=tuple(coordinates)), fps))
    assert len({plan.cohorts[0].digest for plan in plans}) == 1


def test_private_closure_preserves_unconnected_sets_and_charges_full_rank_demand():
    """Admission charges every closed-set member's full weights and transient."""
    from vllm_omni.diffusion.weight_management.errors import HostCapacityError
    from vllm_omni.diffusion.weight_management.host.admission import admit
    from vllm_omni.diffusion.weight_management.host.election import ElectionRecord
    from vllm_omni.diffusion.weight_management.host.layout import HostDemand

    topo, fps = inputs(3)
    fps = (
        replace(fps[0], plan_fingerprint="b" * 32 + "/private"),
        *fps[1:4],
        *(replace(fp, write_groups=(), content_identities={"dit": "unconnected"}) for fp in fps[4:]),
    )
    topo = replace(topo, records=tuple(replace(record, available_bytes=639) for record in topo.records))
    plan = build_share_plan(topo, fps)
    assert tuple(item.members for item in plan.sets) == ((4, 5),)
    assert all(plan.set_for(rank) is None for rank in range(4))
    records = tuple(
        ElectionRecord(
            rank,
            "private" if rank < 4 else "writer" if rank == 4 else "none",
            None if rank < 4 else plan.set_for(rank).share_fingerprint,
            None,
            None,
            None,
            None,
            639,
            HostDemand(100, 0, 0, 0, 10),
            None,
        )
        for rank in range(6)
    )
    records = tuple(replace(record, available_bytes=559) for record in records)
    with pytest.raises(HostCapacityError, match="private_local=400.*transient=60"):
        admit(topo, plan, records)
    admit(topo, plan, tuple(replace(record, available_bytes=560) for record in records))


def test_repeated_vertex_within_one_tp_tile_is_private_before_election():
    """Equal opaque TP identities cannot require two writers to one output file."""
    from vllm_omni.diffusion.weight_management.errors import HostCapacityError
    from vllm_omni.diffusion.weight_management.host.admission import admit
    from vllm_omni.diffusion.weight_management.host.election import ElectionRecord
    from vllm_omni.diffusion.weight_management.host.layout import HostDemand

    topo, fps = inputs()
    fps = tuple(replace(fp, content_identities={"dit": "opaque-equal"}) for fp in fps)
    topo = replace(topo, records=tuple(replace(record, available_bytes=220) for record in topo.records))
    plan = build_share_plan(topo, fps)
    assert not plan.sets and not plan.cohorts
    assert all("TP tile repeats" in reason for reason in plan.private_reasons)
    records = tuple(
        ElectionRecord(
            rank, "private", None, None, None, None, None, 219, HostDemand(100, 0, 0, 0, 10), plan.private_reasons[rank]
        )
        for rank in range(2)
    )
    with pytest.raises(HostCapacityError, match="private_local=200.*transient=20"):
        admit(topo, plan, records)
    admit(topo, plan, tuple(replace(record, available_bytes=220) for record in records))


def test_component_contract_is_folded_once_into_logical_sharing_identity():
    """Overlapping slices of different placement graphs are separately admitted copies."""
    topo, fps = inputs()
    original = build_share_plan(topo, fps)
    changed_record = replace(topo.records[0], local_key=replace(topo.records[0].local_key, boot_id="different-host"))
    changed = build_share_plan(replace(topo, records=(changed_record, topo.records[1])), fps)
    assert original.cohorts[0].digest != changed.cohorts[0].digest
    assert original.set_for(1).share_fingerprint != changed.set_for(1).share_fingerprint
    assert original.set_for(1).members == changed.set_for(1).members == (1,)
    assert fps[1].plan_fingerprint == "b" * 32


def test_deployment_isolation_and_epoch_endpoints_do_not_change_logical_identity():
    """Scopes isolate gates, and epochs isolate sockets without changing shareability."""
    from vllm_omni.diffusion.weight_management.host.share import data_endpoint

    topo, fps = inputs()
    first = build_share_plan(replace(topo, replica_startup_id="c" * 32), fps)
    later = build_share_plan(replace(topo, replica_startup_id="d" * 32), fps)
    isolated = build_share_plan(replace(topo, deployment_id="e" * 32), fps)
    assert first.cohorts == later.cohorts
    assert first.sets == later.sets
    assert first.cohorts[0].digest == isolated.cohorts[0].digest
    assert first.cohorts[0].socket_name != isolated.cohorts[0].socket_name
    assert first.set_for(0).share_fingerprint == isolated.set_for(0).share_fingerprint
    endpoints = {data_endpoint(first.set_for(0), epoch) for epoch in ("c" * 32, "d" * 32)}
    assert len(endpoints) == 2 and all(len(name) < 108 for name in endpoints)


def test_one_winning_replica_rotates_groups_across_complete_independent_tiles():
    """Coupling selects the replica while exact cover preserves parallel slice owners."""
    from vllm_omni.diffusion.weight_management.host.assignment import assign_collective_groups
    from vllm_omni.diffusion.weight_management.host.election import ElectionRecord
    from vllm_omni.diffusion.weight_management.host.layout import HostDemand

    topo, fps = inputs(2)
    topo = replace(topo, replica_startup_id="c" * 32)
    groups = (
        WriteGroup("a", ("dit.a.weight", "dit.a.scale"), "tp"),
        WriteGroup("b", ("dit.b.weight", "dit.b.scale"), "tp"),
    )
    names = tuple(name for group in groups for name in group.tensors)
    fps = tuple(replace(fp, write_groups=groups, local_host_tensors=names) for fp in fps)
    plan = build_share_plan(topo, fps)
    records = tuple(
        ElectionRecord(
            rank,
            "writer" if plan.set_for(rank).representative == rank else "none",
            plan.set_for(rank).share_fingerprint,
            100,
            0,
            None,
            None,
            1000,
            HostDemand(100, 0, 0, 0, 0),
            None,
            plan.cohorts[0].digest,
            topo.replica_startup_id,
        )
        for rank in range(4)
    )
    assert assign_collective_groups(topo, plan, records, fps) == {"a": (0, 1), "b": (2, 3)}


def test_unequal_physical_tp_placement_closes_only_the_impossible_component():
    """Two TP0 files cannot both be produced through a single shared TP1 file."""
    from vllm_omni.diffusion.weight_management.errors import HostCapacityError
    from vllm_omni.diffusion.weight_management.host.admission import admit
    from vllm_omni.diffusion.weight_management.host.election import ElectionRecord
    from vllm_omni.diffusion.weight_management.host.layout import HostDemand

    topo, fps = inputs(3)
    hosts = ("h0", "h1", "h2", "h1", "q0", "q1")
    topo = replace(
        topo,
        replica_startup_id="c" * 32,
        records=tuple(
            replace(record, machine=host, available_bytes=220, local_key=replace(record.local_key, boot_id=host))
            for record, host in zip(topo.records, hosts)
        ),
    )
    plan = build_share_plan(topo, fps)
    assert all(plan.set_for(rank) is None for rank in range(4))
    assert all("TP placement" in reason for reason in plan.private_reasons[:4])
    assert all(plan.set_for(rank) is not None for rank in (4, 5))
    assert len(plan.cohorts) == 1
    records = tuple(
        ElectionRecord(
            rank,
            "private" if rank < 4 else "writer",
            None if rank < 4 else plan.set_for(rank).share_fingerprint,
            None,
            None,
            None,
            None,
            219,
            HostDemand(100, 0, 0, 0, 10),
            plan.private_reasons[rank],
            "" if rank < 4 else plan.cohorts[0].digest,
            "" if rank < 4 else topo.replica_startup_id,
        )
        for rank in range(6)
    )
    with pytest.raises(HostCapacityError, match="private_local=200.*transient=20"):
        admit(topo, plan, records)
    admit(topo, plan, tuple(replace(record, available_bytes=220) for record in records))
