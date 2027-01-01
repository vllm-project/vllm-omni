# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""TP dependencies determine sharing identity, eligibility and common anchors."""

from dataclasses import replace

import pytest

from tests.diffusion.weight_management.host.test_share_plan import topology
from vllm_omni.diffusion.weight_management.errors import HostCapacityError
from vllm_omni.diffusion.weight_management.host.admission import admit
from vllm_omni.diffusion.weight_management.host.election import ElectionRecord
from vllm_omni.diffusion.weight_management.host.layout import HostDemand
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


def test_changed_peer_input_changes_local_sharing_identity_only():
    """A peer's source can change a TP MAX result despite equal local input."""
    topo, fps = inputs()
    original = build_share_plan(topo, fps)
    changed = build_share_plan(topo, (fps[0], replace(fps[1], content_identities={"dit": "different"})))
    assert original.set_for(0).share_fingerprint != changed.set_for(0).share_fingerprint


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
    assert all(len(plan.cohorts) == 1 for plan in plans)
    assert len({plan.cohorts[0].digest for plan in plans}) == 1
    assert len({plan.cohorts[0].socket_name for plan in plans}) == 1
    assert len(plans[0].cohorts[0].socket_name) < 108


def admission_records(plan, outcomes, available, *, startup_id="", include_reasons=True):
    """Charge 100 bytes per local copy and 10 transient bytes per rank."""
    base = ElectionRecord(0, "private", None, None, None, None, None, available, HostDemand(100, 0, 0, 0, 10), None)
    return tuple(
        replace(
            base,
            rank=rank,
            outcome=outcome,
            share_fingerprint=None if outcome == "private" else plan.set_for(rank).share_fingerprint,
            reason=plan.private_reasons[rank] if include_reasons else None,
            component_digest=plan.cohorts[0].digest if startup_id and outcome != "private" else "",
            owner_startup_id="" if outcome == "private" else startup_id,
        )
        for rank, outcome in enumerate(outcomes)
    )


def test_private_closure_preserves_unconnected_sets_and_charges_full_rank_demand():
    """Admission charges every closed-set member's full weights and transient."""
    topo, fps = inputs(3)
    fps = (
        replace(fps[0], plan_fingerprint="b" * 32 + "/private"),
        *fps[1:4],
        *(replace(fp, write_groups=(), content_identities={"dit": "unconnected"}) for fp in fps[4:]),
    )
    topo = replace(topo, records=tuple(replace(record, available_bytes=639) for record in topo.records))
    plan = build_share_plan(topo, fps)
    assert tuple(item.members for item in plan.sets) == ((4, 5),)
    assert not plan.cohorts
    assert all("TP" in reason for reason in plan.private_reasons[1:4])
    assert all(plan.set_for(rank) is None for rank in range(4))
    records = admission_records(plan, ("private",) * 4 + ("writer", "none"), 559, include_reasons=False)
    with pytest.raises(HostCapacityError, match="private_local=400.*transient=60"):
        admit(topo, plan, records)
    admit(topo, plan, tuple(replace(record, available_bytes=560) for record in records))


def test_repeated_vertex_within_one_tp_tile_is_private_before_election():
    """Equal opaque TP identities cannot require two writers to one output file."""
    topo, fps = inputs()
    fps = tuple(replace(fp, content_identities={"dit": "opaque-equal"}) for fp in fps)
    topo = replace(topo, records=tuple(replace(record, available_bytes=220) for record in topo.records))
    plan = build_share_plan(topo, fps)
    assert not plan.sets and not plan.cohorts
    assert all("TP tile repeats" in reason for reason in plan.private_reasons)
    records = admission_records(plan, ("private", "private"), 219)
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


def test_unequal_physical_tp_placement_closes_only_the_impossible_component():
    """Two TP0 files cannot both be produced through a single shared TP1 file."""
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
    records = admission_records(plan, ("private",) * 4 + ("writer", "writer"), 219, startup_id=topo.replica_startup_id)
    with pytest.raises(HostCapacityError, match="private_local=200.*transient=20"):
        admit(topo, plan, records)
    admit(topo, plan, tuple(replace(record, available_bytes=220) for record in records))
