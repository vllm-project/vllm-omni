# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure admission counts shared allocations and every active rank transient."""

from dataclasses import replace
from multiprocessing.reduction import ForkingPickler

import pytest

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_layout import Entry, HostPlan, request
from tests.diffusion.weight_management.host.test_local_storage import final_manifest
from vllm_omni.diffusion.weight_management.errors import HostCapacityError, LifecycleError
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl
from vllm_omni.diffusion.weight_management.host.admission import admit
from vllm_omni.diffusion.weight_management.host.election import ElectionRecord, SharePlan
from vllm_omni.diffusion.weight_management.host.layout import HostDemand
from vllm_omni.diffusion.weight_management.host.record import LocalRecord
from vllm_omni.diffusion.weight_management.host.share import ShareSet
from vllm_omni.diffusion.weight_management.interfaces import (
    Elections,
    HostRequest,
    RankFingerprints,
    Topology,
)
from vllm_omni.diffusion.weight_management.loader import ExpectedManifest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def topology(*available):
    records = tuple(
        LocalRecord(rank, 123, "host", "machine", None, (), value, "fixture") for rank, value in enumerate(available)
    )
    return Topology("a" * 32, False, 0, len(records), records, ())


def election(rank, *, local=100, staging=10, transient=30, available=1000):
    return ElectionRecord(
        rank,
        "private",
        None,
        None,
        None,
        None,
        None,
        available,
        HostDemand(local, 0, 0, staging, transient),
        "basic private profile",
    )


def plan(size, *sets):
    indices: list[int | None] = [None] * size
    for index, shared in enumerate(sets):
        for rank in shared.members:
            indices[rank] = index
    return SharePlan("a" * 32, True, sets, tuple(indices), (None,) * size)


def shared_set(members=(0, 1), fingerprint="b" * 32, machine="machine"):
    return ShareSet(fingerprint, b"\0fixture/" + fingerprint.encode(), machine, members, members[0])


def shared_elections(shared, size, *, outcome="writer", remaining=None, sealed=None):
    records = [election(rank, staging=0, transient=0, available=None) for rank in range(size)]
    records[shared.representative] = replace(
        records[shared.representative],
        outcome=outcome,
        share_fingerprint=shared.share_fingerprint,
        writer_pid=123,
        writer_stage_id=0,
        remote_sealed=sealed,
        remote_bytes_remaining=remaining,
    )
    for rank in shared.members[1:]:
        records[rank] = replace(records[rank], outcome="none")
    return records


def assert_boundary(topo, sharing, records, required):
    observations = tuple(replace(record, available_bytes=None) for record in records)
    records_at_boundary = tuple(replace(record, available_bytes=required) for record in topo.records)
    admit(replace(topo, records=records_at_boundary), sharing, observations)
    records_below = tuple(replace(record, available_bytes=required - 1) for record in topo.records)
    with pytest.raises(HostCapacityError):
        admit(replace(topo, records=records_below), sharing, observations)


@pytest.mark.parametrize(
    "field", ["local_bytes", "shard_bytes", "cold_extra_bytes", "staging_bytes", "transient_bytes"]
)
def test_each_private_formula_term_counts_once_per_rank(field):
    demand = replace(HostDemand(1 if field == "transient_bytes" else 0, 0, 0, 0, 0), **{field: 19})
    records = tuple(replace(election(rank), demand=demand) for rank in range(2))
    assert_boundary(topology(None, None), plan(2), records, 40 if field == "transient_bytes" else 38)


def test_shared_allocation_counts_once_and_parallel_producer_transients_all_count():
    shared = shared_set()
    records = shared_elections(shared, 4)
    for rank, record in enumerate(records):
        records[rank] = replace(record, demand=HostDemand(100 if rank < 3 else 0, 7, 11, 13, 17))
    assert_boundary(topology(None, None, None, None), plan(4, shared), records, 392)


def test_private_election_fallback_allocates_each_member_copy():
    shared = shared_set()
    records = shared_elections(shared, 2, outcome="private")
    assert_boundary(topology(None, None), plan(2, shared), records, 200)


@pytest.mark.parametrize("sealed,remaining,required", [(False, 40, 248), (False, 100, 308), (True, 0, 208)])
def test_external_writer_excludes_w_and_local_transients_but_keeps_shard_work(sealed, remaining, required):
    shared = shared_set()
    records = shared_elections(shared, 3, outcome="remote", remaining=remaining, sealed=sealed)
    records[0] = replace(records[0], demand=HostDemand(100, 0, 0, 10, 30))
    records[1] = replace(
        records[1], demand=HostDemand(100, 7, 11, 10, 30), remote_bytes_remaining=remaining, remote_sealed=sealed
    )
    records[2] = replace(records[2], demand=HostDemand(100, 0, 0, 10, 30))
    assert_boundary(topology(None, None, None), plan(3, shared), records, required)


def test_multiple_external_sets_subtract_each_remaining_allocation_once():
    first, second = shared_set(), shared_set((2, 3), "c" * 32)
    records = shared_elections(first, 4, outcome="remote", remaining=11, sealed=False)
    other = shared_elections(second, 4, outcome="remote", remaining=17, sealed=False)
    records[2:] = other[2:]
    assert_boundary(topology(None, None, None, None), plan(4, first, second), records, 28)


def test_shared_and_external_admission_groups_machines_and_is_deterministic():
    shared = shared_set()
    records = shared_elections(shared, 3, outcome="remote", remaining=40, sealed=False)
    topo = topology(40, 40, 100)
    topo = replace(topo, records=(*topo.records[:2], replace(topo.records[2], machine="other")))
    admit(topo, plan(3, shared), tuple(records))
    errors = []
    for _ in range(2):
        with pytest.raises(HostCapacityError) as error:
            admit(
                replace(topo, records=(replace(topo.records[0], available_bytes=39), *topo.records[1:])),
                plan(3, shared),
                tuple(records),
            )
        errors.append(str(error.value))
    assert errors[0] == errors[1]
    assert "external_remaining=40" in errors[0]
    assert "hostnames=['host']" in errors[0]


def test_private_admission_sums_ranks_and_uses_minimum_fresh_observation():
    topo = topology(1000, 1000)
    records = (election(0), election(1))
    admit(topo, plan(2), records)
    with pytest.raises(HostCapacityError, match="demand=280"):
        admit(topo, plan(2), (election(0, available=279), records[1]))
    with pytest.raises(HostCapacityError, match="available=279"):
        admit(topology(279, 1000), plan(2), records)
    admit(topology(280, 1000), plan(2), records)


def test_private_admission_groups_different_machines_and_handles_missing_observations(caplog):
    topo = topology(150, 150)
    topo = replace(topo, records=(topo.records[0], replace(topo.records[1], machine="other")))
    admit(topo, plan(2), (election(0), election(1)))
    admit(topology(None), plan(1), (election(0, available=None),))
    assert "skipping admission" in caplog.text


def test_missing_duplicate_or_unordered_election_records_fail():
    topo = topology(1000, 1000)
    for records in [(), (election(1), election(0)), (election(0), election(0))]:
        with pytest.raises(HostCapacityError):
            admit(topo, plan(2), records)


@pytest.mark.parametrize("nonempty", [True, False])
def test_real_manager_private_startup_contract_and_cleanup(nonempty, monkeypatch):
    manager = HostWeightManagerImpl(make_startup_context())
    topo = topology(2 * 1024**3)
    req = request("encoder.a") if nonempty else HostRequest((), {}, 0, 0, True)
    entries = (Entry("encoder.a"),) if nonempty else ()
    expected = ExpectedManifest(1, entries)
    host_layout = manager.layout(HostPlan(req), expected)
    with pytest.raises(LifecycleError, match="already computed"):
        manager.layout(HostPlan(req), expected)
    fingerprints = (RankFingerprints(0, {}, host_layout.plan_fingerprint, {}),)
    with pytest.raises(LifecycleError, match="confirmed layout"):
        manager.share_plan(topo, fingerprints)
    host_layout.bind_groups({})
    plan = manager.share_plan(topo, fingerprints)
    assert plan.set_for(0) is None
    fresh = replace(topo.records[0], available_bytes=3 * 1024**3)
    monkeypatch.setattr(manager, "local_record", lambda: fresh)
    elected = manager.elect(plan)
    record = elected.record()
    assert record.outcome == ("private" if nonempty else "none")
    assert record.demand == host_layout.demand()
    assert record.available_bytes == fresh.available_bytes
    assert ForkingPickler.loads(ForkingPickler.dumps(record)) == record
    assert ForkingPickler.loads(ForkingPickler.dumps(plan)) == plan
    decisions = Elections(elected, (record,))
    with pytest.raises(LifecycleError, match="admission"):
        manager.allocate(host_layout, plan, decisions)
    manager.admit(topo, plan, decisions, host_layout)
    storage = manager.allocate(host_layout, plan, decisions)
    elected.close()
    elected.close()
    with pytest.raises(LifecycleError, match="already created"):
        manager.elect(plan)
    storage.connect_writer()
    tensors = {}
    for entry in entries:
        tensor = storage.view(entry.name)
        tensor.fill_(3)
        tensors[entry.name] = tensor
        storage.note_written(entry.name)
    storage.seal(final_manifest(entries, tensors))
    if nonempty:
        assert storage.ranges(req.units[0])[0].length == 24
        assert tensors["encoder.a"].tolist() == [[3, 3, 3], [3, 3, 3]]
    with pytest.raises(LifecycleError):
        manager.allocate(host_layout, plan, decisions)
    with pytest.raises(LifecycleError):
        manager.admit(topo, plan, decisions, host_layout)
    storage.close()
    storage.close()


def test_external_unsealed_writer_requires_a_remaining_byte_observation():
    shared = shared_set()
    records = shared_elections(shared, 2, outcome="remote", sealed=False)
    with pytest.raises(HostCapacityError):
        admit(topology(1000, 1000), plan(2, shared), tuple(records))


def test_private_relayout_admits_both_file_sets_before_allocation():
    from tests.diffusion.weight_management.host.test_layout import PAGE, layout

    size = 256 * 1024**2
    entries = tuple(
        Entry(f"encoder.{index}", shape=(size // 4,), stride=(1,), nbytes=size, replaced_at_finalize=index == 0)
        for index in range(8)
    )
    demand = layout(entries).demand()
    original = 8 * size + PAGE
    required = original + original + PAGE + demand.staging_bytes + size
    record = replace(election(0), demand=demand)
    assert_boundary(topology(None), plan(1), [record], required)
    fixed = layout(tuple(replace(entry, replaced_at_finalize=False) for entry in entries)).demand()
    assert fixed.cold_extra_bytes == 0 and fixed.transient_bytes == size


def test_checkpoint_pages_count_overlapping_mappings_once_per_file():
    records = []
    for rank in range(2):
        pages = (((1, 42), rank * 4096, (rank + 2) * 4096), ((2, 42), 0, 4096))
        demand = HostDemand(0, 0, 0, 0, 0, file_pages=pages)
        records.append(replace(election(rank), demand=demand))
    assert_boundary(topology(None, None), plan(2), tuple(records), 4 * 4096)
