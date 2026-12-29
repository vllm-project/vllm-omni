# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Production manager/storage sharing, disjoint producers and real kernel seals."""

import fcntl
import gc
import mmap
import multiprocessing
import os
import secrets
import weakref
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_layout import Entry, HostPlan, request
from vllm_omni.diffusion.weight_management.errors import AllocationError, FinalizeError, LifecycleError
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl
from vllm_omni.diffusion.weight_management.host.record import LocalKey, LocalRecord
from vllm_omni.diffusion.weight_management.host.sysapi import F_GET_SEALS, REQUIRED_SEALS, SysApi
from vllm_omni.diffusion.weight_management.interfaces import (
    Elections,
    HostUnitRequest,
    ParallelCoordinate,
    RankCoordinates,
    RankFingerprints,
    Topology,
)
from vllm_omni.diffusion.weight_management.loader import ExpectedManifest, FinalEntry, FinalManifest, WriteGroup

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

ENTRIES = tuple(Entry(f"encoder.{name}", aliases=("encoder.tied",) if name == "a" else ()) for name in "abcd")


class SpecialParameter(nn.Parameter):
    pass


def manager_inputs(rank, count, deployment, *, sysapi=None, write_groups=()):
    manager = HostWeightManagerImpl(replace(make_startup_context(), rank=rank, world_size=count), sysapi=sysapi)
    expected = ExpectedManifest(1, ENTRIES, write_groups)
    layout = manager.layout(HostPlan(request(*(entry.name for entry in ENTRIES))), expected)
    layout.bind_groups({})
    record = LocalRecord(
        rank, os.getpid(), "host", "boot", LocalKey("boot", (1, 2), (3, 4), (5, 6), os.geteuid()), (), 2**40, "test"
    )
    manager.local_record = lambda: record
    return manager, expected, layout, record


def fingerprints(layout, count, groups=()):
    names = tuple(sorted(tensor.name for file in layout.local_files for tensor in file.tensors))
    return tuple(
        RankFingerprints(rank, {"encoder": "content"}, layout.plan_fingerprint, {}, groups, names)
        for rank in range(count)
    )


def final_manifest(expected, tensors, owned):
    entries = tuple(
        FinalEntry(
            entry.name,
            entry.component,
            entry.shape,
            entry.dtype,
            entry.stride,
            "host",
            entry.name,
            entry.aliases,
            "self" if entry.name in owned else "shared",
        )
        for entry in ENTRIES
    )
    live = {name: (tensor,) for name, tensor in tensors.items()}
    return FinalManifest(1, expected.digest(), entries, _live=MappingProxyType(live))


def targets(storage):
    tensors = {}
    owned = []
    for entry in ENTRIES:
        view = storage.view(entry.name)
        if not view.is_meta:
            owned.append(entry.name)
        parameter = SpecialParameter(view, requires_grad=False)
        parameter.marker = entry.name
        tensors[entry.name] = parameter
        for alias in entry.aliases:
            tensors[alias] = parameter
    return tensors, tuple(owned)


def write(storage, tensors):
    with torch.no_grad():
        for index, entry in enumerate(ENTRIES):
            if not tensors[entry.name].is_meta:
                tensors[entry.name].copy_(torch.arange(6).reshape(2, 3) + index * 10)
            storage.note_written(entry.name)


def assert_values(tensors):
    for index, entry in enumerate(ENTRIES):
        assert torch.equal(tensors[entry.name], torch.arange(6).reshape(2, 3) + index * 10)
        assert isinstance(tensors[entry.name], SpecialParameter)
        assert tensors[entry.name].marker == entry.name
    assert tensors["encoder.tied"] is tensors["encoder.a"]


def mapping_evidence(storage):
    intervals = storage.ranges(HostUnitRequest("encoder", "encoder", "local", tuple(entry.name for entry in ENTRIES)))
    assert intervals and all(interval.read_only for interval in intervals)
    inodes = set()
    for interval in intervals:
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split()
            start, end = (int(value, 16) for value in fields[0].split("-"))
            if start <= interval.address < end:
                assert fields[1].startswith("r--s")
                inodes.add(int(fields[4]))
                break
        else:
            raise AssertionError("range is not mapped")
    assert len(inodes) == 1
    found = 0
    for path in Path("/proc/self/fd").iterdir():
        try:
            fd = int(path.name)
            if os.fstat(fd).st_ino not in inodes:
                continue
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY
            assert fcntl.fcntl(fd, F_GET_SEALS) & REQUIRED_SEALS == REQUIRED_SEALS
            assert fcntl.fcntl(fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
            found += 1
        except FileNotFoundError:
            pass
        except OSError as error:
            if error.errno != 9:
                raise
    assert found
    return next(iter(inodes))


def test_scoped_singleton_uses_memfd_and_rebinds_live_objects_to_sealed_readonly_storage():
    from vllm_omni.diffusion.weight_management.observability import memory_report

    before = memory_report().host_bytes["shared"]
    deployment = secrets.token_hex(16)
    manager, expected, layout, record = manager_inputs(0, 1, deployment)
    topology = Topology(deployment, True, 0, 1, (record,), ())
    sharing = manager.share_plan(topology, fingerprints(layout, 1))
    election = manager.elect(sharing)
    storage = None
    try:
        assert election.record().outcome == "writer"
        elections = Elections(election, (election.record(),))
        manager.admit(topology, sharing, elections, layout)
        storage = manager.allocate(layout, sharing, elections)
        mapped_bytes = mmap.PAGESIZE
        assert memory_report().host_bytes["shared"] == before + mapped_bytes
        election.close()
        storage.connect_writer()
        tensors, owned = targets(storage)
        identities = {name: id(tensor) for name, tensor in tensors.items()}
        write(storage, tensors)
        storage.seal(final_manifest(expected, tensors, owned))
        assert memory_report().host_bytes["shared"] == before + mapped_bytes
        assert_values(tensors)
        assert identities == {name: id(tensor) for name, tensor in tensors.items()}
        inode = mapping_evidence(storage)
        assert_late_consumer(deployment, inode)
        with pytest.raises(LifecycleError):
            storage.view(ENTRIES[0].name)
        storage.close()
        assert memory_report().host_bytes["shared"] == before
        assert_values(tensors)
    finally:
        if storage is not None:
            storage.close()
        election.close()


def child_member(rank, count, deployment, pipe, failure=None):
    storage = election = None
    try:
        manager, expected, layout, record = manager_inputs(rank, count, deployment)
        pipe.send(("record", record))
        records = pipe.recv()
        topology = Topology(deployment, True, 0, count, records, ())
        sharing = manager.share_plan(topology, fingerprints(layout, count))
        election = manager.elect(sharing)
        pipe.send(("election", election.record()))
        gathered = pipe.recv()
        elections = Elections(election, gathered)
        manager.admit(topology, sharing, elections, layout)
        storage = manager.allocate(layout, sharing, elections)
        election.close()
        storage.connect_writer()
        tensors, owned = targets(storage)
        identities = {name: id(tensor) for name, tensor in tensors.items()}
        pipe.send(("ready", owned))
        assert pipe.recv() == "write"
        write(storage, tensors)
        pipe.send(("written", owned))
        assert pipe.recv() == "seal"
        if failure == "producer_dies":
            os._exit(73)
        storage.seal(final_manifest(expected, tensors, owned))
        assert_values(tensors)
        assert identities == {name: id(tensor) for name, tensor in tensors.items()}
        pipe.send(("sealed", mapping_evidence(storage), owned, os.getpid()))
        if pipe.recv() == "verify":
            assert_values(tensors)
            pipe.send(("survived",))
            pipe.recv()
        tensors.clear()
        gc.collect()
    except BaseException as error:
        pipe.send(("error", repr(error)))
        raise
    finally:
        if storage is not None:
            storage.close()
        if election is not None:
            election.close()
        pipe.close()


def receive(pipe, kind):
    assert pipe.poll(180), f"child did not send {kind}"
    message = pipe.recv()
    assert message[0] == kind, message
    return message


@pytest.mark.parametrize("failure", [None, "producer_dies"])
def test_two_parallel_producers_and_external_consumer_share_one_sealed_physical_file(failure):
    context = multiprocessing.get_context("spawn")
    deployment = secrets.token_hex(16)
    parents, processes = [], []
    try:
        for rank in range(2):
            parent, child = context.Pipe()
            process = context.Process(
                target=child_member, args=(rank, 2, deployment, child, failure if rank == 1 else None)
            )
            process.start()
            child.close()
            parents.append(parent)
            processes.append(process)
        records = tuple(receive(pipe, "record")[1] for pipe in parents)
        for pipe in parents:
            pipe.send(records)
        gathered = tuple(receive(pipe, "election")[1] for pipe in parents)
        assert tuple(record.outcome for record in gathered) == ("writer", "none")
        for pipe in parents:
            pipe.send(gathered)
        ready = [receive(pipe, "ready")[1] for pipe in parents]
        assert all(ready) and not set(ready[0]) & set(ready[1])
        assert set(ready[0]) | set(ready[1]) == {entry.name for entry in ENTRIES}
        parent, child = context.Pipe()
        consumer = context.Process(target=child_member, args=(0, 1, deployment, child))
        consumer.start()
        child.close()
        parents.append(parent)
        processes.append(consumer)
        record = receive(parent, "record")[1]
        parent.send((record,))
        remote = receive(parent, "election")[1]
        assert remote.outcome == "remote" and not remote.remote_sealed
        parent.send((remote,))
        assert receive(parent, "ready")[1] == ()
        for pipe in parents:
            pipe.send("write")
        for pipe in parents:
            receive(pipe, "written")
        for pipe in parents:
            pipe.send("seal")
        if failure is not None:
            for index in (0, 2):
                assert "FinalizeError" in receive(parents[index], "error")[1]
            for process in processes:
                process.join(30)
            assert [process.exitcode for process in processes] == [1, 73, 1]
            manager, _, layout, record = manager_inputs(0, 1, deployment)
            sharing = manager.share_plan(Topology(deployment, True, 0, 1, (record,), ()), fingerprints(layout, 1))
            probe = manager.elect(sharing)
            try:
                assert probe.record().outcome == "writer"
            finally:
                probe.close()
            return
        sealed = [receive(pipe, "sealed") for pipe in parents]
        assert len({message[1] for message in sealed}) == 1
        assert len({message[3] for message in sealed[:2]}) == 2
        parents[0].send("close")
        processes[0].join(30)
        assert processes[0].exitcode == 0
        parents[2].send("verify")
        receive(parents[2], "survived")
        for pipe in parents[1:]:
            pipe.send("close")
        for process in processes[1:]:
            process.join(30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(10)
        for pipe in parents:
            pipe.close()


def assert_late_consumer(deployment, inode):
    manager, expected, layout, record = manager_inputs(0, 1, deployment)
    topology = Topology(deployment, True, 0, 1, (record,), ())
    sharing = manager.share_plan(topology, fingerprints(layout, 1))
    election = manager.elect(sharing)
    storage = None
    try:
        assert election.record().outcome == "remote" and election.record().remote_sealed
        elections = Elections(election, (election.record(),))
        manager.admit(topology, sharing, elections, layout)
        storage = manager.allocate(layout, sharing, elections)
        election.close()
        storage.connect_writer()
        tensors, owned = targets(storage)
        assert not owned
        write(storage, tensors)
        storage.seal(final_manifest(expected, tensors, owned))
        assert mapping_evidence(storage) == inode
        assert_values(tensors)
    finally:
        if storage is not None:
            storage.close()
        election.close()


class RecordingApi(SysApi):
    def __init__(self, *, fail_second=False, failure=None):
        super().__init__()
        self.fail_second = fail_second
        self.failure = failure
        self.allocations = 0
        self.mappings = []
        self.seals = 0

    def create_memfd(self, key, size):
        self.allocations += 1
        if self.fail_second and self.allocations == 2:
            raise OSError("injected second memfd failure")
        return super().create_memfd(key, size)

    def map_file(self, fd, size, *, read_only):
        mapping = super().map_file(fd, size, read_only=read_only)
        self.mappings.append(weakref.ref(mapping))
        return mapping

    def reopen_readonly(self, fd):
        if self.failure == "header":
            os.pwrite(fd, b"\0" * 8, 0)
        if self.failure == "readonly_mode":
            return os.dup(fd)
        return super().reopen_readonly(fd)

    def seal_file(self, fd):
        self.seals += 1
        return super().seal_file(fd)


def admitted_singleton(*, sysapi=None):
    deployment = secrets.token_hex(16)
    manager, expected, layout, record = manager_inputs(0, 1, deployment, sysapi=sysapi)
    topology = Topology(deployment, True, 0, 1, (record,), ())
    sharing = manager.share_plan(topology, fingerprints(layout, 1))
    election = manager.elect(sharing)
    elections = Elections(election, (election.record(),))
    manager.admit(topology, sharing, elections, layout)
    return manager, expected, layout, sharing, election, elections


def test_memfd_allocation_failure_releases_mappings_and_retains_election_owner(monkeypatch):
    monkeypatch.setattr(__name__ + ".ENTRIES", (ENTRIES[0], replace(ENTRIES[1], dtype=torch.float16, nbytes=12)))
    api = RecordingApi(fail_second=True)
    manager, _, layout, sharing, election, elections = admitted_singleton(sysapi=api)
    try:
        with pytest.raises(AllocationError):
            manager.allocate(layout, sharing, elections)
        assert all(reference() is None for reference in api.mappings)
        resources = election.take_resources()
        assert resources.listener is not None
        resources.close()
    finally:
        election.close()


@pytest.mark.parametrize("failure", ["retained_view", "header", "readonly_mode"])
def test_seal_failure_poisoning_rejects_retained_writable_views_and_reopen_faults(failure):
    api = RecordingApi(failure=failure)
    manager, expected, layout, sharing, election, elections = admitted_singleton(sysapi=api)
    storage = manager.allocate(layout, sharing, elections)
    election.close()
    try:
        storage.connect_writer()
        retained = storage.view(ENTRIES[0].name).detach() if failure == "retained_view" else None
        tensors, owned = targets(storage)
        write(storage, tensors)
        with pytest.raises(FinalizeError):
            storage.seal(final_manifest(expected, tensors, owned))
        assert api.seals == 0
        if retained is not None:
            assert retained.tolist() == [[0, 1, 2], [3, 4, 5]]
        with pytest.raises(LifecycleError):
            storage.view(ENTRIES[0].name)
        tensors.clear()
        del retained
        gc.collect()
    finally:
        storage.close()
        election.close()


class ReceivingFaultApi(SysApi):
    def __init__(self, failure):
        super().__init__()
        self.failure = failure

    def fd_state(self, fd):
        stat, flags, seals, inheritable = super().fd_state(fd)
        if self.failure in ("uid", "size"):
            values = list(stat)
            values[4 if self.failure == "uid" else 6] += 1
            stat = os.stat_result(values)
        elif self.failure == "access":
            flags = (flags & ~os.O_ACCMODE) | os.O_RDWR
        elif self.failure == "seals":
            seals = 0
        elif self.failure == "cloexec":
            inheritable = True
        return stat, flags, seals, inheritable


@pytest.mark.parametrize("failure", ["uid", "size", "access", "seals", "cloexec", "digest"])
def test_external_receiver_rejects_wrong_fd_observations_or_final_digest(failure):
    manager, expected, layout, sharing, election, elections = admitted_singleton()
    owner = manager.allocate(layout, sharing, elections)
    consumer = remote_election = None
    try:
        owner.connect_writer()
        tensors, owned = targets(owner)
        write(owner, tensors)
        owner.seal(final_manifest(expected, tensors, owned))
        remote, remote_expected, remote_layout, record = manager_inputs(
            0, 1, sharing.deployment_id, sysapi=ReceivingFaultApi(failure)
        )
        topology = Topology(sharing.deployment_id, True, 0, 1, (record,), ())
        remote_plan = remote.share_plan(topology, fingerprints(remote_layout, 1))
        remote_election = remote.elect(remote_plan)
        assert remote_election.record().outcome == "remote"
        decisions = Elections(remote_election, (remote_election.record(),))
        remote.admit(topology, remote_plan, decisions, remote_layout)
        consumer = remote.allocate(remote_layout, remote_plan, decisions)
        consumer.connect_writer()
        waiting, owned = targets(consumer)
        assert not owned
        write(consumer, waiting)
        manifest = final_manifest(remote_expected, waiting, owned)
        if failure == "digest":
            manifest = replace(manifest, version=2)
        with pytest.raises(FinalizeError):
            consumer.seal(manifest)
    finally:
        if consumer is not None:
            consumer.close()
        if remote_election is not None:
            remote_election.close()
        owner.close()
        election.close()


@pytest.mark.parametrize("mode", ["crossed", "private"])
def test_manager_checks_collective_elections_before_any_memfd_allocation(mode):
    group = WriteGroup("opaque-tp", (ENTRIES[0].name, ENTRIES[1].name), "tp")
    api = RecordingApi()
    manager, _, layout, record = manager_inputs(0, 2, secrets.token_hex(16), sysapi=api, write_groups=(group,))
    one = ParallelCoordinate(1, 0)
    coordinates = tuple(
        RankCoordinates(ParallelCoordinate(2, rank), one, one, one, one, one, one, None, None) for rank in range(2)
    )
    topology = Topology(
        secrets.token_hex(16),
        True,
        0,
        2,
        (record, replace(record, rank=1, pid=record.pid + 1)),
        coordinates,
        secrets.token_hex(16),
    )
    if mode == "private":
        topology = replace(topology, records=tuple(replace(item, local_key=None) for item in topology.records))
    confirmed = tuple(
        replace(fp, content_identities={"encoder": f"tp{fp.rank}"}) for fp in fingerprints(layout, 2, (group,))
    )
    sharing = manager.share_plan(topology, confirmed)
    election = manager.elect(sharing)
    try:
        from vllm_omni.diffusion.weight_management.host.cohort import CohortClaim

        claims = [() for _ in range(2)]
        for cohort in sharing.cohorts:
            claims[cohort.anchor_rank] = (CohortClaim(cohort.digest, topology.replica_startup_id),)
        election.complete(claims)
        local = election.record()
        if mode == "crossed":
            remote = replace(
                local,
                rank=1,
                outcome="remote",
                share_fingerprint=sharing.set_for(1).share_fingerprint,
                writer_pid=record.pid + 1,
                remote_sealed=True,
                remote_bytes_remaining=0,
            )
        else:
            remote = replace(local, rank=1)
        decisions = Elections(election, (local, remote))
        if mode == "crossed":
            with pytest.raises(LifecycleError, match="confirmed cohort owner"):
                manager.admit(topology, sharing, decisions, layout)
        else:
            manager.admit(topology, sharing, decisions, layout)
            storage = manager.allocate(layout, sharing, decisions)
            try:
                storage.connect_writer()
                tensors, owned = targets(storage)
                assert len(owned) == len(ENTRIES)
                write(storage, tensors)
                storage.seal(final_manifest(ExpectedManifest(1, ENTRIES, (group,)), tensors, owned))
            finally:
                storage.close()
        assert api.allocations == 0
        if mode == "crossed":
            resources = election.take_resources()
            assert resources.listener is not None
            resources.close()
    finally:
        election.close()
