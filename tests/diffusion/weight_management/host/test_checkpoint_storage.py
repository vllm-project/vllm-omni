# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Physical page accounting and rank-local views of checkpoint mappings."""

import mmap
import secrets
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_admission import assert_boundary, election, plan, topology
from tests.diffusion.weight_management.host.test_layout import Entry, request
from tests.diffusion.weight_management.host.test_shared_storage import (
    ENTRIES,
    assert_values,
    final_manifest,
    fingerprints,
    targets,
    write,
)
from vllm_omni.diffusion.weight_management.backing import FileSource, FileStamp, LogicalSlice
from vllm_omni.diffusion.weight_management.errors import AllocationError, LifecycleError
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl
from vllm_omni.diffusion.weight_management.host.layout import HostDemand, build_layout
from vllm_omni.diffusion.weight_management.interfaces import Elections, Topology
from vllm_omni.diffusion.weight_management.loader import ExpectedManifest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_checkpoint_admission_counts_the_union_of_same_host_file_pages():
    first = HostDemand(0, 0, 0, 0, 0, (((1, 42), 0, 8192), ((2, 42), 0, 4096)))
    second = HostDemand(0, 0, 0, 0, 0, (((1, 42), 4096, 12288), ((2, 42), 0, 4096)))
    records = (replace(election(0), demand=first), replace(election(1), demand=second))
    assert_boundary(topology(None, None), plan(2), records, 16384)


def test_checkpoint_admission_uses_file_identity_across_hardlinks(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.write_bytes(bytes(128))
    second.hardlink_to(first)
    entry = Entry("encoder.a")
    records = []
    for rank, path in enumerate((first, second)):
        source = FileSource(str(path), 24 * rank, 24, FileStamp.from_stat(path.stat()))
        manifest = ExpectedManifest(1, (entry,), file_sources={entry.name: source})
        demand = build_layout(request(entry.name), manifest).demand()
        records.append(replace(election(rank), demand=demand, outcome="none"))
    assert_boundary(topology(None, None), plan(2), tuple(records), 2 * demand.staging_bytes + mmap.PAGESIZE)


@pytest.mark.parametrize("mapped_count", [1, 4])
def test_checkpoint_ranges_share_file_pages_without_writable_targets(tmp_path, mapped_count):
    path = tmp_path / "weights"
    values = [(torch.arange(6).reshape(2, 3).float() + i * 10).T.contiguous() for i in range(4)]
    path.write_bytes(b"header00" + b"".join(t.numpy().tobytes() for t in values))
    stamp = FileStamp.from_stat(path.stat())
    sources = {
        e.name: FileSource(str(path), 8 + 24 * i, 24, stamp, LogicalSlice((4, 3, 2), 24 * i))
        for i, e in enumerate(ENTRIES[:mapped_count])
    }
    manager = HostWeightManagerImpl(make_startup_context())
    expected = ExpectedManifest(1, ENTRIES, file_sources=sources)
    host = request(*(e.name for e in ENTRIES))
    plan = SimpleNamespace(host_request=lambda: host)
    layout = manager.layout(plan, expected)
    layout.bind_groups({})
    assert set(layout.local_tensors) == {e.name for e in ENTRIES} - sources.keys()
    record = manager.local_record()
    topology = Topology(secrets.token_hex(16), True, 0, 1, (record,), ())
    sharing = manager.share_plan(topology, fingerprints(layout, 1))
    election = manager.elect(sharing)
    elections = Elections(election, (election.record(),))
    manager.admit(topology, sharing, elections, layout)
    storage = manager.allocate(layout, sharing, elections)
    try:
        storage.connect_writer()
        tensors, owned = targets(storage)
        assert all(tensors[name].is_meta for name in sources)
        with pytest.raises(LifecycleError):
            storage.logical_view(ENTRIES[0].name)
        write(storage, tensors)
        storage.seal(final_manifest(expected, tensors, owned))
        assert_values(tensors)
        assert tensors["encoder.tied"] is tensors["encoder.a"]
        for name in sources:
            assert torch.equal(storage.logical_view(name), torch.stack(values))
        spans = storage.ranges(SimpleNamespace(tensors=tuple(e.name for e in ENTRIES)))
        assert sum(s.length for s in spans if s.mapping.kind == "checkpoint" and s.read_only) == 24 * mapped_count
        for span in spans:
            mapping = span.mapping
            if mapping.kind == "checkpoint":
                assert mapping.prefault is not None
                mapping.prefault(mapping.address, mapping.length)
                with pytest.raises(ValueError, match="outside mapping"):
                    mapping.prefault(mapping.address, mapping.length + mmap.PAGESIZE)
            else:
                assert mapping.prefault is None
    finally:
        storage.close()
        election.close()


def test_checkpoint_rejects_same_inode_on_another_device(tmp_path):
    from vllm_omni.diffusion.weight_management.host.checkpoint_storage import CheckpointStorage

    path = tmp_path / "weights"
    path.write_bytes(bytes(24))
    state = path.stat()
    other = replace(FileStamp.from_stat(state), identity=(state.st_dev + 1, state.st_ino))
    source = FileSource(str(path), 0, 24, other)
    entry = ENTRIES[0]
    manifest = ExpectedManifest(1, (entry,), file_sources={entry.name: source})
    with pytest.raises(AllocationError, match="checkpoint changed after preflight"):
        CheckpointStorage(build_layout(request(entry.name), manifest))
