# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ctypes
import gc
import mmap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.weight_management.host.lifecycle import fd_links, fork_check, mapped
from tests.diffusion.weight_management.host.test_layout import (
    Entry,
    ShardComponentRequest,
    ShardRequest,
    ShardUnitRequest,
    layout,
)
from tests.diffusion.weight_management.host.test_local_storage import final_manifest
from vllm_omni.diffusion.weight_management.errors import AllocationError, FinalizeError, LifecycleError, WriteError
from vllm_omni.diffusion.weight_management.host.shard_storage import ShardHostStorage
from vllm_omni.diffusion.weight_management.host.sysapi import HostMapping, SysApi

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
PAGE = max(4096, mmap.PAGESIZE)


def entry(name, size, **kwargs):
    return Entry(
        name, component=name.split(".")[0], shape=(size,), stride=(1,), dtype=torch.uint8, nbytes=size, **kwargs
    )


def shard_layout(entries, *, cold="thin", count=4, rank=1, units=None):
    components = sorted({e.component for e in entries})
    if units is None:
        units = tuple(
            ShardUnitRequest(c, c, "sharded", tuple(e.name for e in entries if e.component == c)) for c in components
        )
    request = ShardRequest(
        units,
        {c: ShardComponentRequest(c, count, rank, cold) for c in components},
        staging_bytes=0,
    )
    result = layout(entries, request)
    object.__setattr__(result, "_bound", True)
    return result


def allocate(entries, **kwargs):
    plan = shard_layout(entries, **kwargs)
    storage = ShardHostStorage(plan, SysApi())
    storage.connect_writer()
    return plan, storage


def resident_pages(storage):
    """Sample actual page residency without touching payload or yielding to a worker."""
    api = ctypes.CDLL(None, use_errno=True)
    api.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    api.mincore.restype = ctypes.c_int
    resident = 0
    for component, mapping in storage._maps.items():
        identity = storage._identities[component]
        vector = (ctypes.c_ubyte * (len(mapping) // mmap.PAGESIZE))()
        assert api.mincore(identity.address, len(mapping), vector) == 0
        resident += sum(bool(value & 1) for value in vector)
    return resident


def private_bytes(storage):
    """Count physical private pages rather than zero-page residency after readback."""
    spans = [(m.address, m.address + m.length) for m in storage._identities.values()]
    active = False
    total = 0
    for line in Path("/proc/self/smaps").read_text().splitlines():
        fields = line.split()
        if len(fields) >= 5 and "-" in fields[0]:
            start, end = (int(value, 16) for value in fields[0].split("-"))
            active = any(start < upper and lower < end for lower, upper in spans)
        elif active and fields[0] in ("Private_Clean:", "Private_Dirty:"):
            total += int(fields[1]) * 1024
    return total


def unit(component, *names):
    return SimpleNamespace(unit_id=component, tensors=names)


def test_noreserve_untouched_views_strides_meta_zero_extents_and_lifetime():
    entries = (
        entry("a.a", PAGE * 4 - 6),
        replace(entry("a.b", PAGE * 4), shape=(2, PAGE // 2), stride=(1, 8), nbytes=PAGE * 4 - 6),
        entry("a.c", PAGE * 4 - 6),
        entry("a.z", 0),
    )
    plan, storage = allocate(entries, count=3)
    assert resident_pages(storage) == 0
    assert private_bytes(storage) == 0
    assert storage.view("a.a").is_meta and storage.view("a.c").is_meta
    assert storage.view("a.z").is_meta and storage.view("a.z").numel() == 0
    tensor = storage.view("a.b")
    assert not tensor.is_meta and tensor.stride() == entries[1].stride
    address = tensor.data_ptr()
    smaps = Path("/proc/self/smaps").read_text()
    lines = smaps.splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.split()[0].startswith(f"{storage._identities['a'].address:x}-")
    )
    flags = next(line for line in lines[start:] if line.startswith("VmFlags:"))
    assert {"nr", "dc", "nh"} <= set(flags.split())
    assert plan.sharded[0].size > 0
    tensor.fill_(17)
    storage.close()
    assert mapped(address) and int(tensor[0, 0]) == 17
    del tensor
    gc.collect()
    assert not mapped(address)


def test_global_threshold_duplicate_notifications_partial_writes_and_seal_bytes():
    entries = (entry("a.weight", 16 * PAGE), entry("b.weight", 8 * PAGE))
    plan, storage = allocate(entries)
    tensors = {e.name: storage.view(e.name) for e in entries}
    assert resident_pages(storage) == 0
    tensors["a.weight"][: 2 * PAGE].fill_(11)
    assert resident_pages(storage) == 2
    tensors["b.weight"][:PAGE].fill_(23)
    assert resident_pages(storage) == 3
    assert storage._pending_bytes == 0
    tensors["a.weight"].fill_(11)
    storage.note_written("a.weight")
    assert storage._pending_bytes == 12 * PAGE and resident_pages(storage) == 17
    storage.note_written("a.weight")
    assert storage._pending_bytes == 12 * PAGE
    tensors["b.weight"].fill_(23)
    storage.note_written("b.weight")
    assert storage._pending_bytes == 0 and resident_pages(storage) == 6
    assert private_bytes(storage) == 6 * PAGE
    storage.seal(final_manifest(entries, tensors))
    assert resident_pages(storage) == 6
    for index, e in enumerate(entries):
        ranges = storage.ranges(unit(e.component, e.name))
        assert len(ranges) == 1 and ranges[0].length == e.nbytes // 4
        assert ranges[0].mapping.kind == "shard" and not ranges[0].read_only
        expected = torch.zeros(e.nbytes, dtype=torch.uint8)
        expected[e.nbytes // 4 : e.nbytes // 2] = (11, 23)[index]
        assert torch.equal(tensors[e.name], expected)
    assert plan.demand().cold_extra_bytes == 40 * PAGE
    with pytest.raises(LifecycleError):
        storage.note_written("a.weight")
    storage.close()


def test_large_thin_reservation_stays_within_physical_cold_bound():
    count = 16 * 1024**2 // (2 * PAGE)
    entries = tuple(
        entry(f"a.u{i:04}.{name}", size)
        for i in range(count)
        for name, size in (("a", PAGE - 1), ("b", 2), ("c", PAGE - 1))
    )
    units = tuple(
        ShardUnitRequest(f"a/u{i}", "a", "sharded", tuple(e.name for e in entries[3 * i : 3 * i + 3]))
        for i in range(count)
    )
    plan, storage = allocate(entries, count=2, rank=1, units=units)
    tensors = {e.name: storage.view(e.name) for e in entries}
    address = tensors[entries[1].name].data_ptr()
    tensor = None
    try:
        demand = plan.demand()
        bound = demand.shard_bytes + demand.cold_extra_bytes
        assert plan.sharded[0].size == 16 * 1024**2
        assert resident_pages(storage) == private_bytes(storage) == 0
        for i in range(count):
            assert tensors[entries[3 * i].name].is_meta
            for e in entries[3 * i + 1 : 3 * i + 3]:
                tensor = tensors[e.name]
                tensor.fill_(91)
                assert resident_pages(storage) * mmap.PAGESIZE <= bound
                storage.note_written(e.name)
                storage.note_written(e.name)
                assert resident_pages(storage) * mmap.PAGESIZE <= bound
            if i % 128 == 0:
                assert private_bytes(storage) <= bound
        storage.seal(final_manifest(entries, tensors))
        assert private_bytes(storage) == demand.shard_bytes
        assert resident_pages(storage) * mmap.PAGESIZE == demand.shard_bytes
        for i in range(count):
            assert int(tensors[entries[3 * i + 1].name][1]) == 91
            assert tensors[entries[3 * i + 2].name].eq(91).all()
    finally:
        storage.close()
        tensors.clear()
        tensor = None
    assert not mapped(address)


def test_pending_completed_page_and_two_partial_boundaries_fit_physical_admission():
    sizes = (PAGE // 2 - 1, PAGE // 2 - 1, 1, 2, PAGE // 2 - 1, PAGE // 2 - 1, 1)
    entries = tuple(entry(f"a.u{i}.{j}", size) for i in range(3) for j, size in enumerate(sizes))
    units = tuple(
        ShardUnitRequest(f"a/u{i}", "a", "sharded", tuple(e.name for e in entries[7 * i : 7 * i + 7])) for i in range(3)
    )
    plan, storage = allocate(entries, count=2, rank=1, units=units)
    tensors = {e.name: storage.view(e.name) for e in entries}
    try:
        for i in range(3):
            for e in entries[7 * i + 4 : 7 * i + 7]:
                tensors[e.name].fill_(37)
                storage.note_written(e.name)
        tensors["a.u0.3"].fill_(37)
        storage.note_written("a.u0.3")
        for i in (1, 2):
            tensors[f"a.u{i}.3"][:1].fill_(37)
        demand = plan.demand()
        assert resident_pages(storage) * mmap.PAGESIZE == private_bytes(storage) == 6 * PAGE
        assert private_bytes(storage) <= demand.shard_bytes + demand.cold_extra_bytes
        assert demand.cold_extra_bytes == 4 * PAGE
        for i in (1, 2):
            tensors[f"a.u{i}.3"][1:].fill_(37)
            storage.note_written(f"a.u{i}.3")
        storage.seal(final_manifest(entries, tensors))
        assert private_bytes(storage) == resident_pages(storage) * mmap.PAGESIZE == 3 * PAGE
        for i in range(3):
            assert int(tensors[f"a.u{i}.3"][1]) == 37
            for e in entries[7 * i + 4 : 7 * i + 7]:
                assert tensors[e.name].eq(37).all()
    finally:
        storage.close()
        tensors.clear()


@pytest.mark.parametrize("rank", [0, 1])
def test_completed_unaligned_boundaries_stay_within_admitted_cold_bound(rank):
    entries = tuple(
        replace(entry(f"a.u{i}.{group}.{name}", size), dtype=dtype, nbytes=size * dtype.itemsize)
        for i in range(8)
        for group, dtype in (("byte", torch.uint8), ("float", torch.float32))
        for name, size in (("a", 1), ("b", 2 * PAGE // dtype.itemsize - 2), ("c", 1))
    )
    units = tuple(
        ShardUnitRequest(f"a/u{i}", "a", "sharded", tuple(e.name for e in entries if e.name.startswith(f"a.u{i}.")))
        for i in range(8)
    )
    plan, storage = allocate(entries, count=2, rank=rank, units=units)
    tensors = {}
    try:
        for e in entries:
            tensor = tensors[e.name] = storage.view(e.name)
            if not tensor.is_meta:
                tensor.fill_(17 if e.name.endswith(".b") else 31)
            storage.note_written(e.name)
        demand = plan.demand()
        assert private_bytes(storage) < demand.shard_bytes + demand.cold_extra_bytes
        assert resident_pages(storage) * mmap.PAGESIZE < demand.shard_bytes + demand.cold_extra_bytes
        storage.seal(final_manifest(entries, tensors))
        assert private_bytes(storage) == demand.shard_bytes
        assert resident_pages(storage) * mmap.PAGESIZE == demand.shard_bytes
        for planned in plan.sharded[0].units:
            for group in planned.groups:
                for extent in group.layout.tensors:
                    start = max(extent.offset, group.owned_offset - group.offset)
                    end = min(extent.offset + extent.nbytes, group.owned_offset - group.offset + group.owned_bytes)
                    if end > start:
                        tensor = tensors[extent.name]
                        first = (start - extent.offset) // tensor.element_size()
                        last = (end - extent.offset) // tensor.element_size()
                        assert tensor[first:last].eq(17 if extent.name.endswith(".b") else 31).all()
    finally:
        storage.close()


@pytest.mark.parametrize("cold", ["thin", "full_then_trim"])
def test_seal_flushes_allowed_missing_completion_and_preserves_padding(cold):
    entries = (entry("a.weight", PAGE * 5 + 3),)
    plan, storage = allocate(entries, cold=cold, count=3, rank=2)
    tensor = storage.view("a.weight")
    tensor.fill_(29)
    storage.seal(final_manifest(entries, {entries[0].name: tensor}))
    group = plan.sharded[0].units[0].groups[0]
    identity = storage.ranges(unit("a", "a.weight"))[0]
    assert identity.length == group.owned_bytes
    assert resident_pages(storage) == 3
    assert tensor[group.owned_offset :].eq(29).all()
    assert tensor[: group.owned_offset // PAGE * PAGE].eq(0).all()
    padding = ctypes.string_at(identity.address + identity.length - 1, 1)
    assert padding == b"\0"
    storage.close()


@pytest.mark.parametrize("cold", ["thin", "full_then_trim"])
def test_wholly_outside_targets_and_dtype_ranges_match_shared_flatten_order(cold):
    entries = (
        entry("a.a", 4 * PAGE),
        entry("a.b", 4 * PAGE),
        entry("a.c", 4 * PAGE),
        replace(entry("a.scale", 12), dtype=torch.float32, shape=(3,), nbytes=12),
    )
    plan, storage = allocate(entries, cold=cold, count=3, rank=1)
    tensors = {e.name: storage.view(e.name) for e in entries}
    for name, tensor in tensors.items():
        assert tensor.is_meta == (cold == "thin" and name in ("a.a", "a.c"))
        if not tensor.is_meta:
            tensor.fill_(61)
        storage.note_written(name)
    storage.seal(final_manifest(entries, tensors))
    assert private_bytes(storage) == 5 * PAGE
    ranges = storage.ranges(unit("a", *(e.name for e in reversed(entries))))
    groups = plan.sharded[0].units[0].groups
    assert [r.length for r in ranges] == [g.owned_bytes for g in groups]
    assert [r.address - r.mapping.address for r in ranges] == [g.owned_offset for g in groups]
    assert tensors["a.b"].eq(61).all()
    assert tensors["a.scale"][1].item() == 61
    if cold == "full_then_trim":
        assert tensors["a.a"].eq(0).all() and tensors["a.c"].eq(0).all()
    storage.close()


@pytest.mark.parametrize("cold", ["thin", "full_then_trim"])
def test_zero_only_component_never_reserves_and_has_no_ranges(cold):
    entries = (entry("a.empty", 0),)
    _, storage = allocate(entries, cold=cold)
    tensor = storage.view("a.empty")
    assert tensor.numel() == 0 and tensor.is_meta == (cold == "thin")
    assert not storage._maps
    storage.seal(final_manifest(entries, {"a.empty": tensor}))
    assert storage.ranges(unit("a", "a.empty")) == []
    storage.close()


@pytest.mark.parametrize("failure", ["view", "unknown", "range", "closed", "foreign_unit", "duplicate"])
def test_lifecycle_and_exact_unit_ranges(failure):
    entries = (entry("a.weight", PAGE * 4),)
    plan = shard_layout(entries)
    storage = ShardHostStorage(plan, SysApi())
    if failure == "view":
        with pytest.raises(LifecycleError):
            storage.view("a.weight")
    else:
        storage.connect_writer()
        if failure == "unknown":
            with pytest.raises(WriteError):
                storage.note_written("missing")
        elif failure == "range":
            with pytest.raises(LifecycleError):
                storage.ranges(unit("a", "a.weight"))
        else:
            tensor = storage.view("a.weight")
            storage.seal(final_manifest(entries, {"a.weight": tensor}))
            if failure == "closed":
                storage.close()
            request = unit("unknown" if failure == "foreign_unit" else "a", "a.weight")
            if failure == "duplicate":
                request.tensors = ("a.weight", "a.weight")
            with pytest.raises(LifecycleError):
                storage.ranges(request)
    storage.close()


def test_full_trim_relayout_copies_only_owned_final_span_and_rebinds_aliases():
    original = entry("a.weight", 16 * PAGE, aliases=("a.tied",), replaced_at_finalize=True)

    class PeakApi(SysApi):
        def __init__(self):
            super().__init__()
            self.identities = {}
            self.samples = []

        def reserve(self, size):
            mapping = super().reserve(size)
            address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping.buffer))
            self.identities[address] = SimpleNamespace(address=address, length=size)
            self.samples.append(private_bytes(SimpleNamespace(_identities=self.identities)))
            return mapping

        def discard(self, mapping, offset, length):
            self.samples.append(private_bytes(SimpleNamespace(_identities=self.identities)))
            super().discard(mapping, offset, length)

    api = PeakApi()
    plan = shard_layout((original,), cold="full_then_trim", count=4, rank=1)
    storage = ShardHostStorage(plan, api)
    storage.connect_writer()
    storage.view("a.weight").fill_(7)
    old_address = storage._identities["a"].address
    final_entry = replace(original, shape=(2, PAGE), stride=(1, 2), nbytes=2 * PAGE)
    tensor = torch.empty_strided(final_entry.shape, final_entry.stride, dtype=final_entry.dtype)
    tensor.as_strided((2 * PAGE,), (1,)).copy_(torch.arange(2 * PAGE, dtype=torch.uint8))
    alias = torch.nn.Parameter(tensor, requires_grad=False)
    tensors = {"a.weight": tensor, "a.tied": alias}
    storage.seal(final_manifest((final_entry,), tensors))
    ranges = storage.ranges(unit("a", "a.weight"))
    assert ranges[0].length == PAGE // 2 and ranges[0].mapping.address != old_address
    assert alias.data_ptr() == tensor.data_ptr() and alias.stride() == (1, 2)
    flat = tensor.as_strided((2 * PAGE,), (1,))
    assert resident_pages(storage) == 1
    assert torch.equal(flat[PAGE // 2 : PAGE], torch.arange(PAGE // 2, PAGE, dtype=torch.int64).to(torch.uint8))
    assert flat[: PAGE // 2].eq(0).all() and flat[PAGE:].eq(0).all()
    assert not mapped(old_address)
    assert private_bytes(storage) == PAGE
    assert max(api.samples) == 17 * PAGE
    assert max(api.samples) <= plan.demand().shard_bytes + plan.demand().cold_extra_bytes
    assert plan.sharded[0].size == 16 * PAGE
    storage.close()


@pytest.mark.parametrize("rank", [0, 1])
def test_full_trim_accepts_final_tensor_growth_within_unchanged_unit_bounds(rank):
    entries = (
        entry("a.a", PAGE, aliases=("a.tied",), replaced_at_finalize=True),
        entry("a.b", 3 * PAGE, replaced_at_finalize=True),
    )
    plan, storage = allocate(entries, cold="full_then_trim", count=2, rank=rank)
    final_entries = tuple(replace(e, shape=(2 * PAGE,), nbytes=2 * PAGE) for e in entries)
    tensors = {e.name: torch.full(e.shape, value, dtype=e.dtype) for e, value in zip(final_entries, (7, 13))}
    tensors["a.tied"] = torch.nn.Parameter(tensors["a.a"], requires_grad=False)
    try:
        for e in entries:
            storage.view(e.name).fill_(41)
        storage.seal(final_manifest(final_entries, tensors))
        ranges = storage.ranges(unit("a", "a.a", "a.b"))
        assert len(ranges) == 1 and ranges[0].length == 2 * PAGE
        assert private_bytes(storage) == plan.demand().shard_bytes == 2 * PAGE
        assert resident_pages(storage) * mmap.PAGESIZE == 2 * PAGE
        assert tensors["a.tied"].data_ptr() == tensors["a.a"].data_ptr()
        assert tensors["a.a"].eq(7 if rank == 0 else 0).all()
        assert tensors["a.b"].eq(13 if rank == 1 else 0).all()
    finally:
        storage.close()


def test_full_trim_rejects_growth_beyond_admitted_transient_before_second_reservation(mocker):
    entries = tuple(entry(f"a.{name}", PAGE, replaced_at_finalize=True) for name in "ab")
    plan, storage = allocate(entries, cold="full_then_trim", count=2, rank=0)
    assert plan.demand().transient_bytes == PAGE
    reserve = mocker.spy(storage._sysapi, "reserve")
    final_entries = (replace(entries[0], shape=(2 * PAGE,), nbytes=2 * PAGE), replace(entries[1], shape=(0,), nbytes=0))
    tensors = {e.name: torch.zeros(e.shape, dtype=e.dtype) for e in final_entries}
    try:
        with pytest.raises(FinalizeError, match="transient"):
            storage.seal(final_manifest(final_entries, tensors))
        assert storage._phase == "closed"
        reserve.assert_not_called()
    finally:
        storage.close()


@pytest.mark.parametrize("failure", ["unit_growth", "dtype_groups", "undeclared", "shape", "binding"])
def test_relayout_rejects_growth_and_invalid_metadata_before_second_reservation(failure):
    entries = (entry("a.a", 256, replaced_at_finalize=True), entry("a.b", 512, replaced_at_finalize=True))
    _, storage = allocate(entries, cold="full_then_trim", count=2, rank=0)
    replacements = list(entries)
    tensors = {e.name: storage.view(e.name) for e in entries}
    if failure == "unit_growth":
        replacements[0] = replace(entries[0], shape=(257,), nbytes=257)
    elif failure == "dtype_groups":
        replacements[1] = replace(entries[1], dtype=torch.float32, shape=(128,), nbytes=512)
    elif failure == "undeclared":
        storage._components["a"] = replace(
            storage._components["a"],
            tensors=tuple(replace(t, replaced_at_finalize=False) for t in storage._tensors.values()),
        )
        replacements[0] = replace(entries[0], shape=(128,), nbytes=128)
    elif failure == "shape":
        replacements[0] = replace(entries[0], shape=(128,), stride=(-1,), nbytes=128)
    else:
        tensors["a.a"] = tensors["a.a"].clone()
    for original, e in zip(entries, replacements):
        if failure != "shape" and (e.shape, e.dtype) != (original.shape, original.dtype):
            tensors[e.name] = torch.zeros(e.shape, dtype=e.dtype)
    with pytest.raises(FinalizeError):
        storage.seal(final_manifest(replacements, tensors))
    assert storage._phase == "closed"


def test_shard_storage_and_mapping_reject_fork_without_touching_parent_pages():
    entries = (entry("a.weight", PAGE * 4),)
    _, storage = allocate(entries)
    tensor = storage.view("a.weight")
    tensor.fill_(37)
    address = tensor.data_ptr()
    mapping = storage._maps["a"]

    def child():
        assert not mapped(address)
        with pytest.raises(LifecycleError):
            storage.view("a.weight")
        with pytest.raises(LifecycleError):
            mapping.discard(0, PAGE)
        storage.close()

    fork_check(child)
    assert tensor.eq(37).all()
    storage.close()


def test_partial_allocation_failure_releases_mapping_with_retained_exception():
    class Failing(SysApi):
        def reserve(self, size):
            if hasattr(self, "mapping"):
                raise OSError("second reservation")
            self.mapping = super().reserve(size)
            self.address = ctypes.addressof(ctypes.c_ubyte.from_buffer(self.mapping.buffer))
            return self.mapping

    api = Failing()
    plan = shard_layout((entry("a.weight", PAGE * 4), entry("b.weight", PAGE * 4)))
    with pytest.raises(AllocationError) as failure:
        ShardHostStorage(plan, api)
    assert isinstance(failure.value.__cause__, OSError)
    assert not mapped(api.address)


def test_meta_view_failure_releases_already_exported_reservation(monkeypatch):
    class Recording(SysApi):
        def reserve(self, size):
            mapping = super().reserve(size)
            self.address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping.buffer))
            return mapping

    entries = tuple(entry(f"a.{name}", PAGE) for name in "abc")
    plan = shard_layout(entries, count=3, rank=1)
    api = Recording()
    original = torch.empty_strided

    def fail_meta(*args, **kwargs):
        if kwargs.get("device") == "meta":
            raise RuntimeError("meta view allocation")
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "empty_strided", fail_meta)
    with pytest.raises(AllocationError) as failure:
        ShardHostStorage(plan, api)
    assert isinstance(failure.value.__cause__, RuntimeError)
    assert not mapped(api.address)


def test_relayout_reservation_failure_reclaims_original_without_dangling_views():
    class Failing(SysApi):
        def reserve(self, size):
            if hasattr(self, "address"):
                raise OSError("replacement reservation")
            mapping = super().reserve(size)
            self.address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping.buffer))
            return mapping

    original = entry("a.weight", PAGE * 4, replaced_at_finalize=True)
    api = Failing()
    storage = ShardHostStorage(shard_layout((original,), cold="full_then_trim"), api)
    storage.connect_writer()
    storage.view("a.weight").fill_(67)
    final = replace(original, shape=(PAGE * 2,), nbytes=PAGE * 2)
    tensor = torch.full(final.shape, 71, dtype=final.dtype)
    with pytest.raises(FinalizeError) as failure:
        storage.seal(final_manifest((final,), {final.name: tensor}))
    assert isinstance(failure.value.__cause__, OSError)
    assert not mapped(api.address) and tensor.eq(71).all()


def test_checked_discard_rejects_invalid_pages_and_propagates_syscall_failure(monkeypatch):
    mapping = HostMapping(-1, PAGE, noreserve=True)
    for offset, length in ((-PAGE, PAGE), (1, PAGE), (0, 1), (0, 2 * PAGE)):
        with pytest.raises(ValueError):
            mapping.discard(offset, length)
    mapping.close()
    entries = (entry("a.weight", PAGE * 4), entry("b.weight", PAGE * 4))
    _, storage = allocate(entries)
    monkeypatch.setattr(storage._sysapi, "discard", lambda *args: (_ for _ in ()).throw(OSError("madvise failed")))
    storage.note_written("a.weight")
    with pytest.raises(WriteError, match="reclamation"):
        storage.note_written("b.weight")
    assert storage._phase == "closed"


def test_mapping_discard_checks_kernel_errno(monkeypatch):
    from vllm_omni.diffusion.weight_management.host.sysapi import _mapping_api

    mapping = HostMapping(-1, PAGE, noreserve=True)

    def fail(*args):
        ctypes.set_errno(1)
        return -1

    with monkeypatch.context() as patch:
        patch.setattr(_mapping_api(), "madvise", fail)
        with pytest.raises(OSError) as failure:
            mapping.discard(0, PAGE)
        assert failure.value.errno == 1
    mapping.close()


def test_nohuge_advice_failure_unmaps_before_export(monkeypatch):
    """Rejected shard advice propagates errno without a mapping or descriptor leak."""
    from vllm_omni.diffusion.weight_management.host.sysapi import _mapping_api

    api = _mapping_api()
    original = api.madvise
    addresses = []

    def advise(address, size, advice):
        if advice == mmap.MADV_NOHUGEPAGE:
            addresses.append(address)
            ctypes.set_errno(1)
            return -1
        return original(address, size, advice)

    before = fd_links()
    mapping = HostMapping.__new__(HostMapping)
    monkeypatch.setattr(api, "madvise", advise)
    with pytest.raises(OSError) as failure:
        mapping.__init__(-1, PAGE, noreserve=True)
    assert failure.value.errno == 1
    assert len(addresses) == 1 and not mapped(addresses[0])
    assert mapping._buffer is None
    assert fd_links() == before
    mapping.close()


@pytest.mark.parametrize("kind", ["local", "file", "readonly_file"])
def test_nonshard_mapping_keeps_existing_advice(monkeypatch, kind):
    """Ordinary private and shared mappings retain their existing THP policy."""
    from vllm_omni.diffusion.weight_management.host.forksafe import close_fd
    from vllm_omni.diffusion.weight_management.host.sysapi import _mapping_api

    api = _mapping_api()
    original = api.madvise
    advice = []

    def advise(address, size, value):
        advice.append(value)
        return original(address, size, value)

    monkeypatch.setattr(api, "madvise", advise)
    fd = SysApi().create_memfd("nonshard-advice", PAGE) if kind != "local" else -1
    try:
        mapping = HostMapping(fd, PAGE, read_only=kind == "readonly_file")
        mapping.close()
        assert advice == [mmap.MADV_DONTFORK]
    finally:
        if fd >= 0:
            close_fd(fd)


def test_zero_size_reservation_fails_without_advice_or_export(monkeypatch):
    """A zero-length mmap still fails before any advice or buffer export."""
    from vllm_omni.diffusion.weight_management.host.sysapi import _mapping_api

    monkeypatch.setattr(_mapping_api(), "madvise", lambda *args: pytest.fail("zero mapping reached advice"))
    mapping = HostMapping.__new__(HostMapping)
    with pytest.raises(OSError):
        mapping.__init__(-1, 0, noreserve=True)
    assert mapping._buffer is None
    mapping.close()
