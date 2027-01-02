# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import mmap
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.weight_management.offload.test_module_transaction import write_and_seal
from vllm_omni.diffusion.weight_management.host.local_storage import Mapping, MemoryRange
from vllm_omni.diffusion.weight_management.host.sysapi import HostMapping
from vllm_omni.diffusion.weight_management.offload import transaction, transfer
from vllm_omni.diffusion.weight_management.offload.plan import storage_span

pytest_plugins = ["tests.diffusion.weight_management.offload.test_module_transaction"]

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
PAGE = mmap.PAGESIZE


@pytest.fixture
def registration_case(module_tx, monkeypatch):
    case = module_tx
    case.plan = replace(case.plan, pin_cpu_memory=True)
    case.plan.bind_groups({})
    storage = case.storage
    storage.mapping = HostMapping(-1, PAGE * 16)
    base = torch.frombuffer(storage.mapping.buffer, dtype=torch.uint8)
    storage.identity = Mapping("test", base.data_ptr(), base.numel())
    storage.by_unit = {}
    for index, unit in enumerate(case.plan.units.values()):
        spans = []
        for number, name in enumerate(unit.tensors):
            decl = case.plan._tensors[name]
            size = storage_span(decl.shape, decl.dtype, decl.stride)
            offset = index * PAGE * 4 + number * 256 + 128
            storage.views[name] = (
                base[offset : offset + size].view(decl.dtype).as_strided(decl.shape, decl.stride).detach()
            )
            spans.append(MemoryRange(base.data_ptr() + offset, size, storage.identity))
        storage.by_unit[unit.unit_id] = spans

    def ranges(unit):
        assert storage.sealed
        return storage.by_unit[unit.unit_id]

    storage.ranges = ranges
    close = storage.close

    def close_mapping():
        close()
        storage.mapping.close()

    storage.close = close_mapping
    calls: list[tuple[object, ...]] = []
    stages = []
    allocate = torch.empty

    def empty(*args, **kwargs):
        pinned = kwargs.pop("pin_memory", False)
        if kwargs.get("dtype") == torch.uint8 and args == (16,):
            stages.append(pinned)
        return allocate(*args, **kwargs)

    def support():
        calls.append(("support",))
        return True, True

    def pinned(address):
        calls.append(("pinned", address))
        return True

    platform = SimpleNamespace(
        empty_cache=lambda: None,
        get_free_memory=lambda device: 100_000,
        host_registration_support=support,
        register_host_range=lambda address, length, **kw: calls.append(("register", address, length, kw["read_only"])),
        unregister_host_range=lambda address: calls.append(("unregister", address)),
        host_range_is_pinned=pinned,
        record_device_event=lambda: None,
        synchronize=lambda: None,
    )
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(transaction, "current_omni_platform", platform)
    monkeypatch.setattr(transfer, "current_omni_platform", platform)
    case.platform, case.calls, case.stages = platform, calls, stages
    return case


def test_registered_units_copy_final_mapped_spans_without_staging(registration_case, monkeypatch):
    case = registration_case
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    assert case.calls == [("support",)] and case.stages == []
    manifest, expected = write_and_seal(case, tx)
    runtime = tx.commit(manifest)
    copied = []
    original = torch.Tensor.copy_

    def copy(target, source, non_blocking=False):
        copied.append((source.data_ptr(), target.numel(), non_blocking))
        return original(target, source, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    runtime._transfer.load("text/module")
    assert torch.equal(case.model.text.weight, expected["text.weight"])
    assert torch.equal(case.model.text.layout, expected["text.layout"])
    assert case.model.text.layout.stride() == expected["text.layout"].stride()
    assert case.model.text.weight is case.model.text.tie
    assert copied and all(nonblocking for _, _, nonblocking in copied)
    assert all(
        case.storage.identity.address <= address < case.storage.identity.address + PAGE * 16 for address, _, _ in copied
    )
    assert case.stages == []
    assert len([call for call in case.calls if call[0] == "register"]) == 2
    runtime.close()
    runtime.close()
    tx.abort()
    assert len([call for call in case.calls if call[0] == "unregister"]) == 2
    assert case.storage.close_count == 1


def relocate(case, name, offset):
    decl = case.plan._tensors[name]
    size = storage_span(decl.shape, decl.dtype, decl.stride)
    base = torch.frombuffer(case.storage.mapping.buffer, dtype=torch.uint8)
    case.storage.views[name] = (
        base[offset : offset + size].view(decl.dtype).as_strided(decl.shape, decl.stride).detach()
    )
    unit_id = case.plan.placement(name).unit_id
    case.storage.by_unit[unit_id] = [
        MemoryRange(
            case.storage.views[key].data_ptr(),
            storage_span(case.plan._tensors[key].shape, case.plan._tensors[key].dtype, case.plan._tensors[key].stride),
            case.storage.identity,
        )
        for key in case.plan.units[unit_id].tensors
    ]


def commit_case(case):
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, expected = write_and_seal(case, tx)
    return tx, tx.commit(manifest), expected


@pytest.mark.parametrize("pin", [False, True])
def test_disabled_or_unsupported_registration_stages_whole_units(registration_case, pin, caplog):
    case = registration_case
    case.plan = replace(case.plan, pin_cpu_memory=pin)
    case.plan.bind_groups({})

    def support():
        case.calls.append(("support",))
        return False, False

    case.platform.host_registration_support = support
    caplog.set_level("INFO")
    tx, runtime, expected = commit_case(case)
    assert case.stages == [pin, pin]
    assert case.calls == ([("support",)] if pin else [])
    runtime._transfer.load("text/module")
    assert torch.equal(case.model.text.weight, expected["text.weight"])
    assert "reason=unsupported" in caplog.text if pin else "reason=pin_disabled" in caplog.text
    runtime.close()
    tx.abort()


def test_unique_merged_byte_limit_and_shared_page_membership(registration_case, caplog):
    case = registration_case
    relocate(case, "dit.weight", 1024)
    case.plan = replace(case.plan, registration_limit_bytes=PAGE)
    case.plan.bind_groups({})
    caplog.set_level("INFO")
    _, runtime, _ = commit_case(case)
    assert runtime._transfer._registered_units == frozenset(case.plan.units)
    assert [call[2] for call in case.calls if call[0] == "register"] == [PAGE]
    assert f"registered_bytes={PAGE}" in caplog.text
    from vllm_omni.diffusion.weight_management.observability import memory_report

    assert memory_report().registered_bytes == PAGE
    runtime.close()


def test_limit_rejection_does_not_exclude_later_smaller_unit(registration_case, caplog):
    case = registration_case
    relocate(case, "text.layout", PAGE * 2 + 128)
    case.plan = replace(case.plan, registration_order=("text/module", "dit/module"), registration_limit_bytes=PAGE)
    case.plan.bind_groups({})
    caplog.set_level("INFO")
    _, runtime, expected = commit_case(case)
    assert runtime._transfer._registered_units == frozenset({"dit/module"})
    assert "unit=text/module path=staging reason=limit" in caplog.text
    assert [call[2] for call in case.calls if call[0] == "register"] == [PAGE]
    for unit_id in case.plan.units:
        runtime._transfer.load(unit_id)
    assert torch.equal(case.model.text.layout, expected["text.layout"])
    assert torch.equal(case.model.dit.weight, expected["dit.weight"])
    runtime.close()


def test_read_only_capability_stages_only_affected_units_without_attempt(registration_case, caplog):
    case = registration_case
    case.storage.by_unit["text/module"] = [
        replace(span, read_only=True) for span in case.storage.by_unit["text/module"]
    ]
    case.storage.by_unit["dit/module"] = [
        replace(span, mapping=replace(span.mapping, mapping_id="other")) for span in case.storage.by_unit["dit/module"]
    ]
    case.platform.host_registration_support = lambda: (True, False)
    caplog.set_level("INFO")
    _, runtime, _ = commit_case(case)
    assert runtime._transfer._registered_units == frozenset({"dit/module"})
    assert all(not call[3] for call in case.calls if call[0] == "register")
    assert "unit=text/module path=staging reason=unsupported" in caplog.text
    runtime.close()


@pytest.mark.parametrize("failure", ["register", "first", "last", "verify_error"])
def test_late_failure_stages_all_touching_units_and_allocates_late(registration_case, failure, caplog):
    from vllm_omni.platforms.interface import HostRegistrationFailure

    case = registration_case
    relocate(case, "dit.weight", 1024)
    address = case.storage.identity.address
    original = case.platform.register_host_range

    def register(*args, **kwargs):
        original(*args, **kwargs)
        if failure == "register":
            raise HostRegistrationFailure("injected registration failure")

    def pinned(value):
        case.calls.append(("pinned", value))
        if failure == "verify_error":
            raise HostRegistrationFailure("injected verification failure")
        return value != address if failure == "first" else value != address + PAGE - 1

    case.platform.register_host_range = register
    case.platform.host_range_is_pinned = pinned
    caplog.set_level("INFO")
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    assert case.stages == []
    manifest, expected = write_and_seal(case, tx)
    runtime = tx.commit(manifest)
    assert not runtime._transfer._registered_units
    assert case.stages == [True, True]
    assert len([call for call in case.calls if call[0] == "unregister"]) == (failure != "register")
    for unit_id in case.plan.units:
        runtime._transfer.load(unit_id)
    assert torch.equal(case.model.text.layout, expected["text.layout"])
    assert "path=staging reason=failed" in caplog.text and "registered_bytes=0" in caplog.text
    runtime.close()
    tx.abort()
    assert len([call for call in case.calls if call[0] == "unregister"]) == (failure != "register")


@pytest.mark.parametrize("shared", [False, True])
def test_failed_unit_releases_orphan_intervals_but_keeps_shared_success(registration_case, shared):
    from vllm_omni.platforms.interface import HostRegistrationFailure

    case = registration_case
    if shared:
        relocate(case, "dit.weight", 1024)
    failed_page = 3 if shared else 2
    relocate(case, "text.layout", PAGE * failed_page + 128)
    first = case.storage.identity.address
    original = case.platform.register_host_range

    def register(address, *args, **kwargs):
        original(address, *args, **kwargs)
        if address == first + PAGE * failed_page:
            raise HostRegistrationFailure("second text interval failed")

    case.platform.register_host_range = register
    _, runtime, _ = commit_case(case)
    assert runtime._transfer._registered_units == frozenset({"dit/module"})
    assert len([call for call in case.calls if call[0] == "unregister"]) == (0 if shared else 1)
    runtime.close()
    assert len([call for call in case.calls if call[0] == "unregister"]) == (1 if shared else 2)


def test_rollback_failure_remains_owned_for_abort(registration_case):
    from vllm_omni.diffusion.weight_management.errors import CommitError
    from vllm_omni.platforms.interface import HostRegistrationFailure

    case = registration_case
    case.platform.host_range_is_pinned = lambda address: False
    original = case.platform.unregister_host_range

    def unregister(address):
        original(address)
        if len([call for call in case.calls if call[0] == "unregister"]) == 1:
            raise HostRegistrationFailure("injected rollback failure")

    case.platform.unregister_host_range = unregister
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)
    with pytest.raises(CommitError):
        tx.commit(manifest)
    assert case.storage.close_count == 0
    tx.abort()
    tx.abort()
    assert len([call for call in case.calls if call[0] == "unregister"]) == 2
    assert case.storage.close_count == 1


@pytest.mark.parametrize("corruption", ["outside", "inconsistent", "source"])
def test_corrupt_final_ranges_fail_without_registration(registration_case, corruption):
    from vllm_omni.diffusion.weight_management.errors import CommitError

    case = registration_case
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)
    ranges = case.storage.by_unit["text/module"]
    if corruption == "outside":
        ranges[0] = replace(ranges[0], address=case.storage.identity.address - 1)
    elif corruption == "inconsistent":
        ranges[0] = replace(ranges[0], mapping=replace(ranges[0].mapping, length=PAGE * 15))
    else:
        for tensor in manifest.live("text.weight"):
            tensor.data = tensor.detach().clone()
    with pytest.raises(CommitError):
        tx.commit(manifest)
    assert not any(call[0] == "register" for call in case.calls)
    tx.abort()


def test_adjacent_host_and_device_spans_coalesce_into_one_direct_copy(registration_case, monkeypatch):
    case = registration_case
    relocate(case, "text.layout", 128)
    relocate(case, "text.weight", 160)
    _, runtime, expected = commit_case(case)
    copies = []
    original = torch.Tensor.copy_

    def copy(target, source, non_blocking=False):
        copies.append((target.numel(), non_blocking))
        return original(target, source, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    runtime._transfer.load("text/module")
    assert copies == [(56, True)]
    assert torch.equal(case.model.text.weight, expected["text.weight"])
    assert torch.equal(case.model.text.layout, expected["text.layout"])
    runtime.close()


def test_capability_error_falls_back_without_register_calls(registration_case):
    from vllm_omni.platforms.interface import HostRegistrationFailure

    case = registration_case

    def support():
        case.calls.append(("support",))
        raise HostRegistrationFailure("capability query failed")

    case.platform.host_registration_support = support
    _, runtime, _ = commit_case(case)
    assert case.calls == [("support",)] and case.stages == [True, True]
    runtime.close()


def test_zero_units_skip_capability_query_even_when_pinning_enabled(resident, monkeypatch):
    from tests.diffusion.weight_management.offload.conftest import manifest_for

    resident.plan = replace(resident.plan, pin_cpu_memory=True)
    resident.plan.bind_groups({})
    resident.platform.host_registration_support = lambda: pytest.fail("zero Units must not query capabilities")
    tx = resident.offloader.prepare_materialization(resident.model, resident.plan, resident.storage)
    runtime = tx.commit(manifest_for(resident.model, resident.catalog))
    runtime.close()


def test_late_staging_allocation_failure_aborts_owned_registration(registration_case, monkeypatch):
    from vllm_omni.diffusion.weight_management.errors import CommitError

    case = registration_case
    first = case.storage.identity.address
    case.platform.host_range_is_pinned = lambda address: not (first <= address < first + PAGE)
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)
    allocate = torch.empty

    def empty(*args, **kwargs):
        if kwargs.get("dtype") == torch.uint8 and args == (16,):
            raise MemoryError("late staging allocation failed")
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    with pytest.raises(CommitError):
        tx.commit(manifest)
    tx.abort()
    assert case.storage.close_count == 1
    assert len([call for call in case.calls if call[0] == "register"]) == 2
    assert len([call for call in case.calls if call[0] == "unregister"]) == 2


def test_failed_direct_copy_drops_temporary_host_views_with_exception_retained(registration_case, monkeypatch):
    from vllm_omni.diffusion.weight_management.errors import RuntimeFault

    case = registration_case
    _, runtime, _ = commit_case(case)

    def copy(target, source, non_blocking=False):
        del target, source
        raise ValueError("injected direct copy failure")

    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    with pytest.raises(RuntimeFault) as caught:
        runtime._transfer.load("text/module")
    assert isinstance(caught.value.__cause__, ValueError)
    runtime.close()
    assert case.storage.close_count == 1


def test_alignment_clamps_last_interval_to_final_mapping_bound(registration_case):
    case = registration_case
    spans = [span for ranges in case.storage.by_unit.values() for span in ranges]
    end = max(span.address + span.length for span in spans)
    identity = replace(case.storage.identity, length=end - case.storage.identity.address)
    for unit_id, ranges in case.storage.by_unit.items():
        case.storage.by_unit[unit_id] = [replace(span, mapping=identity) for span in ranges]
    _, runtime, _ = commit_case(case)
    registrations = [call for call in case.calls if call[0] == "register"]
    assert all(address + length <= end for _, address, length, _ in registrations)
    assert max(address + length for _, address, length, _ in registrations) == end
    for _, address, length, _ in registrations:
        assert ("pinned", address) in case.calls
        assert ("pinned", address + length - 1) in case.calls
    runtime.close()


def test_adjacent_distinct_mapping_intervals_are_registered_separately(registration_case):
    case = registration_case
    relocate(case, "dit.weight", PAGE + 128)
    for index, unit_id in enumerate(("text/module", "dit/module")):
        identity = replace(
            case.storage.identity, mapping_id=unit_id, address=case.storage.identity.address + index * PAGE, length=PAGE
        )
        case.storage.by_unit[unit_id] = [replace(span, mapping=identity) for span in case.storage.by_unit[unit_id]]
    _, runtime, _ = commit_case(case)
    assert [call[2] for call in case.calls if call[0] == "register"] == [PAGE, PAGE]
    runtime.close()


@pytest.mark.parametrize("fail", [False, True])
def test_checkpoint_reads_overlap_registration_and_finish_before_release(registration_case, monkeypatch, fail):
    from threading import Barrier, get_ident

    from vllm_omni.diffusion.weight_management.errors import CommitError
    from vllm_omni.diffusion.weight_management.offload import registration

    case = registration_case
    start = case.storage.identity.address
    overlap = Barrier(2, timeout=10)
    caller = get_ident()
    warmed: set[tuple[int, int]] = set()
    registered: list[int] = []
    released: list[int] = []
    monkeypatch.setattr(registration, "_PREFETCH_BYTES", PAGE)

    def prefault(address, length):
        assert get_ident() != caller
        if address == start + PAGE:
            overlap.wait()
            if fail:
                raise OSError("read failed")
        warmed.add((address, length))

    def register(address, length, *, read_only):
        assert get_ident() == caller
        assert read_only and (address, length) in warmed
        if address == start:
            overlap.wait()
        registered.append(address)

    weight = case.storage.views["text.weight"]
    case.storage.views["text.weight"] = weight.as_strided(
        weight.shape, weight.stride(), PAGE // weight.element_size() - 1
    )
    del weight
    mapping = replace(case.storage.identity, kind="checkpoint", prefault=prefault)
    for key in case.storage.by_unit:
        case.storage.by_unit[key] = [MemoryRange(start, 5 * PAGE, mapping, True)]
    case.platform.register_host_range = register
    case.platform.unregister_host_range = released.append
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, expected = write_and_seal(case, tx)
    try:
        if fail:
            with pytest.raises(CommitError) as error:
                tx.commit(manifest)
            assert isinstance(error.value.__cause__, OSError)
            assert registered == [start]
        else:
            runtime = tx.commit(manifest)
            try:
                for raw, _ in runtime._transfer.record("text/module").spans:
                    assert raw.data_ptr() % PAGE + raw.numel() <= PAGE
                del raw
                runtime._transfer.load("text/module")
                assert torch.equal(case.model.text.weight, expected["text.weight"])
            finally:
                runtime.close()
            assert registered == list(range(start, start + 5 * PAGE, PAGE))
            assert warmed == {(address, PAGE) for address in registered}
    finally:
        tx.abort()
    assert released == registered[::-1]
