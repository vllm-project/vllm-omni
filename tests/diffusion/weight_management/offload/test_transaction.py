# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resident transaction admission, validation, ownership and local lifecycle."""

import weakref
from dataclasses import replace

import pytest
import torch

from tests.diffusion.weight_management.fakes import run_startup
from tests.diffusion.weight_management.offload.conftest import (
    RuntimeFactory,
    commit,
    manifest_for,
    prepare,
    registered_catalog,
    topology,
)
from vllm_omni.diffusion.weight_management.components import OverlaySlotDecl
from vllm_omni.diffusion.weight_management.errors import (
    CommitError,
    DeviceCapacityError,
    LifecycleError,
    PrepareError,
    RuntimeFault,
)
from vllm_omni.diffusion.weight_management.offload import transaction

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_binding_required_and_target_lifecycle(resident):
    r = resident
    with pytest.raises(LifecycleError):
        r.offloader.prepare_materialization(r.model, r.plan, r.storage)
    tx = prepare(r)
    name = next(iter(r.catalog.entries.values())).tensors[0].name
    assert tx.target(name) is None
    with pytest.raises(LifecycleError):
        tx.target("missing")
    tx.abort()
    tx.abort()
    assert r.storage.close_count == 1
    with pytest.raises(LifecycleError):
        tx.target(name)
    with pytest.raises(LifecycleError):
        tx.commit(manifest_for(r.model, r.catalog))


def test_admission_precedes_allocations_and_equality_fits(resident, monkeypatch):
    r = resident
    required = r.plan.device_demand.resident_bytes + 32
    r.platform.get_free_memory = lambda device: r.events.append("free") or required - 1
    with pytest.raises(DeviceCapacityError) as error:
        prepare(r)
    assert r.events == ["empty", "free"] and not r.ctx.memory_pools.events
    assert r.storage.close_count == 0
    assert f"total={required}" in str(error.value)
    assert "policy" in error.value.fix
    r.platform.get_free_memory = lambda device: required
    tx = r.offloader.prepare_materialization(r.model, r.plan, r.storage)
    assert r.ctx.memory_pools.events == ["weights:enter", "weights:exit"]
    tx.abort()


def test_telemetry_failure_preserves_caller_storage(resident):
    def fail(device):
        raise ValueError("telemetry")

    resident.platform.get_free_memory = fail
    with pytest.raises(PrepareError) as error:
        prepare(resident)
    assert isinstance(error.value.__cause__, ValueError)
    assert resident.storage.close_count == 0


def test_zeroed_overlay_slots_bind_once_and_survive_runtime_close(resident):
    r = resident
    r.catalog = registered_catalog(
        r.model, r.catalog.entries, ("body",), overlay_slots=(OverlaySlotDecl("slot", "body.0", (2, 3), torch.float32),)
    )
    r.plan = r.offloader.plan(r.catalog, topology(), None)
    runtime = commit(r)
    slot = r.catalog.bound_overlay_slots["slot"]
    assert torch.count_nonzero(slot) == 0 and slot.device == r.ctx.device
    assert r.catalog.entries["body"].fully_resident is True
    from vllm_omni.diffusion.weight_management.observability import memory_report

    assert memory_report().device_slot_bytes["overlay"] == 24
    runtime.close()
    assert all(value == 0 for value in memory_report().device_slot_bytes.values())
    runtime.close()
    assert r.storage.close_count == 1 and r.catalog.bound_overlay_slots["slot"] is slot


@pytest.mark.parametrize("fail_at, error_type", [(0, MemoryError), (1, ValueError)])
def test_slot_allocation_failure_drops_partial_allocations(resident, monkeypatch, fail_at, error_type):
    r = resident
    slots = tuple(OverlaySlotDecl(f"slot{i}", "body.0", (2, 3), torch.float32) for i in range(2))
    r.catalog = registered_catalog(r.model, r.catalog.entries, ("body",), overlay_slots=slots)
    r.plan = r.offloader.plan(r.catalog, topology(), None)
    original = torch.zeros
    refs: list[weakref.ReferenceType[torch.Tensor]] = []

    def allocate(*args, **kwargs):
        if len(refs) == fail_at:
            raise error_type("slot allocation failed")
        value = original(*args, **kwargs)
        refs.append(weakref.ref(value))
        return value

    monkeypatch.setattr(torch, "zeros", allocate)
    with pytest.raises(PrepareError) as error:
        prepare(r)
    assert isinstance(error.value.__cause__, error_type)
    assert "slot allocation" in str(error.value.__cause__)
    assert len(refs) == fail_at and all(ref() is None for ref in refs)
    assert r.storage.close_count == 0


def test_unsourced_alias_copy_is_allocated_once_inside_weights_even_on_same_device(resident, monkeypatch):
    r = resident
    original = r.model.body[1].scratch
    r.model.body[0].register_buffer("also_scratch", original, persistent=False)
    r.model.body[0].register_buffer("sourced", torch.ones(3), persistent=False)
    from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog

    r.catalog = build_catalog(r.model, sources={"body.0.sourced": "source"})
    r.plan = r.offloader.plan(r.catalog, topology(), None)
    source = r.model.body[0].sourced
    original_to = torch.Tensor.to
    calls = []
    original_id = id(original)

    def copy(tensor, *args, **kwargs):
        assert id(tensor) == original_id
        assert r.ctx.memory_pools.events[-1] == "weights:enter"
        calls.append(kwargs)
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", copy)
    tx = prepare(r)
    copied = r.model.body[1].scratch
    assert len(calls) == 1 and calls[0]["copy"] is True
    assert copied is not original and copied is r.model.body[0].also_scratch
    assert copied.data_ptr() != original.data_ptr() and torch.equal(copied, original)
    assert r.model.body[0].sourced is source
    assert "scratch" in r.model.body[1]._non_persistent_buffers_set
    old_ref = weakref.ref(original)
    del original
    assert old_ref() is None
    tx.abort()


def test_partial_buffer_copy_failure_restores_all_original_alias_bindings(resident, monkeypatch):
    r = resident
    first = r.model.body[1].scratch
    second = torch.ones(3)
    r.model.body[0].register_buffer("alias", first, persistent=False)
    r.model.body[1].register_buffer("second", second, persistent=False)
    original_to = torch.Tensor.to
    refs: list[weakref.ReferenceType[torch.Tensor]] = []

    def copy(tensor, *args, **kwargs):
        if tensor is second:
            raise ValueError("copy failure")
        value = original_to(tensor, *args, **kwargs)
        refs.append(weakref.ref(value))
        return value

    monkeypatch.setattr(torch.Tensor, "to", copy)
    with pytest.raises(PrepareError) as error:
        prepare(r)
    assert isinstance(error.value.__cause__, ValueError)
    assert r.model.body[0].alias is first and r.model.body[1].scratch is first
    assert r.model.body[1].second is second and r.storage.close_count == 0
    assert refs[0]() is None


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "extra",
        "duplicate",
        "component",
        "aliases",
        "residency",
        "storage_key",
        "shape",
        "dtype",
        "stride",
        "live",
        "meta",
    ],
)
def test_manifest_rejection_publishes_nothing(resident, change):
    r = resident
    tx = prepare(r)
    manifest = manifest_for(r.model, r.catalog)
    first, *rest = manifest.entries
    values = {
        "component": "wrong",
        "aliases": ("wrong",),
        "residency": "host",
        "storage_key": first.name,
        "shape": (7,),
        "dtype": torch.float16,
        "stride": (99, 1),
    }
    if change in values:
        manifest = replace(manifest, entries=(replace(first, **{change: values[change]}), *rest))
    elif change == "missing":
        manifest = replace(manifest, entries=tuple(rest))
    elif change == "extra":
        manifest = replace(manifest, entries=(*manifest.entries, replace(first, name="extra")))
    elif change == "duplicate":
        manifest = replace(manifest, entries=(*manifest.entries, first))
    else:
        manifest.bindings[first.name] = () if change == "live" else (torch.empty(first.shape, device="meta"),)
    with pytest.raises(CommitError):
        tx.commit(manifest)
    assert r.catalog.entries["body"].fully_resident is None and not r.catalog.bound_overlay_slots
    assert all("_apply" not in module.__dict__ for module in r.model.modules())
    with pytest.raises(LifecycleError):
        tx.target(first.name)
    with pytest.raises(LifecycleError):
        tx.commit(manifest)
    tx.abort()
    assert r.storage.close_count == 1


def test_declared_replacement_validates_live_final_layout(resident):
    r = resident
    entry = r.catalog.entries["body"]
    name = entry.tensors[0].name
    r.catalog = registered_catalog(r.model, {"body": replace(entry, finalize_replaced=(name,))}, ("body",))
    r.plan = r.offloader.plan(r.catalog, topology(), None)
    tx = prepare(r)
    r.model.body[0].weight = torch.nn.Parameter(torch.ones(4, 3))
    manifest = manifest_for(r.model, r.catalog)
    manifest = replace(
        manifest,
        entries=tuple(
            replace(item, shape=(4, 3), stride=(3, 1)) if item.name == name else item for item in manifest.entries
        ),
    )
    runtime = tx.commit(manifest)
    tx.abort()
    assert r.storage.close_count == 0
    runtime.close()


def test_guard_failure_stays_owned_until_abort(resident, monkeypatch):
    r = resident
    tx = prepare(r)
    original = transaction.install_guard
    installed: list[torch.nn.Module] = []

    def fail(module, *args):
        if installed:
            raise ValueError("guard failed")
        result = original(module, *args)
        installed.append(module)
        return result

    monkeypatch.setattr(transaction, "install_guard", fail)
    with pytest.raises(CommitError) as error:
        tx.commit(manifest_for(r.model, r.catalog))
    assert isinstance(error.value.__cause__, ValueError)
    assert "_apply" in installed[0].__dict__ and r.storage.close_count == 0
    tx.abort()
    assert all("_apply" not in module.__dict__ for module in r.model.modules())
    assert r.storage.close_count == 1


def test_local_runtime_sleep_and_close(resident, monkeypatch):
    r = resident
    runtime = commit(r)
    for name in ("barrier", "all_gather", "all_reduce", "destroy_process_group"):
        monkeypatch.setattr(torch.distributed, name, lambda *a, **k: pytest.fail("runtime collective"))
    with runtime.grad_mode():
        assert torch.is_inference_mode_enabled()
    with runtime.execution():
        with pytest.raises(RuntimeFault):
            runtime.after_wake()
    runtime.before_sleep()
    with pytest.raises(RuntimeFault):
        with runtime.execution():
            pass
    with pytest.raises(RuntimeFault):
        runtime.before_sleep()
    runtime.after_wake()
    with pytest.raises(RuntimeFault):
        runtime.after_wake()
    with runtime.execution():
        pass
    runtime.before_sleep()
    runtime.close()
    runtime.close()
    assert r.storage.close_count == 1
    for action in (runtime.before_sleep, runtime.after_wake):
        with pytest.raises(RuntimeFault):
            action()
    with pytest.raises(RuntimeFault):
        with runtime.execution():
            pass


def test_all_admission_terms_are_counted_before_allocating(resident):
    r = resident
    demand = replace(
        r.plan.device_demand,
        overlay_bytes=11,
        ring_bytes=13,
        shard_slot_bytes=17,
        write_transient_bytes=19,
        service_use_bytes=23,
    )
    r.plan = replace(r.plan, device_demand=demand)
    total = demand.resident_bytes + 11 + 13 + 17 + 23 + 32
    r.platform.get_free_memory = lambda device: total - 1
    with pytest.raises(DeviceCapacityError, match=f"total={total}"):
        prepare(r)
    assert not r.ctx.memory_pools.events
    r.platform.get_free_memory = lambda device: total
    r.offloader.prepare_materialization(r.model, r.plan, r.storage).abort()


def test_last_invalid_manifest_entry_prevents_slot_publication(resident):
    r = resident
    r.catalog = registered_catalog(
        r.model, r.catalog.entries, ("body",), overlay_slots=(OverlaySlotDecl("slot", "body.0", (1,), torch.float32),)
    )
    r.plan = r.offloader.plan(r.catalog, topology(), None)
    tx = prepare(r)
    manifest = manifest_for(r.model, r.catalog)
    manifest = replace(manifest, entries=(*manifest.entries[:-1], replace(manifest.entries[-1], residency="host")))
    with pytest.raises(CommitError):
        tx.commit(manifest)
    assert not r.catalog.bound_overlay_slots and r.catalog.entries["body"].fully_resident is None
    tx.abort()


def test_live_layout_alias_and_missing_lookup_validation(resident):
    r = resident
    r.model.body[1].weight = r.model.body[0].weight
    from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog

    r.catalog = build_catalog(r.model)
    r.plan = r.offloader.plan(r.catalog, topology(), None)
    tx = prepare(r)
    manifest = manifest_for(r.model, r.catalog)
    declaration = next(t for t in r.catalog.entries["body"].tensors if t.aliases)
    assert tx.target(declaration.aliases[0]) is None
    manifest.bindings[declaration.aliases[0]] = (torch.empty(declaration.shape),)
    with pytest.raises(CommitError, match="alias storage"):
        tx.commit(manifest)
    assert r.catalog.entries["body"].fully_resident is None
    tx.abort()


def test_sleep_cache_failure_keeps_runtime_awake_and_close_aggregates(resident, monkeypatch):
    r = resident
    from vllm_omni.diffusion.weight_management.offload import runtime as runtime_module

    def close_storage():
        assert all("_apply" not in module.__dict__ for module in r.model.body.modules())
        r.storage.close_count += 1
        raise ValueError("storage cleanup")

    r.storage.close = close_storage
    runtime = commit(r)

    def fail_cache():
        raise ValueError("cache empty")

    monkeypatch.setattr(
        runtime_module, "current_omni_platform", type("Platform", (), {"empty_cache": staticmethod(fail_cache)})
    )
    with pytest.raises(ValueError, match="cache empty"):
        runtime.before_sleep()
    with runtime.execution():
        pass
    with pytest.raises(LifecycleError) as error:
        runtime.close()
    assert isinstance(error.value.__cause__, ValueError)
    runtime.close()
    assert r.storage.close_count == 1


def test_real_offloader_startup_handoff(resident_inputs):
    r = resident_inputs
    factory = RuntimeFactory(r)
    handle = run_startup(r.ctx, factory=factory)
    try:
        assert r.catalog.entries["body"].fully_resident is True
        assert factory.hwm.storage is not None
        assert factory.loader.close_count == 1 and factory.hwm.storage.close_count == 0
        assert all(torch.all(param == 2) for param in r.model.parameters())
        with handle.runtime.execution(), handle.runtime.grad_mode():
            assert torch.is_inference_mode_enabled()
    finally:
        handle.close()
    assert factory.hwm.storage is not None and factory.hwm.storage.close_count == 1
    assert factory.loader.close_count == 1
    assert all("_apply" not in module.__dict__ for module in r.model.body.modules())
