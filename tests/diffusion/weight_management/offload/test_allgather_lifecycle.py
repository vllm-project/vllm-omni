# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ctypes
import gc
import subprocess
import sys
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.weight_management.offload import test_fixed_transaction as fixed
from tests.diffusion.weight_management.offload.test_ring_allgather_multiproc import Event, Stream
from vllm_omni.diffusion.weight_management import startup
from vllm_omni.diffusion.weight_management.errors import RuntimeFault
from vllm_omni.diffusion.weight_management.offload import ring, runtime, transport
from vllm_omni.diffusion.weight_management.offload.plan import Transport

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
pytest_plugins = ["tests.diffusion.weight_management.offload.test_fixed_transaction"]


def release_test_quarantine():
    """Balance deliberate production leaks only after CPU test owners are safe."""
    groups, startup._device_quarantine = startup._device_quarantine, []
    decref = ctypes.PYFUNCTYPE(None, ctypes.py_object)(("Py_DecRef", ctypes.pythonapi))
    for owners in groups:
        decref(owners)


@pytest.fixture
def allgather_case(shard_case, monkeypatch):
    case = shard_case
    monkeypatch.setattr(startup, "_runtime_failure", None)
    monkeypatch.setattr(startup, "_device_quarantine", [])
    compute = Stream()
    case.platform.Stream = Stream
    case.platform.Event = Event
    case.platform.current_stream = lambda: compute
    case.platform.stream = lambda stream: nullcontext()
    case.platform.is_graph_capturing = lambda: False
    for module in (ring, runtime, transport):
        monkeypatch.setattr(module, "current_omni_platform", case.platform, raising=False)
    calls = []

    def gather(destination, source, *, group):
        calls.append((destination, source, group))
        case.transfer.assembly_stream.actions.append(("gather", source.dtype))
        if source.dtype == torch.int64:
            destination.fill_(source.item())
        else:
            destination.zero_()

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    case.runtime = tx.commit(fixed.seal_shards(case, tx))
    case.transfer = case.runtime._transfer
    case.calls = calls
    yield case
    case.runtime.close()
    release_test_quarantine()


def enter(case, index=0):
    key = tuple(case.plan.units)[index]
    case.runtime.enter_unit(key, case.plan.units[key].roots[0])
    case.runtime.exit_unit(key)


def test_order_precedes_uint8_payload_and_ready_is_on_assembly(allgather_case):
    case = allgather_case
    resource = case.transfer.ring(Transport.ALLGATHER)
    with case.runtime.execution():
        for index in (0, 2, 1):
            enter(case, index)
    assert case.calls and case.calls[0][1].dtype == torch.int64
    assert all(source.dtype in (torch.uint8, torch.int64) for _, source, _ in case.calls)
    assert all(group is case.plan.group("dit") for _, _, group in case.calls)
    assert all(event.actions[-1] == ("record", case.transfer.assembly_stream) for event in resource.ready)
    assert case.transfer.assembly_stream.actions[:3] == [
        ("gather", torch.int64),
        ("wait", case.transfer.shard_slots[0].h2d),
        ("gather", torch.uint8),
    ]
    assert any(("synchronize",) in slot.assembled.actions for slot in case.transfer.shard_slots)
    assert not any(action[0] == "wait" for action in resource.copy_stream.actions)
    assert any(action[0] == "wait" and action[1] in resource.done for action in case.transfer.assembly_stream.actions)
    case.transfer.assembly_stream.actions.clear()
    with case.runtime.execution():
        enter(case)
    assert ("wait", resource.done[0]) in case.transfer.assembly_stream.actions
    assert sum(source.dtype == torch.int64 for _, source, _ in case.calls) >= 4


def test_previous_execution_participation_does_not_poison_a_precollective_error(allgather_case):
    case = allgather_case
    with case.runtime.execution():
        enter(case)
    before = case.transfer.collective_count
    original = ValueError("before this execution's first collective")
    with pytest.raises(ValueError) as caught:
        with case.runtime.execution():
            raise original
    assert caught.value is original and case.transfer.collective_count == before
    assert not startup.weight_runtime_failed()
    with case.runtime.execution():
        enter(case)


@pytest.mark.parametrize("pending", [False, True])
def test_escaping_postcollective_error_is_original_and_terminal(allgather_case, pending):
    case = allgather_case
    original = ValueError("forward escaped after participation")
    resources = case.transfer.ring(Transport.ALLGATHER)
    address = resources.buffer.data_ptr()
    stages = tuple(case.transfer._staging)
    cleanup = []
    case.runtime._ledger.register(object(), startup.ResourceKind.REGISTRATION, lambda: cleanup.append("unregister"))
    with pytest.raises(ValueError) as caught:
        with case.runtime.execution():
            enter(case)
            case.transfer._last_assembly.complete = not pending
            raise original
    assert caught.value is original
    assert case.transfer.unsafe_assembly == pending
    assert bool(startup._device_quarantine) == pending
    with pytest.raises(RuntimeFault, match="forward escaped"):
        with case.runtime.execution():
            pass
    assembly = case.transfer.assembly_stream
    if pending:
        assert ("synchronize",) not in assembly.actions
    case.runtime.close()
    case.runtime.close()
    assert case.storage._phase == "closed" and cleanup == ["unregister"]
    assert all(stage.buffer is None for stage in stages)
    assert all(parameter.numel() == 0 for parameter in case.model.parameters())
    if pending:
        held = [owner for group in startup._device_quarantine for owner in group]
        assert any(isinstance(owner, torch.UntypedStorage) and owner.data_ptr() == address for owner in held)
        assert not any(owner is case.storage or owner is case.transfer for owner in held)
        assert ("synchronize",) not in assembly.actions


def test_order_assert_fails_before_payload_even_when_model_catches_it(allgather_case, monkeypatch):
    case = allgather_case
    calls = []

    def mismatched(destination, source, *, group):
        calls.append(source.dtype)
        destination.fill_(source.item() + 1)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", mismatched)
    with pytest.raises(RuntimeFault):
        with case.runtime.execution():
            with pytest.raises(RuntimeError, match="order mismatch"):
                enter(case)
    assert calls == [torch.int64]
    assert case.transfer.unsafe_assembly and startup.weight_runtime_failed()


def test_partial_collective_launch_and_cancellation_preserve_original(allgather_case, monkeypatch):
    case = allgather_case
    original = KeyboardInterrupt("partial launch cancelled")

    def cancelled(*args, **kwargs):
        raise original

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", cancelled)
    with pytest.raises(KeyboardInterrupt) as caught:
        with case.runtime.execution():
            enter(case)
    assert caught.value is original and case.transfer.collective_count == 1
    assert case.transfer.unsafe_assembly


def test_quarantine_keeps_actual_native_free_callback_from_running(allgather_case, monkeypatch):
    from vllm.device_allocator.cumem import CuMemAllocator

    case = allgather_case
    resource = case.transfer.ring(Transport.ALLGATHER)
    tensor = resource.buffer
    storage = tensor.untyped_storage()
    pointer = storage.data_ptr()
    allocator = SimpleNamespace(
        pointer_to_data={
            pointer: SimpleNamespace(
                cpu_backup_tensor=None, is_asleep=False, tag="weight_slots", handle=(0, storage.nbytes(), pointer, [])
            )
        }
    )
    calls = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device=None: calls.append(device))
    finalizer = weakref.finalize(storage, CuMemAllocator._python_free_callback, allocator, pointer)
    with case.runtime.execution():
        enter(case)
    case.transfer.quarantine("native callback must not synchronize")
    case.runtime.close()
    del storage, tensor
    case.calls.clear()
    gc.collect()
    assert finalizer.alive and pointer in allocator.pointer_to_data and calls == []
    release_test_quarantine()
    gc.collect()
    assert not finalizer.alive and pointer not in allocator.pointer_to_data and calls == [0]


def test_preparation_rejects_canonical_order_id_collision(shard_case, monkeypatch):
    from vllm_omni.diffusion.weight_management.errors import PrepareError
    from vllm_omni.diffusion.weight_management.offload import transfer

    monkeypatch.setattr(transfer.hashlib, "blake2b", lambda *args, **kwargs: SimpleNamespace(digest=lambda: b"\0" * 8))
    with pytest.raises(PrepareError) as caught:
        shard_case.planner.prepare_materialization(shard_case.model, shard_case.plan, shard_case.storage)
    assert "identity collision" in str(caught.value.__cause__)
    shard_case.storage.close()


def test_first_h2d_failure_before_collective_remains_recoverable(allgather_case, monkeypatch):
    case = allgather_case
    original = ValueError("copy failed before participation")
    copy = case.transfer.copy_into

    def fail(*args, **kwargs):
        monkeypatch.setattr(case.transfer, "copy_into", copy)
        raise original

    monkeypatch.setattr(case.transfer, "copy_into", fail)
    with pytest.raises(ValueError) as caught:
        with case.runtime.execution():
            enter(case)
    assert caught.value is original and case.transfer.collective_count == 0
    assert not startup.weight_runtime_failed()
    with case.runtime.execution():
        enter(case)


def test_unsafe_close_aggregates_cleanup_failure_and_still_closes_host(allgather_case):
    from vllm_omni.diffusion.weight_management.errors import LifecycleError

    case = allgather_case
    original = ValueError("registration cleanup failed")

    def fail():
        raise original

    case.runtime._ledger.register(object(), startup.ResourceKind.REGISTRATION, fail)
    with case.runtime.execution():
        enter(case)
    case.transfer.quarantine("assembly uncertain")
    with pytest.raises(LifecycleError) as caught:
        case.runtime.close()
    assert caught.value.__cause__ is original and case.storage._phase == "closed"
    assert all(parameter.numel() == 0 for parameter in case.model.parameters())
    case.runtime.close()


def test_real_commit_quarantines_resident_overlay_moved_and_live_use_storage(allgather_case, monkeypatch):
    from tests.diffusion.weight_management.offload.test_ring_allgather_multiproc import make_case

    case = make_case(monkeypatch, 1, 3, allgather_case.plan.group("dit"), extras=True)
    resources = case.transfer
    resident = case.model.resident.weight
    moved = case.model.dit.blocks[0].scratch
    overlay = case.plan._catalog.bound_overlay_slots["overlay"]
    expected = {value.untyped_storage().data_ptr() for value in (resident, moved, overlay)}
    original = ValueError("pending assembly with live module allocation")
    try:
        with pytest.raises(ValueError) as caught:
            with case.runtime.execution():
                use = next(key for key, unit in case.plan.units.items() if unit.component == "use")
                case.runtime.enter_unit(use, "use")
                case.runtime.exit_unit(use)
                expected.add(resources.record(use).buffer.data_ptr())
                key = next(key for key, unit in case.plan.units.items() if unit.component == "dit")
                case.runtime.enter_unit(key, "dit.blocks.0")
                case.runtime.exit_unit(key)
                resources._last_assembly.complete = False
                raise original
        assert caught.value is original
        case.runtime.close()
        for value in (resident, moved, overlay):
            value.data = torch.empty(0, dtype=value.dtype)
        gc.collect()
        held = {
            owner.data_ptr()
            for group in startup._device_quarantine
            for owner in group
            if isinstance(owner, torch.UntypedStorage)
        }
        assert expected <= held
        assert case.storage._phase == "closed"
        assert all(parameter.numel() == 0 for parameter in case.model.dit.parameters())
    finally:
        case.runtime.close()


def test_process_lifetime_tuple_survives_actual_native_release_and_normal_exit():
    code = """
import gc, os, sys
from types import SimpleNamespace
from vllm.device_allocator.cumem import CuMemAllocator
from vllm_omni.diffusion.weight_management import startup
class Owner:
    def __init__(self, label): self.label = label
    def __del__(self, write=os.write): write(1, ("finalized:" + self.label + "\\n").encode())
allocator = SimpleNamespace(allocator_and_pools={"weights": [(Owner("pool"), Owner("allocator"))]})
retained = tuple(owner for entries in allocator.allocator_and_pools.values() for entry in entries for owner in entry)
if sys.argv[1] == "quarantine":
    startup.fail_weight_runtime("test terminal assembly", retained)
    startup._device_quarantine.clear()
del retained
CuMemAllocator.release_pools(allocator)
gc.collect()
assert not allocator.allocator_and_pools
print("normal-exit:" + sys.argv[1], flush=True)
"""
    for mode in ("normal", "quarantine"):
        result = subprocess.run([sys.executable, "-c", code, mode], capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stderr
        assert f"normal-exit:{mode}" in result.stdout
        assert ("finalized:pool" in result.stdout) == (mode == "normal")
        assert ("finalized:allocator" in result.stdout) == (mode == "normal")


def test_async_assembly_error_surfaces_at_normal_execution_exit(allgather_case, monkeypatch):
    case = allgather_case
    original = RuntimeError("device-side assertion at assembly completion")

    def fail():
        raise original

    with pytest.raises(RuntimeError) as caught:
        with case.runtime.execution():
            enter(case)
            monkeypatch.setattr(case.transfer._last_assembly, "synchronize", fail)
    assert caught.value is original
    assert case.transfer.unsafe_assembly and startup.weight_runtime_failed()
    with pytest.raises(RuntimeFault, match="device-side assertion"):
        with case.runtime.execution():
            pass


def test_startup_import_preserves_existing_pythonapi_signature():
    code = """
import ctypes, sys
assert "vllm_omni.diffusion.weight_management.startup" not in sys.modules
shared = ctypes.pythonapi.Py_IncRef
shared.argtypes = (ctypes.c_void_p,)
shared.restype = ctypes.c_ssize_t
before = (shared.argtypes, shared.restype)
from vllm_omni.diffusion.weight_management import startup
assert (shared.argtypes, shared.restype) == before
held = (object(),)
count = sys.getrefcount(held)
startup._retain_until_exit(held)
assert sys.getrefcount(held) == count + 1
release = ctypes.PYFUNCTYPE(None, ctypes.py_object)(("Py_DecRef", ctypes.pythonapi))
release(held)
assert sys.getrefcount(held) == count
assert (shared.argtypes, shared.restype) == before
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("clear_local", [True, False])
def test_terminal_restart_gathers_even_when_only_one_peer_cleared_rings(allgather_case, clear_local):
    case = allgather_case
    with case.runtime.execution():
        enter(case, 2)
        before = case.transfer.collective_count
        if clear_local:
            case.transfer.drain()
            case.runtime._clear_rings()
        enter(case, 2)
        assert case.transfer.collective_count == before + 1


@pytest.mark.parametrize("new_request", [False, True])
def test_terminal_restart_waits_for_overlapping_tail_before_head_payload(allgather_case, new_request):
    case = allgather_case
    resource = case.transfer.ring(Transport.ALLGATHER)
    actions = case.transfer.assembly_stream.actions
    with case.runtime.execution():
        enter(case, 1)
        enter(case, 2)
        actions.clear()
        if not new_request:
            enter(case, 2)
    if new_request:
        with case.runtime.execution():
            enter(case, 2)
    assert actions.index(("wait", resource.done[1])) < actions.index(("gather", torch.uint8))
