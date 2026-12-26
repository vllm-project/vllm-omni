# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for the CuMemAllocator free-path patch (#8016).

Releasing an inline diffusion engine's MemPool makes torch free every cached
block through ``_python_free_callback``. Blocks already swept by
``use_memory_pool()`` or unmapped by ``sleep()`` must come back as handles the
C extension can release, instead of raising and poisoning later frees.
"""

import inspect

import pytest
from vllm.device_allocator import AllocationData
from vllm.device_allocator import cumem as cumem_module
from vllm.device_allocator.cumem import CuMemAllocator

import vllm_omni.patch as omni_patch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

HANDLE = (0, 2 << 20, 0x7F0000000000, 1234)
EMPTY_HANDLE: tuple[int, int, int, list[int]] = (*HANDLE[:3], [])
PTR = HANDLE[2]


@pytest.fixture(params=["module", "class", "native"])
def allocator_api(request, monkeypatch):
    if request.param == "native":
        return (CuMemAllocator, "_") if hasattr(CuMemAllocator, "_unmap_and_release") else (cumem_module, "")
    for name in ("unmap_and_release", "create_and_map", "release_cpu_backup"):
        hook = getattr(CuMemAllocator, "_" + name, None)
        if hook is None:
            hook = getattr(cumem_module, name)
        if request.param == "class":
            monkeypatch.setattr(CuMemAllocator, "_" + name, staticmethod(hook), raising=False)
            monkeypatch.delattr(cumem_module, name, raising=False)
        else:
            monkeypatch.setattr(cumem_module, name, hook, raising=False)
            monkeypatch.delattr(CuMemAllocator, "_" + name, raising=False)
    return (CuMemAllocator, "_") if request.param == "class" else (cumem_module, "")


@pytest.fixture(params=[pytest.param(False, id="cuda"), pytest.param(True, id="rocm")])
def allocator(request, monkeypatch, allocator_api):
    allocator = CuMemAllocator.__new__(CuMemAllocator)
    allocator.pointer_to_data = {}
    monkeypatch.setattr(CuMemAllocator, "instance", allocator)
    monkeypatch.setattr(omni_patch, "_cumem_platform_is_rocm", lambda: request.param)
    calls = []
    monkeypatch.setattr(cumem_module, "python_unmap_and_release", lambda *h: calls.append(("unmap", h)))
    monkeypatch.setattr(cumem_module, "python_create_and_map", lambda *h: calls.append(("map", h)))
    owner, prefix = allocator_api
    unmap_name = prefix + "unmap_and_release"
    monkeypatch.setattr(owner, unmap_name, inspect.getattr_static(owner, unmap_name))

    def release_backup(backup):
        calls.append(("release_backup", backup))

    monkeypatch.setattr(
        owner,
        prefix + "release_cpu_backup",
        staticmethod(release_backup) if prefix else release_backup,
    )

    def unpatched_free_callback(self, ptr):
        raise AssertionError("The allocator patch did not install")

    monkeypatch.setattr(CuMemAllocator, "_python_free_callback", unpatched_free_callback)
    monkeypatch.setattr(cumem_module, "cumem_available", True)
    allocator.synchronizations = []
    monkeypatch.setattr(omni_patch.torch.accelerator, "synchronize", allocator.synchronizations.append)
    omni_patch._patch_cumem_free_callback_cuda()

    allocator.unmap_and_release = getattr(allocator, "_unmap_and_release") if prefix else cumem_module.unmap_and_release
    allocator.calls = calls
    return allocator, request.param


def test_swept_block_is_releasable_when_torch_frees_it(allocator):
    allocator, is_rocm = allocator
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights")
    # use_memory_pool() exit sweep: untrack, then unmap the idle segment.
    allocator.unmap_and_release(allocator._python_free_callback(PTR))
    assert PTR not in allocator.pointer_to_data

    # The MemPool still caches the block and frees it again on release.
    assert allocator._python_free_callback(PTR) == (EMPTY_HANDLE if is_rocm else HANDLE)
    expected_calls = [("unmap", HANDLE)]
    if not is_rocm:
        expected_calls.append(("map", HANDLE))
    assert allocator.calls == expected_calls
    with pytest.raises(KeyError):
        allocator._python_free_callback(PTR)


def test_asleep_block_is_releasable_on_free(allocator):
    allocator, is_rocm = allocator
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights", is_asleep=True)

    assert allocator._python_free_callback(PTR) == (EMPTY_HANDLE if is_rocm else HANDLE)
    assert allocator.calls == ([] if is_rocm else [("map", HANDLE)])
    assert PTR not in allocator.pointer_to_data


def test_sleep_unmap_of_tracked_block_is_not_recorded_as_swept(allocator):
    allocator, _ = allocator
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights")
    allocator.unmap_and_release(HANDLE)

    assert not allocator.__dict__.get("_omni_swept_handles")


def test_shutdown_retirement_drains_mapped_and_asleep_blocks(allocator):
    allocator, is_rocm = allocator
    asleep_handle = (HANDLE[0], HANDLE[1], HANDLE[2] + HANDLE[1], HANDLE[3])
    asleep_ptr = asleep_handle[2]
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights")
    allocator.pointer_to_data[asleep_ptr] = AllocationData(
        asleep_handle,
        "weights",
        is_asleep=True,
    )

    retired_bytes = omni_patch.release_cumem_allocations_for_shutdown(allocator)

    assert retired_bytes == HANDLE[1] + asleep_handle[1]
    assert allocator.get_current_usage() == 0
    assert allocator.__dict__["_omni_swept_handles"] == {
        PTR: HANDLE,
        asleep_ptr: asleep_handle,
    }
    assert allocator.calls == [("unmap", HANDLE)]

    expected_handle = EMPTY_HANDLE if is_rocm else HANDLE
    assert allocator._python_free_callback(PTR) == expected_handle
    expected_asleep_handle = (*asleep_handle[:3], []) if is_rocm else asleep_handle
    assert allocator._python_free_callback(asleep_ptr) == expected_asleep_handle
    expected_calls = [("unmap", HANDLE)]
    if not is_rocm:
        expected_calls.extend([("map", HANDLE), ("map", asleep_handle)])
    assert allocator.calls == expected_calls


def test_shutdown_retirement_keeps_failed_unmap_tracked(allocator, monkeypatch, allocator_api):
    allocator, _ = allocator
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights")

    def fail_unmap(*_handle):
        raise RuntimeError("unmap failed")

    owner, prefix = allocator_api
    monkeypatch.setattr(
        owner,
        prefix + "unmap_and_release",
        staticmethod(fail_unmap) if prefix else fail_unmap,
    )

    with pytest.raises(RuntimeError, match="unmap failed"):
        omni_patch.release_cumem_allocations_for_shutdown(allocator)

    assert allocator.pointer_to_data[PTR].handle == HANDLE
    assert not allocator.__dict__.get("_omni_swept_handles")


def test_unknown_pointer_still_raises(allocator):
    allocator, _ = allocator
    with pytest.raises(KeyError):
        allocator._python_free_callback(PTR)


def test_mapped_block_free_synchronizes_before_returning_handle(allocator):
    allocator, _ = allocator
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights")

    assert allocator._python_free_callback(PTR) == HANDLE
    assert allocator.synchronizations == [HANDLE[0]]
    assert PTR not in allocator.pointer_to_data
    assert allocator.calls == []


def test_free_releases_cpu_backup(allocator):
    allocator, _ = allocator
    backup = object()
    data = AllocationData(HANDLE, "weights", cpu_backup_tensor=backup)
    allocator.pointer_to_data[PTR] = data

    assert allocator._python_free_callback(PTR) == HANDLE
    assert allocator.calls == [("release_backup", backup)]
    assert data.cpu_backup_tensor is None


@pytest.mark.parametrize("is_asleep", [False, True])
def test_shutdown_releases_cpu_backup(allocator, is_asleep):
    allocator, _ = allocator
    backup = object()
    data = AllocationData(HANDLE, "weights", is_asleep=is_asleep, cpu_backup_tensor=backup)
    allocator.pointer_to_data[PTR] = data

    assert omni_patch.release_cumem_allocations_for_shutdown(allocator) == HANDLE[1]
    expected_calls = [] if is_asleep else [("unmap", HANDLE)]
    assert allocator.calls == [*expected_calls, ("release_backup", backup)]
    assert data.cpu_backup_tensor is None
    assert allocator.get_current_usage() == 0


def test_patch_installation_is_idempotent(allocator, allocator_api):
    owner, prefix = allocator_api
    callback = CuMemAllocator._python_free_callback
    unmap = getattr(owner, prefix + "unmap_and_release")

    omni_patch._patch_cumem_free_callback_cuda()

    assert CuMemAllocator._python_free_callback is callback
    assert getattr(owner, prefix + "unmap_and_release") is unmap


def test_native_trim_preserves_swept_handle(allocator, mocker, request):
    if request.node.callspec.params["allocator_api"] != "native":
        pytest.skip("This case exercises the installed allocator API")
    allocator, is_rocm = allocator
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights")
    pool = mocker.Mock(spec=omni_patch.torch.cuda.memory.MemPool)
    pool.snapshot.return_value = [{"address": PTR, "allocated_size": 0}]

    allocator._trim(pool)

    assert allocator.pointer_to_data == {}
    assert allocator.__dict__["_omni_swept_handles"] == {PTR: HANDLE}
    assert allocator._python_free_callback(PTR) == (EMPTY_HANDLE if is_rocm else HANDLE)
    assert allocator.calls == [("unmap", HANDLE)] + ([] if is_rocm else [("map", HANDLE)])


def test_missing_backup_helper_preserves_free_and_shutdown(allocator, allocator_api, monkeypatch):
    allocator, _ = allocator
    owner, prefix = allocator_api
    monkeypatch.delattr(owner, prefix + "release_cpu_backup", raising=False)
    monkeypatch.setattr(CuMemAllocator, "_python_free_callback", lambda self, ptr: None)
    omni_patch._patch_cumem_free_callback_cuda()
    backup = object()
    free_data = AllocationData(HANDLE, "weights", cpu_backup_tensor=backup)
    allocator.pointer_to_data[PTR] = free_data

    assert allocator._python_free_callback(PTR) == HANDLE
    assert free_data.cpu_backup_tensor is None
    shutdown_data = AllocationData(HANDLE, "weights", cpu_backup_tensor=backup)
    allocator.pointer_to_data[PTR] = shutdown_data
    assert omni_patch.release_cumem_allocations_for_shutdown(allocator) == HANDLE[1]
    assert shutdown_data.cpu_backup_tensor is None
    assert allocator.get_current_usage() == 0
    assert allocator.calls == [("unmap", HANDLE)]


@pytest.mark.parametrize("module_helper", ["unmap_and_release", "create_and_map"])
def test_required_helpers_resolve_independently(allocator, allocator_api, monkeypatch, module_helper):
    allocator, is_rocm = allocator
    owner, prefix = allocator_api
    alternate = cumem_module if prefix else CuMemAllocator
    alternate_prefix = "" if prefix else "_"
    hook = getattr(owner, prefix + module_helper)
    monkeypatch.setattr(
        alternate,
        alternate_prefix + module_helper,
        staticmethod(hook) if alternate_prefix else hook,
        raising=False,
    )
    monkeypatch.delattr(owner, prefix + module_helper)
    monkeypatch.setattr(CuMemAllocator, "_python_free_callback", lambda self, ptr: None)
    omni_patch._patch_cumem_free_callback_cuda()
    unmap, _, _ = omni_patch._cumem_allocator_helpers(cumem_module)
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights")

    unmap(allocator._python_free_callback(PTR))
    expected_handle = EMPTY_HANDLE if is_rocm else HANDLE
    assert allocator._python_free_callback(PTR) == expected_handle
    allocator.pointer_to_data[PTR] = AllocationData(HANDLE, "weights")
    assert omni_patch.release_cumem_allocations_for_shutdown(allocator) == HANDLE[1]
    assert allocator._python_free_callback(PTR) == expected_handle
    assert allocator.get_current_usage() == 0
    assert allocator.calls == ([("unmap", HANDLE)] + ([] if is_rocm else [("map", HANDLE)])) * 2
