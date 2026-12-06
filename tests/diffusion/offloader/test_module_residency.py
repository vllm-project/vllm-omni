# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from contextlib import contextmanager

import pytest
import torch
from torch import nn

import vllm_omni.diffusion.offloader.module_residency as residency_module
from vllm_omni.diffusion.cache.exact_projection_cache import ExactProjectionCache
from vllm_omni.diffusion.offloader.module_residency import (
    BoundedAllocatorCache,
    PinnedModuleStager,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


class _DummyStream:
    def wait_stream(self, _stream) -> None:
        return None

    def wait_event(self, _event) -> None:
        return None


class _DummyEvent:
    def __init__(self) -> None:
        self.record_count = 0

    def record(self, _stream) -> None:
        self.record_count += 1


@contextmanager
def _dummy_stream(_stream):
    yield


@pytest.fixture
def patched_runtime(monkeypatch, mocker):
    empty_cache = mocker.Mock()
    synchronize = mocker.Mock()
    monkeypatch.setattr(residency_module.current_omni_platform, "Stream", _DummyStream)
    monkeypatch.setattr(residency_module.current_omni_platform, "Event", _DummyEvent)
    monkeypatch.setattr(residency_module.current_omni_platform, "current_stream", _DummyStream)
    monkeypatch.setattr(residency_module.current_omni_platform, "stream", _dummy_stream)
    monkeypatch.setattr(residency_module.current_omni_platform, "empty_cache", empty_cache)
    monkeypatch.setattr(residency_module.current_omni_platform, "synchronize", synchronize)
    return empty_cache, synchronize


def _aliased_modules() -> tuple[nn.Module, nn.Module]:
    parameter_storage = torch.arange(12, dtype=torch.float32)
    buffer_storage = torch.arange(8, dtype=torch.int64)
    left = nn.Module()
    right = nn.Module()
    left.weight = nn.Parameter(parameter_storage[:8].view(2, 4))
    right.weight = nn.Parameter(parameter_storage[4:].view(2, 4))
    left.register_buffer("state", buffer_storage[:6])
    right.register_buffer("state", buffer_storage[2:])
    return left, right


@pytest.mark.parametrize(
    "allocation_error", [RuntimeError("pinned slab exhausted"), MemoryError("pinned slab exhausted")]
)
def test_packed_allocation_failure_uses_separate_pageable_masters(
    monkeypatch, patched_runtime, mocker, allocation_error
):
    left, right = _aliased_modules()
    expected = [tensor.detach().clone() for tensor in (left.weight, right.weight, left.state, right.state)]
    original_empty = torch.empty
    pinned_calls = []

    def fail_packed_allocation(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise allocation_error
        return original_empty(*args, **kwargs)

    def record_pin(tensor):
        pinned_calls.append(tensor.numel())
        return tensor.clone()

    monkeypatch.setattr(torch, "empty", fail_packed_allocation)
    monkeypatch.setattr(torch.Tensor, "pin_memory", record_pin)
    stager = PinnedModuleStager(
        [left, right],
        torch.device("cpu"),
        pin_memory=True,
        pack_by_dtype=True,
        cache_retention=mocker.Mock(spec=BoundedAllocatorCache),
    )
    assert pinned_calls == []
    assert not any(group.master.is_pinned() for group in stager._groups)
    for transition in (stager.load, stager.offload):
        transition()
        assert left.weight.untyped_storage().data_ptr() == right.weight.untyped_storage().data_ptr()
        assert left.state.untyped_storage().data_ptr() == right.state.untyped_storage().data_ptr()
        for actual, reference in zip((left.weight, right.weight, left.state, right.state), expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_later_pack_failure_releases_earlier_packs_before_pageable_fallback(monkeypatch, patched_runtime, mocker):
    left, right = _aliased_modules()
    expected = [tensor.detach().clone() for tensor in (left.weight, right.weight, left.state, right.state)]
    original_empty = torch.empty
    original_pack = PinnedModuleStager._pack_groups
    original_copy = residency_module._copy_groups_to_cpu
    pinned_allocations = []
    copy_pin_flags = []
    first_pack_master = None

    def fail_second_pinned_allocation(*args, **kwargs):
        if kwargs.get("pin_memory"):
            pinned_allocations.append(args[0])
            if len(pinned_allocations) == 2:
                raise RuntimeError("pinned cache exhausted")
            kwargs = {**kwargs, "pin_memory": False}
        return original_empty(*args, **kwargs)

    def track_first_pack(groups, pin_memory):
        nonlocal first_pack_master
        result = original_pack(groups, pin_memory)
        if first_pack_master is None:
            first_pack_master = weakref.ref(result.master)
        return result

    def checked_copy(*args, **kwargs):
        copy_pin_flags.append(kwargs["pin_memory"])
        if len(copy_pin_flags) == 2:
            assert first_pack_master is not None and first_pack_master() is None
        return original_copy(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_second_pinned_allocation)
    monkeypatch.setattr(
        torch.Tensor, "pin_memory", mocker.Mock(side_effect=AssertionError("fallback must stay pageable"))
    )
    monkeypatch.setattr(PinnedModuleStager, "_pack_groups", staticmethod(track_first_pack))
    monkeypatch.setattr(residency_module, "_copy_groups_to_cpu", checked_copy)
    stager = PinnedModuleStager(
        [left, right],
        torch.device("cpu"),
        pin_memory=True,
        pack_by_dtype=True,
        cache_retention=mocker.Mock(spec=BoundedAllocatorCache),
    )
    assert len(pinned_allocations) == 2
    assert copy_pin_flags == [False, False]
    assert not any(group.master.is_pinned() for group in stager._groups)
    for transition in (stager.load, stager.offload):
        transition()
        assert left.weight.untyped_storage().data_ptr() == right.weight.untyped_storage().data_ptr()
        assert left.state.untyped_storage().data_ptr() == right.state.untyped_storage().data_ptr()
        for actual, reference in zip((left.weight, right.weight, left.state, right.state), expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("inference_parameter", [False, True])
def test_inference_staging_preserves_parameter_version_tracking(patched_runtime, mocker, inference_parameter):
    with torch.inference_mode(inference_parameter):
        module = nn.Linear(4, 2)
    with torch.inference_mode():
        stager = PinnedModuleStager(
            module, torch.device("cpu"), pin_memory=False, cache_retention=mocker.Mock(spec=BoundedAllocatorCache)
        )
        for transition in (stager.load, stager.offload):
            transition()
            assert module.weight.is_inference() == inference_parameter
            assert torch.isfinite(module(torch.ones(1, 4))).all()
        if inference_parameter:
            with pytest.raises(RuntimeError, match="version counter"):
                _ = module.weight._version
        else:
            version = module.weight._version
            module.weight.add_(1)
            assert module.weight._version == version + 1


def test_inference_staging_preserves_projection_cache_invalidation(patched_runtime, mocker):
    module = nn.Linear(4, 2)
    with torch.inference_mode():
        stager = PinnedModuleStager(
            module, torch.device("cpu"), pin_memory=False, cache_retention=mocker.Mock(spec=BoundedAllocatorCache)
        )
        for transition in (stager.load, stager.offload):
            transition()
            signature = ExactProjectionCache._signature(module)
            module.weight.add_(1)
            assert ExactProjectionCache._signature(module) != signature


@pytest.mark.parametrize("pack_by_dtype", [False, True])
def test_module_group_preserves_parameter_and_buffer_storage_aliases(patched_runtime, mocker, pack_by_dtype):
    left, right = _aliased_modules()
    expected_left_weight = left.weight.detach().clone()
    expected_right_weight = right.weight.detach().clone()
    expected_left_state = left.state.clone()
    expected_right_state = right.state.clone()
    retention = mocker.Mock(spec=BoundedAllocatorCache)
    stager = PinnedModuleStager(
        [left, right],
        torch.device("cpu"),
        pin_memory=False,
        cache_retention=retention,
        pack_by_dtype=pack_by_dtype,
    )

    master_weight_ptr = left.weight.untyped_storage().data_ptr()
    master_state_ptr = left.state.untyped_storage().data_ptr()
    assert right.weight.untyped_storage().data_ptr() == master_weight_ptr
    assert right.state.untyped_storage().data_ptr() == master_state_ptr
    assert (left.weight.storage_offset(), right.weight.storage_offset()) == (0, 4)
    assert (left.state.storage_offset(), right.state.storage_offset()) == (0, 2)

    stager.load()

    assert left.weight.untyped_storage().data_ptr() != master_weight_ptr
    assert right.weight.untyped_storage().data_ptr() == left.weight.untyped_storage().data_ptr()
    assert right.state.untyped_storage().data_ptr() == left.state.untyped_storage().data_ptr()
    left.weight.data[1, 0] = -1
    left.state[2] = -1
    assert right.weight[0, 0].item() == -1
    assert right.state[0].item() == -1

    stager.offload()

    assert left.weight.untyped_storage().data_ptr() == master_weight_ptr
    assert right.weight.untyped_storage().data_ptr() == master_weight_ptr
    assert left.state.untyped_storage().data_ptr() == master_state_ptr
    assert right.state.untyped_storage().data_ptr() == master_state_ptr
    assert torch.equal(left.weight, expected_left_weight)
    assert torch.equal(right.weight, expected_right_weight)
    assert torch.equal(left.state, expected_left_state)
    assert torch.equal(right.state, expected_right_state)
    retention.release_if_needed.assert_called_once_with(force=False)


def test_packed_offload_preserves_strided_offset_aliases_across_requests(patched_runtime, mocker):
    """Slab offsets must not overwrite a strided view or its cross-module alias."""
    storage = torch.arange(16, dtype=torch.float32)
    left, right = nn.Module(), nn.Module()
    left.bias = nn.Parameter(torch.tensor([101.0, 102.0]))
    left.weight = nn.Parameter(storage[2:14].reshape(3, 4).t())
    right.weight = nn.Parameter(storage[6:14].reshape(2, 4))
    expected = torch.tensor([[2.0, 6.0, 10.0], [3.0, 7.0, 11.0], [4.0, 8.0, 12.0], [5.0, 9.0, 13.0]])
    stager = PinnedModuleStager(
        [left, right],
        torch.device("cpu"),
        pin_memory=False,
        cache_retention=mocker.Mock(spec=BoundedAllocatorCache),
        pack_by_dtype=True,
    )
    for _ in range(3):
        stager.load()
        assert left.weight.stride() == (1, 4)
        assert left.weight.untyped_storage().data_ptr() == right.weight.untyped_storage().data_ptr()
        assert right.weight.storage_offset() - left.weight.storage_offset() == 4
        torch.testing.assert_close(left.weight, expected, rtol=0, atol=0)
        left.weight.data[0, 1] = -99
        assert right.weight[0, 0].item() == -99
        stager.offload()
        torch.testing.assert_close(left.weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(left.bias, torch.tensor([101.0, 102.0]), rtol=0, atol=0)


def test_pack_by_dtype_keeps_module_boundaries_and_values(patched_runtime, mocker):
    left = nn.Linear(4, 2)
    right = nn.Linear(4, 2)
    left.register_buffer("position_ids", torch.arange(4, dtype=torch.int64))
    expected = [
        tensor.detach().clone() for module in (left, right) for tensor in (*module.parameters(), *module.buffers())
    ]
    retention = mocker.Mock(spec=BoundedAllocatorCache)

    stager = PinnedModuleStager(
        [left, right],
        torch.device("cpu"),
        pin_memory=False,
        cache_retention=retention,
        pack_by_dtype=True,
    )

    # left float, left int64, and right float are separate transfer groups.
    assert len(stager._groups) == 3
    assert sorted(len(group.bindings) for group in stager._groups) == [1, 2, 2]
    stager.load()
    stager.offload()

    actual = [tensor for module in (left, right) for tensor in (*module.parameters(), *module.buffers())]
    assert all(torch.equal(value, reference) for value, reference in zip(actual, expected, strict=True))
    retention.release_if_needed.assert_called_once_with(force=False)


def test_staging_transitions_are_idempotent_and_reuse_one_event(patched_runtime, mocker):
    module = nn.Linear(2, 2)
    retention = mocker.Mock(spec=BoundedAllocatorCache)
    stager = PinnedModuleStager(
        module,
        torch.device("cpu"),
        pin_memory=False,
        cache_retention=retention,
    )
    ready_event = stager._ready_event

    stager.load()
    first_storage = module.weight.untyped_storage().data_ptr()
    stager.load()
    assert module.weight.untyped_storage().data_ptr() == first_storage
    assert stager._ready_event is ready_event
    assert ready_event.record_count == 1

    stager.offload()
    stager.offload()
    assert not stager.loaded
    retention.release_if_needed.assert_called_once_with(force=False)


def test_failed_load_restores_master_and_forces_cache_release(monkeypatch, patched_runtime, mocker):
    module = nn.Linear(2, 2)
    expected = module.weight.detach().clone()
    retention = mocker.Mock(spec=BoundedAllocatorCache)
    stager = PinnedModuleStager(
        module,
        torch.device("cpu"),
        pin_memory=False,
        cache_retention=retention,
    )
    master_ptr = module.weight.untyped_storage().data_ptr()

    def fail_after_rebind() -> None:
        device_storages = [torch.empty_like(group.master) for group in stager._groups]
        stager._bind(device_storages)
        module.weight.data.zero_()
        raise RuntimeError("copy failed")

    monkeypatch.setattr(stager, "_load_once", fail_after_rebind)
    with pytest.raises(RuntimeError, match="copy failed"):
        stager.load()

    assert not stager.loaded
    assert module.weight.untyped_storage().data_ptr() == master_ptr
    assert torch.equal(module.weight, expected)
    retention.release_if_needed.assert_called_once_with(force=True)


def test_out_of_memory_releases_cache_and_retries_once(monkeypatch, patched_runtime, mocker):
    module = nn.Linear(2, 2)
    retention = mocker.Mock(spec=BoundedAllocatorCache)
    stager = PinnedModuleStager(
        module,
        torch.device("cpu"),
        pin_memory=False,
        cache_retention=retention,
    )
    load_once = stager._load_once
    attempts = 0

    def fail_once() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise torch.OutOfMemoryError("memory pressure")
        load_once()

    monkeypatch.setattr(stager, "_load_once", fail_once)
    stager.load()

    assert stager.loaded
    assert attempts == 2
    retention.release_if_needed.assert_called_once_with(force=True)


@pytest.mark.parametrize(
    ("reserved", "allocated", "free", "expected_release"),
    [
        (20, 10, 80, False),
        (40, 10, 80, True),
        (20, 10, 4, True),
    ],
)
def test_allocator_cache_policy_enforces_cache_and_free_memory_bounds(
    monkeypatch,
    patched_runtime,
    reserved,
    allocated,
    free,
    expected_release,
):
    empty_cache, _ = patched_runtime
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _device: reserved)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _device: allocated)
    monkeypatch.setattr(
        residency_module.current_omni_platform,
        "get_device_memory",
        lambda _device: (free, 100),
    )
    retention = BoundedAllocatorCache(torch.device("cpu"))

    released = retention.release_if_needed()

    assert released is expected_release
    assert empty_cache.call_count == int(expected_release)


def test_allocator_cache_releases_when_telemetry_is_unavailable(monkeypatch, patched_runtime):
    empty_cache, _ = patched_runtime

    def unavailable(_device):
        raise NotImplementedError

    monkeypatch.setattr(torch.accelerator, "memory_reserved", unavailable)
    retention = BoundedAllocatorCache(torch.device("cpu"))

    assert retention.release_if_needed()
    empty_cache.assert_called_once_with()


@pytest.fixture
def npu_allocator_runtime(mocker):
    device = mocker.Mock(spec=torch.device)
    device.type = "npu"
    device_module = mocker.Mock(spec=["memory_reserved", "memory_allocated"])
    device_module.memory_reserved.return_value = 20
    device_module.memory_allocated.return_value = 10
    get_device_module = mocker.patch.object(torch, "get_device_module", return_value=device_module)
    get_device_memory = mocker.patch.object(
        residency_module.current_omni_platform, "get_device_memory", return_value=(80, 100)
    )
    generic_reserved = mocker.patch.object(torch.accelerator, "memory_reserved")
    generic_allocated = mocker.patch.object(torch.accelerator, "memory_allocated")
    return (
        BoundedAllocatorCache(device),
        device_module,
        get_device_module,
        get_device_memory,
        (generic_reserved, generic_allocated),
    )


@pytest.mark.parametrize(
    ("reserved", "allocated", "free", "expected_release"),
    [
        (20, 10, 80, False),
        (35, 10, 5, False),
        (36, 10, 80, True),
        (20, 10, 4, True),
    ],
)
def test_npu_allocator_cache_uses_registered_device_telemetry(
    patched_runtime, npu_allocator_runtime, reserved, allocated, free, expected_release
):
    empty_cache, _ = patched_runtime
    retention, device_module, get_device_module, get_device_memory, generic_telemetry = npu_allocator_runtime
    device_module.memory_reserved.return_value = reserved
    device_module.memory_allocated.return_value = allocated
    get_device_memory.return_value = (free, 100)

    assert retention.release_if_needed() is expected_release

    get_device_module.assert_called_once_with(retention.device)
    device_module.memory_reserved.assert_called_once_with(retention.device)
    device_module.memory_allocated.assert_called_once_with(retention.device)
    get_device_memory.assert_called_once_with(retention.device)
    assert empty_cache.call_count == int(expected_release)
    for query in generic_telemetry:
        query.assert_not_called()


@pytest.mark.parametrize("unavailable_api", ["memory_reserved", "memory_allocated"])
def test_npu_allocator_cache_releases_when_registered_telemetry_is_unavailable(
    patched_runtime, npu_allocator_runtime, unavailable_api
):
    empty_cache, _ = patched_runtime
    retention, device_module, get_device_module, get_device_memory, generic_telemetry = npu_allocator_runtime
    getattr(device_module, unavailable_api).side_effect = NotImplementedError("NPU telemetry unavailable")

    assert retention.release_if_needed()

    get_device_module.assert_called_once_with(retention.device)
    getattr(device_module, unavailable_api).assert_called_once_with(retention.device)
    get_device_memory.assert_not_called()
    empty_cache.assert_called_once_with()
    for query in generic_telemetry:
        query.assert_not_called()


def test_npu_allocator_cache_forced_release_does_not_query_telemetry(patched_runtime, npu_allocator_runtime):
    empty_cache, _ = patched_runtime
    retention, device_module, get_device_module, get_device_memory, generic_telemetry = npu_allocator_runtime

    assert retention.release_if_needed(force=True)

    get_device_module.assert_not_called()
    device_module.memory_reserved.assert_not_called()
    device_module.memory_allocated.assert_not_called()
    get_device_memory.assert_not_called()
    empty_cache.assert_called_once_with()
    for query in generic_telemetry:
        query.assert_not_called()
