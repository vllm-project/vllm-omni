# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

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
from vllm_omni.diffusion.offloader.sequential_backend import (
    apply_sequential_offload,
    sequential_offload_component,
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


def test_pageable_fallback_requires_opt_in_and_preserves_aliases(patched_runtime, mocker):
    left, right = _aliased_modules()
    modules = (left, right)
    device = torch.device("cpu")
    mocker.patch.object(residency_module.current_omni_platform, "is_rocm", return_value=False)
    mocker.patch.object(torch.Tensor, "is_pinned", return_value=False)
    pin = mocker.patch.object(torch.Tensor, "pin_memory", side_effect=MemoryError("pin failed"))
    with pytest.raises(MemoryError, match="pin failed"):
        PinnedModuleStager(modules, device)

    master = left.weight.data_ptr()
    expected = right.weight.detach().clone()
    stager = PinnedModuleStager(modules, device, fallback_to_pageable=True)
    for _ in range(2):
        stager.load()
        assert left.weight.data_ptr() != master
        assert left.weight[1].data_ptr() == right.weight[0].data_ptr()
        torch.testing.assert_close(right.weight, expected)
        stager.offload()
        assert left.weight.data_ptr() == master
        torch.testing.assert_close(right.weight, expected)
    assert pin.call_count == 2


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


def test_module_group_preserves_parameter_and_buffer_storage_aliases(patched_runtime, mocker):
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


def test_residency_budget_keeps_one_physical_storage(patched_runtime):
    left, right = _aliased_modules()
    weight_storage = left.weight.untyped_storage()
    master_pointer = weight_storage.data_ptr()
    stager = PinnedModuleStager(
        [left, right],
        torch.device("cpu"),
        pin_memory=False,
        resident_weight_bytes=weight_storage.nbytes(),
    )
    stager.load()
    resident_pointer = left.weight.untyped_storage().data_ptr()
    assert resident_pointer != master_pointer
    stager.offload()

    assert left.weight.untyped_storage().data_ptr() == master_pointer
    assert [storage.data_ptr() for storage in stager._resident_storages.values()] == [resident_pointer]
    assert not stager._device_storages

    stager.load()
    assert left.weight.untyped_storage().data_ptr() == resident_pointer
    assert right.weight.untyped_storage().data_ptr() == resident_pointer
    assert (left.weight.storage_offset(), right.weight.storage_offset()) == (0, 4)
    torch.testing.assert_close(left.weight, torch.arange(8, dtype=torch.float32).reshape(2, 4))
    torch.testing.assert_close(right.weight, torch.arange(12, dtype=torch.float32)[4:].reshape(2, 4))


@pytest.mark.parametrize("master_dtype", [torch.uint8, torch.float32])
def test_residency_budget_counts_bytes_not_elements(patched_runtime, monkeypatch, master_dtype):
    left, right = _aliased_modules()
    storage_bytes = left.weight.untyped_storage().nbytes()
    budget = storage_bytes // 2
    assert storage_bytes // left.weight.element_size() < budget < storage_bytes

    snapshot_groups = PinnedModuleStager._snapshot_groups

    def snapshot_with_dtype(*args, **kwargs):
        groups = snapshot_groups(*args, **kwargs)
        # Simulate an alternative typed master of the same physical storage.
        for group in groups:
            group.master = group.master.view(master_dtype)
        return groups

    monkeypatch.setattr(PinnedModuleStager, "_snapshot_groups", staticmethod(snapshot_with_dtype))
    stager = PinnedModuleStager(
        [left, right],
        torch.device("cpu"),
        pin_memory=False,
        include_buffers=False,
        resident_weight_bytes=budget,
    )

    stager.load()
    stager.offload()

    assert not stager._resident_storages
    assert not stager._device_storages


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


@pytest.mark.parametrize("resident_weight_bytes", [0, 16])
def test_out_of_memory_releases_cache_and_retries_once(monkeypatch, patched_runtime, mocker, resident_weight_bytes):
    module = nn.Linear(2, 2)
    retention = mocker.Mock(spec=BoundedAllocatorCache)
    stager = PinnedModuleStager(
        module,
        torch.device("cpu"),
        pin_memory=False,
        cache_retention=retention,
        resident_weight_bytes=resident_weight_bytes,
    )
    stager.load()
    stager.offload()
    assert bool(stager._resident_storages) == bool(resident_weight_bytes)
    retention.reset_mock()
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
    assert not stager._resident_storages
    assert not stager._resident_indices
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


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failed_sequential_encode_forces_cache_release_before_retry(patched_runtime, mocker, cleanup_fails):
    device = torch.device("cpu")
    encoder = nn.Linear(2, 2)
    cache = mocker.Mock(spec=BoundedAllocatorCache)
    stager = PinnedModuleStager(encoder, device, pin_memory=False, cache_retention=cache)
    master = encoder.weight.data_ptr()
    mocker.patch.object(residency_module.current_omni_platform, "get_free_memory", return_value=0)
    apply_sequential_offload(
        dit_modules=[nn.Linear(2, 2)],
        encoder_modules=[encoder],
        device=device,
        pin_memory=False,
        encoder_stager_factories={encoder: lambda: stager},
    )
    if cleanup_fails:
        cache.release_if_needed.side_effect = RuntimeError("cache release failed")
    failure = RuntimeError("encode failed")
    with pytest.raises(RuntimeError) as error:
        with sequential_offload_component(encoder):
            assert stager.loaded
            raise failure
    assert error.value is failure
    assert not stager.loaded
    assert encoder.weight.data_ptr() == master
    cache.release_if_needed.assert_called_once_with(force=True)

    cache.release_if_needed.reset_mock(side_effect=True)
    with sequential_offload_component(encoder):
        assert stager.loaded
    assert encoder.weight.data_ptr() == master
    cache.release_if_needed.assert_called_once_with(force=False)


@pytest.mark.parametrize("retry_load", [False, True])
def test_offload_sync_failure_keeps_device_ownership_until_rebound(patched_runtime, retry_load):
    empty_cache, synchronize = patched_runtime
    encoder = nn.Linear(2, 2)
    stager = PinnedModuleStager(encoder, torch.device("cpu"), pin_memory=False)
    master = encoder.weight.data_ptr()
    stager.load()
    resident = encoder.weight.data_ptr()
    assert resident != master
    synchronize.side_effect = [RuntimeError("delayed device error"), None, None]
    with pytest.raises(RuntimeError, match="delayed device error"):
        stager.offload()
    assert stager.loaded and encoder.weight.data_ptr() == resident
    assert any(storage.data_ptr() == resident for storage in stager._device_storages)
    empty_cache.assert_not_called()
    if retry_load:
        stager.load()
        assert synchronize.call_count == 2
        assert stager.loaded
    stager.offload()
    assert not stager.loaded and not stager._device_storages
    assert encoder.weight.data_ptr() == master
