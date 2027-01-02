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
    PinnedHostAllocationError,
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
    monkeypatch.setattr(residency_module.current_omni_platform, "is_rocm", lambda: False)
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


def test_unpin_masters_releases_pinned_backing_and_preserves_aliases(patched_runtime, monkeypatch, mocker):
    left, right = _aliased_modules()
    expected_left_weight = left.weight.detach().clone()
    expected_right_weight = right.weight.detach().clone()
    expected_left_state = left.state.clone()
    expected_right_state = right.state.clone()
    pinned_backings: list[torch.Tensor] = []
    pinned_ptrs: set[int] = set()

    def fake_pin_memory(tensor: torch.Tensor, device=None) -> torch.Tensor:
        del device
        pinned = tensor.detach().clone()
        pinned_backings.append(pinned)
        pinned_ptrs.add(pinned.untyped_storage().data_ptr())
        return pinned

    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin_memory)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t, device=None: t.untyped_storage().data_ptr() in pinned_ptrs)
    empty_host_cache = mocker.patch.object(residency_module, "_empty_host_cache")

    with torch.inference_mode():
        stager = PinnedModuleStager(
            [left, right],
            torch.device("cpu"),
            pin_memory=True,
            cache_retention=mocker.Mock(spec=BoundedAllocatorCache),
        )
        assert left.weight.is_pinned() and right.weight.is_pinned()
        assert left.state.is_pinned() and right.state.is_pinned()
        pinned_weight_ptr = left.weight.untyped_storage().data_ptr()

        stager.unpin_masters()

        empty_host_cache.assert_called_once_with()

        assert not left.weight.is_pinned() and not right.weight.is_pinned()
        assert not left.state.is_pinned() and not right.state.is_pinned()
        pageable_weight_ptr = left.weight.untyped_storage().data_ptr()
        pageable_state_ptr = left.state.untyped_storage().data_ptr()
        assert pageable_weight_ptr != pinned_weight_ptr
        assert right.weight.untyped_storage().data_ptr() == pageable_weight_ptr
        assert right.state.untyped_storage().data_ptr() == pageable_state_ptr
        assert (left.weight.storage_offset(), right.weight.storage_offset()) == (0, 4)
        assert (left.state.storage_offset(), right.state.storage_offset()) == (0, 2)
        assert torch.equal(left.weight, expected_left_weight)
        assert torch.equal(right.weight, expected_right_weight)
        assert torch.equal(left.state, expected_left_state)
        assert torch.equal(right.state, expected_right_state)
        assert not left.weight.is_inference()
        version = left.weight._version
        left.weight.add_(1)
        assert left.weight._version == version + 1


@pytest.mark.parametrize(
    ("exc", "expect_pin_error"),
    [
        (MemoryError("host memory exhausted"), True),
        (torch.OutOfMemoryError("CUDA out of memory"), True),
        (RuntimeError("CUDA error: out of memory"), True),
        (RuntimeError("aclrtMallocHost failed"), True),
        (RuntimeError("hipHostMalloc failed"), True),
        (RuntimeError("Cannot allocate memory (ENOMEM)"), True),
        (RuntimeError("CUDA error: OS call failed or operation not supported on this OS"), False),
        (RuntimeError("unexpected pin error"), False),
        (RuntimeError("CUDA error: device-side assert triggered"), False),
        (RuntimeError("pin_memory failed: CUDA error: device-side assert triggered"), False),
        (RuntimeError("CUDA error: an illegal memory access was encountered"), False),
    ],
)
def test_pin_memory_errors_classify_host_allocation_vs_unrelated_cuda_errors(
    patched_runtime, monkeypatch, mocker, exc, expect_pin_error
):
    module = nn.Linear(4, 2)

    def fail_pin(_tensor: torch.Tensor, device=None) -> torch.Tensor:
        del device
        raise exc

    monkeypatch.setattr(torch.Tensor, "pin_memory", fail_pin)
    expected_type = PinnedHostAllocationError if expect_pin_error else RuntimeError
    with pytest.raises(expected_type) as caught:
        PinnedModuleStager(
            module,
            torch.device("cpu"),
            pin_memory=True,
            cache_retention=mocker.Mock(spec=BoundedAllocatorCache),
            optional_pinning=True,
        )
    if expect_pin_error:
        assert str(exc) in str(caught.value)
        assert caught.value.__cause__ is exc
    else:
        assert not isinstance(caught.value, PinnedHostAllocationError)
        assert caught.value is exc


def test_required_pin_memory_propagates_raw_allocation_error(patched_runtime, monkeypatch, mocker):
    module = nn.Linear(4, 2)
    exc = torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda _tensor, device=None: (_ for _ in ()).throw(exc))

    with pytest.raises(torch.OutOfMemoryError) as caught:
        PinnedModuleStager(
            module,
            torch.device("cpu"),
            pin_memory=True,
            cache_retention=mocker.Mock(spec=BoundedAllocatorCache),
        )
    assert caught.value is exc


def test_try_stage_modules_flushes_host_cache_on_second_module_pin_failure(patched_runtime, monkeypatch, mocker):
    import weakref

    first = nn.Linear(4, 2, bias=False)
    second = nn.Linear(4, 2, bias=False)
    calls = 0
    first_master_ref: weakref.ReferenceType[torch.Tensor] | None = None
    first_released_at_flush: list[bool] = []

    def fail_second(tensor: torch.Tensor, device=None) -> torch.Tensor:
        del device
        nonlocal calls, first_master_ref
        calls += 1
        if calls == 2:
            raise RuntimeError("aclrtMallocHost failed")
        pinned = tensor.detach().clone()
        first_master_ref = weakref.ref(pinned)
        return pinned

    def record_flush() -> None:
        assert first_master_ref is not None
        first_released_at_flush.append(first_master_ref() is None)

    monkeypatch.setattr(torch.Tensor, "pin_memory", fail_second)
    empty_host_cache = mocker.patch.object(residency_module, "_empty_host_cache", side_effect=record_flush)

    assert PinnedModuleStager.try_stage_modules([first, second], torch.device("cpu")) is None
    assert calls == 2
    empty_host_cache.assert_called_once_with()
    assert first_released_at_flush == [True]


def test_empty_host_cache_prefers_public_api_with_private_fallback(monkeypatch, mocker):
    public_api = mocker.Mock()
    private_api = mocker.Mock()
    monkeypatch.setattr(torch.accelerator, "empty_host_cache", public_api, raising=False)
    monkeypatch.setattr(torch._C, "_host_emptyCache", private_api, raising=False)

    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("mps"))
    residency_module._empty_host_cache()
    public_api.assert_not_called()
    private_api.assert_not_called()

    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    residency_module._empty_host_cache()
    public_api.assert_called_once_with()
    private_api.assert_not_called()

    monkeypatch.setattr(torch.accelerator, "empty_host_cache", None, raising=False)
    residency_module._empty_host_cache()
    private_api.assert_called_once_with()


def test_unpin_masters_while_loaded_synchronizes_before_releasing(patched_runtime, monkeypatch, mocker):
    _, synchronize = patched_runtime
    module = nn.Linear(4, 2)
    expected_weight = module.weight.detach().clone()
    pinned_backings: list[torch.Tensor] = []
    pinned_ptrs: set[int] = set()

    def fake_pin_memory(tensor: torch.Tensor, device=None) -> torch.Tensor:
        del device
        pinned = tensor.detach().clone()
        pinned_backings.append(pinned)
        pinned_ptrs.add(pinned.untyped_storage().data_ptr())
        return pinned

    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin_memory)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t, device=None: t.untyped_storage().data_ptr() in pinned_ptrs)
    empty_host_cache = mocker.patch.object(residency_module, "_empty_host_cache")

    stager = PinnedModuleStager(
        module,
        torch.device("cpu"),
        pin_memory=True,
        cache_retention=mocker.Mock(spec=BoundedAllocatorCache),
    )
    stager.load()
    synchronize.reset_mock()

    stager.unpin_masters()

    synchronize.assert_called_once_with()
    empty_host_cache.assert_called_once_with()
    stager.offload()
    assert not module.weight.is_pinned()
    assert torch.equal(module.weight, expected_weight)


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


def test_offloader_module_residency_is_canonical_alias():
    from vllm_omni.diffusion import module_residency as canonical
    from vllm_omni.diffusion.offloader import module_residency as legacy_alias

    assert legacy_alias is canonical
    assert legacy_alias.PinnedModuleStager is canonical.PinnedModuleStager
    assert legacy_alias.BoundedAllocatorCache is canonical.BoundedAllocatorCache
    assert legacy_alias.PinnedHostAllocationError is canonical.PinnedHostAllocationError
    assert legacy_alias.resolve_host_pin_memory is canonical.resolve_host_pin_memory


@pytest.mark.parametrize(
    ("pin_cpu_memory", "offload_cfg", "override", "expected"),
    [
        (False, None, None, False),
        (True, None, None, True),
        (True, {"mode": "module", "components": ["dit"], "pin_memory": False}, None, False),
        (False, {"mode": "module", "components": ["dit"], "pin_memory": True}, None, True),
        (False, {"mode": "module", "components": ["dit"]}, None, False),
        (False, {"mode": "module", "components": ["dit"], "pin_memory": False}, True, True),
        (True, {"mode": "module", "components": ["dit"], "pin_memory": True}, False, False),
    ],
)
def test_resolve_host_pin_memory_precedence(pin_cpu_memory, offload_cfg, override, expected):
    from types import SimpleNamespace

    from vllm_omni.diffusion.module_residency import resolve_host_pin_memory
    from vllm_omni.diffusion.offload_config import parse_diffusion_offload_config

    od_config = SimpleNamespace(pin_cpu_memory=pin_cpu_memory, diffusion_offload_config=offload_cfg)
    assert resolve_host_pin_memory(od_config, override=override) is expected
    if offload_cfg is not None:
        parsed_config = SimpleNamespace(
            pin_cpu_memory=pin_cpu_memory,
            diffusion_offload_config=parse_diffusion_offload_config(offload_cfg),
        )
        assert resolve_host_pin_memory(parsed_config, override=override) is expected
