# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the shared host store and the layerwise host copies built on it."""

from __future__ import annotations

import weakref
from pathlib import Path

import pytest
import torch
from torch import nn

import vllm_omni.diffusion.offloader.layerwise_backend as layerwise_backend_module
from tests.diffusion.offloader.helpers import DummyStream, _SingleBlockModel, patch_offload_runtime
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.host_registration import HostRegistrationCleanupError, HostRegistrationError
from vllm_omni.diffusion.offloader.layerwise_backend import LayerWiseOffloadBackend, LayerwiseOffloadHook
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.offloader.shared_host_store import (
    SHARED_STORE_ENV,
    SHARED_STORE_VERIFY_ENV,
    SharedHostBuffer,
    SharedHostStore,
    SharedHostStoreError,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture
def patched_offload_runtime(monkeypatch):
    patch_offload_runtime(monkeypatch, layerwise_backend_module.current_omni_platform, synchronize=True)


def _fill_with(values: torch.Tensor):
    def fill(flat: torch.Tensor) -> None:
        flat.copy_(values)

    return fill


def _no_fill(flat: torch.Tensor) -> None:
    raise AssertionError("an existing entry must not be written again")


# --- The store -------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float8_e4m3fn, torch.uint8])
def test_second_engine_maps_the_first_engines_bytes(tmp_path, dtype: torch.dtype) -> None:
    values = torch.arange(1, 4097).to(torch.float32).to(dtype)
    first = SharedHostStore(tmp_path).acquire("dit/3", dtype, values.numel(), fill=_fill_with(values))
    second = SharedHostStore(tmp_path).acquire("dit/3", dtype, values.numel(), fill=_no_fill)

    assert first.created and not second.created
    assert first.path == second.path and first.nbytes == values.numel() * dtype.itemsize
    for shared in (first, second):
        assert shared.tensor.dtype == dtype and shared.tensor.shape == values.shape
        assert torch.equal(shared.tensor.view(torch.uint8), values.view(torch.uint8))
    # Two mappings of one file, not two copies.
    assert first.address != second.address


def test_layout_is_part_of_the_entry(tmp_path) -> None:
    store = SharedHostStore(tmp_path)
    small = store.acquire("dit/0", torch.float32, 8, fill=_fill_with(torch.ones(8)))
    other_size = store.acquire("dit/0", torch.float32, 16, fill=_fill_with(torch.zeros(16)))
    other_dtype = store.acquire("dit/0", torch.bfloat16, 8, fill=_fill_with(torch.zeros(8, dtype=torch.bfloat16)))
    other_block = store.acquire("dit/1", torch.float32, 8, fill=_fill_with(torch.zeros(8)))

    assert len({small.path, other_size.path, other_dtype.path, other_block.path}) == 4
    assert all(shared.created for shared in (other_size, other_dtype, other_block))
    assert torch.equal(small.tensor, torch.ones(8))


def test_names_that_sanitize_alike_do_not_collide(tmp_path) -> None:
    store = SharedHostStore(tmp_path)
    a = store.acquire("transformer:gen/0", torch.float32, 4, fill=_fill_with(torch.ones(4)))
    b = store.acquire("transformer_gen_0", torch.float32, 4, fill=_fill_with(torch.zeros(4)))
    assert a.path != b.path and b.created


def test_an_entry_that_differs_from_the_engines_weights_is_refused(tmp_path) -> None:
    SharedHostStore(tmp_path).acquire("dit/0", torch.float32, 4, fill=_fill_with(torch.ones(4)))

    with pytest.raises(SharedHostStoreError, match="differs from the weights"):
        SharedHostStore(tmp_path).acquire("dit/0", torch.float32, 4, fill=_no_fill, matches=lambda flat: False)
    # Without verification the existing entry is used as it is.
    unverified = SharedHostStore(tmp_path, verify=False).acquire(
        "dit/0", torch.float32, 4, fill=_no_fill, matches=lambda flat: False
    )
    assert torch.equal(unverified.tensor, torch.ones(4))


def test_a_failed_write_leaves_no_entry(tmp_path) -> None:
    store = SharedHostStore(tmp_path)

    def failing(flat: torch.Tensor) -> None:
        raise RuntimeError("loader failed")

    with pytest.raises(RuntimeError, match="loader failed"):
        store.acquire("dit/0", torch.float32, 4, fill=failing)
    assert not list(tmp_path.glob("*.bin")) and not list(tmp_path.glob("*.tmp"))

    # The next engine writes it.
    assert store.acquire("dit/0", torch.float32, 4, fill=_fill_with(torch.ones(4))).created


def test_a_crashed_writers_leftover_is_removed(tmp_path) -> None:
    store = SharedHostStore(tmp_path)
    entry = store._entry("dit/0", torch.float32, 4)
    leftover = entry.with_name(f"{entry.name}.12345.tmp")
    leftover.write_bytes(b"\0" * 7)

    assert store.acquire("dit/0", torch.float32, 4, fill=_fill_with(torch.ones(4))).created
    assert not leftover.exists()


def test_a_truncated_entry_is_refused(tmp_path) -> None:
    store = SharedHostStore(tmp_path)
    store._entry("dit/0", torch.float32, 4).write_bytes(b"\0" * 5)
    with pytest.raises(SharedHostStoreError, match="expected 16"):
        store.acquire("dit/0", torch.float32, 4, fill=_no_fill)


def test_a_writable_store_shares_writable_mappings(tmp_path) -> None:
    values = torch.arange(8, dtype=torch.float32)
    first = SharedHostStore(tmp_path, writable=True).acquire("dit/0", torch.float32, 8, fill=_fill_with(values))
    second = SharedHostStore(tmp_path, writable=True).acquire("dit/0", torch.float32, 8, fill=_no_fill)

    assert not first.read_only and not second.read_only
    assert torch.equal(second.tensor, values)
    # One set of pages behind both mappings.
    first.tensor[0] = 42.0
    assert second.tensor[0] == 42.0
    # A read-only store still maps the same entry, without write access.
    assert SharedHostStore(tmp_path).acquire("dit/0", torch.float32, 8, fill=_no_fill).read_only


def test_write_protect_takes_only_this_mappings_write_access(tmp_path) -> None:
    values = torch.arange(8, dtype=torch.float32)
    store = SharedHostStore(tmp_path, writable=True)
    first = store.acquire("dit/0", torch.float32, 8, fill=_fill_with(values))
    second = store.acquire("dit/0", torch.float32, 8, fill=_no_fill)

    first.write_protect()

    assert torch.equal(first.tensor, values)
    second.tensor[0] = 42.0
    assert first.tensor[0] == 42.0
    maps = Path("/proc/self/maps")
    if maps.exists():
        permissions = {int(line.split("-", 1)[0], 16): line.split()[1] for line in maps.read_text().splitlines()}
        assert permissions[first.address] == "r--s"
        assert permissions[second.address] == "rw-s"


@pytest.mark.parametrize("writable", [False, True])
def test_probe_maps_a_page_and_leaves_nothing(tmp_path, writable: bool) -> None:
    probe = SharedHostStore(tmp_path, writable=writable).probe()

    assert probe.nbytes == probe.tensor.numel() > 0
    assert probe.address % probe.nbytes == 0
    assert probe.read_only is not writable
    assert list(tmp_path.iterdir()) == []


def test_store_needs_a_directory_and_elements(tmp_path) -> None:
    with pytest.raises(SharedHostStoreError, match="not a directory"):
        SharedHostStore(tmp_path / "missing")
    with pytest.raises(ValueError, match="needs elements"):
        SharedHostStore(tmp_path).acquire("dit/0", torch.float32, 0, fill=_no_fill)


def test_from_env(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(SHARED_STORE_ENV, raising=False)
    assert SharedHostStore.from_env() is None
    monkeypatch.setenv(SHARED_STORE_ENV, str(tmp_path))
    monkeypatch.setenv(SHARED_STORE_VERIFY_ENV, "0")
    store = SharedHostStore.from_env()
    assert store is not None and store.root == tmp_path and not store.verify


# --- Layerwise host copies -------------------------------------------------


class _Block(nn.Module):
    """Mixed dtypes, a strided weight and a buffer, like a quantized block."""

    def __init__(self, start: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(start, start + 12).reshape(3, 4).t(), requires_grad=False)
        self.bias = nn.Parameter(torch.arange(start, start + 5), requires_grad=False)
        self.quantized = nn.Parameter(
            torch.arange(start, start + 6).to(torch.float8_e4m3fn).reshape(2, 3), requires_grad=False
        )
        self.register_buffer("scale", torch.full((7,), start, dtype=torch.bfloat16))


def _hook(next_block: nn.Module, store: SharedHostStore | None, name: str = "dit/1") -> LayerwiseOffloadHook:
    hook = LayerwiseOffloadHook(
        next_block=next_block,
        device=torch.device("cpu"),
        stream=DummyStream(),
        pin_memory=False,
        shared_store=store,
        shared_name=name,
    )
    hook.initialize_hook(_Block(1.0))
    return hook


def _state(block: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in block.state_dict().items()}


def _assert_state(block: nn.Module, expected: dict[str, torch.Tensor]) -> None:
    for name, tensor in block.state_dict().items():
        assert tensor.dtype == expected[name].dtype and tensor.shape == expected[name].shape
        assert torch.equal(tensor.contiguous().view(torch.uint8), expected[name].contiguous().view(torch.uint8)), name


def test_two_engines_stream_one_block_from_one_host_copy(patched_offload_runtime, tmp_path) -> None:
    expected = _state(_Block(100.0))
    engines = [_Block(100.0), _Block(100.0)]
    hooks = [_hook(block, SharedHostStore(tmp_path)) for block in engines]

    # One entry per dtype; only the first engine wrote them.
    assert len(list(tmp_path.glob("*.bin"))) == 3
    assert [shared.created for shared in hooks[0].shared_buffers] == [True] * 3
    assert [shared.created for shared in hooks[1].shared_buffers] == [False] * 3
    for first, second in zip(hooks[0].shared_buffers, hooks[1].shared_buffers, strict=True):
        assert first.path == second.path

    for block, hook in zip(engines, hooks, strict=True):
        # The loader's own tensors are gone; the block streams from the mapping.
        assert block.weight.numel() == 0
        hook.prefetch_layer(non_blocking=False)
        _assert_state(block, expected)
        assert block.weight.stride() == expected["weight"].stride()


def test_an_engine_with_other_weights_is_refused(patched_offload_runtime, tmp_path) -> None:
    _hook(_Block(100.0), SharedHostStore(tmp_path))
    other = _Block(100.0)
    with torch.no_grad():
        other.bias[2] += 1
    expected = _state(other)

    with pytest.raises(SharedHostStoreError, match="differs from the weights"):
        _hook(other, SharedHostStore(tmp_path))
    # The refused engine keeps its loaded weights.
    _assert_state(other, expected)


class _PackedBlock(nn.Module):
    """A packed NVFP4 weight, whose dtype has no fill or cast kernels, next to a float bias."""

    def __init__(self, start: int) -> None:
        super().__init__()
        packed = (torch.arange(24, dtype=torch.uint8) + start).view(torch.float4_e2m1fn_x2).reshape(4, 6)
        self.register_buffer("packed", packed)
        self.bias = nn.Parameter(torch.arange(5.0) + start, requires_grad=False)


def test_two_engines_stream_a_packed_nvfp4_block_from_one_host_copy(patched_offload_runtime, tmp_path) -> None:
    expected = _state(_PackedBlock(3))
    engines = [_PackedBlock(3), _PackedBlock(3)]
    hooks = [_hook(block, SharedHostStore(tmp_path)) for block in engines]

    assert len(list(tmp_path.glob("*.float4_e2m1fn_x2.*.bin"))) == 1
    assert [shared.created for shared in hooks[0].shared_buffers] == [True] * 2
    assert [shared.created for shared in hooks[1].shared_buffers] == [False] * 2
    for hook, block in zip(hooks, engines, strict=True):
        hook.prefetch_layer(non_blocking=False)
        _assert_state(block, expected)


def test_privatized_buffers_hold_the_same_bytes(patched_offload_runtime, tmp_path) -> None:
    block = _Block(100.0)
    expected = _state(block)
    hook = _hook(block, SharedHostStore(tmp_path))
    shared_addresses = {shared.address for shared in hook.shared_buffers}

    hook.privatize_shared_buffers()

    assert not hook.shared_buffers
    for buffer in hook.dtype_cpu_flattened_weights.values():
        assert buffer.data_ptr() not in shared_addresses
    hook.prefetch_layer(non_blocking=False)
    _assert_state(block, expected)


def test_without_a_store_the_host_copy_stays_private(patched_offload_runtime, tmp_path) -> None:
    block = _Block(100.0)
    expected = _state(block)
    hook = _hook(block, None)

    assert not hook.shared_buffers and not list(tmp_path.iterdir())
    hook.prefetch_layer(non_blocking=False)
    _assert_state(block, expected)


# --- The backend -----------------------------------------------------------


class _Pipeline(nn.Module):
    _offload_plan = OffloadPlan(block_attrs={"transformer": ("blocks",)})

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.transformer = _SingleBlockModel(num_blocks=4)


def _backend(pin: bool = False) -> LayerWiseOffloadBackend:
    return LayerWiseOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.LAYER_WISE, pin_cpu_memory=pin, components=frozenset({"dit"})),
        torch.device("cpu"),
    )


def test_backend_shares_block_copies_between_engines(patched_offload_runtime, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(SHARED_STORE_ENV, str(tmp_path))
    pipelines = [_Pipeline(), _Pipeline()]
    expected = _state(pipelines[0].transformer)
    backends = [_backend(), _backend()]

    for backend, pipeline in zip(backends, pipelines, strict=True):
        backend.enable(pipeline)

    assert len(list(tmp_path.glob("*.bin"))) == 4
    created = [
        [shared.created for hook in backend._dit_hooks for shared in hook.shared_buffers] for backend in backends
    ]
    assert created == [[True] * 4, [False] * 4]

    # Disabling gives each engine its own weights back; the store keeps its entries.
    for backend, pipeline in zip(backends, pipelines, strict=True):
        backend.disable()
        _assert_state(pipeline.transformer, expected)
    assert len(list(tmp_path.glob("*.bin"))) == 4


def test_backend_without_the_variable_writes_no_store(patched_offload_runtime, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(SHARED_STORE_ENV, raising=False)
    backend, pipeline = _backend(), _Pipeline()
    backend.enable(pipeline)
    assert all(not hook.shared_buffers for hook in backend._dit_hooks)
    backend.disable()


class _Registration:
    def __init__(self, failures: int = 0) -> None:
        self.closed = False
        self._failures = failures

    def close(self) -> tuple[str, ...]:
        if self._failures:
            self._failures -= 1
            return ("the range is still registered",)
        self.closed = True
        return ()


def _ring(tmp_path, *, writable: bool = False) -> list[LayerwiseOffloadHook]:
    """One engine's hook ring over the store, built on the CPU."""
    blocks = list(_Pipeline().transformer.blocks)
    return layerwise_backend_module._install_layerwise_hook_group(
        blocks,
        torch.device("cpu"),
        DummyStream(),
        False,
        shared_store=SharedHostStore(tmp_path, writable=writable),
        shared_group="transformer:blocks",
    )


def _device_backend() -> LayerWiseOffloadBackend:
    # Registration is a device-runtime call; these tests replace it and only
    # need the backend to believe its engine runs on such a device.
    backend = _backend(pin=True)
    backend.device = torch.device("cuda")
    return backend


def test_backend_registers_shared_buffers_and_releases_them(patched_offload_runtime, monkeypatch, tmp_path) -> None:
    registered: list[tuple[list, _Registration]] = []

    def register(regions, *, device, max_bytes, allow_writable=False):
        registration = _Registration()
        registered.append((list(regions), registration))
        return registration

    monkeypatch.setattr(layerwise_backend_module, "register_host_mappings", register)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, device=None: True)
    backend, hooks = _device_backend(), _ring(tmp_path)

    backend._register_shared_buffers(hooks)

    ((regions, registration),) = registered
    buffers = [shared for hook in hooks for shared in hook.shared_buffers]
    assert len(buffers) == 4
    assert [(region.address, region.length, region.read_only) for region in regions] == [
        (shared.address, shared.nbytes, True) for shared in buffers
    ]
    assert backend._shared_registrations == [registration] and not registration.closed

    backend._release_shared_registrations()
    assert registration.closed and not backend._shared_registrations


def test_backend_keeps_a_registration_it_cannot_release(patched_offload_runtime, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(SHARED_STORE_ENV, str(tmp_path))
    backend, pipeline = _backend(), _Pipeline()
    expected = _state(pipeline.transformer)
    backend.enable(pipeline)
    hooks = list(backend._dit_hooks)
    stuck, released = _Registration(failures=1), _Registration()
    backend._shared_registrations.extend([stuck, released])

    with pytest.raises(HostRegistrationCleanupError):
        backend.disable()

    # The failed registration stays, with the hooks that own its mappings.
    assert released.closed and backend._shared_registrations == [stuck]
    assert backend.enabled and backend._dit_hooks == hooks
    assert all(hook.shared_buffers for hook in hooks)

    backend.disable()
    assert stuck.closed and not backend._shared_registrations and not backend._dit_hooks
    _assert_state(pipeline.transformer, expected)


@pytest.mark.parametrize("protect_fails", [False, True])
def test_backend_write_protects_writable_buffers_once_registered(
    patched_offload_runtime, monkeypatch, tmp_path, protect_fails: bool
) -> None:
    events: list[str] = []
    registration = _Registration()

    def register(regions, *, device, max_bytes, allow_writable=False):
        assert allow_writable and not any(region.read_only for region in regions)
        events.append("register")
        return registration

    def write_protect(self):
        events.append("protect")
        if protect_fails:
            raise OSError("mprotect failed")

    monkeypatch.setattr(layerwise_backend_module, "register_host_mappings", register)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, device=None: True)
    monkeypatch.setattr(SharedHostBuffer, "write_protect", write_protect)
    backend, hooks = _device_backend(), _ring(tmp_path, writable=True)

    backend._register_shared_buffers(hooks)

    # Write access is needed until the pages are locked, and not after.
    assert events == ["register"] + ["protect"] * (1 if protect_fails else 4)
    # A buffer that stays writable is still shared and registered.
    assert backend._shared_registrations == [registration] and not registration.closed
    assert all(hook.shared_buffers for hook in hooks)


def test_backend_leaves_read_only_buffers_as_mapped(patched_offload_runtime, monkeypatch, tmp_path) -> None:
    def write_protect(self):
        raise AssertionError("already read-only")

    monkeypatch.setattr(layerwise_backend_module, "register_host_mappings", lambda regions, **_: _Registration())
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, device=None: True)
    monkeypatch.setattr(SharedHostBuffer, "write_protect", write_protect)
    backend, hooks = _device_backend(), _ring(tmp_path)

    backend._register_shared_buffers(hooks)

    assert len(backend._shared_registrations) == 1


def test_backend_does_not_register_on_the_cpu_or_unpinned(patched_offload_runtime, monkeypatch, tmp_path) -> None:
    def register(regions, *, device, max_bytes, allow_writable=False):
        raise AssertionError("nothing to register")

    monkeypatch.setattr(layerwise_backend_module, "register_host_mappings", register)
    hooks = _ring(tmp_path)

    _backend(pin=True)._register_shared_buffers(hooks)
    unpinned = _device_backend()
    unpinned.config = OffloadConfig(
        strategy=OffloadStrategy.LAYER_WISE, pin_cpu_memory=False, components=frozenset({"dit"})
    )
    unpinned._register_shared_buffers(hooks)

    assert all(hook.shared_buffers for hook in hooks)


def test_backend_falls_back_to_private_copies_when_registration_fails(
    patched_offload_runtime, monkeypatch, tmp_path
) -> None:
    def register(regions, *, device, max_bytes, allow_writable=False):
        raise HostRegistrationError("the pages cannot be locked")

    monkeypatch.setattr(layerwise_backend_module, "register_host_mappings", register)
    backend, hooks = _device_backend(), _ring(tmp_path)
    shared_addresses = {shared.address for hook in hooks for shared in hook.shared_buffers}

    backend._register_shared_buffers(hooks)

    assert not backend._shared_registrations
    assert all(not hook.shared_buffers for hook in hooks)
    for hook in hooks:
        for buffer in hook.dtype_cpu_flattened_weights.values():
            assert buffer.data_ptr() not in shared_addresses
    # The store still holds the entries for engines that can register them.
    assert len(list(tmp_path.glob("*.bin"))) == 4


def _probe_setup(monkeypatch, tmp_path, *, read_only_supported, fail: bool = False):
    """A device backend whose runtime calls are recorded instead of made."""
    monkeypatch.setenv(SHARED_STORE_ENV, str(tmp_path))
    probes: list[tuple[list, bool, _Registration]] = []
    pages: list[weakref.ref] = []
    map_page = SharedHostStore.probe

    def probe(self):
        buffer = map_page(self)
        pages.append(weakref.ref(buffer.tensor))
        return buffer

    def supported(device):
        if isinstance(read_only_supported, Exception):
            raise read_only_supported
        return read_only_supported

    def register(regions, *, device, max_bytes, allow_writable=False):
        # A region is only an address: the page must still be mapped when the
        # runtime sees it, which the mapping's tensor being alive stands for.
        assert [page() is not None for page in pages] == [True]
        if fail:
            raise HostRegistrationError("the pages cannot be locked")
        registration = _Registration()
        probes.append((list(regions), allow_writable, registration))
        return registration

    monkeypatch.setattr(SharedHostStore, "probe", probe)
    monkeypatch.setattr(layerwise_backend_module, "read_only_host_registration_supported", supported)
    monkeypatch.setattr(layerwise_backend_module, "register_host_mappings", register)
    return _device_backend(), probes


@pytest.mark.parametrize(
    ("read_only_supported", "writable"),
    [(True, False), (False, True), (HostRegistrationError("no answer"), True)],
)
def test_backend_picks_the_mapping_mode_the_device_can_register(
    patched_offload_runtime, monkeypatch, tmp_path, read_only_supported, writable: bool
) -> None:
    backend, probes = _probe_setup(monkeypatch, tmp_path, read_only_supported=read_only_supported)

    store = backend._open_shared_store()

    assert store is not None and store.writable is writable
    (((region,), allow_writable, registration),) = probes
    assert region.read_only is not writable and region.length > 0
    assert allow_writable and registration.closed
    # Only the probe touched the store.
    assert list(tmp_path.iterdir()) == []


def test_backend_leaves_the_store_alone_when_its_mappings_cannot_be_registered(
    patched_offload_runtime, monkeypatch, tmp_path
) -> None:
    backend, probes = _probe_setup(monkeypatch, tmp_path, read_only_supported=False, fail=True)

    assert backend._open_shared_store() is None
    assert probes == [] and list(tmp_path.iterdir()) == []


def test_backend_does_not_probe_on_the_cpu(patched_offload_runtime, monkeypatch, tmp_path) -> None:
    _, probes = _probe_setup(monkeypatch, tmp_path, read_only_supported=True)

    store = _backend(pin=True)._open_shared_store()

    assert store is not None and not store.writable and probes == []
