# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Host-to-device copies that do not block the host on queued CUDA/NPU/XPU work.

A copy from pageable host memory (``tensor.to("cuda")``, ``torch.tensor(...,
device="cuda")``, ``torch.as_tensor(..., device="cuda")``) makes the CPU wait
until every kernel already queued on the stream has finished. In a per-step
path under async scheduling that removes the CPU/GPU overlap the batch queue
exists for. Staging the data in
pinned memory and copying with ``non_blocking`` keeps the host running ahead;
the caching host allocator keeps the pinned source alive until the copy's
stream event completes. That is a property of the device's caching host
allocator, not of these helpers; on XPU it is checked with torch 2.14.0+xpu
by ``tests/platforms/xpu/test_xpu_device_copy.py``.

A source that is already pinned is copied from in place, so the caller must
not overwrite it until the copy has completed on the stream.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import prod
from threading import Lock

import numpy as np
import torch
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import is_pin_memory_available

_PIN_MEMORY = is_pin_memory_available()


def _is_capturing(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if device.index is None or device.index == torch.accelerator.current_device_index():
        return torch.cuda.is_current_stream_capturing()
    if device.index < 0 or device.index >= torch.accelerator.device_count():
        return False
    with torch.accelerator.device_index(device.index):
        return torch.cuda.is_current_stream_capturing()


def to_device_nonblocking(tensor: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Copy CPU tensors to CUDA/NPU/XPU without waiting for queued device work."""
    device = torch.device(device)
    if not _PIN_MEMORY or tensor.device.type != "cpu" or device.type not in {"cuda", "npu", "xpu"}:
        return tensor.to(device)
    return tensor.pin_memory().to(device, non_blocking=True)


def index_to_device(values: Sequence[int], device: torch.device | str, dtype: torch.dtype = torch.long) -> torch.Tensor:
    """A host index list as a device tensor, without a host sync."""
    if not _PIN_MEMORY or torch.device(device).type not in {"cuda", "npu", "xpu"}:
        return torch.tensor(values, dtype=dtype, device=device)
    return torch.tensor(values, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


class PinnedHostBuffer:
    """Stage current-stream copies in up to ``slots`` lazily allocated pinned tensors.

    Keep slots in submission order so an out-of-order completion on another
    stream cannot change which outstanding transfer is oldest.
    """

    def __init__(self, *, slots: int = 1) -> None:
        if type(slots) is not int or slots < 1:
            raise ValueError(f"slots must be a positive int, got {slots!r}")
        self._lock = Lock()
        self._num_slots = slots
        self._ring: list[tuple[torch.Tensor, torch.Event, torch.device]] = []
        self._active_slot: tuple[torch.Tensor, torch.Event, torch.device] | None = None

    @property
    def _host(self) -> torch.Tensor | None:
        if self._active_slot is not None:
            return self._active_slot[0]
        return self._ring[-1][0] if self._ring else None

    @property
    def _done(self) -> torch.Event | None:
        if self._active_slot is not None:
            return self._active_slot[1]
        return self._ring[-1][1] if self._ring else None

    @property
    def _device(self) -> torch.device | None:
        if self._active_slot is not None:
            return self._active_slot[2]
        return self._ring[-1][2] if self._ring else None

    def prewarm(
        self,
        num_elements: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        count: int = 1,
    ) -> int:
        """Pre-allocate up to ``count`` pinned host slots at startup to avoid live cudaHostAlloc stalls."""
        device = torch.device(device)
        if not _PIN_MEMORY or device.type not in {"cuda", "npu", "xpu"} or num_elements <= 0 or count <= 0:
            return 0
        if _is_capturing(device):
            return 0
        num_elements = int(num_elements)
        target = min(int(count), self._num_slots)
        dev_idx = device.index if device.index is not None else torch.accelerator.current_device_index()
        allocated = 0
        with torch.accelerator.device_index(dev_idx):
            stream = torch.accelerator.current_stream(device)
            with self._lock:

                def allocate_slot() -> tuple[torch.Tensor, torch.Event, torch.device]:
                    with torch.inference_mode(False):
                        host = torch.empty(num_elements, device="cpu", dtype=dtype, pin_memory=True)
                    return host, torch.Event(device=stream.device), stream.device

                matching = 0
                for host, done_ev, _ in self._ring:
                    if done_ev.query() and host.dtype == dtype and host.numel() >= num_elements:
                        matching += 1
                while len(self._ring) < self._num_slots and matching < target:
                    self._ring.append(allocate_slot())
                    matching += 1
                    allocated += 1
                if matching < target:
                    for idx, (host, done_ev, _) in enumerate(self._ring):
                        if matching >= target:
                            break
                        if not done_ev.query() or (host.dtype == dtype and host.numel() >= num_elements):
                            continue
                        self._ring[idx] = allocate_slot()
                        matching += 1
                        allocated += 1
        return allocated

    @contextmanager
    def stage(
        self,
        shape: Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
        *,
        min_elements: int = 0,
    ) -> Iterator[torch.Tensor]:
        """Fill the view and enqueue its transfer inside the scope, without changing streams."""
        device = torch.device(device)
        size = prod(shape)
        if _is_capturing(device):
            # A captured H2D would retain a temporary or reusable host address
            # across replays, beyond the lifetime protected by the slot event.
            raise RuntimeError("Stage host transfers before CUDA graph capture")
        try:
            stream = torch.accelerator.current_stream(device)
        except (RuntimeError, ValueError, AttributeError):
            if device.type in {"cuda", "npu", "xpu"} and _PIN_MEMORY:
                raise
            with torch.inference_mode(False):
                host = torch.empty(shape, device="cpu", dtype=dtype)
            yield host
            return
        with self._lock:
            exact_idx: int | None = None
            fallback_idx: int | None = None
            for candidate, (host, done, _) in enumerate(self._ring):
                if not done.query():
                    continue
                if fallback_idx is None:
                    fallback_idx = candidate
                if host.numel() >= size and host.dtype == dtype:
                    exact_idx = candidate
                    break
            if exact_idx is not None:
                idx = exact_idx
            elif len(self._ring) < self._num_slots:
                idx = len(self._ring)
            elif fallback_idx is not None:
                idx = fallback_idx
            else:
                idx = 0
                self._ring[idx][1].synchronize()

            if idx == len(self._ring):
                host = None
                done_ev = torch.Event(device=stream.device)
            else:
                host, done_ev, ev_dev = self._ring[idx]
                if ev_dev != stream.device:
                    done_ev = torch.Event(device=stream.device)
            if host is None or host.numel() < size or host.dtype != dtype:
                alloc_size = max(size, int(min_elements))
                with torch.inference_mode(False):
                    host = torch.empty(alloc_size, device="cpu", dtype=dtype, pin_memory=_PIN_MEMORY)
            if idx < len(self._ring):
                self._ring.pop(idx)
            self._active_slot = (host, done_ev, stream.device)
            try:
                with torch.inference_mode(False):
                    view = host[:size].view(shape)
                yield view
            finally:
                self._active_slot = None
                try:
                    done_ev.record(stream)
                except BaseException:
                    sync = getattr(stream, "synchronize", None)
                    if callable(sync):
                        sync()
                    raise
                self._ring.append((host, done_ev, stream.device))


_SHARED_CANVAS_PINNED_LOCK = Lock()
_SHARED_CANVAS_PINNED_BUFFERS: dict[int, PinnedHostBuffer] = {}


def get_canvas_pinned_buffer(device: torch.device) -> PinnedHostBuffer:
    """Return the shared per-device PinnedHostBuffer used for Canvas M-RoPE H2D staging."""
    device = torch.device(device)
    dev_idx = (
        torch.accelerator.current_device_index()
        if device.index is None and device.type in {"cuda", "npu", "xpu"}
        else int(device.index or 0)
    )
    buf = _SHARED_CANVAS_PINNED_BUFFERS.get(dev_idx)
    if buf is None:
        with _SHARED_CANVAS_PINNED_LOCK:
            buf = _SHARED_CANVAS_PINNED_BUFFERS.get(dev_idx)
            if buf is None:
                buf = PinnedHostBuffer(slots=16)
                _SHARED_CANVAS_PINNED_BUFFERS[dev_idx] = buf
    return buf


class DeviceStager:
    """Small per-step host arrays read by the GPU in place, through UVA, with no copy launch.

    The values go into a ring of pinned host slots, and the result is a device
    view of the slot (unified virtual addressing): the kernels that consume it
    read host memory directly. This costs a host ``memcpy`` (~3 us) instead of
    a pinned allocation, a device allocation and a copy launch (~15-50 us).

    A view stays valid until its slot comes around again. The slots form
    groups; leaving a group records an event on the current stream, by which
    time the readers of every result in it are queued there, and a group is
    reused only after its event completes. Readers on other streams can hold a
    result's slot with :meth:`retire`. So a result must be consumed by kernels
    queued before the next call to the same stager (or retired with an event
    that follows its last reader), and must not be kept across steps or used
    inside a CUDA graph capture.
    """

    def __init__(self, dtype: torch.dtype = torch.int64, slots: int = 16, group: int = 4, capacity: int = 1024) -> None:
        assert slots % group == 0 and slots // group >= 2
        self.dtype = dtype
        self._slots = slots
        self._group = group
        self._capacity = [0] * slots
        self._host_np: list[np.ndarray | None] = [None] * slots
        self._view: list[torch.Tensor | None] = [None] * slots
        # (slot, shape) -> device view; shapes repeat while the batch size holds.
        self._shaped: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
        self._fence: list[torch.cuda.Event | None] = [None] * (slots // group)
        self._retired: list[list[torch.cuda.Event]] = [[] for _ in range(slots)]
        self._np_dtype = torch.empty((), dtype=dtype).numpy().dtype
        self._init_capacity = capacity
        self._prev = -1

    def _grow(self, slot: int, n: int, device: torch.device) -> None:
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        capacity = max(self._init_capacity, 1 << (n - 1).bit_length())
        host = torch.empty(capacity, dtype=self.dtype, pin_memory=True)
        self._host_np[slot] = host.numpy()
        with torch.accelerator.device_index(device.index):
            # The view keeps the pinned tensor alive.
            self._view[slot] = get_accelerator_view_from_cpu_tensor(host)
        self._capacity[slot] = capacity
        for key in [key for key in self._shaped if key[0] == slot]:
            del self._shaped[key]

    def retire(self, event: torch.cuda.Event) -> None:
        """Keep the most recent result's slot until ``event`` completes (for readers on other streams)."""
        if self._prev >= 0:
            self._retired[self._prev].append(event)

    def __call__(self, values: np.ndarray | Sequence[int], device: torch.device | str) -> torch.Tensor:
        arr = np.asarray(values, dtype=self._np_dtype)
        if not isinstance(device, torch.device):
            device = torch.device(device)
        if device.type != "cuda" or not is_uva_available():
            return to_device_nonblocking(torch.from_numpy(np.ascontiguousarray(arr)), device)
        if arr.size == 0:
            return torch.empty(arr.shape, dtype=self.dtype, device=device)
        slot = (self._prev + 1) % self._slots
        if slot % self._group == 0:
            if self._prev >= 0:
                # Leaving a group: the readers of all its results are queued on this stream.
                g = self._prev // self._group
                fence = self._fence[g]
                if fence is None:
                    fence = self._fence[g] = torch.cuda.Event()
                fence.record(torch.cuda.current_stream(device))
            fence = self._fence[slot // self._group]
            if fence is not None and not fence.query():
                fence.synchronize()
        retired = self._retired[slot]
        if retired:
            for event in retired:
                event.synchronize()
            retired.clear()
        n = arr.size
        if n > self._capacity[slot]:
            self._grow(slot, n, device)
        host_np = self._host_np[slot]
        assert host_np is not None
        host_np[:n] = arr.reshape(-1)
        self._prev = slot
        key = (slot, arr.shape)
        out = self._shaped.get(key)
        if out is None:
            view = self._view[slot]
            assert view is not None
            out = self._shaped[key] = view[:n].view(arr.shape)
        return out


class HostCopyBatch:
    """Device-to-host copies of one step's outputs behind one host wait.

    ``wait`` waits on an event recorded after the copies, and is free when a
    later sync already covered them. Off CUDA, or without pinned memory,
    :meth:`copy` is the blocking ``tensor.to("cpu")``. A contiguous host tensor
    passes through.
    """

    def __init__(self, pin_memory: bool) -> None:
        self._pin_memory = bool(pin_memory)
        self._event: torch.cuda.Event | None = None

    def copy(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type == "cpu" and not tensor.requires_grad and tensor.is_contiguous():
            return tensor
        tensor = tensor.detach()
        if tensor.device.type != "cuda" or not self._pin_memory:
            return tensor.to("cpu").contiguous()
        host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
        host.copy_(tensor, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.accelerator.current_stream(tensor.device))
        self._event = event
        return host

    def wait(self) -> None:
        event = self._event
        if event is None:
            return
        self._event = None
        if not event.query():
            event.synchronize()
