# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""IPC utilities for transferring large tensors via POSIX shared memory.

Used by Hop1 (GPU worker <-> scheduler) to avoid pickling large video tensors
through the MessageQueue. Tensors above ``_SHM_TENSOR_THRESHOLD`` are copied
into a named shared-memory segment; only a lightweight metadata dict is
serialised through the queue.
"""

from __future__ import annotations

import atexit
import mmap
import os
import shutil
import sys
import threading
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from multiprocessing import shared_memory
from typing import Any, TypeGuard

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    FloatVideoConsumer,
    VideoColorModel,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoTransportConstraints,
    VideoValueRange,
)

_SHM_TENSOR_THRESHOLD = 1_000_000  # 1 MB
DIFFUSION_RPC_RESULT_ENVELOPE = "diffusion_rpc_result"
_DIFFUSION_MEDIA_WIRE_TYPE = "diffusion_media_v1"
logger = init_logger(__name__)

# An uncertain CUDA cleanup must not unmap memory still used by the device.
# Retain failed transfers until worker exit and reject further registrations.
_failed_shm_copies: list[tuple[Any, torch.Tensor, torch.Tensor, torch.Stream]] = []

# Sentinel so compute-then-assign packing can tell "field not packed" apart from
# "field packed to None".
_UNSET = object()

_SHM_RING_HEADER_BYTES = 64
_SHM_RING_MAX_SLOT_BYTES = 48 * 1024 * 1024
_SHM_RING_DEFAULT_SLOTS = 4
_SHM_RING_MAX_SLOTS = 16
_SHM_RING_CONSUMER_CACHE_MAX = 64
_SHM_RING_NAME_PREFIX = "vomni_ring_"


def _shm_ring_num_slots() -> int:
    """Return configured SHM ring slot count from ``VLLM_OMNI_DIFFUSION_SHM_RING``."""
    raw = os.environ.get("VLLM_OMNI_DIFFUSION_SHM_RING", "0").strip()
    if not raw:
        return 0
    try:
        val = int(raw)
    except ValueError:
        logger.warning_once(
            "Invalid VLLM_OMNI_DIFFUSION_SHM_RING=%r; keeping SHM ring disabled.",
            raw,
        )
        return 0
    if val < 0:
        logger.warning_once(
            "Invalid VLLM_OMNI_DIFFUSION_SHM_RING=%r; keeping SHM ring disabled.",
            raw,
        )
        return 0
    if val == 0:
        return 0
    if val == 1:
        return _SHM_RING_DEFAULT_SLOTS
    if val > _SHM_RING_MAX_SLOTS:
        logger.warning_once(
            "VLLM_OMNI_DIFFUSION_SHM_RING=%d exceeds max %d; clamping to %d.",
            val,
            _SHM_RING_MAX_SLOTS,
            _SHM_RING_MAX_SLOTS,
        )
        return _SHM_RING_MAX_SLOTS
    return val


class _ProducerRingSlot:
    """Producer-owned pre-faulted POSIX shared-memory slot."""

    __slots__ = ("name", "shm", "capacity")

    def __init__(self, name: str, shm: shared_memory.SharedMemory, capacity: int) -> None:
        self.name = name
        self.shm = shm
        self.capacity = capacity


_PRODUCER_RING_LOCK = threading.Lock()
_PRODUCER_RING_SLOTS: list[_ProducerRingSlot | None] = []
_PRODUCER_RING_CURSOR: int = 0
_PRODUCER_RING_GEN: int = 0
_PRODUCER_RING_ATEXIT_REGISTERED: bool = False

_CONSUMER_RING_LOCK = threading.Lock()
_CONSUMER_RING_SHM_CACHE: OrderedDict[tuple[int | None, int | str], tuple[str, shared_memory.SharedMemory]] = (
    OrderedDict()
)
_CONSUMER_RING_IN_USE: dict[int, int] = {}
_CONSUMER_RING_ATEXIT_REGISTERED: bool = False


def _close_shm_quietly(shm: shared_memory.SharedMemory) -> None:
    """Close a shared-memory mapping, ignoring already-closed or buffer errors."""
    with suppress(OSError, BufferError, ValueError):
        shm.close()


def _unlink_shm_quietly(shm: shared_memory.SharedMemory) -> None:
    """Unlink a shared-memory segment, ignoring missing-segment errors."""
    with suppress(FileNotFoundError, OSError):
        shm.unlink()


def _cleanup_producer_ring_slots() -> None:
    """Close and unlink every producer-owned SHM ring slot."""
    global _PRODUCER_RING_CURSOR
    with _PRODUCER_RING_LOCK:
        slots = list(_PRODUCER_RING_SLOTS)
        _PRODUCER_RING_SLOTS.clear()
        _PRODUCER_RING_CURSOR = 0
    for slot in slots:
        if slot is not None:
            _close_shm_quietly(slot.shm)
            _unlink_shm_quietly(slot.shm)


def release_consumer_shm_ring(owner_pids: set[int] | None = None) -> None:
    """Close cached consumer ring mappings, optionally filtered by producer PIDs.

    Mappings currently inside ``_array_from_shm`` are detached from the cache so
    their in-flight ``finally:`` block closes them once copy-out completes.
    """
    closable: list[shared_memory.SharedMemory] = []
    with _CONSUMER_RING_LOCK:
        if owner_pids is None:
            items = [shm for _, shm in _CONSUMER_RING_SHM_CACHE.values()]
            _CONSUMER_RING_SHM_CACHE.clear()
        else:
            items = []
            for key in [k for k in _CONSUMER_RING_SHM_CACHE if k[0] in owner_pids]:
                _, shm = _CONSUMER_RING_SHM_CACHE.pop(key)
                items.append(shm)
        closable = [shm for shm in items if _CONSUMER_RING_IN_USE.get(id(shm), 0) == 0]
    for shm in closable:
        _close_shm_quietly(shm)


def release_shm_ring() -> None:
    """Close and unlink producer ring slots and clear cached consumer mappings."""
    _cleanup_producer_ring_slots()
    release_consumer_shm_ring()


def _current_resource_tracker_id() -> tuple[int, int] | None:
    """Return ``(st_dev, st_ino)`` of the active ``resource_tracker`` pipe fd.

    In CPython 3.10-3.12 ``spawn`` workers inherit the parent's tracker pipe fd
    while leaving ``_resource_tracker._pid`` as ``None``, so comparing the pipe
    inode accurately detects whether producer and consumer share one tracker.
    """
    try:
        from multiprocessing import resource_tracker

        fd = getattr(resource_tracker._resource_tracker, "_fd", None)
        if not isinstance(fd, int) or fd < 0:
            return None
        st = os.fstat(fd)
        return (st.st_dev, st.st_ino)
    except (ImportError, AttributeError, OSError):
        return None


def _create_producer_ring_slot_locked(slot_idx: int, capacity: int) -> _ProducerRingSlot | None:
    """Allocate, reserve, and pre-fault one producer ring slot under the producer lock."""
    global _PRODUCER_RING_GEN, _PRODUCER_RING_ATEXIT_REGISTERED

    _PRODUCER_RING_GEN += 1
    name = f"{_SHM_RING_NAME_PREFIX}{os.getpid()}_{slot_idx}_{_PRODUCER_RING_GEN}"
    total_size = _SHM_RING_HEADER_BYTES + capacity
    shm: shared_memory.SharedMemory | None = None
    succeeded = False
    try:
        if os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free < total_size:
            return None
        shm = _allocate_shm(total_size, name=name)
        buf = shm.buf
        if buf is None:
            raise OSError("SharedMemory buffer is unavailable")
        pages = np.frombuffer(buf, dtype=np.uint8)
        try:
            pages[:: mmap.PAGESIZE] = 0
        finally:
            del pages
        buf[0] = 0
        succeeded = True
    except (OSError, MemoryError):
        return None
    finally:
        if shm is not None and not succeeded:
            _close_shm_quietly(shm)
            _unlink_shm_quietly(shm)
    if not _PRODUCER_RING_ATEXIT_REGISTERED:
        atexit.register(_cleanup_producer_ring_slots)
        _PRODUCER_RING_ATEXIT_REGISTERED = True
    return _ProducerRingSlot(name=shm.name, shm=shm, capacity=capacity)


def _release_producer_ring_slot(name: str | None) -> None:
    """Reset a producer-owned ring slot's header flag to FREE."""
    if not name:
        return
    with _PRODUCER_RING_LOCK:
        for slot in _PRODUCER_RING_SLOTS:
            if slot is not None and slot.name == name:
                with suppress(BufferError, ValueError, OSError):
                    if slot.shm.buf is not None:
                        slot.shm.buf[0] = 0
                return


def _try_ring_array_to_shm(array: np.ndarray) -> dict[str, object] | None:
    """Pack *array* into a pre-faulted producer ring slot, or return ``None`` to fall back.

    Each slot reserves ``_SHM_RING_HEADER_BYTES`` with byte 0 as a cross-process
    ownership flag (``0=FREE``, ``1=IN_USE``). The producer marks ``IN_USE``
    under ``_PRODUCER_RING_LOCK`` before copying single-threaded with
    ``np.copyto`` so concurrent async forwards are not perturbed. Returns
    ``None`` when the ring is disabled, all slots are busy, ``nbytes`` exceeds
    ``_SHM_RING_MAX_SLOT_BYTES``, or ``/dev/shm`` allocation fails.
    """
    global _PRODUCER_RING_CURSOR
    target_slots = _shm_ring_num_slots()
    nbytes = int(array.nbytes)
    if target_slots <= 0 or nbytes <= 0 or nbytes > _SHM_RING_MAX_SLOT_BYTES:
        return None

    page = mmap.PAGESIZE
    aligned_cap = (nbytes + page - 1) & ~(page - 1)
    acquired: _ProducerRingSlot | None = None
    acquired_idx = -1

    with _PRODUCER_RING_LOCK:
        if len(_PRODUCER_RING_SLOTS) < target_slots:
            _PRODUCER_RING_SLOTS.extend([None] * (target_slots - len(_PRODUCER_RING_SLOTS)))
        scan_len = min(target_slots, len(_PRODUCER_RING_SLOTS))
        for step in range(scan_len):
            idx = (_PRODUCER_RING_CURSOR + step) % scan_len
            slot = _PRODUCER_RING_SLOTS[idx]
            if slot is None:
                created = _create_producer_ring_slot_locked(idx, aligned_cap)
                if created is None:
                    continue
                _PRODUCER_RING_SLOTS[idx] = created
                slot = created
            elif slot.shm.buf is None or slot.shm.buf[0] != 0:
                continue
            elif slot.capacity < nbytes:
                created = _create_producer_ring_slot_locked(idx, aligned_cap)
                if created is None:
                    continue
                old_slot = slot
                _PRODUCER_RING_SLOTS[idx] = created
                slot = created
                _close_shm_quietly(old_slot.shm)
                _unlink_shm_quietly(old_slot.shm)

            slot_buf = slot.shm.buf
            assert slot_buf is not None
            slot_buf[0] = 1
            _PRODUCER_RING_CURSOR = (idx + 1) % scan_len
            acquired = slot
            acquired_idx = idx
            break

    if acquired is None:
        return None

    buf = acquired.shm.buf
    if buf is None:
        _release_producer_ring_slot(acquired.name)
        return None

    succeeded = False
    slice_buf: memoryview | None = None
    target: np.ndarray | None = None
    try:
        slice_buf = buf[_SHM_RING_HEADER_BYTES : _SHM_RING_HEADER_BYTES + nbytes]
        target = np.ndarray(array.shape, dtype=array.dtype, buffer=slice_buf)
        np.copyto(target, array)
        succeeded = True
    finally:
        if target is not None:
            del target
        if slice_buf is not None:
            slice_buf.release()
        if not succeeded:
            _release_producer_ring_slot(acquired.name)

    return {
        "name": acquired.name,
        "shape": list(array.shape),
        "numpy_dtype": str(array.dtype),
        "nbytes": nbytes,
        "offset": _SHM_RING_HEADER_BYTES,
        "ring_slot": True,
        "slot_idx": acquired_idx,
        "owner_pid": os.getpid(),
        "owner_tracker_id": _current_resource_tracker_id(),
    }


def _open_consumer_ring_shm(
    name: str,
    owner_pid: int | None,
    slot_idx: int | None = None,
    owner_tracker_id: tuple[int, int] | None = None,
) -> tuple[tuple[int | None, int | str], shared_memory.SharedMemory]:
    """Open or reuse a cached consumer mapping for a producer ring slot.

    Cache keys are ``(owner_pid, slot_idx)`` so a resized slot immediately
    closes its superseded unlinked mapping instead of retaining ghost
    ``/dev/shm`` pages. On Python <3.13, consumer-side ``resource_tracker``
    unregistration runs only when both sides report non-``None`` unequal
    tracker pipe IDs so shared-tracker ``spawn`` workers retain SIGKILL
    cleanup and never emit double-unregister ``KeyError``s.
    """
    global _CONSUMER_RING_ATEXIT_REGISTERED
    cache_key: tuple[int | None, int | str] = (owner_pid, slot_idx if slot_idx is not None else name)

    with _CONSUMER_RING_LOCK:
        existing = _CONSUMER_RING_SHM_CACHE.get(cache_key)
        if existing is not None:
            existing_name, existing_shm = existing
            if existing_name == name:
                _CONSUMER_RING_SHM_CACHE.move_to_end(cache_key)
                shm_id = id(existing_shm)
                _CONSUMER_RING_IN_USE[shm_id] = _CONSUMER_RING_IN_USE.get(shm_id, 0) + 1
                return cache_key, existing_shm
            _CONSUMER_RING_SHM_CACHE.pop(cache_key, None)
            if _CONSUMER_RING_IN_USE.get(id(existing_shm), 0) == 0:
                _close_shm_quietly(existing_shm)

        if sys.version_info >= (3, 13):
            shm = shared_memory.SharedMemory(name=name, track=False)
            tracked = False
        else:
            shm = shared_memory.SharedMemory(name=name)
            tracked = True
        if tracked and owner_pid is not None and owner_pid != os.getpid():
            consumer_tracker_id = _current_resource_tracker_id()
            if (
                owner_tracker_id is not None
                and consumer_tracker_id is not None
                and owner_tracker_id != consumer_tracker_id
            ):
                with suppress(ImportError, AttributeError, KeyError, OSError, ValueError):
                    from multiprocessing import resource_tracker

                    tracker_name = getattr(shm, "_name", None)
                    if tracker_name:
                        resource_tracker.unregister(tracker_name, "shared_memory")

        if len(_CONSUMER_RING_SHM_CACHE) >= _SHM_RING_CONSUMER_CACHE_MAX:
            for evict_key, (_, evict_shm) in list(_CONSUMER_RING_SHM_CACHE.items()):
                if _CONSUMER_RING_IN_USE.get(id(evict_shm), 0) == 0:
                    _CONSUMER_RING_SHM_CACHE.pop(evict_key, None)
                    _close_shm_quietly(evict_shm)
                    break
            else:
                _CONSUMER_RING_SHM_CACHE.popitem(last=False)

        _CONSUMER_RING_SHM_CACHE[cache_key] = (name, shm)
        shm_id = id(shm)
        _CONSUMER_RING_IN_USE[shm_id] = _CONSUMER_RING_IN_USE.get(shm_id, 0) + 1
        if not _CONSUMER_RING_ATEXIT_REGISTERED:
            atexit.register(release_consumer_shm_ring)
            _CONSUMER_RING_ATEXIT_REGISTERED = True
        return cache_key, shm


def _release_consumer_ring_shm(
    cache_key: tuple[int | None, int | str],
    shm: shared_memory.SharedMemory,
) -> None:
    """Release a ring slot after copy-out completes and close evicted mappings.

    Completing a lock acquire/release cycle before publishing ``buf[0] = 0``
    places a full release-acquire barrier between ``view.copy()`` loads and the
    FREE store on weakly-ordered CPUs such as ARM64.
    """
    with _CONSUMER_RING_LOCK:
        pass
    with _CONSUMER_RING_LOCK:
        with suppress(BufferError, ValueError, OSError):
            if shm.buf is not None:
                shm.buf[0] = 0
        shm_id = id(shm)
        remaining = _CONSUMER_RING_IN_USE.get(shm_id, 1) - 1
        if remaining <= 0:
            _CONSUMER_RING_IN_USE.pop(shm_id, None)
            remaining = 0
        else:
            _CONSUMER_RING_IN_USE[shm_id] = remaining
        current = _CONSUMER_RING_SHM_CACHE.get(cache_key)
        if remaining == 0 and (current is None or current[1] is not shm):
            _close_shm_quietly(shm)


class LingBotRingRGB(np.ndarray):
    """One contiguous RGB chunk sent through the local MP result ring."""


class _SharedMemoryLease:
    """Keep an unlinked shared-memory mapping alive while array views use it."""

    def __init__(self, shm: Any, array: np.ndarray) -> None:
        self.shm = shm
        self.__array_interface__ = array.__array_interface__

    def __del__(self) -> None:
        # No contextlib.suppress: module globals may already be gone when a
        # borrowed tensor is collected during interpreter shutdown.
        try:
            self.shm.close()
        except BufferError:
            pass


def _shm_fd(shm: shared_memory.SharedMemory) -> int:
    fd = getattr(shm, "_fd", None)
    if fd is None:
        raise OSError("SharedMemory does not expose a POSIX file descriptor")
    return fd


def _allocate_shm(size: int, *, name: str | None = None) -> shared_memory.SharedMemory:
    """Reserve Linux tmpfs space before any writer can fault in pages."""
    shm = shared_memory.SharedMemory(name=name, create=True, size=size)
    try:
        if sys.platform == "linux" or hasattr(os, "posix_fallocate"):
            reserve = getattr(os, "posix_fallocate", None)
            if reserve is None:
                raise OSError("Cannot reserve POSIX shared memory")
            reserve(_shm_fd(shm), 0, size)
        return shm
    except BaseException:
        shm.close()
        shm.unlink()
        raise


class StreamingVideoSHM:
    """Prepare one single-use segment ahead of a streaming RGB chunk.

    The worker serializes packing and cleanup. The helper never reads model
    data or publishes a handle. A slow consumer may keep any published view.
    """

    def __init__(self) -> None:
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1, thread_name_prefix="VideoSHM")
        self._pending: Future[shared_memory.SharedMemory] | None = None

    @staticmethod
    def _prepare(size: int) -> shared_memory.SharedMemory:
        shm = _allocate_shm(size)
        try:
            np.ndarray(size, dtype=np.uint8, buffer=shm.buf)[:: mmap.PAGESIZE] = 0
        except BaseException:
            shm.close()
            shm.unlink()
            raise
        return shm

    def _take(self, size: int | None) -> shared_memory.SharedMemory | None:
        if self._pending is None:
            return None
        try:
            shm = self._pending.result()
        except (MemoryError, OSError):
            self._pending = None
            logger.debug("Could not reserve streaming SHM", exc_info=True)
            return None
        if size is not None and (shm.size == size or (sys.platform == "linux" and shm.size > size)):
            self._pending = None
            return shm
        shm.close()
        with suppress(FileNotFoundError):
            shm.unlink()
        self._pending = None
        return None

    def discard(self) -> None:
        """Release the unpublished segment, keeping the helper for later streams."""
        self._take(None)

    def _prefetch(self, size: int) -> None:
        if self._executor is None or not hasattr(os, "posix_fallocate"):
            return
        pending: Future[shared_memory.SharedMemory] = Future()

        def prepare() -> None:
            if not pending.set_running_or_notify_cancel():
                return
            try:
                pending.set_result(self._prepare(size))
            except BaseException as exc:
                pending.set_exception(exc)

        try:
            self._pending = pending
            self._executor.submit(prepare)
        except BaseException as exc:
            if pending.cancel():
                self._pending = None
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
            self.discard()
            if not isinstance(exc, RuntimeError):
                raise
            logger.debug("Video SHM executor unavailable", exc_info=True)

    def pack(self, array: np.ndarray, *, finished: bool) -> dict[str, Any]:
        size = array.nbytes
        handle = _array_to_shm(np.ascontiguousarray(array), shm=self._take(size), use_ring=False)
        try:
            try:
                free = shutil.disk_usage("/dev/shm").free
            except OSError:
                return handle
            if free >= 4 * size:
                handle["borrow_on_unpack"] = True
                if not finished:
                    self._prefetch(size)
            return handle
        except BaseException:
            _unlink_shm_handle(handle)
            raise

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self.discard()


def _new_shm_array(
    shape: tuple[int, ...], dtype: np.dtype, shm: shared_memory.SharedMemory | None = None
) -> tuple[shared_memory.SharedMemory, np.ndarray, dict[str, Any]]:
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if shm is None:
        shm = _allocate_shm(nbytes)
    array = np.ndarray(shape, dtype=dtype, buffer=shm.buf[:nbytes])
    handle = {
        "name": shm.name,
        "shape": list(shape),
        "numpy_dtype": str(dtype),
        "nbytes": nbytes,
    }
    return shm, array, handle


def _array_to_shm(
    array: np.ndarray,
    *,
    shm: shared_memory.SharedMemory | None = None,
    use_ring: bool = True,
) -> dict[str, Any]:
    """Copy a contiguous NumPy-compatible array into shared memory."""
    if array.dtype.hasobject:
        raise TypeError("NumPy object arrays cannot be transferred through raw shared memory")

    shrink = shm is not None and shm.size > array.nbytes
    if shm is None:
        array = np.ascontiguousarray(array)
        if use_ring:
            ring_handle = _try_ring_array_to_shm(array)
            if ring_handle is not None:
                return ring_handle
    shm, shm_array, handle = _new_shm_array(array.shape, array.dtype, shm)
    try:
        try:
            # Single-threaded on purpose: this runs on the async output thread
            # while the next forward launches kernels, so it must not wake the
            # intra-op thread pool.
            np.copyto(shm_array, array)
            if shrink:
                os.ftruncate(_shm_fd(shm), array.nbytes)
        finally:
            del shm_array
            shm.close()
    except BaseException:
        # The caller cannot track this segment until we return its handle.
        shm.unlink()
        raise
    return handle


def _array_from_shm(handle: dict[str, Any]) -> np.ndarray:
    """Materialize or borrow an array from shared memory and release/unlink it."""
    if handle.get("ring_slot"):
        name = handle["name"]
        offset = int(handle.get("offset", _SHM_RING_HEADER_BYTES))
        nbytes = int(handle["nbytes"])
        shape = handle["shape"]
        dtype = np.dtype(handle["numpy_dtype"])
        cache_key, shm = _open_consumer_ring_shm(
            name,
            handle.get("owner_pid"),
            handle.get("slot_idx"),
            handle.get("owner_tracker_id"),
        )
        slice_buf: memoryview | None = None
        view: np.ndarray | None = None
        try:
            buf = shm.buf
            if buf is None:
                raise RuntimeError(f"Ring shared memory segment {name!r} is closed")
            slice_buf = buf[offset : offset + nbytes]
            view = np.ndarray(shape, dtype=dtype, buffer=slice_buf)
            return view.copy()
        finally:
            if view is not None:
                del view
            if slice_buf is not None:
                slice_buf.release()
            _release_consumer_ring_shm(cache_key, shm)
    shm = shared_memory.SharedMemory(name=handle["name"])
    array = np.ndarray(
        handle["shape"],
        dtype=np.dtype(handle["numpy_dtype"]),
        buffer=shm.buf[: handle["nbytes"]],
    )
    if handle.get("borrow_on_unpack"):
        # A base owner survives np.asarray(), slicing, and torch.from_numpy().
        # An ndarray subclass attribute does not survive np.asarray().
        borrowed = np.asarray(_SharedMemoryLease(shm, array))
        shm.unlink()
        return borrowed
    try:
        return array.copy()
    finally:
        del array
        shm.close()
        shm.unlink()


def _cuda_registered_shm_copy(tensor: torch.Tensor, d2h_stream: torch.Stream) -> dict[str, Any]:
    """Copy a CUDA tensor directly into a CUDA-registered POSIX SHM segment."""
    if _failed_shm_copies:
        raise RuntimeError("A previous registered SHM transfer failed CUDA cleanup; restart the worker")
    original_dtype = tensor.dtype
    source = tensor.detach()
    # NumPy has no BF16 dtype. Transfer the original bits, without allocating
    # an FP32 accelerator tensor or converting the borrowed CPU result.
    if original_dtype == torch.bfloat16:
        numpy_dtype = np.dtype(np.uint16)
    else:
        numpy_dtype = torch.empty((), dtype=source.dtype).numpy().dtype
    cudart = torch.cuda.cudart()
    shm, shm_array, handle = _new_shm_array(tuple(source.shape), numpy_dtype)
    pointer = shm_array.ctypes.data
    host_tensor = None
    registered = False
    succeeded = False
    try:
        host_tensor = torch.from_numpy(shm_array).view(original_dtype)
        error = cudart.cudaHostRegister(pointer, handle["nbytes"], 0)
        if int(error) != 0:
            raise RuntimeError(f"cudaHostRegister failed: {cudart.cudaGetErrorString(error)}")
        registered = True
        old_stream = torch.accelerator.current_stream()
        torch.accelerator.set_stream(d2h_stream)
        try:
            host_tensor.copy_(source, non_blocking=True)
        finally:
            torch.accelerator.set_stream(old_stream)
        d2h_stream.synchronize()
        error = cudart.cudaHostUnregister(pointer)
        if int(error) != 0:
            raise RuntimeError(f"cudaHostUnregister failed: {cudart.cudaGetErrorString(error)}")
        registered = False
        handle["borrow_on_unpack"] = True
        handle.update(
            {
                "__tensor_shm__": True,
                "torch_dtype": str(original_dtype),
                "torch_dtype_view": original_dtype == torch.bfloat16,
            }
        )
        succeeded = True
        return handle
    finally:
        if registered:
            try:
                # A copy may have been enqueued before a later operation failed.
                d2h_stream.synchronize()
                error = cudart.cudaHostUnregister(pointer)
                if int(error) != 0:
                    raise RuntimeError(f"cudaHostUnregister failed: {cudart.cudaGetErrorString(error)}")
                registered = False
            except Exception:
                assert host_tensor is not None
                _failed_shm_copies.append((shm, host_tensor, source, d2h_stream))
                logger.exception("Retaining registered SHM after CUDA cleanup failure; worker restart required")
        del host_tensor, shm_array
        if not registered:
            shm.close()
        if not succeeded:
            shm.unlink()


def _unlink_shm_handle(handle: dict[str, Any]) -> None:
    """Best-effort removal of a shared-memory segment created during packing."""
    if handle.get("ring_slot"):
        _release_producer_ring_slot(handle.get("name"))
        return
    name = handle.get("name")
    if not name:
        return
    try:
        shm = shared_memory.SharedMemory(name=name)
    except FileNotFoundError:
        return
    try:
        shm.close()
    finally:
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


def _unlink_shm_handles(handles: list[dict[str, Any]]) -> None:
    for handle in handles:
        try:
            _unlink_shm_handle(handle)
        except Exception:
            # Cleanup is best-effort; never mask the original packing failure.
            pass


def _allocate_d2h_buffer(tensor: torch.Tensor) -> torch.Tensor:
    try:
        return torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=PIN_MEMORY)
    except RuntimeError as exc:
        # Ascend can run out of free pages for pinned host allocations.
        # A pageable buffer can still carry the same data.
        message = str(exc)
        if "MallocHost" not in message and "out of memory" not in message.lower():
            raise
        logger.warning_once(
            "Pinned host buffer unavailable for shape=%s dtype=%s; copying through pageable memory.",
            tuple(tensor.shape),
            tensor.dtype,
        )
        return torch.empty(tensor.shape, dtype=tensor.dtype)


def _tensor_to_shm(
    tensor: torch.Tensor,
    d2h_stream: torch.Stream | None = None,
    created: list[dict[str, Any]] | None = None,
    *,
    enable_registered_shm: bool = False,
) -> dict[str, Any]:
    """Copy a tensor into POSIX shared memory and return a metadata handle.

    The shared memory segment remains alive after this call (the local fd is
    closed, but the segment persists until ``_tensor_from_shm`` unlinks it).

    If *d2h_stream* is provided, the D2H copy uses ``copy_()`` into host
    memory pinned per the platform flag ``PIN_MEMORY`` on that stream instead
    of the synchronous ``.cpu()`` path.  The caller must synchronize
    *d2h_stream* after all tensors are packed.
    """
    original_dtype = tensor.dtype
    if (
        d2h_stream is not None
        and enable_registered_shm
        and tensor.device.type == "cuda"
        # ROCm also uses the "cuda" device type, but not this CUDA runtime API.
        and torch.version.cuda is not None
    ):
        handle = _cuda_registered_shm_copy(tensor, d2h_stream)
        if created is not None:
            created.append(handle)
        return handle
    if d2h_stream is not None and tensor.device.type != "cpu":
        with d2h_stream:
            source = tensor.detach()
            cpu = _allocate_d2h_buffer(source)
            cpu.copy_(source, non_blocking=True)
        d2h_stream.synchronize()
        tensor = cpu
    else:
        tensor = tensor.detach().cpu().contiguous()
    # NumPy has no bfloat16: transfer the original bits as uint16 and view them
    # back on unpack, instead of widening to (and narrowing from) fp32 on the host.
    bf16_view = original_dtype == torch.bfloat16
    if bf16_view:
        tensor = tensor.view(torch.uint16)
    handle = _array_to_shm(tensor.numpy())
    handle.update(
        {
            # The plain path is always copied out and unlinked on unpack, even
            # when enable_registered_shm is set, so /dev/shm holds the payload
            # only in flight. Only the CUDA-registered path above borrows.
            "__tensor_shm__": True,
            "torch_dtype": str(original_dtype),
            "torch_dtype_view": bf16_view,
        }
    )
    if created is not None:
        created.append(handle)
    return handle


def _tensor_from_shm(handle: dict[str, Any]) -> torch.Tensor:
    """Reconstruct a tensor from a shared-memory handle and free the segment."""
    tensor = torch.from_numpy(_array_from_shm(handle))
    if handle.get("torch_dtype_view"):
        # NumPy has no bfloat16, so bf16 payloads cross as their raw uint16
        # bits; view them back. Every other dtype already round-trips as is.
        tensor = tensor.view(getattr(torch, handle["torch_dtype"].removeprefix("torch.")))
    return tensor


def _pack_tensor_if_large(
    val: torch.Tensor,
    d2h_stream: torch.Stream | None = None,
    created: list[dict[str, Any]] | None = None,
    *,
    enable_registered_shm: bool = False,
) -> torch.Tensor | dict:
    """Replace a tensor with an SHM handle if it exceeds the threshold.

    Batch outputs are split into per-request views that share one storage.
    Pickle serializes a view's whole storage, so a batch of small views costs
    the full batch tensor once per request. Size the decision on the storage
    to keep those views off the wire; packing copies just the view.

    Tensors below the threshold are pickled inline. On platforms whose
    ``supports_device_tensor_ipc()`` is False, device tensors are moved to CPU
    first, so the receiver gets CPU tensors for every size, as it does for SHM
    handles, and never unpickles onto the accelerator.
    """
    view_bytes = val.nelement() * val.element_size()
    try:
        storage_bytes = val.untyped_storage().nbytes()
    except Exception:
        storage_bytes = view_bytes
    if max(view_bytes, storage_bytes) > _SHM_TENSOR_THRESHOLD:
        return _tensor_to_shm(val, d2h_stream=d2h_stream, created=created, enable_registered_shm=enable_registered_shm)
    if val.device.type != "cpu":
        from vllm_omni.platforms import current_omni_platform

        if not current_omni_platform.supports_device_tensor_ipc():
            return val.detach().cpu().contiguous()
    return val


def _ndarray_to_shm(
    array: np.ndarray,
    created: list[dict[str, Any]] | None = None,
    *,
    video_shm: StreamingVideoSHM | None = None,
    finished: bool = True,
) -> dict[str, Any]:
    """Copy a NumPy array into POSIX shared memory."""
    if video_shm is not None and array.dtype == np.uint8 and array.ndim == 4 and array.shape[-1] == 3:
        handle = video_shm.pack(array, finished=finished)
    else:
        handle = _array_to_shm(array)
    handle["__ndarray_shm__"] = True
    if created is not None:
        created.append(handle)
    return handle


def _ndarray_from_shm(handle: dict[str, Any]) -> np.ndarray:
    """Reconstruct a NumPy array from shared memory and free the segment."""
    return _array_from_shm(handle)


def _pack_value_if_large(
    val: object,
    d2h_stream: torch.Stream | None = None,
    created: list[dict[str, Any]] | None = None,
    video_shm: StreamingVideoSHM | None = None,
    finished: bool = True,
) -> object:
    """Recursively replace large tensors with SHM handles.

    Walks the container shapes pipelines return as ``DiffusionOutput.output``:
    bare tensors, dicts (e.g. Cosmos3 ``{"image"/"video": ...}``), and
    tuples/lists (e.g. LTX2 ``(video, audio)``). Other values pass
    through unchanged. ``_unpack_if_shm_handle`` must mirror these shapes — keep
    the two in sync.
    """
    if isinstance(val, torch.Tensor):
        return _pack_tensor_if_large(val, d2h_stream=d2h_stream, created=created)
    if isinstance(val, LingBotRingRGB):
        if (
            val.dtype != np.uint8
            or not val.flags.c_contiguous
            or val.shape
            not in (
                (9, 480, 832, 3),
                (12, 480, 832, 3),
            )
        ):
            raise ValueError("Unexpected LingBot ring RGB shape, layout or dtype.")
        return np.asarray(val)
    if isinstance(val, np.ndarray):
        return (
            _ndarray_to_shm(val, created=created, video_shm=video_shm, finished=finished)
            if not val.dtype.hasobject and val.nbytes > _SHM_TENSOR_THRESHOLD
            else val
        )

    def pack(item: object) -> object:
        return _pack_value_if_large(
            item, d2h_stream=d2h_stream, created=created, video_shm=video_shm, finished=finished
        )

    if isinstance(val, dict):
        return {key: pack(value) for key, value in val.items()}
    if isinstance(val, list):
        return [pack(item) for item in val]
    if isinstance(val, tuple):
        return tuple(pack(item) for item in val)
    return val


def _unpack_if_shm_handle(val: object) -> object:
    """Reconstruct tensors from SHM handles, mirroring ``_pack_value_if_large``."""
    if isinstance(val, dict) and val.get("__tensor_shm__"):
        return _tensor_from_shm(val)
    if isinstance(val, dict) and val.get("__ndarray_shm__"):
        return _ndarray_from_shm(val)
    if isinstance(val, dict):
        return {key: _unpack_if_shm_handle(value) for key, value in val.items()}
    if isinstance(val, list):
        return [_unpack_if_shm_handle(item) for item in val]
    if isinstance(val, tuple):
        return tuple(_unpack_if_shm_handle(item) for item in val)
    return val


def _pack_diffusion_media(
    media: DiffusionMediaOutput,
    *,
    d2h_stream: torch.Stream | None,
    created: list[dict[str, Any]] | None = None,
    enable_registered_shm: bool = False,
) -> dict[str, Any]:
    media.validate()
    if not media.prepared_for_transport:
        raise ValueError("Diffusion media must be prepared before IPC packing")
    video = media.video
    packed_tensor = _pack_tensor_if_large(
        video.tensor, d2h_stream=d2h_stream, created=created, enable_registered_shm=enable_registered_shm
    )
    if isinstance(packed_tensor, torch.Tensor) and packed_tensor.device.type != "cpu":
        packed_tensor = packed_tensor.detach().cpu().contiguous()
    return {
        "__type__": _DIFFUSION_MEDIA_WIRE_TYPE,
        "schema_version": video.schema_version,
        "prepared_for_transport": True,
        "metadata": media.metadata,
        "video": {
            "tensor": packed_tensor,
            "layout": video.spec.layout.value,
            "encoding": video.spec.encoding.value,
            "value_range": video.spec.value_range.value,
            "color_model": video.spec.color_model.value,
            "preserve_input_dtype": video.spec.preserve_input_dtype,
            "pending_float_consumers": sorted(consumer.value for consumer in video.constraints.pending_float_consumers),
        },
    }


def _unpack_diffusion_media(packed: dict[str, Any]) -> DiffusionMediaOutput:
    if packed.get("__type__") != _DIFFUSION_MEDIA_WIRE_TYPE:
        raise ValueError("Invalid diffusion media wire payload")
    video_payload = packed.get("video")
    if not isinstance(video_payload, dict):
        raise ValueError("Diffusion media wire payload is missing video metadata")
    tensor = _unpack_if_shm_handle(video_payload.get("tensor"))
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("Diffusion media wire payload contains an invalid video tensor")
    schema_version = packed.get("schema_version")
    if schema_version != 1:
        raise ValueError(f"Unsupported video media schema version: {schema_version}")
    if packed.get("prepared_for_transport") is not True:
        raise ValueError("Diffusion media wire payload was not prepared for transport")
    media = DiffusionMediaOutput(
        video=VideoMediaOutput(
            tensor=tensor,
            spec=VideoTensorSpec(
                layout=VideoTensorLayout(video_payload["layout"]),
                encoding=VideoTensorEncoding(video_payload["encoding"]),
                value_range=VideoValueRange(video_payload["value_range"]),
                color_model=VideoColorModel(video_payload["color_model"]),
                preserve_input_dtype=video_payload.get("preserve_input_dtype", False),
            ),
            constraints=VideoTransportConstraints(
                pending_float_consumers=frozenset(
                    FloatVideoConsumer(value) for value in video_payload.get("pending_float_consumers", [])
                )
            ),
            schema_version=1,
        ),
        prepared_for_transport=True,
        metadata=packed.get("metadata", {}),
    )
    media.validate()
    return media


def _pack_diffusion_fields(
    output: DiffusionOutput,
    d2h_stream: torch.Stream | None = None,
    created: list[dict[str, Any]] | None = None,
    pending_updates: list[tuple[DiffusionOutput, str, object]] | None = None,
    *,
    enable_registered_shm: bool = False,
    video_shm: StreamingVideoSHM | None = None,
) -> DiffusionOutput:
    if output.media is not None and output.output is not None:
        raise ValueError("DiffusionOutput cannot contain both media and legacy output")
    if output.media is not None and not isinstance(output.media, DiffusionMediaOutput):
        raise TypeError(f"DiffusionOutput.media must be DiffusionMediaOutput, got {type(output.media).__name__}")

    # Pack into locals first so a mid-payload failure leaves ``output`` unmutated
    # (never enqueue a half-packed object); the caller unlinks any SHM segments
    # accumulated in ``created`` on failure.
    packed_output = _UNSET
    if enable_registered_shm and output.video_output_index is not None:
        index = output.video_output_index
        values = output.output
        if not isinstance(values, tuple) or type(index) is not int or not 0 <= index < len(values):
            raise ValueError("video_output_index must identify a video tensor in the legacy output tuple")
        if not isinstance(values[index], torch.Tensor):
            raise TypeError("The legacy video output must be a tensor")
        packed_output = tuple(
            _pack_tensor_if_large(value, d2h_stream=d2h_stream, created=created, enable_registered_shm=True)
            if position == index
            else _pack_value_if_large(value, d2h_stream=d2h_stream, created=created)
            for position, value in enumerate(values)
        )
    elif output.output is not None:
        if video_shm is not None and (not output.finished or output.chunk_index > 0):
            packed_output = _pack_value_if_large(
                output.output, d2h_stream=d2h_stream, created=created, video_shm=video_shm, finished=output.finished
            )
        else:
            packed_output = _pack_value_if_large(output.output, d2h_stream=d2h_stream, created=created)
    packed_media = _UNSET
    if output.media is not None:
        packed_media = _pack_diffusion_media(
            output.media, d2h_stream=d2h_stream, created=created, enable_registered_shm=enable_registered_shm
        )
    packed_latents = _UNSET
    if isinstance(output.trajectory_latents, torch.Tensor):
        packed_latents = _pack_tensor_if_large(output.trajectory_latents, d2h_stream=d2h_stream, created=created)
    packed_timesteps = _UNSET
    if isinstance(output.trajectory_timesteps, torch.Tensor):
        packed_timesteps = _pack_tensor_if_large(output.trajectory_timesteps, d2h_stream=d2h_stream, created=created)
    packed_log_probs = _UNSET
    if isinstance(output.trajectory_log_probs, torch.Tensor):
        packed_log_probs = _pack_tensor_if_large(output.trajectory_log_probs, d2h_stream=d2h_stream, created=created)

    updates = [
        (output, field_name, value)
        for field_name, value in (
            ("output", packed_output),
            ("media", packed_media),
            ("trajectory_latents", packed_latents),
            ("trajectory_timesteps", packed_timesteps),
            ("trajectory_log_probs", packed_log_probs),
        )
        if value is not _UNSET
    ]
    if pending_updates is None:
        for target, field_name, value in updates:
            setattr(target, field_name, value)
    else:
        pending_updates.extend(updates)
    return output


def _is_rpc_result_envelope(output: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(output, dict) and output.get("type") == DIFFUSION_RPC_RESULT_ENVELOPE


def pack_diffusion_output_shm(
    output: object,
    d2h_stream: torch.Stream | None = None,
    *,
    enable_registered_shm: bool = False,
    video_shm: StreamingVideoSHM | None = None,
) -> object:
    """Replace large tensors in diffusion worker outputs with SHM handles.

    Supports a bare ``DiffusionOutput``, a wrapper object carrying one in
    ``.result`` (for example ``RunnerOutput``), an RPC result envelope carrying
    the diffusion output in ``["result"]``, a batch wrapper carrying
    ``RunnerOutput`` objects in ``.runner_outputs``, or a DP-tagged dict
    ``{"dp_rank": int, "output": DiffusionOutput}`` used by DP multi-concurrency.

    If *d2h_stream* is provided, D2H copies use that stream (non-blocking on
    the default stream).  The caller must synchronize *d2h_stream* afterward.

    ``enable_registered_shm`` opts explicitly identified video tensors into
    direct CUDA-to-SHM transfer and borrowed CPU views. Other payloads, and
    opted-in tensors that fall back to the plain path (non-CUDA devices, host
    tensors, or no *d2h_stream*), keep their existing transport: copied out
    and unlinked on unpack, so /dev/shm holds them only in flight.
    Registration is per transfer, without pooling.

    With *video_shm*, streaming THWC uint8 arrays may borrow their mapping
    through the last consumer view. All other arrays retain copy-on-unpack.

    Packing is failure-atomic: every SHM segment created during the call is
    tracked and unlinked if any part of the payload fails to pack, and field
    mutations are committed only after the complete payload succeeds.
    """
    created: list[dict[str, Any]] = []
    pending_updates: list[tuple[DiffusionOutput, str, object]] = []
    try:
        packed = _pack_output_shm(
            output,
            d2h_stream=d2h_stream,
            created=created,
            pending_updates=pending_updates,
            video_shm=video_shm,
            enable_registered_shm=enable_registered_shm,
        )
    except BaseException:
        _unlink_shm_handles(created)
        if video_shm is not None:
            video_shm.discard()
        raise

    # Commit mutations only after every field and batch entry packed. Until
    # this point, a failure leaves the complete caller-owned payload untouched.
    for target, field_name, value in pending_updates:
        setattr(target, field_name, value)
    return packed


def _iter_diffusion_outputs(output: object) -> Iterator[DiffusionOutput]:
    """Yield every packable ``DiffusionOutput`` leaf in a worker payload."""
    if isinstance(output, DiffusionOutput):
        yield output
        return

    # DP multi-concurrency: {"dp_rank": int, "output": DiffusionOutput}
    if isinstance(output, dict) and "dp_rank" in output and "output" in output:
        inner = output["output"]
        if isinstance(inner, DiffusionOutput):
            yield inner
        return

    if _is_rpc_result_envelope(output):
        yield from _iter_diffusion_outputs(output.get("result"))
        return

    result = getattr(output, "result", None)
    if isinstance(result, DiffusionOutput):
        yield result

    runner_outputs = getattr(output, "runner_outputs", None)
    if isinstance(runner_outputs, list):
        for runner_output in runner_outputs:
            yield from _iter_diffusion_outputs(runner_output)


def payload_carries_typed_media(output: object) -> bool:
    """True if *output* carries any typed ``DiffusionOutput.media`` payload."""
    return any(item.media is not None for item in _iter_diffusion_outputs(output))


def _pack_output_shm(
    output: object,
    *,
    d2h_stream: torch.Stream | None,
    created: list[dict[str, Any]],
    pending_updates: list[tuple[DiffusionOutput, str, object]],
    enable_registered_shm: bool = False,
    video_shm: StreamingVideoSHM | None = None,
) -> object:
    transport_options: dict[str, Any] = {"enable_registered_shm": True} if enable_registered_shm else {}
    if video_shm is not None:
        transport_options["video_shm"] = video_shm
    for item in _iter_diffusion_outputs(output):
        _pack_diffusion_fields(
            item,
            d2h_stream=d2h_stream,
            created=created,
            pending_updates=pending_updates,
            **transport_options,
        )
        if video_shm is not None and (item.finished or item.aborted or item.error is not None):
            video_shm.discard()
    return output


def _unpack_diffusion_fields(output: DiffusionOutput) -> DiffusionOutput:
    output.output = _unpack_if_shm_handle(output.output)
    if isinstance(output.media, dict):
        output.media = _unpack_diffusion_media(output.media)
    output.trajectory_latents = _unpack_if_shm_handle(output.trajectory_latents)
    output.trajectory_timesteps = _unpack_if_shm_handle(output.trajectory_timesteps)
    output.trajectory_log_probs = _unpack_if_shm_handle(output.trajectory_log_probs)
    return output


def _discard_shm_handle(handle: dict[str, object]) -> None:
    """Release a consumer-received SHM handle without copying payload bytes."""
    if handle.get("ring_slot"):
        name = handle.get("name")
        if not isinstance(name, str) or not name:
            return
        owner_pid = handle.get("owner_pid")
        slot_idx = handle.get("slot_idx")
        owner_tracker_id = handle.get("owner_tracker_id")
        tracker_id = (
            owner_tracker_id
            if (
                isinstance(owner_tracker_id, tuple)
                and len(owner_tracker_id) == 2
                and isinstance(owner_tracker_id[0], int)
                and isinstance(owner_tracker_id[1], int)
            )
            else None
        )
        try:
            cache_key, shm = _open_consumer_ring_shm(
                name,
                owner_pid if isinstance(owner_pid, int) else None,
                slot_idx if isinstance(slot_idx, int) else None,
                tracker_id,
            )
        except OSError:
            return
        _release_consumer_ring_shm(cache_key, shm)
        return
    _unlink_shm_handle(handle)


def _discard_if_shm_handle(val: object) -> None:
    """Recursively release SHM handles inside *val* without copying data."""
    if isinstance(val, dict):
        if val.get("__tensor_shm__") or val.get("__ndarray_shm__"):
            _discard_shm_handle(val)
            return
        if val.get("__type__") == _DIFFUSION_MEDIA_WIRE_TYPE:
            video = val.get("video")
            if isinstance(video, dict):
                _discard_if_shm_handle(video.get("tensor"))
            return
        for value in val.values():
            _discard_if_shm_handle(value)
        return
    if isinstance(val, (list, tuple)):
        for item in val:
            _discard_if_shm_handle(item)


def discard_diffusion_output_shm(output: object) -> None:
    """Release SHM handles carried by a discarded worker payload without unpacking.

    Mirrors ``unpack_diffusion_output_shm`` across bare ``DiffusionOutput``
    objects, DP-tagged dicts, RPC result envelopes, ``RunnerOutput``, and
    ``BatchRunnerOutput``. Ring slots are returned to ``FREE`` via consumer
    release (never unlinked); one-shot segments are unlinked.
    """
    for item in _iter_diffusion_outputs(output):
        _discard_if_shm_handle(item.output)
        _discard_if_shm_handle(item.media)
        _discard_if_shm_handle(item.trajectory_latents)
        _discard_if_shm_handle(item.trajectory_timesteps)
        _discard_if_shm_handle(item.trajectory_log_probs)


def unpack_diffusion_output_shm(output: object) -> object:
    """Reconstruct tensors from SHM handles in diffusion worker outputs."""
    if isinstance(output, DiffusionOutput):
        return _unpack_diffusion_fields(output)

    # DP multi-concurrency: {"dp_rank": int, "output": DiffusionOutput}
    if isinstance(output, dict) and "dp_rank" in output and "output" in output:
        inner = output["output"]
        if isinstance(inner, DiffusionOutput):
            output["output"] = _unpack_diffusion_fields(inner)
        return output

    if _is_rpc_result_envelope(output):
        result = output.get("result")
        output["result"] = unpack_diffusion_output_shm(result)
        return output

    result = getattr(output, "result", None)
    if isinstance(result, DiffusionOutput):
        setattr(output, "result", _unpack_diffusion_fields(result))

    runner_outputs = getattr(output, "runner_outputs", None)
    if isinstance(runner_outputs, list):
        for runner_output in runner_outputs:
            unpack_diffusion_output_shm(runner_output)
    return output
