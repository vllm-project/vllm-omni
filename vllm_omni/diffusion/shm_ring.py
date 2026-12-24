# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Lock-free POSIX shared-memory ring buffer for uint8 HWC images."""

from __future__ import annotations

import atexit
import ctypes
import mmap
import os
import struct
import threading
import time
import uuid
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

_RING_MAGIC = int.from_bytes(b"VOSHMRI1", "little")
_HDR_BYTES = 4096
_SLOT_STRIDE = 64
_MAX_SLOTS = 60

_STATE_FREE = 0
_STATE_WRITING = 1
_STATE_READY = 2
_STATE_READING = 3
_STATE_MASK = 3
_GEN_MASK = (1 << 62) - 1

SHM_RING_IMAGE_KEY = "__shm_ring_image__"

_DEFAULT_RING_SLOTS = 4
_DEFAULT_RING_SLOT_BYTES = 64 * 1024 * 1024
_MIN_SHM_HEADROOM_BYTES = 32 * 1024 * 1024

_Atomics = tuple[
    Callable[[int], int],
    Callable[[int, int], None],
    Callable[[int, int, int], int],
    Callable[[int, int], int],
]

_ATOMICS_CACHE: tuple[Any, _Atomics] | None = None
_REGISTRY_LOCK = threading.Lock()
_PRODUCER_RING: ShmImageRing | None = None
_PRODUCER_RING_PID: int | None = None
_CONSUMER_RINGS: dict[str, ShmImageRing] = {}
_CONSUMER_RING_LIMIT = 16
_LEASE_MAP_LOCK = threading.Lock()
_STORAGE_LEASES: dict[tuple[int, int], weakref.ref[ShmRingArrayLease]] = {}


def _load_atomics() -> _Atomics | None:
    global _ATOMICS_CACHE
    try:
        from vllm_omni.entrypoints.openai.images.streaming_png import load_native_png_lib

        lib = load_native_png_lib(allow_compile=True)
    except ImportError:
        return None
    if lib is None:
        return None
    cached = _ATOMICS_CACHE
    if cached is not None and cached[0] is lib:
        return cached[1]
    try:
        atomics: _Atomics = (
            lib.omni_atomic_load_u64,
            lib.omni_atomic_store_u64,
            lib.omni_atomic_cas_u64,
            lib.omni_atomic_fetch_add_u64,
        )
    except AttributeError:
        return None
    _ATOMICS_CACHE = (lib, atomics)
    return atomics


@dataclass(frozen=True, slots=True)
class SlotRef:
    name: str
    slot_id: int
    gen: int
    height: int
    width: int
    channels: int

    def to_wire_dict(self, *, is_torch: bool = False) -> dict[str, Any]:
        return {
            SHM_RING_IMAGE_KEY: True,
            "name": self.name,
            "slot_id": self.slot_id,
            "gen": self.gen,
            "height": self.height,
            "width": self.width,
            "channels": self.channels,
            "is_torch": is_torch,
        }


@dataclass(slots=True)
class SlotHandle:
    slot_id: int
    gen: int
    height: int
    width: int
    channels: int
    view: np.ndarray

    def copy_from_array(self, array: np.ndarray) -> None:
        np.copyto(self.view, array.reshape(self.view.shape))


class ShmRingArrayLease:
    """Keep a mapped ring slot and its backing mapping alive until collected."""

    def __init__(self, ring: ShmImageRing, slot_id: int, gen: int, view: np.ndarray) -> None:
        self._ring = ring
        self._slot_id = slot_id
        self._gen = gen
        self._owner_pid = os.getpid()
        self._view: np.ndarray | None = view
        self._lock = threading.Lock()
        self._released = False
        self.__array_interface__ = view.__array_interface__

    def release(self) -> bool:
        with self._lock:
            if self._released:
                return False
            self._released = True
        if os.getpid() != self._owner_pid:
            return False
        return self._ring.release(self._slot_id, self._gen)

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass
        self._view = None
        try:
            self._ring._end_lease()
        except Exception:
            pass


def _storage_key(obj: Any) -> tuple[int, int] | None:
    fn = getattr(obj, "untyped_storage", None)
    if not callable(fn):
        return None
    try:
        st = fn()
        return (st._cdata, st.data_ptr())
    except Exception:
        return None


def _find_shm_ring_lease(array: Any) -> ShmRingArrayLease | None:
    seen: set[int] = set()
    cur = array
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ShmRingArrayLease):
            return cur
        key = _storage_key(cur)
        if key is not None:
            with _LEASE_MAP_LOCK:
                ref = _STORAGE_LEASES.get(key)
            if ref is not None and (lease := ref()) is not None:
                return lease
        cur = getattr(cur, "base", None)
    return None


def attach_shm_ring_lease(tensor: Any, lease_or_array: Any) -> Any:
    """Track a tensor's backing SHM ring lease so ``release_shm_ring_array`` can free it."""
    lease = lease_or_array if isinstance(lease_or_array, ShmRingArrayLease) else _find_shm_ring_lease(lease_or_array)
    key = _storage_key(tensor)
    if lease is None or key is None:
        return tensor

    def _evict(
        dead: weakref.ref[ShmRingArrayLease],
        k: tuple[int, int] = key,
        table: dict[tuple[int, int], weakref.ref[ShmRingArrayLease]] = _STORAGE_LEASES,
        lock: threading.Lock = _LEASE_MAP_LOCK,
    ) -> None:
        with lock:
            if table.get(k) is dead:
                table.pop(k, None)

    ref = weakref.ref(lease, _evict)
    with _LEASE_MAP_LOCK:
        _STORAGE_LEASES[key] = ref
    return tensor


def release_shm_ring_array(array: Any) -> bool:
    """Release the ring slot backing a borrowed array or tensor, if any."""
    lease = _find_shm_ring_lease(array)
    return lease.release() if lease is not None else False


class ShmImageRing:
    """Lock-free fixed-slot ``/dev/shm`` ring buffer for zero-copy uint8 image IPC."""

    def __init__(
        self,
        name: str,
        *,
        num_slots: int = _DEFAULT_RING_SLOTS,
        slot_bytes: int = _DEFAULT_RING_SLOT_BYTES,
        create: bool = False,
        prefault: bool = True,
    ) -> None:
        self._fd = -1
        self._mm: mmap.mmap | None = None
        self._base = 0
        self._lease_lock = threading.Lock()
        self._active_leases = 0
        self._close_deferred = False

        if not name or "/" in name or ".." in name or "\x00" in name:
            raise ValueError(f"Invalid SHM image ring name: {name!r}")
        atomics = _load_atomics()
        if atomics is None:
            raise RuntimeError("Cross-process atomic primitives unavailable for ShmImageRing")
        self._load, self._store, self._cas, self._faa = atomics
        self.name = name
        self.path = f"/dev/shm/vllm_omni_img_ring_{self.name}"

        if create:
            if not 1 <= num_slots <= _MAX_SLOTS:
                raise ValueError(f"num_slots must be in [1, {_MAX_SLOTS}], got {num_slots}")
            if slot_bytes <= 0:
                raise ValueError(f"slot_bytes must be positive, got {slot_bytes}")
            self.num_slots = int(num_slots)
            self.slot_bytes = (int(slot_bytes) + 4095) & ~4095
            total = _HDR_BYTES + self.num_slots * self.slot_bytes

        try:
            if create:
                self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
                os.posix_fallocate(self._fd, 0, total)
            else:
                self._fd = os.open(self.path, os.O_RDWR)
                total = os.fstat(self._fd).st_size
                if total < _HDR_BYTES:
                    raise RuntimeError(f"Truncated SHM image ring: {self.path}")

            self._mm = mmap.mmap(self._fd, total, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            probe = ctypes.c_char.from_buffer(self._mm)
            self._base = ctypes.addressof(probe)
            del probe

            if create:
                struct.pack_into("<QQQQ", self._mm, 0, _RING_MAGIC, self.num_slots, self.slot_bytes, 0)
                for i in range(self.num_slots):
                    self._store(self._hdr(i), _STATE_FREE)
                if prefault:
                    data_view = np.frombuffer(self._mm, dtype=np.uint8, count=total - _HDR_BYTES, offset=_HDR_BYTES)
                    data_view[::4096] = 0
                    del data_view
            else:
                magic, num_slots_hdr, slot_bytes_hdr, _ = struct.unpack_from("<QQQQ", self._mm, 0)
                if magic != _RING_MAGIC:
                    raise RuntimeError(f"Invalid SHM image ring magic in {self.path}")
                self.num_slots = int(num_slots_hdr)
                self.slot_bytes = int(slot_bytes_hdr)
                if (
                    not 1 <= self.num_slots <= _MAX_SLOTS
                    or self.slot_bytes <= 0
                    or _HDR_BYTES + self.num_slots * self.slot_bytes > total
                ):
                    raise RuntimeError(f"Invalid SHM image ring geometry in {self.path}")
        except BaseException:
            self.close(unlink=create and self._fd >= 0)
            raise

    def _hdr_offset(self, slot_id: int) -> int:
        return 64 + slot_id * _SLOT_STRIDE

    def _hdr(self, slot_id: int) -> int:
        return self._base + self._hdr_offset(slot_id)

    def _offset(self, slot_id: int) -> int:
        return _HDR_BYTES + slot_id * self.slot_bytes

    def _validate_slot_id(self, slot_id: int) -> None:
        if not 0 <= slot_id < self.num_slots:
            raise ValueError(f"slot_id {slot_id} out of range [0, {self.num_slots})")

    def try_acquire_slot(self, height: int, width: int, channels: int = 3) -> SlotHandle | None:
        h, w, c = int(height), int(width), int(channels)
        if h <= 0 or w <= 0 or c <= 0:
            raise ValueError(f"Image dimensions must be positive, got ({h}, {w}, {c})")
        nbytes = h * w * c
        if nbytes > self.slot_bytes:
            raise ValueError(f"Image size {nbytes}B outside slot capacity (0, {self.slot_bytes}]")

        with self._lease_lock:
            if self._mm is None:
                raise RuntimeError("SHM image ring is closed")
            start = int(self._faa(self._base + 24, 1)) % self.num_slots
            for k in range(self.num_slots):
                sid = (start + k) % self.num_slots
                sg = self._load(self._hdr(sid))
                if (sg & _STATE_MASK) == _STATE_FREE:
                    next_gen = ((sg >> 2) + 1) & _GEN_MASK
                    if self._cas(self._hdr(sid), sg, (next_gen << 2) | _STATE_WRITING):
                        buf = np.frombuffer(self._mm, dtype=np.uint8, count=nbytes, offset=self._offset(sid))
                        return SlotHandle(sid, next_gen, h, w, c, buf.reshape(h, w, c))
        return None

    def acquire_slot(self, height: int, width: int, channels: int = 3, *, timeout: float = 5.0) -> SlotHandle:
        deadline = time.monotonic() + timeout
        while True:
            handle = self.try_acquire_slot(height, width, channels)
            if handle is not None:
                return handle
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out acquiring slot in SHM image ring '{self.name}'")
            time.sleep(0.0001)

    def commit(self, slot: SlotHandle) -> SlotRef:
        self._validate_slot_id(slot.slot_id)
        nbytes = slot.height * slot.width * slot.channels
        writing = (slot.gen << 2) | _STATE_WRITING
        ready = (slot.gen << 2) | _STATE_READY
        with self._lease_lock:
            if self._mm is None:
                raise RuntimeError("SHM image ring is closed")
            hdr = self._hdr(slot.slot_id)
            if self._load(hdr) != writing:
                raise RuntimeError(f"SHM image ring slot {slot.slot_id} (gen={slot.gen}) is not WRITING")
            struct.pack_into(
                "<QQQQ",
                self._mm,
                self._hdr_offset(slot.slot_id) + 8,
                slot.height,
                slot.width,
                slot.channels,
                nbytes,
            )
            if not self._cas(hdr, writing, ready):
                raise RuntimeError(f"SHM image ring slot {slot.slot_id} (gen={slot.gen}) is not WRITING")
        return SlotRef(self.name, slot.slot_id, slot.gen, slot.height, slot.width, slot.channels)

    def _map_slot_locked(self, slot_id: int, gen: int) -> np.ndarray:
        if self._mm is None:
            raise RuntimeError("SHM image ring is closed")
        self._validate_slot_id(slot_id)
        if not self._cas(self._hdr(slot_id), (gen << 2) | _STATE_READY, (gen << 2) | _STATE_READING):
            raise RuntimeError(f"SHM image ring slot {slot_id} (gen={gen}) is not READY")
        h, w, c, _ = struct.unpack_from("<QQQQ", self._mm, self._hdr_offset(slot_id) + 8)
        h, w, c = int(h), int(w), int(c)
        nbytes = h * w * c
        if h <= 0 or w <= 0 or c <= 0 or nbytes > self.slot_bytes:
            self._release_locked(slot_id, gen)
            raise RuntimeError(f"Invalid SHM ring slot payload size {nbytes}B (capacity {self.slot_bytes}B)")
        buf = np.frombuffer(self._mm, dtype=np.uint8, count=nbytes, offset=self._offset(slot_id))
        return buf.reshape(h, w, c)

    def map_slot(self, slot_id: int, gen: int) -> np.ndarray:
        with self._lease_lock:
            return self._map_slot_locked(slot_id, gen)

    def map_slot_borrowed(self, slot_id: int, gen: int) -> np.ndarray:
        with self._lease_lock:
            if self._mm is None or self._close_deferred:
                raise RuntimeError("SHM image ring is closed")
            view = self._map_slot_locked(slot_id, gen)
            self._active_leases += 1
        return np.asarray(ShmRingArrayLease(self, slot_id, gen, view))

    def _end_lease(self) -> None:
        with self._lease_lock:
            self._active_leases -= 1
            should_close = self._close_deferred and self._active_leases == 0
        if should_close:
            self.close(unlink=False)

    def _release_locked(self, slot_id: int, gen: int) -> bool:
        if self._mm is None:
            return False
        self._validate_slot_id(slot_id)
        hdr = self._hdr(slot_id)
        free_val = (gen << 2) | _STATE_FREE
        return any(
            self._cas(hdr, (gen << 2) | state, free_val) for state in (_STATE_READING, _STATE_WRITING, _STATE_READY)
        )

    def release(self, slot_id: int, gen: int) -> bool:
        with self._lease_lock:
            return self._release_locked(slot_id, gen)

    def free_slot_count(self) -> int:
        with self._lease_lock:
            if self._mm is None:
                return 0
            return sum(1 for sid in range(self.num_slots) if (self._load(self._hdr(sid)) & _STATE_MASK) == _STATE_FREE)

    def close_when_idle(self) -> None:
        with self._lease_lock:
            self._close_deferred = True
            if self._active_leases > 0:
                return
        self.close(unlink=False)

    def close(self, *, unlink: bool = False) -> None:
        with self._lease_lock:
            mm, self._mm = self._mm, None
            fd, self._fd = self._fd, -1
            self._base = 0
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                pass
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if unlink:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass

    def __del__(self) -> None:
        try:
            self.close(unlink=False)
        except Exception:
            pass

    def __enter__(self) -> ShmImageRing:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _available_shm_bytes() -> int:
    try:
        st = os.statvfs("/dev/shm")
        return int(st.f_bavail) * int(st.f_frsize)
    except OSError:
        return 0


def get_producer_image_ring(min_slot_bytes: int = 0) -> ShmImageRing | None:
    """Return the process-scoped producer SHM image ring, creating it lazily."""
    global _PRODUCER_RING, _PRODUCER_RING_PID
    if os.getenv("VLLM_OMNI_SHM_IMAGE_RING", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    if _load_atomics() is None:
        return None
    pid = os.getpid()
    with _REGISTRY_LOCK:
        if _PRODUCER_RING is not None and _PRODUCER_RING_PID == pid and _PRODUCER_RING._mm is not None:
            return _PRODUCER_RING if min_slot_bytes <= _PRODUCER_RING.slot_bytes else None

        num_slots = max(1, min(_MAX_SLOTS, int(os.getenv("VLLM_OMNI_SHM_IMAGE_RING_SLOTS", str(_DEFAULT_RING_SLOTS)))))
        env_slot_bytes = int(os.getenv("VLLM_OMNI_SHM_IMAGE_RING_SLOT_BYTES", str(_DEFAULT_RING_SLOT_BYTES)))
        req_slot_bytes = (max(env_slot_bytes, min_slot_bytes, 4096) + 4095) & ~4095
        min_aligned = (max(min_slot_bytes, 4096) + 4095) & ~4095

        avail = _available_shm_bytes()
        if avail <= _MIN_SHM_HEADROOM_BYTES + _HDR_BYTES:
            return None
        budget = avail - _MIN_SHM_HEADROOM_BYTES - _HDR_BYTES
        slot_bytes = min(req_slot_bytes, (budget // num_slots) & ~4095)
        if slot_bytes < min_aligned:
            num_slots = budget // min_aligned
            if num_slots < 1:
                return None
            slot_bytes = min(req_slot_bytes, (budget // num_slots) & ~4095)

        ring: ShmImageRing | None = None
        for _ in range(4):
            try:
                ring = ShmImageRing(
                    f"p{pid}_{uuid.uuid4().hex[:8]}", num_slots=num_slots, slot_bytes=slot_bytes, create=True
                )
                break
            except FileExistsError:
                continue
            except (OSError, RuntimeError):
                return None
        if ring is None:
            return None
        _PRODUCER_RING = ring
        _PRODUCER_RING_PID = pid
        return ring


def _get_consumer_image_ring_locked(name: str) -> ShmImageRing:
    ring = _CONSUMER_RINGS.get(name)
    if ring is not None and ring._mm is not None and not ring._close_deferred:
        _CONSUMER_RINGS[name] = _CONSUMER_RINGS.pop(name)
        return ring
    ring = ShmImageRing(name, create=False)
    if len(_CONSUMER_RINGS) >= _CONSUMER_RING_LIMIT:
        _CONSUMER_RINGS.pop(next(iter(_CONSUMER_RINGS))).close_when_idle()
    _CONSUMER_RINGS[name] = ring
    return ring


def get_consumer_image_ring(name: str) -> ShmImageRing:
    """Open or reuse a consumer-side mapping for producer ring *name*."""
    with _REGISTRY_LOCK:
        return _get_consumer_image_ring_locked(name)


def is_uint8_hwc_image(shape: tuple[int, ...], is_uint8: bool) -> bool:
    return is_uint8 and len(shape) == 3 and shape[0] > 0 and shape[1] > 0 and shape[2] in (1, 3, 4)


def pack_uint8_to_ring(
    shape: tuple[int, int, int],
    nbytes: int,
    write_fn: Callable[[SlotHandle], None],
    *,
    is_torch: bool = False,
) -> dict[str, Any] | None:
    ring = get_producer_image_ring(min_slot_bytes=nbytes)
    if ring is None or nbytes > ring.slot_bytes:
        return None
    slot = ring.try_acquire_slot(*shape)
    if slot is None:
        return None
    try:
        write_fn(slot)
        return ring.commit(slot).to_wire_dict(is_torch=is_torch)
    except BaseException:
        ring.release(slot.slot_id, slot.gen)
        raise


def try_pack_uint8_array_to_ring(array: np.ndarray, *, is_torch: bool = False) -> dict[str, Any] | None:
    if not is_uint8_hwc_image(array.shape, array.dtype == np.uint8):
        return None
    return pack_uint8_to_ring(
        array.shape,
        array.nbytes,
        lambda slot: slot.copy_from_array(np.ascontiguousarray(array)),
        is_torch=is_torch,
    )


def unpack_uint8_array_from_ring(handle: dict[str, Any]) -> np.ndarray:
    name = str(handle["name"])
    slot_id, gen = int(handle["slot_id"]), int(handle["gen"])
    with _REGISTRY_LOCK:
        return _get_consumer_image_ring_locked(name).map_slot_borrowed(slot_id, gen)


def release_ring_handle(handle: dict[str, Any]) -> bool:
    name = handle.get("name")
    if not name:
        return False
    slot_id, gen = int(handle["slot_id"]), int(handle["gen"])
    with _REGISTRY_LOCK:
        if _PRODUCER_RING is not None and _PRODUCER_RING.name == name:
            return _PRODUCER_RING.release(slot_id, gen)
        try:
            return _get_consumer_image_ring_locked(str(name)).release(slot_id, gen)
        except OSError:
            return False


def _cleanup_rings_on_exit() -> None:
    global _PRODUCER_RING, _PRODUCER_RING_PID
    pid = os.getpid()
    with _REGISTRY_LOCK:
        for ring in _CONSUMER_RINGS.values():
            ring.close_when_idle()
        _CONSUMER_RINGS.clear()
        if _PRODUCER_RING is not None:
            _PRODUCER_RING.close(unlink=_PRODUCER_RING_PID == pid)
            _PRODUCER_RING = None
            _PRODUCER_RING_PID = None


def _before_fork() -> None:
    _REGISTRY_LOCK.acquire()


def _after_fork_parent() -> None:
    _REGISTRY_LOCK.release()


def _after_fork_child() -> None:
    global _PRODUCER_RING, _PRODUCER_RING_PID, _LEASE_MAP_LOCK
    try:
        rings = list(_CONSUMER_RINGS.values())
        if _PRODUCER_RING is not None:
            rings.append(_PRODUCER_RING)
        _CONSUMER_RINGS.clear()
        _PRODUCER_RING = None
        _PRODUCER_RING_PID = None
        _STORAGE_LEASES.clear()
        _LEASE_MAP_LOCK = threading.Lock()
        for ring in rings:
            ring._lease_lock = threading.Lock()
            ring.close(unlink=False)
    finally:
        _REGISTRY_LOCK.release()


atexit.register(_cleanup_rings_on_exit)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_fork_parent, after_in_child=_after_fork_child)
