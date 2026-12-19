# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded pinned-memory staging for diffusion weight loading (RFC #4896, item 1).

Wraps a ``(name, tensor)`` weights iterator: staging threads copy each CPU
tensor into page-locked (pinned) memory so the consumer's ``param.copy_()``
takes the fast DMA path instead of the pageable-copy path, and staging
overlaps with the H2D copies of previously yielded tensors.

When ``target_dtypes`` maps a tensor's name to a different floating-point
dtype (e.g. an fp32 checkpoint loaded into bf16 params), the dtype cast is
fused into the staging copy. This is required, not just nice: a
dtype-converting H2D ``copy_`` falls off the pinned fast path entirely
(measured as slow as a pageable copy), so without the fused cast pinned
staging buys nothing for mismatched checkpoints. Casting while staging also
halves the staged bytes and H2D traffic for fp32->bf16.

Pinned buffers come from an internal power-of-two size pool and are leased
to the consumer. A buffer returns to the pool only after the consumer has
advanced past that item and dropped every reference to the yielded tensor.
Reuse also waits for a CUDA event recorded on the default stream after the
consumer returned, so a non-blocking H2D issued during that iteration
finishes before the same storage is staged again.

Falls back to passing tensors through unpinned on the first allocation
failure (e.g. ``RLIMIT_MEMLOCK`` in containers); loading then behaves as
before (pass-through tensors are never recycled).
"""

import ctypes
import os
import queue
import sys
import threading
import time
import weakref
from collections.abc import Generator, Iterator, Mapping
from types import TracebackType
from typing import cast

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

_SENTINEL = object()


class _ForwardThreadFailure:
    """Forward a producer failure through its output queue.

    ``threading.Thread`` otherwise reports uncaught failures only through the
    process-wide excepthook, leaving this iterator's consumer blocked.
    """

    def __init__(self, out_q: queue.Queue[object]):
        self._out_q = out_q

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        del exc_type, traceback
        if exc is None:
            return False
        self._out_q.put(exc)
        return True


_MADV_WILLNEED = 3
_PAGE = 4096
_libc = None
if sys.platform == "linux":
    try:
        _libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        _libc = None


def _prefault(tensor: torch.Tensor) -> None:
    """Kick off async readahead of the tensor's backing pages (no-op off Linux)."""
    if _libc is None:
        return
    nbytes = tensor.numel() * tensor.element_size()
    addr = tensor.data_ptr()
    start = addr - (addr % _PAGE)
    _libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(nbytes + addr - start), _MADV_WILLNEED)


def _alloc_pinned(nbytes: int) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


_CASTABLE = (torch.float32, torch.float16, torch.bfloat16)

_MIN_STAGE_BYTES = 64 << 10


def _resolve_out_dtype(
    name: str,
    src_dtype: torch.dtype,
    target_dtypes: Mapping[str, torch.dtype] | None,
    default_dtype: torch.dtype | None,
) -> torch.dtype:
    """Destination dtype for the fused staging cast.

    Exact-name matches in ``target_dtypes`` win (protecting params that
    intentionally keep e.g. fp32); tensors whose checkpoint names don't match
    any param (renamed/fused weights: q/k/v -> qkv etc.) fall back to
    ``default_dtype`` — the dtype the model was constructed under.
    """
    if src_dtype not in _CASTABLE:
        return src_dtype
    want = target_dtypes.get(name) if target_dtypes is not None else None
    if want is None:
        want = default_dtype
    if want is not None and want is not src_dtype and want in _CASTABLE:
        return want
    return src_dtype


def _usable_cpu_count() -> int:
    """CPUs this process may actually use: honors cgroup/taskset affinity
    (os.cpu_count reports HOST cores and over-threads limited containers)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 8


def _auto_staging_threads() -> int:
    """Copy-thread count for ``num_staging_threads=0``.

    ``torch.copy_`` uses intra-op workers of its own, and the source loader
    and page-cache prewarm may also be active. Cap producers at four to avoid
    the nested oversubscription observed on 32-vCPU weight-load hosts.
    """
    return max(2, min(4, _usable_cpu_count() // 4))


def _bucket_bytes(nbytes: int) -> int:
    """Round a request up to a power-of-two bucket (min 1 MiB).

    cudaHostAlloc synchronizes with in-flight device work, so an allocation
    issued while the consumer's H2D copies are running can stall for over
    100 ms regardless of size. Bucketing collapses the thousands of distinct
    tensor sizes in a checkpoint into ~a dozen size classes so the pool hit
    rate approaches 100% after the first few tensors of each class.
    """
    size = 1 << 20
    while size < nbytes:
        size <<= 1
    return size


class _PinnedBufferPool:
    """Power-of-two pinned buffers with a bounded free-list.

    In-flight buffers may temporarily exceed the cache cap, but once the
    consumer returns them only ``max_cached_bytes`` remains page-locked. This
    prevents one-off tensor size classes from accumulating for the lifetime
    of a large component load.
    """

    def __init__(self, max_cached_bytes: int):
        self._max_cached_bytes = max_cached_bytes
        self._free: dict[int, list[tuple[torch.Tensor, torch.cuda.Event | None]]] = {}
        self._lock = threading.Lock()
        self.cached_bytes = 0
        self.reserved_bytes = 0
        self.peak_reserved_bytes = 0
        self.allocs = 0
        self.reuses = 0
        self.drops = 0

    def get(self, nbytes: int) -> torch.Tensor:
        bucket = _bucket_bytes(nbytes)
        with self._lock:
            free = self._free.get(bucket)
            if free:
                self.reuses += 1
                self.cached_bytes -= bucket
                buf, event = free.pop()
            else:
                buf, event = None, None
        if buf is not None:
            if event is not None:
                event.synchronize()
            return buf
        buf = _alloc_pinned(bucket)
        with self._lock:
            self.allocs += 1
            self.reserved_bytes += bucket
            self.peak_reserved_bytes = max(self.peak_reserved_bytes, self.reserved_bytes)
        return buf

    def put(self, buf: torch.Tensor, event: torch.cuda.Event | None = None) -> None:
        size = buf.numel()
        with self._lock:
            effective_cap = max(self._max_cached_bytes, size)
            if self.cached_bytes + size <= effective_cap:
                self._free.setdefault(size, []).append((buf, event))
                self.cached_bytes += size
                return
            self.reserved_bytes -= size
            self.drops += 1
        if event is not None:
            event.synchronize()


def pinned_staging_weights_iterator(
    weights_iter: Iterator[tuple[str, torch.Tensor]],
    max_inflight_bytes: int = 512 << 20,
    num_staging_threads: int = 0,
    target_dtypes: Mapping[str, torch.dtype] | None = None,
    default_dtype: torch.dtype | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Stage CPU tensors into pooled pinned memory on producer threads.

    Yields the same ``(name, tensor)`` pairs as ``weights_iter`` (order may
    interleave across staging threads); tensors stay on CPU so downstream
    ``load_weights`` semantics (TP narrowing, QKV fusion) are unchanged.
    See the module docstring for the buffer-lease consumer contract.

    Mismatched float checkpoints are cast during the staging copy (see the
    module docstring): ``target_dtypes`` (param name -> dtype) by exact name,
    ``default_dtype`` for names it doesn't cover (renamed/fused weights).
    Non-float and quantized tensors always stage dtype-unchanged.

    ``max_inflight_bytes`` bounds read-ahead in checkpoint bytes; the actual
    pinned peak can reach ~2x that (power-of-two buffer buckets, 1 MiB floor).
    The 512 MiB default measured as sufficient for this single-rank path (2 GiB
    gained nothing). The tensor-parallel cooperative path passes its own budget
    instead - up to 4 GiB in flight, i.e. up to ~8 GiB pinned per rank - so this
    default does not describe every staging configuration.
    """
    if num_staging_threads <= 0:
        num_staging_threads = _auto_staging_threads()
    out_q: queue.Queue[object] = queue.Queue()
    lock = threading.Condition()
    state = {
        "inflight": 0,
        "pin_failed": False,
        "stopped": False,
        "producers": num_staging_threads,
    }
    stats = {
        "bytes": 0,
        "source_s": 0.0,
        "stage_s": 0.0,
        "consumer_s": 0.0,
        "casts": 0,
    }
    src_lock = threading.Lock()
    src = iter(weights_iter)
    pool = _PinnedBufferPool(max(2 * max_inflight_bytes, 2 << 20))

    def _next_item():
        with src_lock:
            t0 = time.perf_counter()
            try:
                return next(src)
            except StopIteration:
                return _SENTINEL
            finally:
                stats["source_s"] += time.perf_counter() - t0

    def _stage(name: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor, torch.Tensor | None]:
        """Copy ``tensor`` into a pooled pinned buffer; returns the backing buffer for recycling."""
        if (
            state["pin_failed"]
            or tensor.device.type != "cpu"
            or tensor.is_pinned()
            or tensor.numel() * tensor.element_size() < _MIN_STAGE_BYTES
        ):
            return name, tensor, None
        buf = None
        try:
            t0 = time.perf_counter()
            out_dtype = _resolve_out_dtype(name, tensor.dtype, target_dtypes, default_dtype)
            nbytes = tensor.numel() * out_dtype.itemsize
            _prefault(tensor)
            buf = pool.get(nbytes)
            staged = buf[:nbytes].view(out_dtype).view(tensor.shape)
            staged.copy_(tensor)
            with lock:
                stats["bytes"] += nbytes
                stats["stage_s"] += time.perf_counter() - t0
                if out_dtype is not tensor.dtype:
                    stats["casts"] += 1
            return name, staged, buf
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            if buf is not None:
                pool.put(buf)
            state["pin_failed"] = True
            logger.warning(
                "Pinned staging disabled: staging failed (%s); falling back to pageable copies.",
                exc,
            )
            return name, tensor, None

    def _producer():
        try:
            with _ForwardThreadFailure(out_q):
                while True:
                    if state["stopped"]:
                        break
                    item = _next_item()
                    if item is _SENTINEL:
                        break
                    name, tensor = item
                    nbytes = tensor.numel() * tensor.element_size() if tensor.device.type == "cpu" else 0
                    with lock:
                        while (
                            not state["stopped"]
                            and state["inflight"] > 0
                            and state["inflight"] + nbytes > max_inflight_bytes
                        ):
                            lock.wait(timeout=0.1)
                        if state["stopped"]:
                            break
                        state["inflight"] += nbytes
                    out_q.put((*_stage(name, tensor), nbytes))
        finally:
            with lock:
                state["producers"] -= 1
                if state["producers"] == 0:
                    out_q.put(_SENTINEL)

    uid = f"{id(out_q):x}"
    threads = [
        threading.Thread(target=_producer, name=f"pinned-staging-{uid}-{i}", daemon=True)
        for i in range(num_staging_threads)
    ]
    t_start = time.perf_counter()
    for t in threads:
        t.start()

    def _copy_done_event() -> torch.cuda.Event | None:
        if not torch.cuda.is_available():
            return None
        try:
            event = torch.cuda.Event()
            event.record()
            return event
        except (RuntimeError, AssertionError):
            return None

    def _release_lease(
        leased_ref: weakref.ReferenceType[torch.Tensor] | None,
        leased_buf: torch.Tensor | None,
        leased_event: torch.cuda.Event | None,
    ) -> None:
        if leased_buf is None:
            return
        if leased_ref is not None and leased_ref() is not None:
            return
        pool.put(leased_buf, leased_event)

    prev_ref: weakref.ReferenceType[torch.Tensor] | None = None
    prev_buf: torch.Tensor | None = None
    prev_event: torch.cuda.Event | None = None
    try:
        while True:
            item = out_q.get()
            if item is _SENTINEL:
                break
            if isinstance(item, BaseException):
                raise item
            name, tensor, buf, nbytes = cast("tuple[str, torch.Tensor, torch.Tensor | None, int]", item)
            consumer_t0 = time.perf_counter()
            yield name, tensor
            stats["consumer_s"] += time.perf_counter() - consumer_t0
            _release_lease(prev_ref, prev_buf, prev_event)
            prev_ref = weakref.ref(tensor)
            prev_buf = buf
            prev_event = _copy_done_event() if buf is not None else None
            with lock:
                state["inflight"] -= nbytes
                lock.notify_all()
        _release_lease(prev_ref, prev_buf, prev_event)
        prev_ref, prev_buf, prev_event = None, None, None
    finally:
        _release_lease(prev_ref, prev_buf, prev_event)
        with lock:
            state["stopped"] = True
            lock.notify_all()
        deadline = time.monotonic() + 5.0
        for t in threads:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        if stats["bytes"]:
            wall = time.perf_counter() - t_start
            stage_bw = stats["bytes"] / (1 << 30) / stats["stage_s"] if stats["stage_s"] > 0 else float("inf")
            logger.info(
                "Pinned staging: %.2f GiB in %.2f s wall (source iterator %.2f s; read+stage copy "
                "%.2f s, %.1f GiB/s; consumer/H2D %.2f s; %d producers; %d buffer allocs, %d reuses, "
                "%d drops, %.2f GiB peak pinned, %d dtype casts)",
                stats["bytes"] / (1 << 30),
                wall,
                stats["source_s"],
                stats["stage_s"],
                stage_bw,
                stats["consumer_s"],
                num_staging_threads,
                pool.allocs,
                pool.reuses,
                pool.drops,
                pool.peak_reserved_bytes / (1 << 30),
                stats["casts"],
            )
