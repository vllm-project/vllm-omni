# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import threading
from collections import deque
from typing import Any

import torch

from .logging import get_connector_logger

logger = get_connector_logger(__name__)


class BufferAllocator:
    """
    Manages the allocation of memory segments within a registered pool.
    Thread-safe implementation using a simple free list with optional
    CUDA-event deferred reclamation.
    """

    def __init__(self, total_size: int, alignment: int = 4096):
        self.total_size = total_size
        self.alignment = alignment
        self.lock = threading.Lock()
        self.free_blocks = [(0, total_size)]
        self._pending_frees: deque[tuple[int, int, Any]] = deque()

    @property
    def pending_free_count(self) -> int:
        with self.lock:
            return len(self._pending_frees)

    def _alloc_locked(self, aligned_size: int) -> int | None:
        for i, (start, block_size) in enumerate(self.free_blocks):
            if block_size >= aligned_size:
                new_start = start + aligned_size
                new_size = block_size - aligned_size

                if new_size > 0:
                    self.free_blocks[i] = (new_start, new_size)
                else:
                    self.free_blocks.pop(i)
                return start
        return None

    def _free_locked(self, offset: int, size: int) -> None:
        aligned_size = (size + self.alignment - 1) // self.alignment * self.alignment

        for start, length in self.free_blocks:
            if offset == start and aligned_size == length:
                logger.warning("Double free detected at offset %s, size %s. Ignoring.", offset, aligned_size)
                return
            if offset >= start and offset + aligned_size <= start + length:
                logger.warning(
                    "Double free detected: block %s-%s is already within free block %s-%s. Ignoring.",
                    offset,
                    offset + aligned_size,
                    start,
                    start + length,
                )
                return
            if not (offset + aligned_size <= start or start + length <= offset):
                raise RuntimeError(
                    f"Memory corruption detected: freeing {offset}-{offset + aligned_size} "
                    f"partially overlaps with free block {start}-{start + length}"
                )

        self.free_blocks.append((offset, aligned_size))
        self.free_blocks.sort()

        i = 0
        while i < len(self.free_blocks) - 1:
            curr_start, curr_size = self.free_blocks[i]
            next_start, next_size = self.free_blocks[i + 1]

            if curr_start + curr_size == next_start:
                self.free_blocks[i] = (curr_start, curr_size + next_size)
                self.free_blocks.pop(i + 1)
            else:
                i += 1

    def _drain_completed_locked(self) -> int:
        if not self._pending_frees:
            return 0
        freed = 0
        remaining: deque[tuple[int, int, Any]] = deque()
        while self._pending_frees:
            offset, size, event = self._pending_frees.popleft()
            if event is None or event.query():
                self._free_locked(offset, size)
                freed += 1
            else:
                remaining.append((offset, size, event))
        self._pending_frees = remaining
        return freed

    def _sync_oldest_pending(self) -> bool:
        with self.lock:
            if not self._pending_frees:
                return False
            offset, size, event = self._pending_frees.popleft()
        if event is not None:
            event.synchronize()
        with self.lock:
            self._free_locked(offset, size)
            self._drain_completed_locked()
        return True

    def defer_free(self, offset: int, size: int, event: Any) -> None:
        """
        Defer freeing ``(offset, size)`` until ``event`` completes on the GPU.
        Never calls ``current_stream().synchronize()``.
        """
        if event is None or event.query():
            self.free(offset, size)
            return
        with self.lock:
            self._pending_frees.append((offset, size, event))

    def drain_pending(self, *, wait: bool = False) -> int:
        """
        Reclaim deferred frees whose CUDA events have completed.
        When ``wait=True``, synchronize all remaining pending events first.
        """
        if not wait:
            with self.lock:
                return self._drain_completed_locked()

        freed = 0
        while True:
            with self.lock:
                if not self._pending_frees:
                    break
                batch = list(self._pending_frees)
                self._pending_frees.clear()
            for _, _, event in batch:
                if event is not None:
                    event.synchronize()
            with self.lock:
                for offset, size, _ in batch:
                    self._free_locked(offset, size)
                    freed += 1
        return freed

    def alloc(self, size: int) -> int:
        """
        Allocates a block of *size* bytes and returns the starting offset.
        """
        aligned_size = (size + self.alignment - 1) // self.alignment * self.alignment

        with self.lock:
            self._drain_completed_locked()
            start = self._alloc_locked(aligned_size)
            if start is not None:
                return start

        while self._sync_oldest_pending():
            with self.lock:
                start = self._alloc_locked(aligned_size)
                if start is not None:
                    return start

        raise MemoryError(f"Out of memory in buffer pool. Requested {size} bytes (aligned {aligned_size}).")

    def free(self, offset: int, size: int) -> None:
        """
        Frees a previously allocated block.
        """
        with self.lock:
            self._free_locked(offset, size)


class ManagedBuffer:
    """
    A temporary view into a global memory pool.
    Must be kept alive while the data view is being used.
    """

    def __init__(self, allocator: BufferAllocator | None, offset: int, size: int, pool_tensor: torch.Tensor):
        self.allocator = allocator
        self.offset = offset
        self.size = size
        self.pool_tensor = pool_tensor
        self._released = False

    def release(self, *, immediate: bool = False) -> None:
        """Explicitly release the buffer back to the pool.

        For CUDA-backed pools, unless ``immediate=True``, records a timing-disabled
        CUDA event on the current stream of ``pool_tensor.device`` and defers
        reclamation until that event completes so in-flight async GPU clones/copies
        reading this buffer cannot be overwritten by subsequent allocations.
        """
        if not self._released:
            self._released = True
            if self.allocator is None:
                return
            if not immediate and getattr(self.pool_tensor, "is_cuda", False) and hasattr(self.allocator, "defer_free"):
                event = torch.cuda.Event(enable_timing=False)
                event.record(torch.cuda.current_stream(self.pool_tensor.device))
                self.allocator.defer_free(self.offset, self.size, event)
            else:
                self.allocator.free(self.offset, self.size)

    def __del__(self):
        self.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    @property
    def tensor(self) -> torch.Tensor:
        """
        Returns a 1D uint8 zero-copy view of the buffer.
        """
        return self.pool_tensor[self.offset : self.offset + self.size]

    def as_tensor(self, dtype: torch.dtype, shape: tuple) -> torch.Tensor:
        """
        Returns a typed, shaped zero-copy view.
        Validates size, shape, and alignment.
        """
        itemsize = torch.tensor([], dtype=dtype).element_size()

        expected_bytes = itemsize
        for dim in shape:
            if dim < 0:
                raise ValueError("Dynamic dimension (-1) is not supported in as_tensor")
            expected_bytes *= dim

        if expected_bytes != self.size:
            raise ValueError(
                f"Shape {shape} with dtype {dtype} requires {expected_bytes} bytes, but buffer size is {self.size}"
            )

        if self.offset % itemsize != 0:
            raise RuntimeError(f"Buffer offset {self.offset} is not aligned for dtype {dtype} (itemsize {itemsize})")

        typed_view = self.tensor.view(dtype)
        return typed_view.reshape(shape)

    def to_bytes(self) -> bytes:
        """
        Returns a copy of the data as Python bytes.
        Performs D2H copy if the pool is on a device.
        """
        t = self.tensor
        if getattr(t.device, "type", "cpu") != "cpu":
            t = t.cpu()
        return t.numpy().tobytes()
