# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import bisect
import threading

import torch

from .logging import get_connector_logger

logger = get_connector_logger(__name__)


class BufferAllocator:
    """Thread-safe memory segment allocator using offset- and size-indexed free lists."""

    def __init__(self, total_size: int, alignment: int = 4096):
        if isinstance(total_size, bool) or not isinstance(total_size, int) or total_size <= 0:
            raise ValueError(f"total_size must be a positive integer, got {total_size!r}")
        if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0:
            raise ValueError(f"alignment must be a positive integer, got {alignment!r}")
        self.total_size = total_size
        self.alignment = alignment
        self.lock = threading.Lock()
        self._starts: list[int] = [0]
        self._sizes: list[int] = [total_size]
        self._size_keys: list[int] = [total_size]
        self._size_buckets: dict[int, set[int]] = {total_size: {0}}

    @property
    def free_blocks(self) -> list[tuple[int, int]]:
        """Return a snapshot of free segments as sorted ``(start, size)`` pairs."""
        with self.lock:
            return list(zip(self._starts, self._sizes))

    def _bucket_add(self, start: int, size: int) -> None:
        bucket = self._size_buckets.get(size)
        if bucket is None:
            self._size_buckets[size] = {start}
            bisect.insort(self._size_keys, size)
        else:
            bucket.add(start)

    def _bucket_remove(self, start: int, size: int) -> None:
        bucket = self._size_buckets[size]
        bucket.remove(start)
        if not bucket:
            del self._size_buckets[size]
            key_idx = bisect.bisect_left(self._size_keys, size)
            del self._size_keys[key_idx]

    def alloc(self, size: int) -> int:
        """Allocate a block of *size* bytes and return the starting offset."""
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"size must be a positive integer, got {size!r}")
        aligned_size = (size + self.alignment - 1) // self.alignment * self.alignment

        with self.lock:
            key_idx = bisect.bisect_left(self._size_keys, aligned_size)
            if key_idx >= len(self._size_keys):
                raise MemoryError(f"Out of memory in buffer pool. Requested {size} bytes (aligned {aligned_size}).")

            best_size = self._size_keys[key_idx]
            bucket = self._size_buckets[best_size]
            start = bucket.pop()
            if not bucket:
                del self._size_buckets[best_size]
                del self._size_keys[key_idx]

            remaining = best_size - aligned_size
            start_idx = bisect.bisect_left(self._starts, start)
            if remaining > 0:
                new_start = start + aligned_size
                self._starts[start_idx] = new_start
                self._sizes[start_idx] = remaining
                rem_bucket = self._size_buckets.get(remaining)
                if rem_bucket is None:
                    self._size_buckets[remaining] = {new_start}
                    bisect.insort(self._size_keys, remaining)
                else:
                    rem_bucket.add(new_start)
            else:
                del self._starts[start_idx]
                del self._sizes[start_idx]
            return start

    def free(self, offset: int, size: int) -> None:
        """Free a previously allocated block and coalesce adjacent neighbors."""
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"offset must be a non-negative integer, got {offset!r}")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"size must be a positive integer, got {size!r}")
        aligned_size = (size + self.alignment - 1) // self.alignment * self.alignment
        end = offset + aligned_size
        if end > self.total_size:
            raise ValueError(f"Block {offset}-{end} exceeds total_size {self.total_size}")

        with self.lock:
            starts = self._starts
            sizes = self._sizes
            idx = bisect.bisect_left(starts, offset)

            prev_start = 0
            prev_size = 0
            prev_end = 0
            if idx > 0:
                prev_start = starts[idx - 1]
                prev_size = sizes[idx - 1]
                prev_end = prev_start + prev_size
                if offset == prev_start and aligned_size == prev_size:
                    logger.warning("Double free detected at offset %s, size %s. Ignoring.", offset, aligned_size)
                    return
                if offset >= prev_start and end <= prev_end:
                    logger.warning(
                        "Double free detected: block %s-%s is already within free block %s-%s. Ignoring.",
                        offset,
                        end,
                        prev_start,
                        prev_end,
                    )
                    return
                if offset < prev_end:
                    raise RuntimeError(
                        f"Memory corruption detected: freeing {offset}-{end} "
                        f"partially overlaps with free block {prev_start}-{prev_end}"
                    )

            next_start = 0
            next_size = 0
            if idx < len(starts):
                next_start = starts[idx]
                next_size = sizes[idx]
                next_end = next_start + next_size
                if offset == next_start and aligned_size == next_size:
                    logger.warning("Double free detected at offset %s, size %s. Ignoring.", offset, aligned_size)
                    return
                if offset >= next_start and end <= next_end:
                    logger.warning(
                        "Double free detected: block %s-%s is already within free block %s-%s. Ignoring.",
                        offset,
                        end,
                        next_start,
                        next_end,
                    )
                    return
                if end > next_start:
                    raise RuntimeError(
                        f"Memory corruption detected: freeing {offset}-{end} "
                        f"partially overlaps with free block {next_start}-{next_end}"
                    )

            merge_prev = idx > 0 and prev_end == offset
            merge_next = idx < len(starts) and end == next_start

            if merge_prev and merge_next:
                self._bucket_remove(prev_start, prev_size)
                self._bucket_remove(next_start, next_size)
                merged_size = prev_size + aligned_size + next_size
                sizes[idx - 1] = merged_size
                del starts[idx]
                del sizes[idx]
                self._bucket_add(prev_start, merged_size)
            elif merge_prev:
                self._bucket_remove(prev_start, prev_size)
                merged_size = prev_size + aligned_size
                sizes[idx - 1] = merged_size
                self._bucket_add(prev_start, merged_size)
            elif merge_next:
                self._bucket_remove(next_start, next_size)
                merged_size = aligned_size + next_size
                starts[idx] = offset
                sizes[idx] = merged_size
                self._bucket_add(offset, merged_size)
            else:
                starts.insert(idx, offset)
                sizes.insert(idx, aligned_size)
                self._bucket_add(offset, aligned_size)


class ManagedBuffer:
    """
    A temporary view into a global memory pool.
    Must be kept alive while the data view is being used.
    """

    def __init__(self, allocator: BufferAllocator, offset: int, size: int, pool_tensor: torch.Tensor):
        self.allocator = allocator
        self.offset = offset
        self.size = size
        self.pool_tensor = pool_tensor
        self._released = False

    def release(self) -> None:
        """Explicitly release the buffer back to the pool."""
        if not self._released:
            self.allocator.free(self.offset, self.size)
            self._released = True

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

    def as_tensor(self, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        """
        Returns a typed, shaped zero-copy view.
        Validates size, shape, and alignment.
        """
        itemsize = dtype.itemsize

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
