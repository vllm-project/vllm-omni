# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import bisect
import threading

import torch

from .logging import get_connector_logger

logger = get_connector_logger(__name__)

_MAX_KEYS = 32
_MIN_KEYS = _MAX_KEYS // 2


class _FreeListLeaf:
    """B+Tree leaf storing offset-sorted free segments ``(starts[i], sizes[i])``."""

    __slots__ = ("starts", "sizes", "max_size", "prev", "next")

    def __init__(self) -> None:
        self.starts: list[int] = []
        self.sizes: list[int] = []
        self.max_size: int = 0
        self.prev: _FreeListLeaf | None = None
        self.next: _FreeListLeaf | None = None


class _FreeListInternalNode:
    """B+Tree internal node indexing child maximum starts and maximum block sizes."""

    __slots__ = ("max_starts", "children", "child_max", "max_size")

    def __init__(self) -> None:
        self.max_starts: list[int] = []
        self.children: list[_FreeListLeaf | _FreeListInternalNode] = []
        self.child_max: list[int] = []
        self.max_size: int = 0


class BufferAllocator:
    """Thread-safe exact first-fit memory segment allocator backed by an augmented B+Tree.

    Free segments are kept in strictly ascending offset order across B+Tree leaves
    (with doubly-linked leaf pointers for O(1) adjacent neighbor access during
    coalescing). Each tree node maintains the maximum segment size in its subtree
    so ``alloc`` finds the lowest-offset fitting segment (exact first-fit) and
    ``free`` locates neighbors, validates overlaps/double-frees, coalesces, and
    rebalances in worst-case O(log N) time without O(N) list shifts.
    """

    def __init__(self, total_size: int, alignment: int = 4096):
        if isinstance(total_size, bool) or not isinstance(total_size, int) or total_size <= 0:
            raise ValueError(f"total_size must be a positive integer, got {total_size!r}")
        if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0:
            raise ValueError(f"alignment must be a positive integer, got {alignment!r}")
        self.total_size = total_size
        self.alignment = alignment
        self.lock = threading.Lock()
        root = _FreeListLeaf()
        root.starts.append(0)
        root.sizes.append(total_size)
        root.max_size = total_size
        self._root: _FreeListLeaf | _FreeListInternalNode = root
        self._first_leaf: _FreeListLeaf = root

    @property
    def free_blocks(self) -> list[tuple[int, int]]:
        """Return a snapshot of free segments as sorted ``(start, size)`` pairs."""
        with self.lock:
            out: list[tuple[int, int]] = []
            leaf: _FreeListLeaf | None = self._first_leaf
            while leaf is not None:
                out.extend(zip(leaf.starts, leaf.sizes))
                leaf = leaf.next
            return out

    @staticmethod
    def _refresh_path(path: list[tuple[_FreeListInternalNode, int]]) -> None:
        for parent, child_idx in reversed(path):
            child = parent.children[child_idx]
            changed = False
            child_max = child.max_size
            if parent.child_max[child_idx] != child_max:
                parent.child_max[child_idx] = child_max
                changed = True
            child_max_start = child.starts[-1] if isinstance(child, _FreeListLeaf) else child.max_starts[-1]
            if parent.max_starts[child_idx] != child_max_start:
                parent.max_starts[child_idx] = child_max_start
                changed = True
            if changed:
                parent.max_size = max(parent.child_max)
            else:
                break

    @staticmethod
    def _path_to_prev_leaf(
        path: list[tuple[_FreeListInternalNode, int]],
    ) -> list[tuple[_FreeListInternalNode, int]]:
        for level in range(len(path) - 1, -1, -1):
            parent, child_idx = path[level]
            if child_idx > 0:
                prev_path = path[:level] + [(parent, child_idx - 1)]
                cur: _FreeListLeaf | _FreeListInternalNode = parent.children[child_idx - 1]
                while isinstance(cur, _FreeListInternalNode):
                    last = len(cur.children) - 1
                    prev_path.append((cur, last))
                    cur = cur.children[last]
                return prev_path
        raise RuntimeError("Previous leaf not reachable from tree path")

    @staticmethod
    def _path_to_next_leaf(
        path: list[tuple[_FreeListInternalNode, int]],
    ) -> list[tuple[_FreeListInternalNode, int]]:
        for level in range(len(path) - 1, -1, -1):
            parent, child_idx = path[level]
            if child_idx + 1 < len(parent.children):
                next_path = path[:level] + [(parent, child_idx + 1)]
                cur: _FreeListLeaf | _FreeListInternalNode = parent.children[child_idx + 1]
                while isinstance(cur, _FreeListInternalNode):
                    next_path.append((cur, 0))
                    cur = cur.children[0]
                return next_path
        raise RuntimeError("Next leaf not reachable from tree path")

    def _insert_into_leaf(
        self,
        leaf: _FreeListLeaf,
        idx: int,
        start: int,
        size: int,
        path: list[tuple[_FreeListInternalNode, int]],
    ) -> None:
        leaf.starts.insert(idx, start)
        leaf.sizes.insert(idx, size)
        if size > leaf.max_size:
            leaf.max_size = size
        if len(leaf.starts) <= _MAX_KEYS:
            self._refresh_path(path)
            return

        mid = len(leaf.starts) // 2
        right = _FreeListLeaf()
        right.starts = leaf.starts[mid:]
        right.sizes = leaf.sizes[mid:]
        del leaf.starts[mid:]
        del leaf.sizes[mid:]
        leaf.max_size = max(leaf.sizes)
        right.max_size = max(right.sizes)

        right.prev = leaf
        right.next = leaf.next
        if leaf.next is not None:
            leaf.next.prev = right
        leaf.next = right

        self._propagate_split(
            path,
            left_child=leaf,
            left_max_start=leaf.starts[-1],
            right_child=right,
            right_max_start=right.starts[-1],
        )

    def _propagate_split(
        self,
        path: list[tuple[_FreeListInternalNode, int]],
        left_child: _FreeListLeaf | _FreeListInternalNode,
        left_max_start: int,
        right_child: _FreeListLeaf | _FreeListInternalNode,
        right_max_start: int,
    ) -> None:
        while path:
            parent, child_idx = path.pop()
            parent.max_starts[child_idx] = left_max_start
            parent.child_max[child_idx] = left_child.max_size
            parent.max_starts.insert(child_idx + 1, right_max_start)
            parent.child_max.insert(child_idx + 1, right_child.max_size)
            parent.children.insert(child_idx + 1, right_child)
            parent.max_size = max(parent.child_max)
            if len(parent.children) <= _MAX_KEYS:
                self._refresh_path(path)
                return

            mid = len(parent.children) // 2
            right_internal = _FreeListInternalNode()
            right_internal.max_starts = parent.max_starts[mid:]
            right_internal.children = parent.children[mid:]
            right_internal.child_max = parent.child_max[mid:]
            del parent.max_starts[mid:]
            del parent.children[mid:]
            del parent.child_max[mid:]
            parent.max_size = max(parent.child_max)
            right_internal.max_size = max(right_internal.child_max)

            left_child = parent
            left_max_start = parent.max_starts[-1]
            right_child = right_internal
            right_max_start = right_internal.max_starts[-1]

        new_root = _FreeListInternalNode()
        new_root.max_starts = [left_max_start, right_max_start]
        new_root.children = [left_child, right_child]
        new_root.child_max = [left_child.max_size, right_child.max_size]
        new_root.max_size = max(new_root.child_max)
        self._root = new_root

    def _rebalance_internal(
        self,
        node: _FreeListInternalNode,
        path: list[tuple[_FreeListInternalNode, int]],
    ) -> None:
        while True:
            node.max_size = max(node.child_max)
            if not path:
                if len(node.children) == 1:
                    self._root = node.children[0]
                return
            if len(node.children) >= _MIN_KEYS:
                self._refresh_path(path)
                return

            parent, child_idx = path.pop()
            if child_idx > 0:
                left_sib = parent.children[child_idx - 1]
                assert isinstance(left_sib, _FreeListInternalNode)
                if len(left_sib.children) > _MIN_KEYS:
                    node.max_starts.insert(0, left_sib.max_starts.pop())
                    node.child_max.insert(0, left_sib.child_max.pop())
                    node.children.insert(0, left_sib.children.pop())
                    left_sib.max_size = max(left_sib.child_max)
                    node.max_size = max(node.child_max)
                    parent.max_starts[child_idx - 1] = left_sib.max_starts[-1]
                    parent.max_starts[child_idx] = node.max_starts[-1]
                    parent.child_max[child_idx - 1] = left_sib.max_size
                    parent.child_max[child_idx] = node.max_size
                    parent.max_size = max(parent.child_max)
                    self._refresh_path(path)
                    return

            if child_idx + 1 < len(parent.children):
                right_sib = parent.children[child_idx + 1]
                assert isinstance(right_sib, _FreeListInternalNode)
                if len(right_sib.children) > _MIN_KEYS:
                    node.max_starts.append(right_sib.max_starts.pop(0))
                    node.child_max.append(right_sib.child_max.pop(0))
                    node.children.append(right_sib.children.pop(0))
                    node.max_size = max(node.child_max)
                    right_sib.max_size = max(right_sib.child_max)
                    parent.max_starts[child_idx] = node.max_starts[-1]
                    parent.max_starts[child_idx + 1] = right_sib.max_starts[-1]
                    parent.child_max[child_idx] = node.max_size
                    parent.child_max[child_idx + 1] = right_sib.max_size
                    parent.max_size = max(parent.child_max)
                    self._refresh_path(path)
                    return

            if child_idx > 0:
                left_sib = parent.children[child_idx - 1]
                assert isinstance(left_sib, _FreeListInternalNode)
                left_sib.max_starts.extend(node.max_starts)
                left_sib.child_max.extend(node.child_max)
                left_sib.children.extend(node.children)
                left_sib.max_size = max(left_sib.child_max)
                parent.max_starts[child_idx - 1] = left_sib.max_starts[-1]
                parent.child_max[child_idx - 1] = left_sib.max_size
                del parent.max_starts[child_idx]
                del parent.child_max[child_idx]
                del parent.children[child_idx]
            else:
                right_sib = parent.children[child_idx + 1]
                assert isinstance(right_sib, _FreeListInternalNode)
                node.max_starts.extend(right_sib.max_starts)
                node.child_max.extend(right_sib.child_max)
                node.children.extend(right_sib.children)
                node.max_size = max(node.child_max)
                parent.max_starts[child_idx] = node.max_starts[-1]
                parent.child_max[child_idx] = node.max_size
                del parent.max_starts[child_idx + 1]
                del parent.child_max[child_idx + 1]
                del parent.children[child_idx + 1]
            node = parent

    def _delete_from_leaf(
        self,
        leaf: _FreeListLeaf,
        idx: int,
        path: list[tuple[_FreeListInternalNode, int]],
    ) -> None:
        del leaf.starts[idx]
        del leaf.sizes[idx]
        leaf.max_size = max(leaf.sizes) if leaf.sizes else 0
        if not path:
            return
        if len(leaf.starts) >= _MIN_KEYS:
            self._refresh_path(path)
            return

        parent, child_idx = path.pop()
        if child_idx > 0:
            left_sib = parent.children[child_idx - 1]
            assert isinstance(left_sib, _FreeListLeaf)
            if len(left_sib.starts) > _MIN_KEYS:
                leaf.starts.insert(0, left_sib.starts.pop())
                leaf.sizes.insert(0, left_sib.sizes.pop())
                left_sib.max_size = max(left_sib.sizes)
                leaf.max_size = max(leaf.sizes)
                parent.max_starts[child_idx - 1] = left_sib.starts[-1]
                parent.max_starts[child_idx] = leaf.starts[-1]
                parent.child_max[child_idx - 1] = left_sib.max_size
                parent.child_max[child_idx] = leaf.max_size
                parent.max_size = max(parent.child_max)
                self._refresh_path(path)
                return

        if child_idx + 1 < len(parent.children):
            right_sib = parent.children[child_idx + 1]
            assert isinstance(right_sib, _FreeListLeaf)
            if len(right_sib.starts) > _MIN_KEYS:
                leaf.starts.append(right_sib.starts.pop(0))
                leaf.sizes.append(right_sib.sizes.pop(0))
                leaf.max_size = max(leaf.sizes)
                right_sib.max_size = max(right_sib.sizes)
                parent.max_starts[child_idx] = leaf.starts[-1]
                parent.max_starts[child_idx + 1] = right_sib.starts[-1]
                parent.child_max[child_idx] = leaf.max_size
                parent.child_max[child_idx + 1] = right_sib.max_size
                parent.max_size = max(parent.child_max)
                self._refresh_path(path)
                return

        if child_idx > 0:
            left_sib = parent.children[child_idx - 1]
            assert isinstance(left_sib, _FreeListLeaf)
            left_sib.starts.extend(leaf.starts)
            left_sib.sizes.extend(leaf.sizes)
            left_sib.max_size = max(left_sib.sizes)
            left_sib.next = leaf.next
            if leaf.next is not None:
                leaf.next.prev = left_sib
            parent.max_starts[child_idx - 1] = left_sib.starts[-1]
            parent.child_max[child_idx - 1] = left_sib.max_size
            del parent.max_starts[child_idx]
            del parent.child_max[child_idx]
            del parent.children[child_idx]
        else:
            right_sib = parent.children[child_idx + 1]
            assert isinstance(right_sib, _FreeListLeaf)
            leaf.starts.extend(right_sib.starts)
            leaf.sizes.extend(right_sib.sizes)
            leaf.max_size = max(leaf.sizes)
            leaf.next = right_sib.next
            if right_sib.next is not None:
                right_sib.next.prev = leaf
            parent.max_starts[child_idx] = leaf.starts[-1]
            parent.child_max[child_idx] = leaf.max_size
            del parent.max_starts[child_idx + 1]
            del parent.child_max[child_idx + 1]
            del parent.children[child_idx + 1]

        self._rebalance_internal(parent, path)

    def alloc(self, size: int) -> int:
        """Allocate a block of *size* bytes using exact first-fit and return its offset."""
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"size must be a positive integer, got {size!r}")
        aligned_size = (size + self.alignment - 1) // self.alignment * self.alignment

        with self.lock:
            node = self._root
            if node.max_size < aligned_size:
                raise MemoryError(f"Out of memory in buffer pool. Requested {size} bytes (aligned {aligned_size}).")

            path: list[tuple[_FreeListInternalNode, int]] = []
            while isinstance(node, _FreeListInternalNode):
                for i, child_max in enumerate(node.child_max):
                    if child_max >= aligned_size:
                        path.append((node, i))
                        node = node.children[i]
                        break
                else:
                    raise MemoryError(f"Out of memory in buffer pool. Requested {size} bytes (aligned {aligned_size}).")

            sizes = node.sizes
            for i, block_size in enumerate(sizes):
                if block_size >= aligned_size:
                    start = node.starts[i]
                    if block_size > aligned_size:
                        node.starts[i] = start + aligned_size
                        new_size = block_size - aligned_size
                        sizes[i] = new_size
                        if new_size < node.max_size:
                            new_max = max(sizes)
                            if new_max != node.max_size:
                                node.max_size = new_max
                                self._refresh_path(path)
                    else:
                        self._delete_from_leaf(node, i, path)
                    return start

            raise MemoryError(f"Out of memory in buffer pool. Requested {size} bytes (aligned {aligned_size}).")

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
            node = self._root
            path: list[tuple[_FreeListInternalNode, int]] = []
            while isinstance(node, _FreeListInternalNode):
                child_idx = bisect.bisect_left(node.max_starts, offset)
                if child_idx == len(node.children):
                    child_idx = len(node.children) - 1
                path.append((node, child_idx))
                node = node.children[child_idx]

            leaf = node
            idx = bisect.bisect_left(leaf.starts, offset)

            prev_leaf: _FreeListLeaf | None = None
            prev_idx = -1
            prev_start = 0
            prev_size = 0
            if idx > 0:
                prev_leaf = leaf
                prev_idx = idx - 1
                prev_start = leaf.starts[prev_idx]
                prev_size = leaf.sizes[prev_idx]
            elif leaf.prev is not None:
                prev_leaf = leaf.prev
                prev_idx = len(prev_leaf.starts) - 1
                prev_start = prev_leaf.starts[prev_idx]
                prev_size = prev_leaf.sizes[prev_idx]

            next_leaf: _FreeListLeaf | None = None
            next_idx = -1
            next_start = 0
            next_size = 0
            if idx < len(leaf.starts):
                next_leaf = leaf
                next_idx = idx
                next_start = leaf.starts[next_idx]
                next_size = leaf.sizes[next_idx]
            elif leaf.next is not None:
                next_leaf = leaf.next
                next_idx = 0
                next_start = next_leaf.starts[0]
                next_size = next_leaf.sizes[0]

            if prev_leaf is not None:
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

            if next_leaf is not None:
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

            merge_prev = prev_leaf is not None and prev_start + prev_size == offset
            merge_next = next_leaf is not None and end == next_start

            if merge_prev:
                assert prev_leaf is not None
                added = aligned_size + (next_size if merge_next else 0)
                prev_leaf.sizes[prev_idx] = prev_size + added
                prev_leaf.max_size = max(prev_leaf.sizes)
                if prev_leaf is not leaf:
                    prev_path = self._path_to_prev_leaf(path)
                    self._refresh_path(prev_path)
                if merge_next:
                    assert next_leaf is not None
                    next_path = path if next_leaf is leaf else self._path_to_next_leaf(path)
                    self._delete_from_leaf(next_leaf, next_idx, next_path)
                else:
                    self._refresh_path(path)
            elif merge_next:
                assert next_leaf is not None
                next_leaf.starts[next_idx] = offset
                next_leaf.sizes[next_idx] = next_size + aligned_size
                next_leaf.max_size = max(next_leaf.sizes)
                if next_leaf is not leaf:
                    next_path = self._path_to_next_leaf(path)
                    self._refresh_path(next_path)
                else:
                    self._refresh_path(path)
            else:
                self._insert_into_leaf(leaf, idx, offset, aligned_size, path)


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
