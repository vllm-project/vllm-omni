# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Unit tests for BufferAllocator and ManagedBuffer.
These tests do NOT require Mooncake or RDMA environment.
"""

import threading

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.distributed.omni_connectors.connectors.mooncake_transfer_engine_connector import (
    BufferAllocator,
    ManagedBuffer,
)
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import KVCacheTransferData

# CPU cases opt in below. The CUDA pool smokes use hardware_test instead.
pytestmark = [pytest.mark.parallel, pytest.mark.core_model]


@pytest.mark.core_model
@pytest.mark.cpu
class TestBufferAllocator:
    """Unit tests for BufferAllocator."""

    def test_basic_alloc_free(self):
        """Verify alloc, free, and reuse of freed space."""
        allocator = BufferAllocator(total_size=4096, alignment=64)

        offset1 = allocator.alloc(512)
        assert offset1 == 0

        offset2 = allocator.alloc(512)
        assert offset2 > 0

        # Free first block, should be reusable
        allocator.free(offset1, 512)
        offset3 = allocator.alloc(512)
        assert offset3 == 0

    def test_alignment(self):
        """Verify allocation respects alignment."""
        allocator = BufferAllocator(total_size=4096, alignment=128)

        _offset1 = allocator.alloc(100)
        offset2 = allocator.alloc(100)

        assert offset2 % 128 == 0
        assert offset2 == 128

    def test_exhaustion_and_recovery(self):
        """Test that full allocation fails, then succeeds after free."""
        allocator = BufferAllocator(total_size=1024, alignment=64)

        offset = allocator.alloc(1024)
        assert offset == 0

        with pytest.raises(MemoryError):
            allocator.alloc(64)

        allocator.free(offset, 1024)
        offset2 = allocator.alloc(1024)
        assert offset2 == 0

    def test_thread_safety(self):
        """Verify allocator is thread-safe under concurrent access."""
        allocator = BufferAllocator(total_size=1024 * 1024, alignment=64)
        errors = []

        def worker(worker_id):
            try:
                for i in range(100):
                    size = 1024 + (i % 10) * 64
                    offset = allocator.alloc(size)
                    allocator.free(offset, size)
            except Exception as e:
                errors.append(f"Worker {worker_id}: {e}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread safety errors: {errors}"


@pytest.mark.cpu
class TestAllocatorInvariants:
    """
    Defensive invariant tests for BufferAllocator: double-free, partial
    overlap corruption, and adjacent-block merging.

    Marked @pytest.mark.slow so they are skipped in quick CI but retained
    as regression safety-net.
    """

    @pytest.mark.slow
    def test_double_free_exact_is_safe(self):
        """Double-free of exact same block should warn but NOT crash."""
        allocator = BufferAllocator(total_size=4096, alignment=64)
        offset = allocator.alloc(256)
        allocator.free(offset, 256)
        # Second free of the same block — should be silently ignored
        allocator.free(offset, 256)
        # Pool should still be consistent: allocate full size back
        offset2 = allocator.alloc(4096)
        assert offset2 == 0

    @pytest.mark.slow
    def test_double_free_after_merge_is_safe(self):
        """
        Free A then B (adjacent → merged), then free A again.
        The allocator must detect A is already within the merged block.
        """
        allocator = BufferAllocator(total_size=4096, alignment=64)
        a = allocator.alloc(64)
        b = allocator.alloc(64)
        allocator.free(a, 64)
        allocator.free(b, 64)  # triggers merge with A
        # Now free A again — contained within the merged block
        allocator.free(a, 64)  # should not raise
        # Pool should still be fully usable
        offset = allocator.alloc(4096)
        assert offset == 0

    @pytest.mark.slow
    def test_partial_overlap_raises_corruption(self):
        """Freeing a region that partially overlaps a free block must raise RuntimeError."""
        allocator = BufferAllocator(total_size=4096, alignment=64)
        a = allocator.alloc(128)
        b = allocator.alloc(128)
        allocator.free(a, 128)  # [0, 128) is now free
        # Try to free a region that starts inside [0,128) but extends beyond
        with pytest.raises(RuntimeError):
            allocator.free(64, 128)  # [64, 192) overlaps with free [0, 128)

        # b is still allocated; freeing b should be fine
        allocator.free(b, 128)

    @pytest.mark.slow
    def test_merge_adjacent_blocks(self):
        """Free three adjacent blocks; they should merge into one contiguous region."""
        allocator = BufferAllocator(total_size=4096, alignment=64)
        a = allocator.alloc(64)
        b = allocator.alloc(64)
        c = allocator.alloc(64)
        # Free in non-sequential order to exercise sorting + merging
        allocator.free(b, 64)
        allocator.free(a, 64)
        allocator.free(c, 64)
        # After merge, free_blocks should contain one block starting at 0
        # covering at least 192 bytes (3 * 64).
        # Verify by allocating a contiguous block of 192 bytes.
        offset = allocator.alloc(192)
        assert offset == 0, "Adjacent blocks were not merged properly"

    @pytest.mark.slow
    def test_fragmentation_and_defrag(self):
        """
        Allocate A B C D that exactly fill the pool, free B and D to
        create fragmentation, verify a large contiguous alloc fails,
        then free A and C — should result in full defrag.
        """
        # Total pool = 4 * 64 = 256 bytes, so 4 allocs exhaust it completely
        allocator = BufferAllocator(total_size=256, alignment=64)
        a = allocator.alloc(64)
        b = allocator.alloc(64)
        c = allocator.alloc(64)
        d = allocator.alloc(64)

        allocator.free(b, 64)  # free blocks: [64, 128)
        allocator.free(d, 64)  # free blocks: [64, 128) and [192, 256)

        # Pool has two 64-byte holes; contiguous 128 is unavailable
        with pytest.raises(MemoryError):
            allocator.alloc(128)

        allocator.free(a, 64)
        allocator.free(c, 64)

        # After freeing everything, full pool should be available
        offset = allocator.alloc(256)
        assert offset == 0

    @pytest.mark.cpu
    def test_invalid_inputs_raise_value_error(self):
        """Non-positive or boolean sizes, alignments, and out-of-range offsets must be rejected."""
        with pytest.raises(ValueError, match="total_size"):
            BufferAllocator(total_size=0, alignment=64)
        with pytest.raises(ValueError, match="total_size"):
            BufferAllocator(total_size=True, alignment=64)
        with pytest.raises(ValueError, match="alignment"):
            BufferAllocator(total_size=1024, alignment=0)
        with pytest.raises(ValueError, match="alignment"):
            BufferAllocator(total_size=1024, alignment=False)

        allocator = BufferAllocator(total_size=256, alignment=64)
        for bad_size in (0, -64, True):
            with pytest.raises(ValueError, match="size"):
                allocator.alloc(bad_size)
        with pytest.raises(ValueError, match="offset"):
            allocator.free(-64, 64)
        with pytest.raises(ValueError, match="size"):
            allocator.free(0, 0)
        with pytest.raises(ValueError, match="exceeds total_size"):
            allocator.free(192, 128)

    @pytest.mark.cpu
    def test_randomized_churn_preserves_invariants_and_full_recovery(self):
        """Randomized multi-size alloc/free churn must preserve disjointness, coalescing, and full recovery."""
        import numpy as np

        total_size = 65536
        alignment = 64
        allocator = BufferAllocator(total_size=total_size, alignment=alignment)
        rng = np.random.default_rng(12345)
        live: dict[int, int] = {}

        for _ in range(3000):
            if live and rng.random() < 0.55:
                offset = int(rng.choice(list(live.keys())))
                size = live.pop(offset)
                allocator.free(offset, size)
            else:
                size = int(rng.integers(1, 2048))
                try:
                    offset = allocator.alloc(size)
                except MemoryError:
                    continue
                assert offset not in live
                aligned = (size + alignment - 1) // alignment * alignment
                for other_offset, other_size in live.items():
                    other_aligned = (other_size + alignment - 1) // alignment * alignment
                    assert offset + aligned <= other_offset or other_offset + other_aligned <= offset
                live[offset] = size

            blocks = allocator.free_blocks
            for i in range(len(blocks) - 1):
                assert blocks[i][0] + blocks[i][1] < blocks[i + 1][0]
            free_bytes = sum(length for _, length in blocks)
            live_bytes = sum((sz + alignment - 1) // alignment * alignment for sz in live.values())
            assert free_bytes + live_bytes == total_size

        for offset, size in live.items():
            allocator.free(offset, size)
        assert allocator.free_blocks == [(0, total_size)]

    @pytest.mark.cpu
    def test_first_fit_policy_matches_reviewer_sequence(self):
        """Exact first-fit regression: 640/64/384 -> free first & last -> 320/384/320 all fit."""
        allocator = BufferAllocator(total_size=1088, alignment=64)
        first = allocator.alloc(640)
        middle = allocator.alloc(64)
        last = allocator.alloc(384)
        assert (first, middle, last) == (0, 640, 704)

        allocator.free(first, 640)
        allocator.free(last, 384)
        assert allocator.free_blocks == [(0, 640), (704, 384)]

        b1 = allocator.alloc(320)
        b2 = allocator.alloc(384)
        b3 = allocator.alloc(320)
        assert (b1, b2, b3) == (0, 704, 320)
        assert allocator.free_blocks == []

        allocator.free(b1, 320)
        allocator.free(b3, 320)
        allocator.free(middle, 64)
        allocator.free(b2, 384)
        assert allocator.free_blocks == [(0, 1088)]

    @pytest.mark.cpu
    def test_first_fit_prefers_lowest_offset_fitting_hole(self):
        """First-fit selects the lowest-offset sufficient hole rather than the tightest hole."""
        allocator = BufferAllocator(total_size=1024, alignment=64)
        a = allocator.alloc(64)
        b = allocator.alloc(256)
        c = allocator.alloc(64)
        d = allocator.alloc(128)
        _e = allocator.alloc(64)
        assert (a, b, c, d) == (0, 64, 320, 384)

        allocator.free(b, 256)
        allocator.free(d, 128)

        # First-fit places the 128-byte request at offset 64 (splitting the 256-byte hole),
        # leaving the 128-byte hole at offset 384 intact.
        assert allocator.alloc(128) == 64
        assert allocator.free_blocks == [(192, 128), (384, 128), (576, 448)]

    @staticmethod
    def _assert_tree_invariants(allocator: BufferAllocator) -> None:
        """Verify B+Tree balance, ordering, subtree max_size, separator keys, and leaf links."""
        from vllm_omni.distributed.omni_connectors.utils.memory_pool import (
            _MAX_KEYS,
            _MIN_KEYS,
            _FreeListInternalNode,
            _FreeListLeaf,
        )

        def check(
            node: _FreeListLeaf | _FreeListInternalNode, is_root: bool
        ) -> tuple[int, int, _FreeListLeaf, _FreeListLeaf]:
            if isinstance(node, _FreeListLeaf):
                assert len(node.starts) == len(node.sizes)
                if is_root:
                    assert len(node.starts) <= _MAX_KEYS
                else:
                    assert _MIN_KEYS <= len(node.starts) <= _MAX_KEYS
                for i in range(len(node.starts) - 1):
                    assert node.starts[i] < node.starts[i + 1]
                for seg_size in node.sizes:
                    assert seg_size > 0
                expected_max = max(node.sizes) if node.sizes else 0
                assert node.max_size == expected_max
                max_start = node.starts[-1] if node.starts else -1
                return max_start, expected_max, node, node

            n_children = len(node.children)
            assert len(node.max_starts) == n_children
            assert len(node.child_max) == n_children
            if is_root:
                assert 2 <= n_children <= _MAX_KEYS
            else:
                assert _MIN_KEYS <= n_children <= _MAX_KEYS
            prev_max_start = -1
            first_leaf: _FreeListLeaf | None = None
            last_leaf: _FreeListLeaf | None = None
            for i, child in enumerate(node.children):
                child_max_start, child_max_size, fl, ll = check(child, is_root=False)
                assert child_max_start > prev_max_start
                assert node.max_starts[i] == child_max_start
                assert node.child_max[i] == child_max_size
                prev_max_start = child_max_start
                if first_leaf is None:
                    first_leaf = fl
                else:
                    assert last_leaf is not None
                    assert last_leaf.next is fl
                    assert fl.prev is last_leaf
                last_leaf = ll
            assert node.max_size == max(node.child_max)
            assert first_leaf is not None and last_leaf is not None
            return prev_max_start, node.max_size, first_leaf, last_leaf

        _, _, first_leaf, last_leaf = check(allocator._root, is_root=True)
        cur: _FreeListLeaf | None = allocator._first_leaf
        assert cur is first_leaf
        assert cur.prev is None
        while cur.next is not None:
            assert cur.next.prev is cur
            cur = cur.next
        assert cur is last_leaf

    @pytest.mark.cpu
    def test_differential_first_fit_equivalence_against_linear_reference(self):
        """5,000 randomized ops must match the original linear first-fit policy step-for-step."""

        class _LinearFirstFitReference:
            def __init__(self, total_size: int, alignment: int):
                self.total_size = total_size
                self.alignment = alignment
                self.free_blocks: list[tuple[int, int]] = [(0, total_size)]

            def alloc(self, size: int) -> int:
                aligned = (size + self.alignment - 1) // self.alignment * self.alignment
                for i, (start, block_size) in enumerate(self.free_blocks):
                    if block_size >= aligned:
                        remaining = block_size - aligned
                        if remaining > 0:
                            self.free_blocks[i] = (start + aligned, remaining)
                        else:
                            self.free_blocks.pop(i)
                        return start
                raise MemoryError("OOM")

            def free(self, offset: int, size: int) -> str:
                aligned = (size + self.alignment - 1) // self.alignment * self.alignment
                end = offset + aligned
                for start, length in self.free_blocks:
                    if offset == start and aligned == length:
                        return "double_free_exact"
                    if offset >= start and end <= start + length:
                        return "double_free_contained"
                    if not (end <= start or start + length <= offset):
                        raise RuntimeError("partial_overlap")
                self.free_blocks.append((offset, aligned))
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
                return "freed"

        import random

        rng = random.Random(20270102)
        for total_size, alignment in ((4096, 64), (1088, 64), (32768, 128)):
            allocator = BufferAllocator(total_size=total_size, alignment=alignment)
            ref = _LinearFirstFitReference(total_size=total_size, alignment=alignment)
            live: dict[int, int] = {}
            steps = 5000 if total_size == 32768 else 1500

            for _ in range(steps):
                r = rng.random()
                if live and r < 0.45:
                    off = rng.choice(list(live.keys()))
                    sz = live.pop(off)
                    assert allocator.free(off, sz) is None
                    assert ref.free(off, sz) == "freed"
                    # Occasionally inject a double-free (exact or contained after coalescing)
                    if rng.random() < 0.08:
                        assert allocator.free(off, sz) is None
                        assert ref.free(off, sz) in ("double_free_exact", "double_free_contained")
                elif r < 0.50:
                    # Randomly inject contained double-free or partial overlap corruption
                    if ref.free_blocks and rng.random() < 0.5:
                        fs, fl = rng.choice(ref.free_blocks)
                        if fl >= 2 * alignment and fs + alignment + fl <= total_size:
                            try:
                                ref.free(fs + alignment, fl)
                                raise AssertionError("Expected partial overlap RuntimeError in reference")
                            except RuntimeError:
                                with pytest.raises(RuntimeError):
                                    allocator.free(fs + alignment, fl)
                        else:
                            # Contained sub-block double-free
                            expected_status = "double_free_exact" if fl == alignment else "double_free_contained"
                            assert ref.free(fs, alignment) == expected_status
                            assert allocator.free(fs, alignment) is None
                else:
                    sz = alignment * rng.randint(1, max(1, total_size // (alignment * 4)))
                    ref_oom = False
                    try:
                        ref_off = ref.alloc(sz)
                    except MemoryError:
                        ref_oom = True
                        ref_off = -1

                    if ref_oom:
                        with pytest.raises(MemoryError):
                            allocator.alloc(sz)
                    else:
                        got_off = allocator.alloc(sz)
                        assert got_off == ref_off
                        live[got_off] = sz

                assert allocator.free_blocks == ref.free_blocks
                self._assert_tree_invariants(allocator)

            for off, sz in live.items():
                allocator.free(off, sz)
                ref.free(off, sz)
            assert allocator.free_blocks == [(0, total_size)]
            self._assert_tree_invariants(allocator)

    @pytest.mark.cpu
    def test_adversarial_sorted_and_reverse_sorted_fragmentation(self):
        """Ascending and descending free orders must preserve exact first-fit across splits/merges."""
        n = 1000
        block = 4096
        total_size = (2 * n + 1) * block
        for reverse in (False, True):
            allocator = BufferAllocator(total_size=total_size, alignment=block)
            held = [allocator.alloc(block) for _ in range(2 * n)]
            order = list(range(0, 2 * n, 2))
            if reverse:
                order.reverse()
            for idx in order:
                allocator.free(held[idx], block)
            self._assert_tree_invariants(allocator)

            # Exact first-fit must re-allocate from the lowest even offsets in ascending order.
            reallocated = [allocator.alloc(block) for _ in range(n)]
            assert reallocated == [idx * block for idx in range(0, 2 * n, 2)]
            self._assert_tree_invariants(allocator)

            for off in reallocated:
                allocator.free(off, block)
            for idx in range(1, 2 * n, 2):
                allocator.free(held[idx], block)
            assert allocator.free_blocks == [(0, total_size)]
            self._assert_tree_invariants(allocator)

    @pytest.mark.cpu
    def test_concurrent_fragmented_alloc_free_recovers_full_pool(self):
        """Concurrent threads contending on a fragmented pool must not leak or corrupt segments."""
        allocator = BufferAllocator(total_size=1024 * 1024, alignment=64)
        held = [allocator.alloc(4096) for _ in range(64)]
        for i in range(0, 64, 2):
            allocator.free(held[i], 4096)

        errors: list[Exception] = []

        def worker(worker_id: int) -> None:
            try:
                for step in range(200):
                    size = 64 * (1 + (worker_id + step) % 16)
                    offset = allocator.alloc(size)
                    allocator.free(offset, size)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not errors
        for i in range(1, 64, 2):
            allocator.free(held[i], 4096)
        assert allocator.free_blocks == [(0, 1024 * 1024)]


@pytest.mark.core_model
class TestManagedBuffer:
    """Unit tests for ManagedBuffer."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        # automatically invoked for every test method in the class
        self.allocator = BufferAllocator(total_size=4096, alignment=64)
        self.pool = torch.zeros(4096, dtype=torch.uint8)

    @pytest.mark.cpu
    def test_tensor_view(self):
        """Verify tensor property and as_tensor return correct views."""
        offset = self.allocator.alloc(64)
        buf = ManagedBuffer(self.allocator, offset, 64, self.pool)

        # Write float32 data via pool
        src = torch.arange(16, dtype=torch.float32)
        self.pool[offset : offset + 64] = src.view(torch.uint8)

        # Raw uint8 view
        assert buf.tensor.shape[0] == 64

        # Typed view
        typed = buf.as_tensor(dtype=torch.float32, shape=(4, 4))
        assert typed.shape == (4, 4)
        assert torch.equal(typed.flatten(), src)

        buf.release()

    @pytest.mark.cpu
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.bool])
    def test_as_tensor_supports_multiple_dtypes_without_allocating_dummy_tensor(self, dtype):
        """as_tensor should resolve element size via dtype.itemsize across supported dtypes."""
        itemsize = dtype.itemsize
        count = 16
        nbytes = count * itemsize
        offset = self.allocator.alloc(nbytes)
        buf = ManagedBuffer(self.allocator, offset, nbytes, self.pool)
        try:
            from unittest.mock import patch

            with patch("torch.tensor", side_effect=AssertionError("should not allocate dummy tensor")):
                view = buf.as_tensor(dtype=dtype, shape=(4, 4))
            assert view.dtype == dtype
            assert view.shape == (4, 4)
        finally:
            buf.release()

    @pytest.mark.cpu
    def test_context_manager_releases_buffer(self):
        """Verify context manager releases buffer and space is reusable."""
        offset = self.allocator.alloc(128)

        with ManagedBuffer(self.allocator, offset, 128, self.pool) as buf:
            assert not buf._released

        assert buf._released

        # Space should be reusable
        new_offset = self.allocator.alloc(128)
        assert new_offset == offset

    @pytest.mark.cpu
    def test_to_bytes_cpu_pool(self):
        """Smoke-test Mooncake's ManagedBuffer byte extraction on CPU pools."""
        expected = bytes(range(64))
        offset = self.allocator.alloc(len(expected))
        buf = ManagedBuffer(self.allocator, offset, len(expected), self.pool)
        self.pool[offset : offset + len(expected)] = torch.tensor(list(expected), dtype=torch.uint8)

        try:
            assert buf.to_bytes() == expected
        finally:
            buf.release()

    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for GPU pool smoke test")
    def test_to_bytes_cuda_pool(self):
        """Smoke-test Mooncake's existing CUDA pool D2H byte path."""
        expected = bytes(range(64))
        allocator = BufferAllocator(total_size=4096, alignment=64)
        pool = torch.zeros(4096, dtype=torch.uint8, device="cuda:0")
        offset = allocator.alloc(len(expected))
        buf = ManagedBuffer(allocator, offset, len(expected), pool)
        pool[offset : offset + len(expected)].copy_(torch.tensor(list(expected), dtype=torch.uint8, device="cuda:0"))

        try:
            assert buf.to_bytes() == expected
        finally:
            buf.release()


def _make_kv_payload(device: str | torch.device = "cpu") -> tuple[KVCacheTransferData, torch.Tensor, torch.Tensor]:
    key_tensor = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    value_tensor = key_tensor + 100
    payload = KVCacheTransferData(
        request_id="moon-smoke",
        layer_blocks={"key_cache": [key_tensor], "value_cache": [value_tensor]},
        block_ids=[1],
        metadata={"seq_len": 3},
    )
    return payload, key_tensor, value_tensor


class TestMooncakePackedPayloadSmoke:
    """Smoke tests for Mooncake raw payload helpers without real Mooncake/RDMA."""

    @pytest.mark.cpu
    def test_load_header_from_cpu_tensor(self):
        payload, _, _ = _make_kv_payload()
        raw = payload.to_bytes()
        packed = torch.tensor(list(raw), dtype=torch.uint8)
        header, data_start = KVCacheTransferData._load_header_from_tensor(packed)

        assert header["rid"] == "moon-smoke"
        assert data_start == 4 + int.from_bytes(raw[:4], "big")

    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA is required for packed CUDA smoke test",
    )
    def test_from_bytes_device_cuda_round_trip(self):
        payload, key_tensor, value_tensor = _make_kv_payload(device="cuda:0")
        packed = payload.to_gpu_tensor()

        header, data_start = KVCacheTransferData._load_header_from_tensor(packed)
        decoded = KVCacheTransferData.from_bytes_device(packed)

        assert header["rid"] == "moon-smoke"
        assert data_start == 4 + int.from_bytes(payload.to_bytes()[:4], "big")
        assert decoded["layer_blocks"]["key_cache"][0].is_cuda
        assert decoded["layer_blocks"]["value_cache"][0].is_cuda
        assert torch.equal(decoded["layer_blocks"]["key_cache"][0].cpu(), key_tensor.cpu())
        assert torch.equal(decoded["layer_blocks"]["value_cache"][0].cpu(), value_tensor.cpu())
