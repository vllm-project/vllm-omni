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

    def test_defer_free_nonblocking_drain_and_oom_sync_oldest_only(self):
        """Deferred frees stay pending until ready; OOM syncs ONLY the oldest pending event."""

        class _FakeEvent:
            def __init__(self, ready: bool = False):
                self.ready = ready
                self.sync_calls = 0

            def query(self) -> bool:
                return self.ready

            def synchronize(self) -> None:
                self.sync_calls += 1
                self.ready = True

        allocator = BufferAllocator(total_size=128, alignment=64)
        off0 = allocator.alloc(64)
        off1 = allocator.alloc(64)
        assert (off0, off1) == (0, 64)

        ev0, ev1 = _FakeEvent(ready=False), _FakeEvent(ready=False)
        allocator.defer_free(off0, 64, ev0)
        allocator.defer_free(off1, 64, ev1)
        assert allocator.pending_free_count == 2
        assert allocator.free_blocks == []

        # OOM: must sync ONLY ev0 (oldest), leaving ev1 untouched and pending.
        reused0 = allocator.alloc(64)
        assert reused0 == off0
        assert ev0.sync_calls == 1
        assert ev1.sync_calls == 0
        assert allocator.pending_free_count == 1

        # Once ev1 completes on its own, alloc() drains it non-blockingly without synchronize().
        ev1.ready = True
        reused1 = allocator.alloc(64)
        assert reused1 == off1
        assert ev1.sync_calls == 0
        assert allocator.pending_free_count == 0

        allocator.free(reused0, 64)
        allocator.free(reused1, 64)
        assert allocator.free_blocks == [(0, 128)]

    def test_defer_free_coalescing_alloc_and_multithreaded_contention(self):
        """alloc() must keep syncing pending events to satisfy larger coalesced sizes and survive concurrent steals."""

        class _FakeEvent:
            def __init__(self, ready: bool = False):
                self.ready = ready
                self.sync_calls = 0

            def query(self) -> bool:
                return self.ready

            def synchronize(self) -> None:
                self.sync_calls += 1
                self.ready = True

        allocator = BufferAllocator(total_size=128, alignment=64)
        off0 = allocator.alloc(64)
        off1 = allocator.alloc(64)
        ev0, ev1 = _FakeEvent(ready=False), _FakeEvent(ready=False)
        allocator.defer_free(off0, 64, ev0)
        allocator.defer_free(off1, 64, ev1)

        # Requesting 128B requires syncing BOTH ev0 and ev1 so (0, 64) + (64, 64) coalesce.
        big_off = allocator.alloc(128)
        assert big_off == 0
        assert ev0.sync_calls == 1 and ev1.sync_calls == 1
        allocator.free(big_off, 128)

        # Multi-threaded contention with deferred frees must not raise spurious MemoryError.
        errors: list[Exception] = []

        def _worker() -> None:
            try:
                for _ in range(40):
                    off = allocator.alloc(64)
                    allocator.defer_free(off, 64, _FakeEvent(ready=False))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        allocator.drain_pending(wait=True)
        assert allocator.free_blocks == [(0, 128)]

    def test_drain_pending_wait_syncs_all(self):
        """drain_pending(wait=True) synchronizes and reclaims all pending blocks."""

        class _FakeEvent:
            def __init__(self):
                self.ready = False
                self.sync_calls = 0

            def query(self) -> bool:
                return self.ready

            def synchronize(self) -> None:
                self.sync_calls += 1
                self.ready = True

        allocator = BufferAllocator(total_size=128, alignment=64)
        off0 = allocator.alloc(64)
        off1 = allocator.alloc(64)
        ev0, ev1 = _FakeEvent(), _FakeEvent()
        allocator.defer_free(off0, 64, ev0)
        allocator.defer_free(off1, 64, ev1)

        assert allocator.drain_pending(wait=False) == 0
        assert allocator.drain_pending(wait=True) == 2
        assert ev0.sync_calls == 1 and ev1.sync_calls == 1
        assert allocator.pending_free_count == 0
        assert allocator.free_blocks == [(0, 128)]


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
            allocator.drain_pending(wait=True)

    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for async GPU release test")
    def test_cuda_managed_buffer_deferred_release_protects_async_clone(self):
        """Real GPU test: ManagedBuffer.release() must defer freeing until async clone() completes."""
        slot_bytes = 64 * 1024
        # 1) 2-slot pool: releasing slot 0 while consume stream is busy keeps slot 0 pending
        #    and hands out slot 1 non-blockingly without stalling the consume stream.
        allocator2 = BufferAllocator(total_size=2 * slot_bytes, alignment=4096)
        pool2 = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device="cuda:0")
        s_consume = torch.cuda.Stream()
        s_overwrite = torch.cuda.Stream()
        work_a = torch.randn((2048, 2048), device="cuda:0", dtype=torch.float32)
        work_b = torch.randn((2048, 2048), device="cuda:0", dtype=torch.float32)
        # Warm up cuBLAS so kernel launch overhead is predictable.
        _ = work_a @ work_b
        torch.cuda.current_stream().synchronize()

        off0 = allocator2.alloc(slot_bytes)
        pool2[off0 : off0 + slot_bytes].fill_(0x3C)
        torch.cuda.current_stream().synchronize()
        buf0 = ManagedBuffer(allocator2, off0, slot_bytes, pool2)

        with torch.cuda.stream(s_consume):
            for _ in range(24):
                _ = work_a @ work_b
            cloned0 = buf0.tensor.clone()
            buf0.release()

        assert allocator2.pending_free_count == 1
        off1 = allocator2.alloc(slot_bytes)
        assert off1 != off0
        s_consume.synchronize()
        assert torch.all(cloned0 == 0x3C).item()
        assert allocator2.drain_pending(wait=False) == 1
        allocator2.free(off1, slot_bytes)

        # 2) 1-slot pool (OOM reuse): overwriting reused slot from another stream MUST NOT corrupt
        #    in-flight async clone() because alloc() syncs the oldest pending release event first.
        allocator1 = BufferAllocator(total_size=slot_bytes, alignment=4096)
        pool1 = torch.zeros(slot_bytes, dtype=torch.uint8, device="cuda:0")
        off = allocator1.alloc(slot_bytes)
        pool1[off : off + slot_bytes].fill_(0x5A)
        torch.cuda.current_stream().synchronize()
        buf = ManagedBuffer(allocator1, off, slot_bytes, pool1)

        with torch.cuda.stream(s_consume):
            for _ in range(24):
                _ = work_a @ work_b
            cloned1 = buf.tensor.clone()
            buf.release()

        assert allocator1.pending_free_count == 1
        reused_off = allocator1.alloc(slot_bytes)
        assert reused_off == off
        with torch.cuda.stream(s_overwrite):
            pool1[reused_off : reused_off + slot_bytes].fill_(0xFF)
        s_consume.synchronize()
        s_overwrite.synchronize()
        assert torch.all(cloned1 == 0x5A).item()
        allocator1.free(reused_off, slot_bytes)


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
