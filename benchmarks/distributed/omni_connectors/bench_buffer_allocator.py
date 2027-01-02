# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Alternating A/B CPU benchmark for BufferAllocator and ManagedBuffer.as_tensor.

Compares the frozen linear-scan baseline implementation from commit
a623d2a2e6e5c21a82e6349de2a92a5c599b722d against the current augmented B+Tree
exact first-fit BufferAllocator in the same process, verifying exact First-Fit
offset parity on every round and writing raw per-round records to JSON.

Usage:
    OMP_NUM_THREADS=1 PYTHONPATH=. python \\
        benchmarks/distributed/omni_connectors/bench_buffer_allocator.py \\
        --rounds 5 \\
        --output benchmarks/distributed/omni_connectors/buffer_allocator_ab_results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import torch

from vllm_omni.distributed.omni_connectors.utils.memory_pool import BufferAllocator, ManagedBuffer

BASE_SHA = "a623d2a2e6e5c21a82e6349de2a92a5c599b722d"


class _BaselineBufferAllocator:
    """Frozen linear-scan baseline BufferAllocator from commit a623d2a2e6e5c21a82e6349de2a92a5c599b722d."""

    def __init__(self, total_size: int, alignment: int = 4096):
        self.total_size = total_size
        self.alignment = alignment
        self.lock = threading.Lock()
        self.free_blocks: list[tuple[int, int]] = [(0, total_size)]

    def alloc(self, size: int) -> int:
        aligned_size = (size + self.alignment - 1) // self.alignment * self.alignment

        with self.lock:
            for i, (start, block_size) in enumerate(self.free_blocks):
                if block_size >= aligned_size:
                    new_start = start + aligned_size
                    new_size = block_size - aligned_size

                    if new_size > 0:
                        self.free_blocks[i] = (new_start, new_size)
                    else:
                        self.free_blocks.pop(i)
                    return start

        raise MemoryError(f"Out of memory in buffer pool. Requested {size} bytes (aligned {aligned_size}).")

    def free(self, offset: int, size: int) -> None:
        aligned_size = (size + self.alignment - 1) // self.alignment * self.alignment

        with self.lock:
            for start, length in self.free_blocks:
                if offset == start and aligned_size == length:
                    return
                if offset >= start and offset + aligned_size <= start + length:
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


class _BaselineManagedBuffer:
    """Frozen baseline ManagedBuffer.as_tensor from commit a623d2a2e6e5c21a82e6349de2a92a5c599b722d."""

    def __init__(self, offset: int, size: int, pool_tensor: torch.Tensor):
        self.offset = offset
        self.size = size
        self.pool_tensor = pool_tensor

    @property
    def tensor(self) -> torch.Tensor:
        return self.pool_tensor[self.offset : self.offset + self.size]

    def as_tensor(self, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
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


def _generate_fragmented_ops(
    num_segments: int,
    *,
    mode: str,
    alignment: int = 64,
    seed: int = 42,
) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
    """Build a deterministic sequence of alloc/free ops producing num_segments free holes.

    Returns (total_size, setup_ops, steady_state_ops) where setup_ops leaves the
    allocator fragmented with num_segments disjoint free blocks, and steady_state_ops
    is a sequence of (alloc_size, free_size) pairs tested after setup.
    """
    rng = random.Random(seed)
    # Allocate (2 * num_segments + 1) interleaved [pin, hole, pin, ..., pin] blocks
    # so freeing all num_segments odd-indexed blocks leaves exactly num_segments disjoint holes.
    block_sizes: list[int] = []
    for i in range(2 * num_segments + 1):
        if mode in ("same", "reverse"):
            block_sizes.append(alignment * 4)
        elif mode == "distinct":
            block_sizes.append(alignment * (1 + (i % 16)))
        else:
            raise ValueError(f"Unknown mode: {mode}")

    total_size = sum(block_sizes)
    offsets: list[int] = []
    cur = 0
    for sz in block_sizes:
        offsets.append(cur)
        cur += sz

    alloc_all = [(sz, off) for sz, off in zip(block_sizes, offsets)]
    free_indices = [2 * k + 1 for k in range(num_segments)]
    if mode == "reverse":
        # Free in strictly descending offset order (adversarial for sorted list insertion).
        free_indices.reverse()
    elif mode == "distinct":
        rng.shuffle(free_indices)

    setup_ops: list[tuple[int, int]] = [(sz, -1) for sz, _ in alloc_all]
    for idx in free_indices:
        setup_ops.append((-1, idx))

    # Steady-state alloc+free sizes: fit into the fragmented holes without exhausting the pool.
    min_hole = min(block_sizes[i] for i in free_indices)
    steady_ops = [(min_hole, min_hole) for _ in range(32)]
    return total_size, setup_ops, steady_ops


def _run_setup_and_steady(
    cls: type[_BaselineBufferAllocator] | type[BufferAllocator],
    total_size: int,
    setup_ops: list[tuple[int, int]],
    steady_ops: list[tuple[int, int]],
    alloc_offsets: dict[int, int],
    *,
    alignment: int = 64,
    steady_iters: int = 1,
) -> tuple[float, float, list[int], list[int], list[tuple[int, int]]]:
    allocator = cls(total_size, alignment=alignment)
    allocated: dict[int, int] = {}
    build_offsets: list[int] = []

    t0 = time.perf_counter()
    for i, (sz, free_idx) in enumerate(setup_ops):
        if sz >= 0:
            off = allocator.alloc(sz)
            allocated[i] = sz
            build_offsets.append(off)
        else:
            target_off = alloc_offsets[free_idx]
            target_sz = allocated.pop(free_idx)
            allocator.free(target_off, target_sz)
    build_ms = (time.perf_counter() - t0) * 1000.0

    steady_offsets: list[int] = []
    t1 = time.perf_counter()
    for _ in range(steady_iters):
        for alloc_sz, free_sz in steady_ops:
            off = allocator.alloc(alloc_sz)
            steady_offsets.append(off)
            allocator.free(off, free_sz)
    steady_us_per_op = ((time.perf_counter() - t1) * 1e6) / (len(steady_ops) * steady_iters)

    free_snapshot = allocator.free_blocks if isinstance(allocator, _BaselineBufferAllocator) else allocator.free_blocks
    return build_ms, steady_us_per_op, build_offsets, steady_offsets, list(free_snapshot)


def _run_tiny_holes(
    cls: type[_BaselineBufferAllocator] | type[BufferAllocator],
    num_tiny: int = 5000,
    alignment: int = 64,
    steady_iters: int = 1,
) -> tuple[float, float, list[int], list[tuple[int, int]]]:
    """Create num_tiny 64B holes followed by a single 4096B tail hole (worst-case first-fit scan)."""
    # Layout: [alloc 64B, alloc 64B] repeated num_tiny times, plus 4096B tail.
    total_size = num_tiny * (2 * alignment) + 4096
    allocator = cls(total_size, alignment=alignment)

    t0 = time.perf_counter()
    pinned: list[tuple[int, int]] = []
    holes: list[tuple[int, int]] = []
    for _ in range(num_tiny):
        pinned.append((allocator.alloc(alignment), alignment))
        holes.append((allocator.alloc(alignment), alignment))
    tail_buf = allocator.alloc(4096)
    for off, sz in holes:
        allocator.free(off, sz)
    build_ms = (time.perf_counter() - t0) * 1000.0

    # Each steady-state op allocates 64B (scanning past all 5,000 tiny holes? No:
    # allocate 4096B by freeing tail_buf first -> every 4096B alloc must skip all 5,000 64B holes!).
    allocator.free(tail_buf, 4096)
    offsets: list[int] = []
    t1 = time.perf_counter()
    for _ in range(steady_iters):
        off = allocator.alloc(4096)
        offsets.append(off)
        allocator.free(off, 4096)
    steady_us = ((time.perf_counter() - t1) * 1e6) / steady_iters

    snap = allocator.free_blocks
    return build_ms, steady_us, offsets, list(snap)


def _run_concurrent_workload(
    cls: type[_BaselineBufferAllocator] | type[BufferAllocator],
    *,
    num_segments: int = 1000,
    num_threads: int = 8,
    ops_per_thread: int = 100,
    alignment: int = 64,
) -> tuple[float, float, bool]:
    """Measure multi-thread alloc+free throughput on a fragmented pool."""
    total_size, setup_ops, _ = _generate_fragmented_ops(num_segments, mode="same", alignment=alignment, seed=99)
    allocator = cls(total_size, alignment=alignment)
    allocated: dict[int, int] = {}
    alloc_offsets: dict[int, int] = {}
    for i, (sz, free_idx) in enumerate(setup_ops):
        if sz >= 0:
            off = allocator.alloc(sz)
            allocated[i] = sz
            alloc_offsets[i] = off
        else:
            off = alloc_offsets[free_idx]
            allocator.free(off, allocated.pop(free_idx))

    barrier = threading.Barrier(num_threads)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            for _ in range(ops_per_thread):
                off = allocator.alloc(alignment)
                allocator.free(off, alignment)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    t0 = time.perf_counter()
    for t in threads:
        t.join()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if errors:
        raise RuntimeError(f"Worker error: {errors[0]}")

    total_ops = num_threads * ops_per_thread
    ops_per_sec = total_ops / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
    snap = allocator.free_blocks
    recovered = len(snap) > 0 and sum(sz for _, sz in snap) >= num_segments * alignment
    return elapsed_ms, ops_per_sec, recovered


def benchmark_fragmented(
    name: str,
    *,
    num_segments: int,
    mode: str,
    warmups: int,
    rounds: int,
    seed: int,
) -> dict[str, Any]:
    alignment = 64
    total_size, setup_ops, steady_ops = _generate_fragmented_ops(
        num_segments, mode=mode, alignment=alignment, seed=seed
    )

    # Precompute deterministic alloc_offsets via baseline once.
    alloc_offsets: dict[int, int] = {}
    allocated: dict[int, int] = {}
    probe = _BaselineBufferAllocator(total_size, alignment=alignment)
    for i, (sz, free_idx) in enumerate(setup_ops):
        if sz >= 0:
            off = probe.alloc(sz)
            allocated[i] = sz
            alloc_offsets[i] = off
        else:
            off = alloc_offsets[free_idx]
            probe.free(off, allocated.pop(free_idx))
    if len(probe.free_blocks) != num_segments:
        raise AssertionError(f"Expected {num_segments} disjoint free blocks, got {len(probe.free_blocks)}")

    steady_iters = 4 if num_segments <= 1000 else 1

    for _ in range(warmups):
        _run_setup_and_steady(
            _BaselineBufferAllocator,
            total_size,
            setup_ops,
            steady_ops,
            alloc_offsets,
            alignment=alignment,
            steady_iters=1,
        )
        _run_setup_and_steady(
            BufferAllocator,
            total_size,
            setup_ops,
            steady_ops,
            alloc_offsets,
            alignment=alignment,
            steady_iters=1,
        )

    base_build_ms: list[float] = []
    opt_build_ms: list[float] = []
    base_steady_us: list[float] = []
    opt_steady_us: list[float] = []
    offsets_match_all = True
    free_blocks_match_all = True

    for r in range(rounds):
        if r % 2 == 0:
            b_ms, b_us, b_bo, b_so, b_fb = _run_setup_and_steady(
                _BaselineBufferAllocator,
                total_size,
                setup_ops,
                steady_ops,
                alloc_offsets,
                alignment=alignment,
                steady_iters=steady_iters,
            )
            o_ms, o_us, o_bo, o_so, o_fb = _run_setup_and_steady(
                BufferAllocator,
                total_size,
                setup_ops,
                steady_ops,
                alloc_offsets,
                alignment=alignment,
                steady_iters=steady_iters,
            )
        else:
            o_ms, o_us, o_bo, o_so, o_fb = _run_setup_and_steady(
                BufferAllocator,
                total_size,
                setup_ops,
                steady_ops,
                alloc_offsets,
                alignment=alignment,
                steady_iters=steady_iters,
            )
            b_ms, b_us, b_bo, b_so, b_fb = _run_setup_and_steady(
                _BaselineBufferAllocator,
                total_size,
                setup_ops,
                steady_ops,
                alloc_offsets,
                alignment=alignment,
                steady_iters=steady_iters,
            )

        base_build_ms.append(b_ms)
        opt_build_ms.append(o_ms)
        base_steady_us.append(b_us)
        opt_steady_us.append(o_us)
        if b_bo != o_bo or b_so != o_so:
            offsets_match_all = False
        if b_fb != o_fb:
            free_blocks_match_all = False

    b_b_med = statistics.median(base_build_ms)
    o_b_med = statistics.median(opt_build_ms)
    b_s_med = statistics.median(base_steady_us)
    o_s_med = statistics.median(opt_steady_us)

    return {
        "name": name,
        "kind": "fragmented_alloc_free",
        "num_segments": num_segments,
        "mode": mode,
        "rounds": rounds,
        "steady_iters_per_round": steady_iters,
        "baseline_build_ms_per_round": [round(v, 3) for v in base_build_ms],
        "optimized_build_ms_per_round": [round(v, 3) for v in opt_build_ms],
        "baseline_build_median_ms": round(b_b_med, 3),
        "baseline_build_stdev_ms": round(statistics.stdev(base_build_ms) if len(base_build_ms) > 1 else 0.0, 3),
        "optimized_build_median_ms": round(o_b_med, 3),
        "optimized_build_stdev_ms": round(statistics.stdev(opt_build_ms) if len(opt_build_ms) > 1 else 0.0, 3),
        "build_speedup": round(b_b_med / o_b_med, 2) if o_b_med > 0 else 0.0,
        "baseline_alloc_free_us_per_round": [round(v, 3) for v in base_steady_us],
        "optimized_alloc_free_us_per_round": [round(v, 3) for v in opt_steady_us],
        "baseline_alloc_free_median_us": round(b_s_med, 3),
        "baseline_alloc_free_stdev_us": round(statistics.stdev(base_steady_us) if len(base_steady_us) > 1 else 0.0, 3),
        "optimized_alloc_free_median_us": round(o_s_med, 3),
        "optimized_alloc_free_stdev_us": round(statistics.stdev(opt_steady_us) if len(opt_steady_us) > 1 else 0.0, 3),
        "alloc_free_speedup": round(b_s_med / o_s_med, 2) if o_s_med > 0 else 0.0,
        "offsets_match": offsets_match_all,
        "free_blocks_match": free_blocks_match_all,
    }


def benchmark_tiny_holes(*, num_segments: int = 5000, warmups: int = 1, rounds: int = 5) -> dict[str, Any]:
    for _ in range(warmups):
        _run_tiny_holes(_BaselineBufferAllocator, num_tiny=num_segments, steady_iters=1)
        _run_tiny_holes(BufferAllocator, num_tiny=num_segments, steady_iters=1)

    base_build_ms: list[float] = []
    opt_build_ms: list[float] = []
    base_us: list[float] = []
    opt_us: list[float] = []
    offsets_match_all = True
    free_blocks_match_all = True

    for r in range(rounds):
        if r % 2 == 0:
            bb, bu, bo, bfb = _run_tiny_holes(_BaselineBufferAllocator, num_tiny=num_segments, steady_iters=4)
            ob, ou, oo, ofb = _run_tiny_holes(BufferAllocator, num_tiny=num_segments, steady_iters=4)
        else:
            ob, ou, oo, ofb = _run_tiny_holes(BufferAllocator, num_tiny=num_segments, steady_iters=4)
            bb, bu, bo, bfb = _run_tiny_holes(_BaselineBufferAllocator, num_tiny=num_segments, steady_iters=4)
        base_build_ms.append(bb)
        opt_build_ms.append(ob)
        base_us.append(bu)
        opt_us.append(ou)
        if bo != oo:
            offsets_match_all = False
        if bfb != ofb:
            free_blocks_match_all = False

    b_med = statistics.median(base_us)
    o_med = statistics.median(opt_us)
    return {
        "name": f"TinyHoles N={num_segments} ({num_segments}x64B + 1x4096B)",
        "kind": "tiny_holes_first_fit",
        "num_segments": num_segments,
        "rounds": rounds,
        "baseline_build_ms_per_round": [round(v, 3) for v in base_build_ms],
        "optimized_build_ms_per_round": [round(v, 3) for v in opt_build_ms],
        "baseline_alloc_free_us_per_round": [round(v, 3) for v in base_us],
        "optimized_alloc_free_us_per_round": [round(v, 3) for v in opt_us],
        "baseline_alloc_free_median_us": round(b_med, 3),
        "baseline_alloc_free_stdev_us": round(statistics.stdev(base_us) if len(base_us) > 1 else 0.0, 3),
        "optimized_alloc_free_median_us": round(o_med, 3),
        "optimized_alloc_free_stdev_us": round(statistics.stdev(opt_us) if len(opt_us) > 1 else 0.0, 3),
        "alloc_free_speedup": round(b_med / o_med, 2) if o_med > 0 else 0.0,
        "offsets_match": offsets_match_all,
        "free_blocks_match": free_blocks_match_all,
    }


def benchmark_concurrent(
    *,
    num_segments: int = 1000,
    num_threads: int = 8,
    ops_per_thread: int = 100,
    warmups: int = 1,
    rounds: int = 5,
) -> dict[str, Any]:
    for _ in range(warmups):
        _run_concurrent_workload(
            _BaselineBufferAllocator, num_segments=num_segments, num_threads=num_threads, ops_per_thread=ops_per_thread
        )
        _run_concurrent_workload(
            BufferAllocator, num_segments=num_segments, num_threads=num_threads, ops_per_thread=ops_per_thread
        )

    base_ms: list[float] = []
    opt_ms: list[float] = []
    base_ops_s: list[float] = []
    opt_ops_s: list[float] = []
    recovered_all = True

    for r in range(rounds):
        if r % 2 == 0:
            bm, bo, br = _run_concurrent_workload(
                _BaselineBufferAllocator,
                num_segments=num_segments,
                num_threads=num_threads,
                ops_per_thread=ops_per_thread,
            )
            om, oo, or_ = _run_concurrent_workload(
                BufferAllocator,
                num_segments=num_segments,
                num_threads=num_threads,
                ops_per_thread=ops_per_thread,
            )
        else:
            om, oo, or_ = _run_concurrent_workload(
                BufferAllocator,
                num_segments=num_segments,
                num_threads=num_threads,
                ops_per_thread=ops_per_thread,
            )
            bm, bo, br = _run_concurrent_workload(
                _BaselineBufferAllocator,
                num_segments=num_segments,
                num_threads=num_threads,
                ops_per_thread=ops_per_thread,
            )
        base_ms.append(bm)
        opt_ms.append(om)
        base_ops_s.append(bo)
        opt_ops_s.append(oo)
        if not (br and or_):
            recovered_all = False

    bm_med = statistics.median(base_ms)
    om_med = statistics.median(opt_ms)
    bo_med = statistics.median(base_ops_s)
    oo_med = statistics.median(opt_ops_s)
    return {
        "name": f"{num_threads}-thread contention (N={num_segments}, {num_threads * ops_per_thread} ops)",
        "kind": "concurrent_alloc_free",
        "num_segments": num_segments,
        "num_threads": num_threads,
        "total_ops": num_threads * ops_per_thread,
        "rounds": rounds,
        "baseline_ms_per_round": [round(v, 3) for v in base_ms],
        "optimized_ms_per_round": [round(v, 3) for v in opt_ms],
        "baseline_ops_per_sec_per_round": [round(v, 1) for v in base_ops_s],
        "optimized_ops_per_sec_per_round": [round(v, 1) for v in opt_ops_s],
        "baseline_median_ms": round(bm_med, 3),
        "baseline_stdev_ms": round(statistics.stdev(base_ms) if len(base_ms) > 1 else 0.0, 3),
        "optimized_median_ms": round(om_med, 3),
        "optimized_stdev_ms": round(statistics.stdev(opt_ms) if len(opt_ms) > 1 else 0.0, 3),
        "baseline_median_ops_per_sec": round(bo_med, 1),
        "optimized_median_ops_per_sec": round(oo_med, 1),
        "speedup": round(bm_med / om_med, 2) if om_med > 0 else 0.0,
        "full_recovery": recovered_all,
    }


def benchmark_as_tensor(*, warmups: int = 2, rounds: int = 5, iters: int = 2000) -> dict[str, Any]:
    torch.set_num_threads(1)
    pool = torch.zeros(8192, dtype=torch.uint8)
    base_buf = _BaselineManagedBuffer(0, 4096, pool)
    opt_alloc = BufferAllocator(8192, alignment=64)
    opt_buf = ManagedBuffer(opt_alloc, opt_alloc.alloc(4096), 4096, pool)  # type: ignore[arg-type]

    t_base = base_buf.as_tensor(torch.float32, (1024,))
    t_opt = opt_buf.as_tensor(torch.float32, (1024,))
    values_match = bool(torch.equal(t_base, t_opt))

    for _ in range(warmups):
        for _ in range(100):
            base_buf.as_tensor(torch.float32, (1024,))
            opt_buf.as_tensor(torch.float32, (1024,))

    base_us: list[float] = []
    opt_us: list[float] = []
    for r in range(rounds):
        if r % 2 == 0:
            t0 = time.perf_counter()
            for _ in range(iters):
                base_buf.as_tensor(torch.float32, (1024,))
            base_us.append(((time.perf_counter() - t0) * 1e6) / iters)

            t0 = time.perf_counter()
            for _ in range(iters):
                opt_buf.as_tensor(torch.float32, (1024,))
            opt_us.append(((time.perf_counter() - t0) * 1e6) / iters)
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                opt_buf.as_tensor(torch.float32, (1024,))
            opt_us.append(((time.perf_counter() - t0) * 1e6) / iters)

            t0 = time.perf_counter()
            for _ in range(iters):
                base_buf.as_tensor(torch.float32, (1024,))
            base_us.append(((time.perf_counter() - t0) * 1e6) / iters)

    b_med = statistics.median(base_us)
    o_med = statistics.median(opt_us)
    opt_buf.release()
    return {
        "name": "ManagedBuffer.as_tensor (float32, 4096 B)",
        "kind": "as_tensor",
        "rounds": rounds,
        "iters_per_round": iters,
        "baseline_us_per_round": [round(v, 3) for v in base_us],
        "optimized_us_per_round": [round(v, 3) for v in opt_us],
        "baseline_median_us": round(b_med, 3),
        "baseline_stdev_us": round(statistics.stdev(base_us) if len(base_us) > 1 else 0.0, 3),
        "optimized_median_us": round(o_med, 3),
        "optimized_stdev_us": round(statistics.stdev(opt_us) if len(opt_us) > 1 else 0.0, 3),
        "speedup": round(b_med / o_med, 2) if o_med > 0 else 0.0,
        "values_match": values_match,
    }


def benchmark_free_blocks_snapshot(*, num_segments: int = 5000, rounds: int = 5, iters: int = 200) -> dict[str, Any]:
    total_size, setup_ops, _ = _generate_fragmented_ops(num_segments, mode="same", alignment=64, seed=42)
    alloc = BufferAllocator(total_size, alignment=64)
    allocated: dict[int, int] = {}
    offsets: dict[int, int] = {}
    for i, (sz, free_idx) in enumerate(setup_ops):
        if sz >= 0:
            off = alloc.alloc(sz)
            allocated[i] = sz
            offsets[i] = off
        else:
            off = offsets[free_idx]
            alloc.free(off, allocated.pop(free_idx))

    base_alloc = _BaselineBufferAllocator(total_size, alignment=64)
    base_alloc.free_blocks = alloc.free_blocks

    base_us: list[float] = []
    opt_us: list[float] = []
    snapshots_match = True
    for r in range(rounds):
        if r % 2 == 0:
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = base_alloc.free_blocks
            base_us.append(((time.perf_counter() - t0) * 1e6) / iters)

            t0 = time.perf_counter()
            for _ in range(iters):
                snap = alloc.free_blocks
            opt_us.append(((time.perf_counter() - t0) * 1e6) / iters)
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                snap = alloc.free_blocks
            opt_us.append(((time.perf_counter() - t0) * 1e6) / iters)

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = base_alloc.free_blocks
            base_us.append(((time.perf_counter() - t0) * 1e6) / iters)
        if snap != base_alloc.free_blocks:
            snapshots_match = False

    return {
        "name": f"free_blocks snapshot (N={num_segments})",
        "kind": "free_blocks_snapshot",
        "num_segments": num_segments,
        "rounds": rounds,
        "baseline_us_per_round": [round(v, 3) for v in base_us],
        "optimized_us_per_round": [round(v, 3) for v in opt_us],
        "baseline_median_us": round(statistics.median(base_us), 3),
        "optimized_median_us": round(statistics.median(opt_us), 3),
        "snapshots_match": snapshots_match,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alternating A/B CPU benchmark for BufferAllocator.")
    parser.add_argument("--warmups", type=int, default=1, help="Warmup runs per workload (default: 1)")
    parser.add_argument("--rounds", type=int, default=5, help="Alternating A/B rounds (default: 5)")
    parser.add_argument(
        "--reverse-20k-rounds",
        type=int,
        default=1,
        help="Alternating rounds for adversarial reverse-sorted N=20000 (default: 1; baseline takes ~35s/round)",
    )
    parser.add_argument("--output", type=str, default="", help="Optional path to write full JSON results")
    args = parser.parse_args()
    if args.warmups < 0 or args.rounds < 1 or args.reverse_20k_rounds < 1:
        parser.error("--warmups must be >= 0 and round counts must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    results: list[dict[str, Any]] = [
        benchmark_fragmented(
            "Same-size N=64", num_segments=64, mode="same", warmups=args.warmups, rounds=args.rounds, seed=42
        ),
        benchmark_fragmented(
            "Same-size N=256", num_segments=256, mode="same", warmups=args.warmups, rounds=args.rounds, seed=43
        ),
        benchmark_fragmented(
            "Same-size N=1000", num_segments=1000, mode="same", warmups=args.warmups, rounds=args.rounds, seed=44
        ),
        benchmark_fragmented(
            "Same-size N=5000", num_segments=5000, mode="same", warmups=args.warmups, rounds=args.rounds, seed=45
        ),
        benchmark_fragmented(
            "Distinct-size N=1000",
            num_segments=1000,
            mode="distinct",
            warmups=args.warmups,
            rounds=args.rounds,
            seed=46,
        ),
        benchmark_fragmented(
            "Distinct-size N=5000",
            num_segments=5000,
            mode="distinct",
            warmups=args.warmups,
            rounds=args.rounds,
            seed=47,
        ),
        benchmark_fragmented(
            "Reverse-sorted N=1000",
            num_segments=1000,
            mode="reverse",
            warmups=args.warmups,
            rounds=args.rounds,
            seed=48,
        ),
        benchmark_fragmented(
            "Reverse-sorted N=5000",
            num_segments=5000,
            mode="reverse",
            warmups=args.warmups,
            rounds=args.rounds,
            seed=49,
        ),
        benchmark_fragmented(
            "Reverse-sorted N=20000",
            num_segments=20000,
            mode="reverse",
            warmups=0,
            rounds=args.reverse_20k_rounds,
            seed=50,
        ),
        benchmark_tiny_holes(num_segments=5000, warmups=args.warmups, rounds=args.rounds),
        benchmark_free_blocks_snapshot(num_segments=5000, rounds=args.rounds),
        benchmark_concurrent(
            num_segments=1000, num_threads=8, ops_per_thread=100, warmups=args.warmups, rounds=args.rounds
        ),
        benchmark_as_tensor(warmups=args.warmups, rounds=args.rounds),
    ]

    for item in results:
        if "offsets_match" in item and not item["offsets_match"]:
            raise AssertionError(f"First-Fit offset mismatch detected in {item['name']}!")
        if "free_blocks_match" in item and not item["free_blocks_match"]:
            raise AssertionError(f"free_blocks mismatch detected in {item['name']}!")

    payload: dict[str, Any] = {
        "benchmark": "BufferAllocator alternating A/B",
        "base_sha": BASE_SHA,
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "os_arch": f"{platform.system()}-{platform.machine()}",
            "device": "cpu",
            "omp_num_threads": "1",
        },
        "protocol": {
            "warmups": args.warmups,
            "rounds": args.rounds,
            "reverse_20k_rounds": args.reverse_20k_rounds,
            "order": "alternating_base_head_per_round",
        },
        "reproducer_command": (
            "OMP_NUM_THREADS=1 PYTHONPATH=. python "
            "benchmarks/distributed/omni_connectors/bench_buffer_allocator.py "
            "--rounds 5 --output benchmarks/distributed/omni_connectors/buffer_allocator_ab_results.json"
        ),
        "workloads": results,
    }

    print(
        f"BufferAllocator A/B ({platform.python_version()}, torch {torch.__version__}, "
        f"{platform.system()}-{platform.machine()}, {args.rounds} alternating rounds)"
    )
    print(
        f"{'Workload':42s} | {'Base build (ms)':>15s} | {'Opt build (ms)':>14s} | "
        f"{'Build x':>8s} | {'Base op (us)':>12s} | {'Opt op (us)':>11s} | {'Op x':>8s} | {'Match':>5s}"
    )
    print("-" * 134)
    for r in results:
        if r["kind"] == "fragmented_alloc_free":
            print(
                f"{r['name']:42s} | {r['baseline_build_median_ms']:15.2f} | {r['optimized_build_median_ms']:14.2f} | "
                f"{r['build_speedup']:7.1f}x | {r['baseline_alloc_free_median_us']:12.2f} | "
                f"{r['optimized_alloc_free_median_us']:11.2f} | {r['alloc_free_speedup']:7.1f}x | "
                f"{str(r['offsets_match']):>5s}"
            )
        elif r["kind"] == "tiny_holes_first_fit":
            print(
                f"{r['name']:42s} | {'-':>15s} | {'-':>14s} | {'-':>8s} | "
                f"{r['baseline_alloc_free_median_us']:12.2f} | {r['optimized_alloc_free_median_us']:11.2f} | "
                f"{r['alloc_free_speedup']:7.1f}x | {str(r['offsets_match']):>5s}"
            )
        elif r["kind"] == "concurrent_alloc_free":
            print(
                f"{r['name']:42s} | {r['baseline_median_ms']:12.2f}ms | {r['optimized_median_ms']:11.2f}ms | "
                f"{r['speedup']:7.1f}x | {r['baseline_median_ops_per_sec']:10.0f}/s | "
                f"{r['optimized_median_ops_per_sec']:9.0f}/s | {'ops/s':>8s} | {str(r['full_recovery']):>5s}"
            )
        elif r["kind"] == "as_tensor":
            print(
                f"{r['name']:42s} | {'-':>15s} | {'-':>14s} | {'-':>8s} | "
                f"{r['baseline_median_us']:12.2f} | {r['optimized_median_us']:11.2f} | "
                f"{r['speedup']:7.2f}x | {str(r['values_match']):>5s}"
            )
        else:
            print(
                f"{r['name']:42s} | {'-':>15s} | {'-':>14s} | {'-':>8s} | "
                f"{r['baseline_median_us']:12.2f} | {r['optimized_median_us']:11.2f} | {'snap':>8s} | "
                f"{str(r['snapshots_match']):>5s}"
            )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON results to {args.output}")


if __name__ == "__main__":
    main()
