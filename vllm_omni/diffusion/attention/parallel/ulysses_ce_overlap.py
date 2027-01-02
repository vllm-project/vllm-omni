# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Strict Ulysses attention with copy-engine head-chunk overlap and SM-free cross-GPU signalling.

Plain strict Ulysses exchanges Q/K/V, runs attention and exchanges the output back to back. Here the rank-local heads
are split into ``chunks`` groups and every transfer runs on copy engines (cudaMemcpy2DAsync into peers' symmetric
memory), ordered across GPUs with CUDA stream memory operations (cuStreamWriteValue32 / cuStreamWaitValue32) instead
of kernels. Nothing in the exchange occupies an SM, so it hides behind attention, which runs on the compute stream:
chunk c+1's inputs arrive and chunk c-1's outputs leave while chunk c is computing.

Copies that stay on one GPU (a rank's own rows) are SM work: the driver runs device-to-device memcpy as kernels, which
cannot start while attention holds every SM, so they run on the compute stream (inputs once up front as one strided
copy per tensor, each output chunk right after its attention). Only peer transfers go to copy engines, one stream per
peer so the engines' per-operation latency overlaps across peers.

Each rank keeps the standard Ulysses head assignment (rank r owns heads [r*H/N, (r+1)*H/N)) and computes every head
with the same attention kernel over the same K/V, so the result is bit-identical to plain Ulysses whenever the kernel's
per-head result does not depend on how many heads one call covers. Attention reads its inputs from, and the caller
reads the output from, the symmetric workspace (no copy-out): the output view stays valid until the next call, whose
first action publishes READY only after earlier work on the compute stream has finished.

Flags (uint32, monotonic epochs, one slot per writer rank) live at the start of each rank's workspace:
``READY[N]``: writer's regions are free for this epoch; ``IN[chunks][N]``: writer's chunk inputs landed here;
``OUT[N]``: writer's outputs for every chunk landed here.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from functools import cache

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from vllm_omni.diffusion.distributed.a2a_permute import _ce_runtime

_WAIT_GEQ = 0x0
_COPY_DEFAULT = 4  # cudaMemcpyDefault: peer pointers come from the symmetric-memory mappings
_ALIGN = 4096


@cache
def _driver() -> ctypes.CDLL:
    lib = ctypes.CDLL("libcuda.so.1")
    for name in ("cuStreamWriteValue32_v2", "cuStreamWaitValue32_v2"):
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
    return lib


def _check(result: int, what: str) -> None:
    if result != 0:
        raise RuntimeError(f"{what} failed with error {result}")


class CEOverlapUlysses:
    """One grow-only workspace per (group, device); call ``run`` once per attention layer, from one stream.

    The workspace is sized for the largest local shape seen and smaller shapes reuse it, so mixed resolutions and
    durations do not add allocations. Growth is collective (every rank sees the same shapes in lockstep).
    """

    def __init__(self, group: dist.ProcessGroup, *, device: torch.device) -> None:
        self.group = group
        self.n, self.rank = dist.get_world_size(group), dist.get_rank(group)
        self.device = device
        self.alloc: torch.Tensor | None = None
        self.capacity = 0
        self.max_chunks = 0
        self.layout: tuple | None = None
        self.epoch = 0
        self.peers = [(self.rank + i) % self.n for i in range(1, self.n)]
        self.t_in = {p: torch.cuda.Stream(device=device) for p in self.peers}
        self.t_out = {p: torch.cuda.Stream(device=device) for p in self.peers}
        self.ev_inputs = torch.cuda.Event()
        self.ev_attn: list[torch.cuda.Event] = []
        self.ev_in_done = {p: torch.cuda.Event() for p in self.peers}
        self.ev_out_done = {p: torch.cuda.Event() for p in self.peers}
        _driver()
        _ce_runtime()

    def _flag_bytes(self, chunks: int) -> int:
        # READY[N], OUT[N], IN[chunks][N] at the start of the workspace, so their addresses never hold data.
        return -(-4 * self.n * (chunks + 2) // _ALIGN) * _ALIGN

    def _configure(
        self,
        seq_local: int,
        heads: int,
        head_dim: int,
        chunks: int,
        dtype: torch.dtype,
        kv_heads: int | None = None,
        *,
        kv_seq_local: int | None = None,
        prefix_len: int = 0,
    ) -> None:
        kv_heads = heads if kv_heads is None else kv_heads
        kv_seq_local = seq_local if kv_seq_local is None else kv_seq_local
        layout = (seq_local, heads, head_dim, chunks, dtype, kv_heads, kv_seq_local, prefix_len)
        if layout == self.layout:
            return
        n, rank = self.n, self.rank
        if min(seq_local, kv_seq_local, heads, head_dim) <= 0 or prefix_len < 0:
            raise ValueError(f"Invalid overlap layout: {layout}")
        if chunks < 1 or heads % (n * chunks):
            raise ValueError(f"heads {heads} not divisible by world size {n} x chunks {chunks}")
        if kv_heads <= 0 or heads % kv_heads or kv_heads % n:
            raise ValueError("Ulysses overlap needs complete GQA groups on each rank")
        kv_chunks = min(chunks, kv_heads // n)
        if kv_heads % (n * kv_chunks) or chunks % kv_chunks:
            raise ValueError("Ulysses overlap chunks must align with KV head groups")
        es = dtype.itemsize
        hc = heads // (n * chunks)
        q_bytes = seq_local * heads * head_dim * es
        kv_bytes = (prefix_len + n * kv_seq_local) * (kv_heads // n) * head_dim * es
        data_bytes = 2 * (q_bytes + kv_bytes)
        max_chunks = max(chunks, self.max_chunks)
        required = self._flag_bytes(max_chunks) + data_bytes
        if self.alloc is None or required > self.capacity or max_chunks > self.max_chunks:
            self._grow(max(required, self.capacity), max_chunks)
        self.s, self.h, self.d, self.k, self.hc, self.es, self.dtype = seq_local, heads, head_dim, chunks, hc, es, dtype
        self.data_off = self._flag_bytes(self.max_chunks)
        alloc = self.alloc
        assert alloc is not None
        offset = self.data_off
        self.banks = []
        self.self_inputs = []
        views = []
        kv_layout = (kv_seq_local, kv_heads, kv_chunks, prefix_len, kv_bytes)
        for rows, h, count, prefix, bank_bytes in ((seq_local, heads, chunks, 0, q_bytes), kv_layout, kv_layout):
            width = h // (n * count)
            bank = alloc[offset : offset + bank_bytes].view(dtype).view(count, prefix + n * rows, width, head_dim)
            start = prefix + rank * rows
            local = bank[:, start : start + rows]
            self.banks.append((local.data_ptr() - alloc.data_ptr(), local.stride(0) * es, chunks // count))
            self.self_inputs.append(local)
            views.append(bank.unsqueeze(1))
            offset += bank_bytes
        self.inputs = [
            (views[0][c], views[1][c * kv_chunks // chunks], views[2][c * kv_chunks // chunks]) for c in range(chunks)
        ]
        if prefix_len:
            self.self_inputs.extend(bank[:, 0, :prefix_len] for bank in views[1:])
        self.input_shapes = [(1, x.size(1), n * x.size(0) * x.size(2), head_dim) for x in self.self_inputs]
        self.out_off = offset
        self.output = alloc[offset : offset + q_bytes].view(dtype).view(1, seq_local, heads, head_dim)
        self.self_outputs = self.output.view(seq_local, n, chunks, hc, head_dim).select(1, rank).unbind(1)
        while len(self.ev_attn) < chunks:
            self.ev_attn.append(torch.cuda.Event())
        self.layout = layout

    def _grow(self, capacity: int, max_chunks: int) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "ulysses_ce_overlap: cannot grow the symmetric-memory workspace during CUDA graph capture; "
                "warm up the maximum request shape before capture"
            )
        # Like a2a_permute's grow-only workspace: nothing may still use the previous allocation when it is released.
        torch.accelerator.synchronize(self.device)
        # cuMemCreate cannot reuse free blocks held by PyTorch's caching allocator.
        torch.accelerator.empty_cache()
        alloc = symm_mem._SymmetricMemory.empty_strided_p2p((capacity,), (1,), torch.uint8, self.device)
        alloc.zero_()  # flags start below every epoch
        handle = symm_mem.rendezvous(alloc, self.group.group_name)
        torch.accelerator.synchronize(self.device)
        dist.barrier(group=self.group)
        self.alloc, self.handle, self.capacity, self.max_chunks = alloc, handle, capacity, max_chunks
        self.peer_base = [int(p) for p in handle.buffer_ptrs]
        self.local_base = alloc.data_ptr()
        self.epoch = 0
        self.layout = None

    def _slot(self, kind: str, writer: int, chunk: int = 0) -> int:
        n = self.n
        return 4 * {"ready": writer, "out": n + writer, "in": 2 * n + chunk * n + writer}[kind]

    def _signal(self, stream: torch.cuda.Stream, peer: int, kind: str, chunk: int = 0) -> None:
        address = self.peer_base[peer] + self._slot(kind, self.rank, chunk)
        _check(_driver().cuStreamWriteValue32_v2(stream.cuda_stream, address, self.epoch, 0), "cuStreamWriteValue32")

    def _wait(self, stream: torch.cuda.Stream, writer: int, kind: str, chunk: int = 0) -> None:
        address = self.local_base + self._slot(kind, writer, chunk)
        _check(
            _driver().cuStreamWaitValue32_v2(stream.cuda_stream, address, self.epoch, _WAIT_GEQ),
            "cuStreamWaitValue32",
        )

    def _copy(self, stream, dst, dpitch, src, spitch, width, height) -> None:
        runtime = _ce_runtime()
        runtime.CUDART_CHECK(
            runtime.lib.cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, _COPY_DEFAULT, stream.cuda_stream)
        )

    @torch.compiler.disable
    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exchange local shards and return a reusable output with the query's shape."""
        n, rank, s, h, d, k, hc, es = self.n, self.rank, self.s, self.h, self.d, self.k, self.hc, self.es
        inputs = (query, key, value) + (prefix_kv or ())
        sources = []
        for i, (x, expected) in enumerate(zip(inputs, self.input_shapes, strict=True)):
            if x.shape != expected or x.dtype != self.dtype or x.device != self.device:
                raise ValueError(
                    f"expected {expected} {self.dtype} on {self.device}, got {x.shape} {x.dtype} on {x.device}"
                )
            if i < len(self.banks):
                row_elems = self.self_inputs[i].size(2) * d
                pitch = x.stride(1)
                if x.stride(-1) != 1 or x.stride(-2) != d or pitch < row_elems:
                    raise ValueError(f"expected dense heads, got {x.shape} {x.stride()}")
                sources.append((x.data_ptr(), pitch * es, row_elems * es, expected[1]))

        compute = torch.cuda.current_stream(self.device)
        self.epoch += 1
        width, hpr = hc * d * es, h // n

        # Publish READY: everything earlier on this stream (previous attention and output consumers) has finished.
        for p in self.peers:
            self._signal(compute, p, "ready")
        self.ev_inputs.record(compute)

        # Peer inputs: each peer's stream pushes this rank's rows of every chunk, then raises IN for that chunk.
        for p in self.peers:
            stream = self.t_in[p]
            stream.wait_event(self.ev_inputs)
            self._wait(stream, p, "ready")
            for c in range(k):
                for (ptr, pitch, row_bytes, rows), (offset, step, reuse) in zip(sources, self.banks):
                    if c % reuse:
                        continue
                    part = c // reuse
                    dst = self.peer_base[p] + offset + part * step
                    src = ptr + (p * (k // reuse) + part) * row_bytes
                    self._copy(stream, dst, row_bytes, src, pitch, row_bytes, rows)
                self._signal(stream, p, "in", c)
            self.ev_in_done[p].record(stream)

        # Own input rows: one strided SM copy per tensor while the first peer chunk is in flight.
        for dst, x in zip(self.self_inputs, inputs):
            local = x.view(x.size(1), n, dst.size(0), -1, d).select(1, rank)
            dst.copy_(local.transpose(0, 1))

        for p in self.peers:
            self.t_out[p].wait_event(self.ev_inputs)
            self._wait(self.t_out[p], p, "ready")
        pending = []
        for c in range(k):
            for p in self.peers:
                self._wait(compute, p, "in", c)
            q, kk, v = self.inputs[c]
            out = attn_fn(q, kk, v)  # (1, N*s, hc, D)
            if out.stride(-1) != 1 or out.stride(-2) != d or out.stride(1) != hc * d:
                out = out.contiguous()
            pending.append(out)
            self.ev_attn[c].record(compute)
            col0 = rank * hpr + c * hc
            for p in self.peers:
                stream = self.t_out[p]
                stream.wait_event(self.ev_attn[c])
                dst = self.peer_base[p] + self.out_off + col0 * d * es
                self._copy(stream, dst, h * d * es, out.data_ptr() + p * s * width, width, width, s)
            self.self_outputs[c].copy_(out[0, rank * s : (rank + 1) * s])
        for p in self.peers:
            self._signal(self.t_out[p], p, "out")
            self.ev_out_done[p].record(self.t_out[p])

        # Every peer's output rows have landed; sources and chunk outputs may be released afterwards.
        for p in self.peers:
            compute.wait_event(self.ev_in_done[p])
            compute.wait_event(self.ev_out_done[p])
            self._wait(compute, p, "out")
        del pending
        return self.output


_RUNNERS: dict[tuple, CEOverlapUlysses] = {}
# Whether the overlap is bit-identical to the standard exchange, per (group, attention kernel, shape, dtype, chunks).
# Shared by every layer; all ranks run the layers in the same order, so they fill it identically.
VERDICTS: dict[tuple, bool] = {}


def run_ulysses_ce_overlap(
    pg,
    query,
    key,
    value,
    attn_fn,
    *,
    chunks: int,
    chunk_sizes: tuple[int, ...] | None = None,
    prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Overlap QKV exchange with attn_fn and return the runner's reusable output.

    CUDA workspace growth is collective across ranks. Each KV group is
    exchanged once, even when multiple query chunks share it. A replicated
    prefix occupies the first KV rows and stays local. Explicit chunk_sizes
    select the ordered NPU layout and raise ValueError on other devices.
    """
    if query.device.type == "npu":
        if prefix_kv is not None:
            raise ValueError("prefix_kv requires CUDA copy-engine overlap")
        # Ascend has no copy engines, so the same pipeline is built from asynchronous HCCL collectives.
        from vllm_omni.diffusion.attention.parallel.ulysses_overlap_npu import run_ulysses_overlap_npu

        return run_ulysses_overlap_npu(pg, query, key, value, attn_fn, chunks=chunks, chunk_sizes=chunk_sizes)
    if chunk_sizes is not None:
        raise ValueError("explicit chunk sizes require NPU HCCL overlap")
    _, s, h, d = query.shape
    cache_key = (pg.group_name, query.device)
    runner = _RUNNERS.get(cache_key)
    if runner is None:
        runner = _RUNNERS[cache_key] = CEOverlapUlysses(pg, device=query.device)
    runner._configure(
        s,
        h,
        d,
        chunks,
        query.dtype,
        kv_seq_local=key.size(1),
        kv_heads=key.size(2),
        prefix_len=prefix_kv[0].size(1) if prefix_kv is not None else 0,
    )
    return runner.run(query, key, value, attn_fn, prefix_kv=prefix_kv)


def verify_ulysses_ce_kernel(
    pg: dist.ProcessGroup,
    device: torch.device,
    attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> bool:
    """Reuse the completed exchange's input region for a probe independent of the warmup data."""
    runner = _RUNNERS[(pg.group_name, device)]
    assert runner.alloc is not None
    scratch = runner.alloc[runner.data_off : runner.out_off].view(runner.dtype)
    scratch.normal_(generator=torch.Generator(device=device).manual_seed(0))
    chunk = runner.inputs[0]
    sizes = [x.numel() * (runner.k // reuse) for x, (_, _, reuse) in zip(chunk, runner.banks)]
    parts = scratch.split(sizes)
    inputs = [part.view(1, x.size(1), -1, x.size(3)) for part, x in zip(parts, chunk)]
    full = attn_fn(*inputs)
    partial = attn_fn(*(x[:, :, : part.size(2)].contiguous() for x, part in zip(inputs, chunk)))
    return torch.equal(full[:, :, : chunk[0].size(2)], partial)


def clear_ulysses_ce_overlap_runners() -> None:
    """Release the runners' symmetric-memory workspaces during worker shutdown (called by
    ``a2a_permute.clear_a2a_permute_workspaces``)."""
    VERDICTS.clear()
    npu = sys.modules.get("vllm_omni.diffusion.attention.parallel.ulysses_overlap_npu")
    if npu is not None:
        npu.clear_ulysses_overlap_npu_runners()
    if not _RUNNERS:
        return
    for device in {runner.device for runner in _RUNNERS.values()}:
        torch.accelerator.synchronize(device)
    _RUNNERS.clear()
