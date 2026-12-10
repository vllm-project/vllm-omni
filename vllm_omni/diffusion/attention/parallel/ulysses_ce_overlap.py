# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Strict Ulysses attention with copy-engine head-chunk overlap and SM-free cross-GPU signalling.

Plain strict Ulysses exchanges Q/K/V, runs attention and exchanges the output back to back. Here the rank-local heads
are split into ``chunks`` groups and every transfer runs on copy engines (cudaMemcpy2DAsync into peers' symmetric
memory), ordered across GPUs with CUDA stream memory operations (cuStreamWriteValue32 / cuStreamWaitValue32) instead
of kernels. Nothing in the exchange occupies an SM, so it hides behind attention, which runs on the compute stream:
chunk c+1's inputs arrive and chunk c-1's outputs leave while chunk c is computing.

Copies that stay on one GPU may consume SMs and memory bandwidth. Inputs are staged on the compute stream.
Earlier output groups join the existing first-peer return stream so the next attention can run concurrently;
the final group's local copy stays on the compute stream, parallel to its peer return. Only peer transfers are
assumed to use copy engines. One stream per peer allows the engines' per-operation latency to overlap across peers.

Each rank keeps the standard Ulysses head assignment (rank r owns heads [r*H/N, (r+1)*H/N)) and computes every head
with the same attention kernel over the same K/V, so the result is bit-identical to plain Ulysses whenever the kernel's
per-head result does not depend on how many heads one call covers. Attention reads its inputs from, and the caller
reads the output from, the symmetric workspace (no copy-out): the output view stays valid until the next call, whose
first action publishes READY only after earlier work on the compute stream has finished.

Flags (uint32, one producer and one consumer per slot) live at the start of each rank's workspace:
``READY[N]``: writer's regions are free for this epoch; ``IN[chunks][N]``: writer's chunk inputs landed here;
``OUT[N]``: writer's outputs for every chunk landed here.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from copy import copy
from functools import cache
from itertools import accumulate
from typing import cast

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from vllm_omni.diffusion.distributed.a2a_permute import _ce_runtime

_WAIT_GEQ = 0x0
_COPY_DEFAULT = 4  # cudaMemcpyDefault: peer pointers come from the symmetric-memory mappings
_ALIGN = 4096


class _ValueOp(ctypes.Structure):
    _fields_ = [
        ("operation", ctypes.c_int),
        ("address", ctypes.c_uint64),
        ("value", ctypes.c_uint64),
        ("flags", ctypes.c_uint),
        ("alias", ctypes.c_uint64),
    ]


class _MemOp(ctypes.Union):
    _fields_ = [("value_op", _ValueOp), ("padding", ctypes.c_uint64 * 6)]


@cache
def _driver() -> ctypes.CDLL:
    lib = ctypes.CDLL("libcuda.so.1")
    for name in ("cuStreamWriteValue32_v2", "cuStreamWaitValue32_v2"):
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
    batch = getattr(lib, "cuStreamBatchMemOp_v2", None)
    if batch is not None:
        batch.restype = ctypes.c_int
        batch.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(_MemOp), ctypes.c_uint]
    return lib


def _check(result: int, what: str) -> None:
    if result != 0:
        raise RuntimeError(f"{what} failed with error {result}")


class PreparationError(RuntimeError):
    """A peer could not prepare its local resources before starting the exchange."""


def prepare_local(fn, control):
    failure = None
    try:
        with torch.inference_mode(False), torch.no_grad():
            result = fn()
    except Exception as exc:
        recoverable = isinstance(exc, (PreparationError, torch.OutOfMemoryError, MemoryError, OSError))
        failure = (recoverable, f"{type(exc).__name__}: {exc}")
    peers: list[tuple[bool, str] | None] = [None] * dist.get_world_size(control)
    dist.all_gather_object(peers, failure, group=control)
    errors = [(rank, item[1]) for rank, item in enumerate(peers) if item is not None]
    if errors:
        error_type = PreparationError if all(item[0] for item in peers if item) else RuntimeError
        raise error_type(f"Ulysses local preparation failed: {errors}")
    return result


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
        self.packed_output: torch.Tensor | None = None
        self.capacity = 0
        self.max_chunks = 0
        self.layout: tuple | None = None
        self.peers = [(self.rank + i) % self.n for i in range(1, self.n)]
        self.t_in = {p: torch.cuda.Stream(device=device) for p in self.peers}
        self.t_out = {p: torch.cuda.Stream(device=device) for p in self.peers}
        self.ev_inputs = torch.cuda.Event()
        self.ev_attn: list[torch.cuda.Event] = []
        self.ev_input_ready: list[torch.cuda.Event] = []
        self.ev_in_done = {p: torch.cuda.Event() for p in self.peers}
        self.ev_out_done = {p: torch.cuda.Event() for p in self.peers}
        self.driver = _driver()
        self.epoch = [0]
        self.active_epoch: int | None = None
        _ce_runtime()

    def _epoch_offset(self, chunks):
        return -(-4 * self.n * (chunks + 2) // _ALIGN) * _ALIGN

    def _flag_bytes(self, chunks: int) -> int:
        return 2 * self._epoch_offset(chunks)

    def _configure(
        self,
        seq_local,
        heads,
        head_dim,
        chunks,
        dtype,
        *,
        prefix=0,
        query_prefix=0,
        front=True,
        tail=0,
        direct_output=False,
        defer_rendezvous=False,
    ) -> None:
        n, rank = self.n, self.rank
        if isinstance(chunks, int):
            if chunks <= 0 or heads % (n * chunks):
                raise ValueError(f"heads {heads} must divide evenly across {n} ranks and {chunks} chunks")
            widths = (heads // (n * chunks),) * chunks
        else:
            widths = tuple(chunks)
        if not widths or min(widths) <= 0 or sum(widths) * n != heads or not 0 <= tail <= seq_local:
            raise ValueError("Head widths must cover each rank's heads and the tail must fit its local query")
        if min(prefix, query_prefix) < 0 or (tail and query_prefix):
            raise ValueError("Replicated query rows cannot be combined with query-tail permutation")
        if direct_output and (n != 2 or prefix or query_prefix or tail):
            raise ValueError("Direct packed outputs require two ranks without replicated prefixes or query tails")
        layout = (seq_local, heads, head_dim, widths, dtype, prefix, front, tail, query_prefix, direct_output)
        if layout == self.layout:
            return
        es = dtype.itemsize
        rows = n * seq_local
        prefix_rows = (query_prefix, prefix, prefix)
        input_rows = tuple(rows + length for length in prefix_rows)
        input_bytes = sum(input_rows) * sum(widths) * head_dim * es
        max_chunks = max(len(widths), self.max_chunks)
        output_rows = rows if direct_output else seq_local + query_prefix
        required = self._flag_bytes(max_chunks) + input_bytes + output_rows * heads * head_dim * es
        if self.alloc is None or required > self.capacity or max_chunks > self.max_chunks:
            self._grow(max(required, self.capacity), max_chunks, defer_rendezvous)
        allocation = self.alloc
        assert allocation is not None
        self.s, self.h, self.d, self.k, self.es, self.dtype = seq_local, heads, head_dim, len(widths), es, dtype
        self.widths, self.offsets = widths, tuple(accumulate((0, *widths[:-1])))
        self.tail, self.prefix, self.query_prefix = tail, prefix, query_prefix
        self.front = front
        self.direct_output = direct_output
        self.peer_output_rows = tuple(peer * seq_local if direct_output else 0 for peer in range(n))
        self.data_off = offset = self._flag_bytes(self.max_chunks)
        self.inputs, self.peer_inputs, self.local_inputs, self.prefix_inputs = [], [], [], []
        for c, hc in enumerate(widths):
            parts, local, replicated = [], [], []
            destinations: dict[int, list[int]] = {peer: [] for peer in self.peers}
            pitch = hc * head_dim * es
            for t, length in enumerate(input_rows):
                end = offset + length * pitch
                part = allocation[offset:end].view(dtype).view(1, length, hc, head_dim)
                parts.append(part)
                length_prefix = prefix_rows[t]
                start = length_prefix if front else 0
                for peer in (*self.peers, rank):
                    row = self._query_row(rank, peer) if tail and c == self.k - 1 and t == 0 else rank
                    first = start + row * seq_local
                    if peer == rank:
                        local.append(part[:, first : first + seq_local])
                    else:
                        destinations[peer].append(offset + first * pitch)
                if length_prefix:
                    replicated.append(part[:, :length_prefix] if front else part[:, rows:])
                offset = end
            self.inputs.append(parts)
            self.local_inputs.append(local)
            self.peer_inputs.append(destinations)
            self.prefix_inputs.append(replicated)
        self.out_off = offset
        self.output_table = (
            allocation[offset : offset + output_rows * heads * head_dim * es]
            .view(dtype)
            .view(1, output_rows, heads, head_dim)
        )
        self.output = (
            self.output_table[:, rank * seq_local : (rank + 1) * seq_local] if direct_output else self.output_table
        )
        self.image_row = query_prefix if front else 0
        self.joint_row = 0 if front else seq_local
        self.output_image = self.output[:, self.image_row : self.image_row + seq_local]
        self.output_joint = self.output[:, self.joint_row : self.joint_row + query_prefix]
        self.staging: tuple[Callable[[tuple[int, ...]], object], ...] = ()
        self.prepared_attention = None
        self.attention_outputs: tuple[torch.Tensor, ...] = ()
        self.attention_calls: tuple[Callable[[], object], ...] = ()
        self.self_inputs = []
        if not prefix and not query_prefix and not tail and len(set(widths)) == 1:
            hc = widths[0]
            self.self_inputs = [
                view.as_strided((self.k, seq_local, hc, head_dim), (3 * rows * hc * head_dim, *view.stride()[1:]))
                for view in self.local_inputs[0]
            ]
        while len(self.ev_attn) < self.k:
            self.ev_attn.append(torch.cuda.Event())
        if self.n > 2:
            while len(self.ev_input_ready) < self.k - 1:
                self.ev_input_ready.append(torch.cuda.Event())
        self.flag_ops = {}
        self.graph_flag_ops = {}
        if getattr(self.driver, "cuStreamBatchMemOp_v2", None) is not None:
            for kind, chunk in (("ready", 0), ("out", 0), *(("in", c) for c in range(self.k))):
                operations = (_MemOp * len(self.peers))()
                for operation, peer in zip(operations, self.peers, strict=True):
                    operation.value_op.operation = 2 if kind == "ready" else 1
                    if kind != "ready":
                        operation.value_op.address = (
                            self.local_base + self._epoch_offset(self.max_chunks) + self._slot(kind, peer, chunk)
                        )
                self.flag_ops[kind, chunk] = operations
                graph_ops = (_MemOp * (len(self.peers) * (1 if kind == "ready" else 2)))()
                for index, peer in enumerate(self.peers):
                    if kind == "ready":
                        graph_ops[index].value_op.operation = 2
                        graph_ops[index].value_op.value = 1
                    else:
                        address = self.local_base + self._slot(kind, peer, chunk)
                        for slot, operation, value in ((2 * index, 1, 1), (2 * index + 1, 2, 0)):
                            graph_ops[slot].value_op.operation = operation
                            graph_ops[slot].value_op.address = address
                            graph_ops[slot].value_op.value = value
                self.graph_flag_ops[kind, chunk] = graph_ops
            if getattr(self, "connected_alloc", None) is self.alloc:
                self.bind_flags()
        self.layout = layout

    def bind_flags(self):
        """Bind already allocated CPU submission tables after peer connection."""
        for operation, peer in zip(self.flag_ops.get(("ready", 0), ()), self.peers):
            operation.value_op.address = (
                self.peer_base[peer] + self._epoch_offset(self.max_chunks) + self._slot("ready", self.rank)
            )
        for operation, peer in zip(self.graph_flag_ops.get(("ready", 0), ()), self.peers):
            operation.value_op.address = self.peer_base[peer] + self._slot("ready", self.rank)

    def _query_row(self, source, owner):
        if source == owner:
            return self.n - 1
        return owner if source == self.n - 1 else source

    def _grow(self, capacity: int, max_chunks: int, defer_rendezvous=False) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "ulysses_ce_overlap: cannot grow the symmetric-memory workspace during CUDA graph capture; "
                "warm up the maximum request shape before capture"
            )
        if capacity > self.capacity:
            capacity += min(capacity // 16, 16 * 1024**2)
        # Like a2a_permute's grow-only workspace: nothing may still use the previous allocation when it is released.
        torch.accelerator.synchronize(self.device)
        alloc = symm_mem._SymmetricMemory.empty_strided_p2p((capacity,), (1,), torch.uint8, self.device)
        alloc[: self._flag_bytes(max_chunks)].zero_()
        torch.accelerator.synchronize(self.device)
        self.alloc, self.capacity, self.max_chunks = alloc, capacity, max_chunks
        self.epoch[0] = 0
        self.local_base = alloc.data_ptr()
        self.layout = None
        if not defer_rendezvous:
            self.connect()

    def connect(self):
        self.handle = symm_mem.rendezvous(self.alloc, self.group.group_name)
        self.peer_base = tuple(self.handle.buffer_ptrs)
        self.connected_alloc = self.alloc

    def partition_view(self, widths):
        """Prepare another partition on the same allocation, streams and flags.

        Views are used serially on the same compute stream. run()'s READY and
        final joins protect reuse even when the next call has different widths.
        All ranks must switch partitions at the same logical invocation.
        """
        if len(widths) > self.max_chunks or sum(widths) != self.h // self.n:
            raise ValueError("A partition view must fit the existing workspace")
        plan = copy(self)
        plan.layout = None
        plan._configure(
            self.s,
            self.h,
            self.d,
            widths,
            self.dtype,
            prefix=self.prefix,
            query_prefix=self.query_prefix,
            front=self.front,
            tail=self.tail,
            direct_output=self.direct_output,
        )
        return plan

    def _slot(self, kind: str, writer: int, chunk: int = 0) -> int:
        n = self.n
        return 4 * {"ready": writer, "out": n + writer, "in": 2 * n + chunk * n + writer}[kind]

    def _signal(self, stream: torch.cuda.Stream, peer: int, kind: str, chunk: int = 0) -> None:
        if kind == "ready" and self.flag_ops:
            if peer == self.peers[-1]:
                self._submit_flags(stream, kind, chunk)
            return
        if self.active_epoch is not None:
            address = self.peer_base[peer] + self._epoch_offset(self.max_chunks) + self._slot(kind, self.rank, chunk)
            _check(
                self.driver.cuStreamWriteValue32_v2(stream.cuda_stream, address, self.active_epoch, 0),
                "cuStreamWriteValue32",
            )
            return
        address = self.peer_base[peer] + self._slot(kind, self.rank, chunk)
        _check(_driver().cuStreamWriteValue32_v2(stream.cuda_stream, address, 1, 0), "cuStreamWriteValue32")

    def _wait(self, stream: torch.cuda.Stream, writer: int, kind: str, chunk: int = 0) -> None:
        if kind != "ready" and self.flag_ops:
            if writer == self.peers[-1]:
                self._submit_flags(stream, kind, chunk)
            return
        if self.active_epoch is not None:
            address = self.local_base + self._epoch_offset(self.max_chunks) + self._slot(kind, writer, chunk)
            _check(
                self.driver.cuStreamWaitValue32_v2(stream.cuda_stream, address, self.active_epoch, _WAIT_GEQ),
                "cuStreamWaitValue32",
            )
            return
        address = self.local_base + self._slot(kind, writer, chunk)
        _check(
            _driver().cuStreamWaitValue32_v2(stream.cuda_stream, address, 1, _WAIT_GEQ),
            "cuStreamWaitValue32",
        )
        _check(_driver().cuStreamWriteValue32_v2(stream.cuda_stream, address, 0, 0), "cuStreamWriteValue32")

    def _submit_flags(self, stream, kind, chunk):
        operations = self.graph_flag_ops[kind, chunk] if self.active_epoch is None else self.flag_ops[kind, chunk]
        if self.active_epoch is not None:
            for operation in operations:
                operation.value_op.value = self.active_epoch
        _check(
            self.driver.cuStreamBatchMemOp_v2(stream.cuda_stream, len(operations), operations, 0), "cuStreamBatchMemOp"
        )

    def _copy(self, stream, dst, dpitch, src, spitch, width, height) -> None:
        runtime = _ce_runtime()
        runtime.CUDART_CHECK(
            runtime.lib.cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, _COPY_DEFAULT, stream.cuda_stream)
        )

    def _enqueue_graph_inputs(self, chunk, sources):
        """Prioritize every peer's current chunk before admitting the next one."""
        width = self.widths[chunk] * self.d * self.es
        for peer in self.peers:
            stream = self.t_in[peer]
            if chunk:
                stream.wait_event(self.ev_input_ready[chunk - 1])
            head = peer * (self.h // self.n) + self.offsets[chunk]
            for offset, (pointer, pitch) in zip(self.peer_inputs[chunk][peer], sources):
                self._copy(
                    stream,
                    self.peer_base[peer] + offset,
                    width,
                    pointer + head * self.d * self.es,
                    pitch,
                    width,
                    self.s,
                )
            self._signal(stream, peer, "in", chunk)
            if chunk + 1 == self.k:
                self.ev_in_done[peer].record(stream)

    @torch.compiler.disable
    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        joint_kv=(),
        joint_query=None,
    ) -> torch.Tensor:
        """(1, s, H, D) local Q/K/V -> (1, s, H, D) attention output (a view into the workspace)."""
        rank, s, h, d, es = self.rank, self.s, self.h, self.d, self.es
        if len(joint_kv) != (2 if self.prefix else 0):
            raise ValueError("Replicated K/V must match the configured prefix")
        if (joint_query is not None) != bool(self.query_prefix):
            raise ValueError("Replicated query rows must match the configured query prefix")
        expected = (1, s, h, d)
        for x in (query, key, value):
            if tuple(x.shape) != expected or x.dtype != self.dtype or x.stride(-1) != 1 or x.stride(-2) != d:
                raise ValueError(
                    f"expected {expected} {self.dtype} with dense heads, got {tuple(x.shape)} {x.stride()}"
                )
        compute = torch.cuda.current_stream(self.device)
        peer_base = cast(tuple[int, ...], self.peer_base)
        local_return = self.t_out[self.peers[0]] if self.peers else compute
        hpr = h // self.n
        self.active_epoch = None
        if not torch.cuda.is_current_stream_capturing():
            self.epoch[0] = (self.epoch[0] + 1) & 0xFFFFFFFF
            if self.epoch[0] == 0:
                self.epoch[0] = 1
            self.active_epoch = self.epoch[0]

        # Publish READY: everything earlier on this stream (previous attention and output consumers) has finished.
        for p in self.peers:
            self._signal(compute, p, "ready")
        self.ev_inputs.record(compute)

        # Peer inputs: each peer's stream pushes this rank's rows of every chunk, then raises IN for that chunk.
        sources = [(x.data_ptr(), x.stride(1) * es) for x in (query, key, value)]
        gated_inputs = self.active_epoch is None and self.n > 2 and self.k > 1
        for p in self.peers:
            stream = self.t_in[p]
            stream.wait_event(self.ev_inputs)
            self._wait(stream, p, "ready")
            if gated_inputs:
                continue
            for c, hc in enumerate(self.widths):
                width = hc * d * es
                head0 = p * hpr + self.offsets[c]
                for offset, (ptr, pitch) in zip(self.peer_inputs[c][p], sources):
                    self._copy(stream, peer_base[p] + offset, width, ptr + head0 * d * es, pitch, width, s)
                self._signal(stream, p, "in", c)
            if self.active_epoch is None:
                self.ev_in_done[p].record(stream)
        if gated_inputs:
            self._enqueue_graph_inputs(0, sources)

        local_head = rank * hpr
        if self.prepared_attention is not None and self.query_prefix:
            self.prepared_attention.stage(joint_query, *joint_kv, local_head)
        if self.self_inputs:
            hc = self.widths[0]
            for dst, x in zip(self.self_inputs, (query, key, value)):
                dst.copy_(x[0, :, local_head : local_head + hpr].view(s, self.k, hc, d).permute(1, 0, 2, 3))
        if self.staging:
            pointers = tuple(ptr for ptr, _ in sources) + (joint_query.data_ptr() if joint_query is not None else 0,)
            pointers += tuple(x.data_ptr() for x in joint_kv) if joint_kv else (0, 0)
            for stage in self.staging:
                stage(pointers)
        pending: list[torch.Tensor] = []
        for c, hc in enumerate(self.widths):
            head = local_head + self.offsets[c]
            columns = slice(head, head + hc)
            if not self.self_inputs and not self.staging:
                for dst, x in zip(self.local_inputs[c], (query, key, value)):
                    dst.copy_(x[:, :, columns])
                replicated = ((joint_query,) if joint_query is not None else ()) + tuple(joint_kv)
                for dst, x in zip(self.prefix_inputs[c], replicated, strict=True):
                    dst.copy_(x[:, :, columns])
            for p in self.peers:
                self._wait(compute, p, "in", c)
            if gated_inputs and c + 1 < self.k:
                self.ev_input_ready[c].record(compute)
                self._enqueue_graph_inputs(c + 1, sources)
            q, kk, v = self.inputs[c]
            tail = self.tail if c == self.k - 1 else 0
            if self.prepared_attention is not None:
                self.attention_calls[c]()
                out = self.attention_outputs[c]
            else:
                out = attn_fn(q[:, :-tail] if tail else q, kk, v)
            if out.stride(-1) != 1 or out.stride(-2) != d:
                out = out.contiguous()
            pending.append(out)
            self.ev_attn[c].record(compute)
            pitch = out.stride(1) * es
            for p in self.peers:
                stream = self.t_out[p]
                stream.wait_event(self.ev_attn[c])
                row = self._query_row(p, rank) if tail else p
                image_start = self.query_prefix if self.front else 0
                self._copy(
                    stream,
                    peer_base[p] + self.out_off + ((self.peer_output_rows[p] + self.image_row) * h + head) * d * es,
                    h * d * es,
                    out.data_ptr() + (image_start + row * s) * pitch,
                    pitch,
                    hc * d * es,
                    s,
                )
                if self.query_prefix:
                    joint_start = 0 if self.front else self.n * s
                    self._copy(
                        stream,
                        peer_base[p] + self.out_off + (self.joint_row * h + head) * d * es,
                        h * d * es,
                        out.data_ptr() + joint_start * pitch,
                        pitch,
                        hc * d * es,
                        self.query_prefix,
                    )
            row = (self.query_prefix if self.front else 0) + (self.n - 1 if tail else rank) * s
            if s > tail and not self.direct_output:
                if c == self.k - 1:
                    self.output_image[:, : s - tail, columns].copy_(out[:, row : row + s - tail])
                else:
                    self._copy(
                        local_return,
                        self.output_image.data_ptr() + head * d * es,
                        h * d * es,
                        out.data_ptr() + row * pitch,
                        pitch,
                        hc * d * es,
                        s - tail,
                    )
            if tail:
                self.output_image[:, -tail:, columns].copy_(attn_fn(q[:, -tail:], kk, v))
            if self.query_prefix:
                joint_start = 0 if self.front else self.n * s
                if c == self.k - 1:
                    self.output_joint[:, :, columns].copy_(out[:, joint_start : joint_start + self.query_prefix])
                else:
                    self._copy(
                        local_return,
                        self.output_joint.data_ptr() + head * d * es,
                        h * d * es,
                        out.data_ptr() + joint_start * pitch,
                        pitch,
                        hc * d * es,
                        self.query_prefix,
                    )
        for p in self.peers:
            self._signal(self.t_out[p], p, "out")
            self.ev_out_done[p].record(self.t_out[p])

        # Every peer's output rows have landed; sources and chunk outputs may be released afterwards.
        for p in self.peers:
            if self.active_epoch is None:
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
    auto: bool = False,
    tail: bool = False,
    joint_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    joint_front: bool = True,
) -> torch.Tensor:
    """One runner per (group, device), grown to the largest shape seen; growth is collective and happens in lockstep
    on all ranks."""
    if query.device.type == "npu":
        # Ascend has no copy engines, so the same pipeline is built from asynchronous HCCL collectives.
        from vllm_omni.diffusion.attention.parallel.ulysses_overlap_npu import run_ulysses_overlap_npu

        return run_ulysses_overlap_npu(
            pg,
            query,
            key,
            value,
            attn_fn,
            chunks=chunks,
            auto=auto,
            tail=tail,
            joint_kv=joint_kv,
            joint_front=joint_front,
        )
    if joint_kv is not None:
        raise ValueError("the replicated joint K/V prefix is not supported by the CUDA copy-engine overlap")
    if auto or tail:
        raise ValueError("auto width selection and the query tail are NPU-only for the chunked overlap")
    _, s, h, d = query.shape
    cache_key = (pg.group_name, query.device)
    runner = _RUNNERS.get(cache_key)
    if runner is None:
        runner = _RUNNERS[cache_key] = CEOverlapUlysses(pg, device=query.device)
    runner._configure(s, h, d, chunks, query.dtype)
    return runner.run(query, key, value, attn_fn)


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
