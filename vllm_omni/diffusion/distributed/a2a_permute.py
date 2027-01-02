# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Ulysses all-to-all over symmetric memory.

Uses CUDA copy engines, exposed through functional custom ops:

    ulysses_qkv_ce(q, k, v, group_name, world_size)  # grouped CE forward
    ulysses_o_rev(y, group_name, world_size)     # (B, S, H/p, D) -> (B, S/p, H, D)

These replace the synchronous ``all_to_all_4D`` (permute + NCCL all_to_all_single)
used by Ulysses SP. All symmetric-memory bookkeeping (a grow-only workspace
and transport) lives *inside* the ops, so from torch.compile's point
of view each op is an opaque ``input -> output`` function: no graph break, no
visible buffer mutation, no Python control flow in the traced graph. A
``register_fake`` provides output metadata so Dynamo keeps the op in-graph.

NPU tensors retain their platform symmetric-memory implementation and eager
execution constraints. Grouped QKV and single-tensor gate exchanges dispatch
through the same platform entry points.
"""

from __future__ import annotations

import ctypes
import math
import sys
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed.distributed_c10d import _resolve_process_group
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.interface import pause_gc_during_capture

logger = init_logger(__name__)

_WORKSPACE_LOCK = threading.Lock()
# Bound graph staging per group to 15 MiB for equal-shape Q/K/V and 4 MiB
# each for gate and O (fixed inputs only, excluding allocator rounding).
_CE_GRAPH_MAX_INPUT_BYTES = 4 * 1024 * 1024
_CE_QKV_GRAPH_MAX_INPUT_BYTES = 5 * 1024 * 1024


@dataclass(slots=True)
class _SymmWorkspace:
    allocation: torch.Tensor
    handle: Any
    capacity_bytes: int
    stream_id: int
    views: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = field(default_factory=dict)
    # QKV, gate and O each retain their latest layout without evicting one another.
    ce_plans: dict[tuple[bool, int], _CEPlan] = field(default_factory=dict)
    ce_stream: torch.cuda.Stream | None = None
    ring_credited: bool = False


# A single grow-only byte workspace per device/process-group. Shape changes
# reuse a typed view into the workspace instead of retaining one allocation per
# historical request shape.
_SYMM_WORKSPACES: dict[tuple[torch.device, str], _SymmWorkspace] = {}


class _Extent3D(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in ("width", "height", "depth")]


class _PitchedPtr(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p)] + [(name, ctypes.c_size_t) for name in ("pitch", "xsize", "ysize")]


class _Memcpy3DParams(ctypes.Structure):
    _fields_ = [
        ("srcArray", ctypes.c_void_p),
        ("srcPos", _Extent3D),
        ("srcPtr", _PitchedPtr),
        ("dstArray", ctypes.c_void_p),
        ("dstPos", _Extent3D),
        ("dstPtr", _PitchedPtr),
        ("extent", _Extent3D),
        ("kind", ctypes.c_int),
    ]


@cache
def _ce_runtime() -> CudaRTLibrary:
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    if not current_omni_platform.is_cuda():
        raise ValueError("CE Ulysses requires the CUDA platform")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    if symm_mem.get_backend(device) != "CUDA":
        symm_mem.set_backend("CUDA")
    runtime = CudaRTLibrary()
    copy = runtime.lib.cudaMemcpy2DAsync
    copy.restype = ctypes.c_int
    copy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    copy3d = runtime.lib.cudaMemcpy3DAsync
    copy3d.restype = ctypes.c_int
    copy3d.argtypes = [ctypes.POINTER(_Memcpy3DParams), ctypes.c_void_p]
    return runtime


def validate_a2a_permute_config(
    *,
    enforce_eager: bool | None = None,
    ulysses_mode: str | None = None,
    ulysses_degree: int | None = None,
    ring_degree: int | None = None,
    allgather_degree: int | None = None,
    pipeline_parallel_size: int | None = None,
    data_parallel_size: int | None = None,
    scatter_idx: int | None = None,
    gather_idx: int | None = None,
) -> None:
    """Validate resolved NPU constraints without initializing the backend.

    Only supplied values are checked: the factory supplies configuration,
    direct strategy construction supplies initialized group sizes/layout,
    and each forward supplies its current mode. Callers own context lookup.
    """
    if not current_omni_platform.is_npu():
        return
    if enforce_eager is False:
        raise ValueError(
            "NPU ulysses_a2a_backend='copy_engine' currently requires enforce_eager=True (--enforce-eager)"
        )
    if pipeline_parallel_size is not None and pipeline_parallel_size != 1:
        raise ValueError(
            "NPU ulysses_a2a_backend='copy_engine' requires pipeline_parallel_size = 1 "
            "(NPUSHMEM symmetric allocation is WORLD-collective across stages)"
        )
    if data_parallel_size is not None and data_parallel_size != 1:
        raise ValueError(
            "NPU ulysses_a2a_backend='copy_engine' requires data_parallel_size = 1 "
            "(NPUSHMEM symmetric allocation is WORLD-collective across replicas)"
        )
    if (
        (ulysses_mode is not None and ulysses_mode != "strict")
        or (ulysses_degree is not None and ulysses_degree <= 1)
        or (ring_degree is not None and ring_degree != 1)
        or (allgather_degree is not None and allgather_degree < 1)
    ):
        raise ValueError(
            "NPU ulysses_a2a_backend='copy_engine' requires strict Ulysses without Ring "
            "(ulysses_mode='strict', ulysses_degree > 1, ring_degree = 1, allgather_degree >= 1)"
        )
    if (scatter_idx is not None and scatter_idx != 2) or (gather_idx is not None and gather_idx != 1):
        raise ValueError("NPU ulysses_a2a_backend='copy_engine' requires scatter_idx=2, gather_idx=1")


def ensure_a2a_permute_available() -> None:
    """Initialize the platform transport before serving requests."""
    if current_omni_platform.is_npu():
        from vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu import (
            ensure_a2a_permute_available as ensure_npu,
        )

        ensure_npu()
    else:
        _ce_runtime()


def _required_nbytes(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    return math.prod(shape) * dtype.itemsize


def _get_symm_buffer(
    symm_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    group_name: str,
    *,
    setup_context: Callable[[], AbstractContextManager[None]] = nullcontext,
) -> torch.Tensor:
    """Get a typed view from a grow-only symmetric-memory workspace.

    Allocation/growth and rendezvous are collective. Every rank reaches them in
    lockstep because sequence parallel execution is symmetric. Steady-state
    requests at or below the peak capacity take no synchronization path.
    """
    device = torch.device(device)
    key = (device, group_name)
    required_bytes = _required_nbytes(symm_shape, dtype)
    with _WORKSPACE_LOCK:
        # CE supplies a host-side agreement context on setup/growth. Check local
        # prerequisites before peers enter any collective or rendezvous.
        with setup_context():
            stream_id = torch.cuda.current_stream(device).cuda_stream
            workspace = _SYMM_WORKSPACES.get(key)
            if workspace is not None and workspace.stream_id != stream_id:
                raise RuntimeError("a2a_permute workspace must be used from a single CUDA stream")
            grow = workspace is None or workspace.capacity_bytes < required_bytes
            if grow and torch.cuda.is_current_stream_capturing():
                capacity = 0 if workspace is None else workspace.capacity_bytes
                raise RuntimeError(
                    "a2a_permute: cannot grow the symmetric-memory workspace "
                    f"from {capacity} to {required_bytes} bytes during CUDA graph capture; "
                    "warm up the maximum request shape before capture"
                )
            if workspace is None:
                # Initialize the process-group communicator before rendezvous.
                pg = _resolve_process_group(group_name)
                warm = torch.ones(1, device=device)
        if grow:
            if workspace is None:
                # NCCL symmetric-memory rendezvous requires the communicator to
                # exist before the first allocation. Collective errors propagate:
                # an unhealthy process group cannot safely be used for fallback.
                dist.all_reduce(warm, group=pg)
            with setup_context():
                # Do not release an older buffer while kernels still consume it.
                torch.accelerator.synchronize(device)
                # The workspace is created with cuMemCreate, outside the caching
                # allocator, so return PyTorch's unused cached blocks to the
                # driver first; synchronize alone does not do that.
                torch.accelerator.empty_cache()
                # Peer pointers must identify this allocation, not a pool base.
                allocation = symm_mem._SymmetricMemory.empty_strided_p2p((required_bytes,), (1,), torch.uint8, device)
            with setup_context():
                handle = symm_mem.rendezvous(allocation, group_name)
            workspace = _SymmWorkspace(
                allocation=allocation,
                handle=handle,
                capacity_bytes=required_bytes,
                stream_id=stream_id,
            )
            _SYMM_WORKSPACES[key] = workspace
        assert workspace is not None
        with setup_context():
            view_key = (symm_shape, dtype)
            buffer = workspace.views.get(view_key)
            if buffer is not None:
                return buffer
            buffer = workspace.handle.get_buffer(workspace.handle.rank, symm_shape, dtype)
            # Peer writes target the allocation base; keep the local view aligned
            # even when the handle exposes a window-relative pointer.
            if isinstance(buffer, torch.Tensor) and buffer.data_ptr() != workspace.allocation.data_ptr():
                buffer = workspace.allocation[:required_bytes].view(dtype).view(symm_shape)
            # Keep at most the forward and reverse views; capacity stays grow-only
            # without retaining a view for every historical request shape.
            if len(workspace.views) == 2:
                workspace.views.clear()
            workspace.views[view_key] = buffer
            return buffer


def clear_a2a_permute_workspaces() -> None:
    """Release cached symmetric-memory workspaces during worker shutdown."""
    npu_transport = sys.modules.get("vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu")
    if npu_transport is not None:
        npu_transport.clear_ulysses_symmetric_memory_workspace()
    # The copy-engine overlap runners own symmetric allocations too; release them while the groups are alive.
    ce_overlap = sys.modules.get("vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap")
    if ce_overlap is not None:
        ce_overlap.clear_ulysses_ce_overlap_runners()
    transport = sys.modules.get("vllm_omni.diffusion.distributed.ulysses_transport")
    if transport is not None:
        transport.clear_ulysses_transport_state()
    with _WORKSPACE_LOCK:
        if not _SYMM_WORKSPACES:
            return
        devices = {workspace.allocation.device for workspace in _SYMM_WORKSPACES.values()}
        for device in devices:
            torch.accelerator.synchronize(device)
        count = len(_SYMM_WORKSPACES)
        _SYMM_WORKSPACES.clear()
    logger.info("[a2a_permute] Released %d symmetric-memory workspace(s)", count)


class _CEPlan:
    """Cache copy geometry and stream resources for one exchange layout."""

    def __init__(self, inputs, shared, handle, world_size, reverse, transfer):
        self.signature = tuple((x.shape, x.stride(), x.dtype) for x in inputs)
        self.shared = shared
        self.handle = handle
        self.current = torch.cuda.current_stream(shared.device)
        self.transfer = transfer
        self.ready, self.done = torch.cuda.Event(), torch.cuda.Event()
        self.runtime = _ce_runtime()
        self.reverse = reverse
        self.graph: torch.cuda.CUDAGraph | None = None
        self.coalesce_inputs = len(inputs) == 3 and inputs[0].shape == inputs[1].shape == inputs[2].shape
        limit = _CE_QKV_GRAPH_MAX_INPUT_BYTES if self.coalesce_inputs else _CE_GRAPH_MAX_INPUT_BYTES
        self.use_graph = max(x.nbytes for x in inputs) <= limit
        p, rank = world_size, handle.rank
        order = [rank ^ i for i in range(p)] if p & (p - 1) == 0 else [(rank + i) % p for i in range(p)]
        self.remote = order[1:]
        self.operations: list[list[tuple[int, int, list[int] | _Memcpy3DParams]]] = [[] for _ in range(p)]
        section = 0
        for index, x in enumerate(inputs):
            batch, sequence, heads, dim = x.shape
            width = (heads if reverse else heads // p) * dim * x.element_size()
            rows = sequence // p if reverse else sequence
            source_pitch = x.stride(1) * x.element_size()
            dest_pitch = p * width if reverse else width
            for peer in range(p):
                dest = handle.buffer_ptrs[peer] + section + rank * (width if reverse else rows * width)
                offset = peer * (rows * source_pitch if reverse else width)
                args: list[int] | _Memcpy3DParams
                if batch == 1:
                    args = [dest, dest_pitch, 0, source_pitch, width, rows, 4]
                else:
                    args = _Memcpy3DParams()
                    args.srcPtr = _PitchedPtr(None, source_pitch, source_pitch, sequence)
                    args.dstPtr = _PitchedPtr(dest, dest_pitch, dest_pitch, rows if reverse else p * rows)
                    args.extent = _Extent3D(width, rows, batch)
                    args.kind = 4  # cudaMemcpyDefault, using symmetric peer mappings.
                self.operations[peer].append((index, offset, args))
            section += x.nbytes

    def run(self, inputs, zero_copy=False):
        # An outer graph already amortizes submission costs. Avoid nested
        # capture and staging in that case; large requests use direct CE.
        if not self.use_graph or torch.cuda.is_current_stream_capturing():
            return self._run_eager(inputs, copy_out=not zero_copy)
        if self.graph is None:
            if self.coalesce_inputs:
                batch, sequence, heads, dim = inputs[0].shape
                self.staging = inputs[0].new_empty(3 * batch, sequence, heads, dim)
                self.static_inputs = self.staging.view(3, batch, sequence, heads, dim).unbind(0)
            else:
                self.static_inputs = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in inputs)
            capture_stream = torch.cuda.Stream(device=self.shared.device)
            capture_stream.wait_stream(self.current)
            with torch.cuda.stream(capture_stream):
                self.graph_plan = _CEPlan(
                    self.static_inputs, self.shared, self.handle, len(self.operations), self.reverse, self.transfer
                )
                self.graph_plan._run_eager(self.static_inputs, copy_out=False)
            capture_stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with pause_gc_during_capture(), torch.cuda.graph(self.graph, stream=capture_stream):
                self.graph_plan._run_eager(self.static_inputs, copy_out=False)
            self.current.wait_stream(capture_stream)
        if self.coalesce_inputs:
            torch.cat(inputs, dim=0, out=self.staging)
        else:
            for fixed, incoming in zip(self.static_inputs, inputs):
                fixed.copy_(incoming)
        self.graph.replay()
        # The next exchange's initial barrier protects this copy-out. Clone
        # directly from symmetric memory to avoid retaining a graph output.
        return self.shared.clone()

    def _run_eager(self, inputs, *, copy_out=True):
        pointers = [x.data_ptr() for x in inputs]
        out = torch.empty_like(self.shared) if copy_out else None
        runtime = self.runtime

        def emit(peer, stream):
            for index, offset, args in self.operations[peer]:
                source = pointers[index] + offset
                if isinstance(args, list):
                    args[2] = source
                    result = runtime.lib.cudaMemcpy2DAsync(*args, stream)
                else:
                    args.srcPtr.ptr = source
                    result = runtime.lib.cudaMemcpy3DAsync(ctypes.byref(args), stream)
                runtime.CUDART_CHECK(result)

        # Peers must finish their previous copy-outs before we overwrite them.
        self.handle.barrier()
        self.ready.record(self.current)
        self.transfer.wait_event(self.ready)
        for peer in self.remote:
            emit(peer, self.transfer.cuda_stream)
        emit(self.handle.rank, self.current.cuda_stream)
        self.done.record(self.transfer)
        self.current.wait_event(self.done)
        self.handle.barrier()
        # Ordinary outputs survive later exchanges and satisfy custom-op aliasing.
        if out is not None:
            out.copy_(self.shared)
            return out
        # Zero-copy outputs stay valid until the next exchange, whose first
        # barrier waits for every rank's consumers.
        return self.shared


def _exchange_ce(
    inputs, group_name: str, world_size: int, reverse: bool = False, zero_copy: bool = False
) -> torch.Tensor:
    # Reuse a validated plan before repeating layout and workspace bookkeeping.
    plan_key = (reverse, len(inputs))
    workspace = _SYMM_WORKSPACES.get((inputs[0].device, group_name))
    if workspace is not None:
        plan = workspace.ce_plans.get(plan_key)
        signature = tuple((x.shape, x.stride(), x.dtype) for x in inputs)
        if plan is not None and plan.signature == signature:
            stream_id = torch.cuda.current_stream(inputs[0].device).cuda_stream
            if workspace.stream_id != stream_id:
                raise RuntimeError("a2a_permute workspace must be used from a single CUDA stream")
            return plan.run(inputs, zero_copy)
    _ce_runtime()
    # Preserve regular row-strided QKV views; pack only unsupported layouts.
    inputs = tuple(
        x
        if (
            x.stride(3) == 1 and x.stride(2) == x.size(3) and (x.size(0) == 1 or x.stride(0) == x.size(1) * x.stride(1))
        )
        else x.contiguous()
        for x in inputs
    )
    first = inputs[0]
    shared = _get_symm_buffer((sum(x.numel() for x in inputs),), first.dtype, first.device, group_name)
    workspace = _SYMM_WORKSPACES[(first.device, group_name)]
    if workspace.ce_stream is None:
        workspace.ce_stream = torch.cuda.Stream(device=first.device)
    signature = tuple((x.shape, x.stride(), x.dtype) for x in inputs)
    plan = workspace.ce_plans.get(plan_key)
    if plan is None or plan.signature != signature:
        plan = _CEPlan(inputs, shared, workspace.handle, world_size, reverse, workspace.ce_stream)
        workspace.ce_plans[plan_key] = plan
    return plan.run(inputs, zero_copy)


@torch.library.custom_op("vllm_omni_a2a::ulysses_qkv_ce", mutates_args=(), device_types="cuda")
def ulysses_qkv_ce(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    group_name: str,
    world_size: int,
    zero_copy: bool = False,
) -> torch.Tensor:
    """Push Q/K/V together into packed, batch-major symmetric outputs."""
    return _exchange_ce((query, key, value), group_name, world_size, zero_copy=zero_copy)


@ulysses_qkv_ce.register_fake
def _(query, key, value, group_name, world_size, zero_copy=False):
    return query.new_empty(query.numel() + key.numel() + value.numel())


# ---------------------------------------------------------------------------
# Reverse: (B, S_global, H_local, D) -> (B, S_local, H, D)
#   scatter sequence (dim 1), gather heads (dim 2). Matches all_to_all_4D(y,1,2).
# ---------------------------------------------------------------------------
@torch.library.custom_op("vllm_omni_a2a::ulysses_o_rev", mutates_args=(), device_types="cuda")
def ulysses_o_rev(y: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
    B, S, H, D = y.shape
    # The output leaves the attention layer, so it is always copied out.
    return _exchange_ce((y,), group_name, world_size, reverse=True).view(B, S // world_size, H * world_size, D)


@ulysses_o_rev.register_fake
def _(y: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
    B, s_global, Hl, D = y.shape
    return y.new_empty(B, s_global // world_size, Hl * world_size, D)


@torch.library.custom_op("vllm_omni_a2a::ulysses_qkv_fwd", mutates_args=(), device_types="cuda")
def ulysses_qkv_fwd(x: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
    """Exchange one forward tensor, including optional attention gates."""
    b, s, h, d = x.shape
    return _exchange_ce((x,), group_name, world_size).view(b, s * world_size, h // world_size, d)


@ulysses_qkv_fwd.register_fake
def _(x: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
    b, s, h, d = x.shape
    return x.new_empty(b, s * world_size, h // world_size, d)


@ulysses_qkv_fwd.register_kernel("privateuseone")
def _(x: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
    from vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu import ulysses_qkv_fwd as npu_fwd

    return npu_fwd(x, group_name, world_size)


@torch.compiler.disable
def _ulysses_qkv_ce_zero_copy(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, group_name: str, world_size: int
) -> torch.Tensor:
    # Zero-copy outputs are views of the persistent workspace. Inductor treats a custom op's outputs as buffers it
    # owns and may reuse their storage for later intermediates or graph outputs, which the next exchange would then
    # overwrite. At a compile boundary the views reach the following graph as inputs, whose storage Inductor never
    # reuses. Eager callers pay only the decorator's call overhead.
    return ulysses_qkv_ce(query, key, value, group_name, world_size, True)


def ulysses_qkv_fwd_group(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    group_name: str,
    world_size: int,
    zero_copy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exchange Q/K/V together using the platform transport."""
    if query.device.type == "npu":
        from vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu import ulysses_qkv_fwd_group as npu_fwd_group

        return npu_fwd_group(query, key, value, group_name, world_size)
    inputs = (query, key, value)
    if zero_copy:
        packed = _ulysses_qkv_ce_zero_copy(*inputs, group_name, world_size)
    else:
        packed = ulysses_qkv_ce(*inputs, group_name, world_size)
    if query.shape == key.shape == value.shape:
        b, s, h, d = query.shape
        query, key, value = packed.view(3, b, s * world_size, h // world_size, d).unbind(0)
    else:
        query, key, value = (
            part.view(x.size(0), x.size(1) * world_size, x.size(2) // world_size, x.size(3))
            for part, x in zip(packed.split([x.numel() for x in inputs]), inputs)
        )
    return query, key, value


@ulysses_o_rev.register_kernel("privateuseone")
def _(y: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
    from vllm_omni.diffusion.distributed.ulysses_symmetric_memory_npu import ulysses_o_rev as npu_rev

    return npu_rev(y, group_name, world_size)
