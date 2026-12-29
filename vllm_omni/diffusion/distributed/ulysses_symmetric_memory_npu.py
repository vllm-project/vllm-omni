# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eager NPU Ulysses using Triton and the installed symmetric-memory runtime.

No repository C++/AscendC extension is compiled or loaded. Requires Triton-Ascend,
TorchNPU's NPUSHMEM allocator and the cann-shmem runtime. Supports full-WORLD
and strictly ascending constant-stride subgroup Ulysses communicators (such as
CFG x Ulysses, TP x Ulysses, and Ulysses x AllGather-KV with
``pipeline_parallel_size = 1`` and ``data_parallel_size = 1``) within one HCCS
domain.

Synchronization uses a subgroup-scoped SHMEM team barrier on the active NPU
stream, so disjoint subgroups never stall one another during steady-state cached
exchanges. Because the underlying NPUSHMEM symmetric heap allocator
(``symm_mem.empty``) is WORLD-collective, initial workspace creation and
teardown must be reached collectively by all WORLD ranks in lockstep. Full-WORLD
workspaces grow dynamically on larger requests, whereas subgroup workspace
capacity is fixed from the first exchange after initialization (or after a
collective clear) and post-init subgroup exchanges exceeding active capacity
fall back to subgroup-local HCCL ``all_to_all_4D``.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed.distributed_c10d import _resolve_process_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from vllm_omni.diffusion.distributed.errors import DistributedExecutionError

logger = init_logger(__name__)
_ACLSHMEM_TEAM_INVALID = -1
_ACLSHMEM_TEAM_WORLD = 0
_WORKSPACES: dict[tuple[torch.device, str], NPUUlyssesSymmetricMemory] = {}
_FAILED_INIT_KEY: tuple[torch.device, str] | None = None
_RETAINED_WORKSPACES: list[NPUUlyssesSymmetricMemory] = []
_TEAMS: dict[tuple[torch.device, tuple[int, int, int]], int] = {}


@cache
def _runtime_library() -> ctypes.CDLL:
    try:
        # Load CANN normally before deep-binding SHMEM. Older wheels look up
        # rt* symbols through the ACL handle; lazy loading with LD_PRELOAD
        # can leave those transitive Runtime symbols outside its lookup scope.
        ctypes.CDLL("libascendcl.so", mode=os.RTLD_LOCAL)
        # MemFabric exports some of the same internal HYBM symbols globally.
        # Keep SHMEM's references bound to its own implementation and state.
        mode = os.RTLD_LOCAL | os.RTLD_DEEPBIND
        try:
            package = distribution("cann-shmem")
        except PackageNotFoundError:
            # Preserve separately installed native runtimes on the loader path.
            library = ctypes.CDLL("libshmem.so", mode=mode)
        else:
            soc = torch.npu.get_device_name().lower()
            backend = "950" if "950" in soc or "3510" in soc else "910"
            root = package.locate_file(f"shmem/backends/{backend}")
            # The wheel has no RPATH. Preload its helper so the main library
            # and TorchNPU can resolve the packaged runtime by its SONAME.
            ctypes.CDLL(str(root / "libshmem_utils.so"), mode=mode)
            library = ctypes.CDLL(str(root / "libshmem.so"), mode=mode)
    except OSError as exc:
        raise RuntimeError(
            "Install a compatible cann-shmem wheel or put the native runtime on LD_LIBRARY_PATH"
        ) from exc
    barrier = library.aclshmemx_barrier_all_on_stream
    barrier.argtypes = [ctypes.c_void_p]
    barrier.restype = None
    split_strided = getattr(library, "aclshmem_team_split_strided", None)
    if split_strided is not None:
        split_strided.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        split_strided.restype = ctypes.c_int
    team_barrier = getattr(library, "aclshmemx_barrier_on_stream", None)
    if team_barrier is not None:
        team_barrier.argtypes = [ctypes.c_int, ctypes.c_void_p]
        team_barrier.restype = ctypes.c_int
    return library


def _get_or_create_team(
    library: ctypes.CDLL,
    device: torch.device,
    spec: tuple[int, int, int],
    group_ranks: tuple[int, ...],
) -> int:
    """Cache SHMEM teams per ``(device, (pe_start, pe_stride, pe_size))``.

    ``cann-shmem`` recycles destroyed team indices without resetting their
    device-side per-team sync counters. If disjoint subgroups execute different
    numbers of barriers on slot ``k``, destroying slot ``k`` and splitting a
    different topology that reuses slot ``k`` leaves peers with mismatched sync
    counters and deadlocks ``aclshmemx_barrier_on_stream``. Caching teams by
    exact strided rank layout keeps every subgroup's counters in lockstep across
    workspace growth/recreation and gives each distinct topology a fresh slot.
    """
    key = (device, spec)
    team = _TEAMS.get(key)
    if team is not None:
        return team
    pe_start, pe_stride, pe_size = spec
    team_handle = ctypes.c_int(_ACLSHMEM_TEAM_INVALID)
    rc = library.aclshmem_team_split_strided(
        _ACLSHMEM_TEAM_WORLD, pe_start, pe_stride, pe_size, ctypes.byref(team_handle)
    )
    if rc != 0 or team_handle.value == _ACLSHMEM_TEAM_INVALID:
        raise RuntimeError(
            f"aclshmem_team_split_strided failed (rc={rc}, team={team_handle.value}) "
            f"for subgroup ranks {list(group_ranks)}"
        )
    _TEAMS[key] = team_handle.value
    return team_handle.value


def _strided_team_spec(ranks: tuple[int, ...]) -> tuple[int, int, int] | None:
    """Return ``(pe_start, pe_stride, pe_size)`` if ``ranks`` is strictly ascending with constant stride."""
    size = len(ranks)
    if size < 2:
        return None
    start = ranks[0]
    stride = ranks[1] - start
    if start < 0 or stride <= 0:
        return None
    if any(ranks[i] != start + i * stride for i in range(size)):
        return None
    return start, stride, size


def ensure_a2a_permute_available() -> None:
    """Check dependencies without building a repository-owned extension."""
    _runtime_library()
    if triton.runtime.driver.active.get_current_target().backend not in ("npu", "ascend"):
        raise RuntimeError("NPU symmetric-memory Ulysses requires Triton-Ascend")


@triton.jit
def _tile_offsets(
    rank,
    world: tl.constexpr,
    seq: tl.constexpr,
    channels: tl.constexpr,
    reverse: tl.constexpr,
    rows: tl.constexpr,
    columns: tl.constexpr,
    batch,
    peer,
    tile,
    offset: tl.constexpr,
    interleave: tl.constexpr = 1,
):
    # Widen operands before multiplication: valid staging/output offsets can
    # exceed 2**31 elements even though each head-shard row is at most 32 KiB.
    rank = tl.cast(rank, tl.int64)
    batch = tl.cast(batch, tl.int64)
    peer = tl.cast(peer, tl.int64)
    s = tl.cast(tile, tl.int64) * rows + tl.arange(0, rows).to(tl.int64)[:, None]
    c = tl.arange(0, columns).to(tl.int64)[None, :]
    if reverse:
        base = offset + (batch * world + rank) * seq * channels
        src = s * channels + c
        dst = ((batch * seq + s) * world + peer) * channels + c
    else:
        base = offset + (batch * seq * world * interleave + rank) * channels
        src = s * world * interleave * channels + c
        dst = ((batch * world + peer) * seq + s) * channels + c
    return base, src, dst, (s < seq) & (c < channels)


@triton.jit
def _pull_tile(
    peers,
    output,
    rank,
    world: tl.constexpr,
    seq: tl.constexpr,
    channels: tl.constexpr,
    reverse: tl.constexpr,
    rows: tl.constexpr,
    columns: tl.constexpr,
    batch,
    peer,
    tile,
    offset: tl.constexpr,
    interleave: tl.constexpr = 1,
):
    base, src, dst, mask = _tile_offsets(
        rank, world, seq, channels, reverse, rows, columns, batch, peer, tile, offset, interleave
    )
    address = tl.load(peers + peer)
    # Form the row base in integer address space before creating the pointer.
    # This also handles 128-byte GQA rank offsets that the Ascend compiler
    # otherwise folds into an incompatible nonzero memref offset.
    element_bytes: tl.constexpr = 4 if output.dtype.element_ty == tl.float32 else 2
    source = (address + base.to(tl.uint64) * element_bytes).to(tl.pointer_type(output.dtype.element_ty))
    values = tl.load(source + src, mask, other=0)
    tl.store(output + dst, values, mask)


@triton.jit
def _pull(
    peers,
    q,
    k,
    v,
    rank,
    world: tl.constexpr,
    batch: tl.constexpr,
    seq: tl.constexpr,
    qc: tl.constexpr,
    kc: tl.constexpr,
    vc: tl.constexpr,
    q_columns: tl.constexpr,
    k_columns: tl.constexpr,
    v_columns: tl.constexpr,
    reverse: tl.constexpr,
    count: tl.constexpr,
    rows: tl.constexpr,
    packed: tl.constexpr = False,
):
    tiles: tl.constexpr = triton.cdiv(seq, rows)
    # Tile-major order spreads adjacent jobs across peers. A persistent grid
    # bounds concurrent remote readers instead of launching one core per tile.
    for job in range(tl.program_id(0).to(tl.int64), batch * world * tiles * count, tl.num_programs(0).to(tl.int64)):
        peer = job % world
        tile = (job // world) % tiles
        b = (job // (world * tiles)) % batch
        item = job // (world * tiles * batch)
        if count == 1:
            _pull_tile(peers, q, rank, world, seq, qc, reverse, rows, q_columns, b, peer, tile, 0)
        elif item == 0:
            _pull_tile(
                peers,
                q,
                rank,
                world,
                seq,
                qc,
                False,
                rows,
                q_columns,
                b,
                peer,
                tile,
                0,
                3 if packed else 1,
            )
        elif item == 1:
            _pull_tile(
                peers,
                k,
                rank,
                world,
                seq,
                kc,
                False,
                rows,
                k_columns,
                b,
                peer,
                tile,
                (1 if packed else batch * seq) * world * qc,
                3 if packed else 1,
            )
        else:
            _pull_tile(
                peers,
                v,
                rank,
                world,
                seq,
                vc,
                False,
                rows,
                v_columns,
                b,
                peer,
                tile,
                (1 if packed else batch * seq) * world * (qc + kc),
                3 if packed else 1,
            )


@dataclass(slots=True)
class _ExchangePlan:
    dtype: torch.dtype
    shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    staging_packed: torch.Tensor | None
    staging: tuple[torch.Tensor, ...]
    launch: Callable[..., None]
    constants: tuple[int | bool, ...]


class _NpuRuntimeC(Protocol):
    def _npu_isCurrentStreamCapturing(self) -> bool: ...

    def _npu_getDevice(self) -> int: ...

    def _npu_getCurrentStream(self, device: int) -> int: ...


@dataclass(frozen=True)
class _WorkspacePreflight:
    group: dist.ProcessGroup
    world: int
    ranks: tuple[int, ...]
    is_world: bool
    team_spec: tuple[int, int, int] | None
    library: ctypes.CDLL
    npu_c: _NpuRuntimeC
    device: torch.device


def _preflight_workspace(group: dist.ProcessGroup | None) -> _WorkspacePreflight:
    import torch_npu

    if not dist.is_initialized():
        raise RuntimeError("Symmetric memory exchange requires an initialized process group")
    from vllm_omni.diffusion.distributed import parallel_state

    if parallel_state._PP is not None and parallel_state._PP.world_size != 1:
        raise ValueError("NPU symmetric memory Ulysses requires pipeline_parallel_size = 1")
    if parallel_state._DP is not None and parallel_state._DP.world_size != 1:
        raise ValueError("NPU symmetric memory Ulysses requires data_parallel_size = 1")
    target_group = dist.group.WORLD if group is None else group
    group_size = dist.get_world_size(target_group)
    if group_size < 2:
        raise RuntimeError("Symmetric memory exchange requires a Ulysses group with at least two ranks")
    group_ranks = tuple(dist.get_process_group_ranks(target_group))
    is_world = group_ranks == tuple(range(dist.get_world_size()))
    team_spec: tuple[int, int, int] | None = None
    if not is_world:
        team_spec = _strided_team_spec(group_ranks)
        if team_spec is None:
            raise ValueError(
                "NPU symmetric memory Ulysses requires a strictly ascending constant-stride "
                f"subgroup rank layout (got {list(group_ranks)})"
            )
    ensure_a2a_permute_available()
    library = _runtime_library()
    if not is_world and any(
        getattr(library, symbol, None) is None
        for symbol in ("aclshmem_team_split_strided", "aclshmemx_barrier_on_stream")
    ):
        raise RuntimeError(
            "NPU symmetric memory Ulysses subgroups require a cann-shmem runtime with "
            "aclshmem_team_split_strided and aclshmemx_barrier_on_stream"
        )
    npu_c: _NpuRuntimeC = torch_npu._C
    if npu_c._npu_isCurrentStreamCapturing():
        raise RuntimeError("NPU symmetric memory Ulysses requires eager execution; graph capture is unsupported")
    device = torch.device("npu", npu_c._npu_getDevice())
    if symm_mem.get_backend(device) != "NPUSHMEM":
        raise RuntimeError("TorchNPU with the NPUSHMEM symmetric-memory allocator is required")
    return _WorkspacePreflight(
        group=target_group,
        world=group_size,
        ranks=group_ranks,
        is_world=is_world,
        team_spec=team_spec,
        library=library,
        npu_c=npu_c,
        device=device,
    )


class NPUUlyssesSymmetricMemory:
    """Owned outputs over one eager Ulysses symmetric-memory workspace.

    Each exchange fences publication before peer reads and fences reuse after
    them on the workspace's Ulysses group (full WORLD or a constant-stride
    subgroup). One symmetric staging buffer is shared across layers and shapes.
    """

    def __init__(
        self,
        capacity_bytes: int,
        group: dist.ProcessGroup | None = None,
        *,
        _preflight: _WorkspacePreflight | None = None,
    ) -> None:
        if _preflight is None and not dist.is_initialized():
            raise RuntimeError("Symmetric memory exchange requires an initialized process group")
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        preflight = _preflight_workspace(group) if _preflight is None else _preflight
        target_group = preflight.group
        group_size = preflight.world
        group_ranks = preflight.ranks
        is_world = preflight.is_world
        team_spec = preflight.team_spec
        library = preflight.library
        self._npu = preflight.npu_c
        self.device = preflight.device
        self._is_world = is_world
        self._warned_overflow = False
        self.group = target_group
        self.group_name = target_group.group_name
        self.group_ranks = group_ranks
        self.world = group_size
        self.rank = dist.get_rank(target_group)
        self.capacity_bytes = capacity_bytes
        self.stream = torch.npu.current_stream(self.device)
        # Use the same existing bindings as current_stream(), without rebuilding
        # its Python Stream wrapper and resolving a generic accelerator device.
        self._stream_key = self._npu._npu_getCurrentStream(self.device.index)
        self._barrier_all: Callable[[ctypes.c_void_p], None] = library.aclshmemx_barrier_all_on_stream
        self._barrier_team: Callable[[int, ctypes.c_void_p], int] | None = (
            library.aclshmemx_barrier_on_stream if not is_world else None
        )
        self._team = _ACLSHMEM_TEAM_WORLD
        self._raw_stream = int(self.stream.npu_stream)
        self._plans: dict[tuple[bool, int], _ExchangePlan] = {}
        self._closed = False
        self._unusable = False
        self.allocation: Any = None
        self.handle: Any = None
        self.peer_ptrs: Any = None
        try:
            self.allocation = symm_mem.empty(capacity_bytes, dtype=torch.uint8, device=self.device)
            self.handle = symm_mem.rendezvous(self.allocation, self.group_name)
            pointers = self.handle.buffer_ptrs
            if len(pointers) != self.world or any(ptr == 0 for ptr in pointers):
                raise RuntimeError("All Ulysses group peers must be directly accessible in one HCCS domain")
            self.peer_ptrs = torch.tensor(pointers, dtype=torch.int64, device=self.device)
            if self._barrier_team is not None:
                assert team_spec is not None
                self._team = _get_or_create_team(library, self.device, team_spec, group_ranks)
        except BaseException as exc:
            self._mark_unusable()
            if isinstance(exc, DistributedExecutionError):
                raise
            raise DistributedExecutionError(
                f"NPU symmetric memory Ulysses initialization failed after collective setup started ({exc}); "
                "retaining workspace storage until process exit"
            ) from exc

    def _mark_unusable(self) -> None:
        if not self._unusable:
            self._unusable = True
            _RETAINED_WORKSPACES.append(self)

    def _check_stream(self) -> None:
        if self._closed:
            raise RuntimeError("Symmetric memory workspace is closed")
        if self._unusable:
            raise DistributedExecutionError(
                "Symmetric memory workspace lost synchronization or failed teardown; "
                "retaining storage until process exit"
            )
        if self._npu._npu_getDevice() != self.device.index:
            raise RuntimeError("Symmetric memory workspace must be used on its original NPU device")
        if self._npu._npu_getCurrentStream(self.device.index) != self._stream_key:
            raise RuntimeError("Symmetric memory workspace must be used on a single NPU stream")
        if self._npu._npu_isCurrentStreamCapturing():
            raise RuntimeError("NPU symmetric memory Ulysses requires eager execution; graph capture is unsupported")

    def _fence(self) -> None:
        # This fresh property lookup drains TorchNPU's host task queue before
        # direct ACL submission. Caching this value here would break ordering.
        stream = ctypes.c_void_p(int(self.stream.npu_stream))
        if self._barrier_team is not None:
            rc = self._barrier_team(self._team, stream)
            if rc != 0:
                raise RuntimeError(f"aclshmemx_barrier_on_stream failed (rc={rc}) for team {self._team}")
        else:
            self._barrier_all(stream)

    def _row_bytes(self, tensor: torch.Tensor, reverse: bool = False) -> int:
        if tensor.device != self.device:
            raise ValueError("Input must be on the workspace NPU device")
        if tensor.requires_grad:
            raise ValueError("NPU symmetric memory Ulysses is inference-only")
        if tensor.ndim != 4 or any(tensor.shape[i] <= 0 for i in (0, 2, 3)):
            raise ValueError("Input must be [B, S, H, D] with positive batch, heads and head size")
        if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("Supported dtypes: bfloat16, float16, float32")
        if reverse:
            if tensor.shape[1] % self.world:
                raise ValueError("Global sequence length must be divisible by Ulysses group size")
        elif tensor.shape[2] % self.world:
            raise ValueError("Head count must be divisible by Ulysses group size; pad/repeat GQA heads upstream")
        row_bytes = tensor.shape[2] * tensor.shape[3] * tensor.element_size() // (1 if reverse else self.world)
        if row_bytes % 32 or row_bytes > 32768:
            raise ValueError("Head shard rows must be 32-byte aligned and at most 32 KiB")
        return row_bytes

    @staticmethod
    def _packed_input(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
        if len(tensors) != 3 or tensors[0].shape != tensors[1].shape or tensors[0].shape != tensors[2].shape:
            return None
        query, key, value = tensors
        batch, seq, heads, dim = query.shape
        row, stride = heads * dim, query.stride()
        if stride[1:] != (3 * row, dim, 1) or key.stride() != stride or value.stride() != stride:
            return None
        pointer, step = query.data_ptr(), row * query.element_size()
        if key.data_ptr() != pointer + step or value.data_ptr() != pointer + 2 * step:
            return None
        return query.as_strided((batch, seq, 3, heads, dim), (stride[0], stride[1], row, dim, 1))

    def _make_plan(
        self,
        tensors: tuple[torch.Tensor, ...],
        outputs: tuple[torch.Tensor, ...],
        reverse: bool,
        interleaved: bool,
    ) -> _ExchangePlan:
        query = tensors[0]
        batch, seq = query.shape[:2]
        seq_local = seq // self.world if reverse else seq
        sizes = [tensor.numel() for tensor in tensors]
        required = sum(sizes) * query.element_size()
        if required > self.capacity_bytes:
            raise ValueError(f"Input requires {required} bytes; capacity is {self.capacity_bytes}")
        flat = self.allocation[:required].view(query.dtype)
        if interleaved:
            packed_view = flat.view(batch, seq, 3, *query.shape[2:])
            staging_packed: torch.Tensor | None = packed_view
            staging = packed_view.unbind(2)
        else:
            staging_packed = None
            views = []
            offset = 0
            for tensor, size in zip(tensors, sizes):
                views.append(flat[offset : offset + size].view(tensor.shape))
                offset += size
            staging = tuple(views)
        channels = [tensor.shape[2] * tensor.shape[3] // (1 if reverse else self.world) for tensor in tensors]
        qc, kc, vc = (channels * 3)[:3] if len(channels) == 1 else channels
        # Resolve Python helpers here: some Ascend JIT contexts pass constexpr
        # wrappers to next_power_of_2(), which cannot evaluate bit_length().
        q_columns, k_columns, v_columns = (triton.next_power_of_2(c) for c in (qc, kc, vc))
        rows = max(1, min(32, 32768 // (max(q_columns, k_columns, v_columns) * query.element_size())))
        rows = 2 ** (rows.bit_length() - 1)
        # Bound reader concurrency on large transfers; small transfers benefit
        # from more readers. This is independent of a particular SoC or rank count.
        workers = (4 if required <= (16 << 20) else 2) * self.world
        q, k, v = (outputs * 3)[:3] if len(outputs) == 1 else outputs
        constants = (
            self.world,
            batch,
            seq_local,
            qc,
            kc,
            vc,
            q_columns,
            k_columns,
            v_columns,
            reverse,
            len(tensors),
            rows,
            interleaved,
        )
        kernel = _pull.warmup(
            self.peer_ptrs,
            q,
            k,
            v,
            self.rank,
            *constants,
            grid=(workers,),
        )
        return _ExchangePlan(
            query.dtype,
            tuple(tuple(t.shape) for t in tensors),
            tuple(tuple(o.shape) for o in outputs),
            staging_packed,
            staging,
            kernel[(workers, 1, 1)],
            # Triton 3.6 retains constexpr slots in the compiled launcher;
            # older Ascend launchers accept only the runtime arguments.
            constants if "constexpr" in kernel.src.signature.values() else (),
        )

    def _validate_inputs(
        self,
        tensors: tuple[torch.Tensor, ...],
        reverse: bool,
        *,
        check_shapes: bool = True,
    ) -> None:
        query = tensors[0]
        for tensor in tensors:
            if tensor.device != self.device or tensor.requires_grad:
                raise ValueError("Inputs must be inference tensors on the workspace NPU device")
            if tensor.dtype != query.dtype:
                raise ValueError("Q/K/V must share dtype")
            if check_shapes:
                self._row_bytes(tensor, reverse)
                if tensor.shape[:2] != query.shape[:2]:
                    raise ValueError("Q/K/V must share batch/sequence dimensions")

    def _exchange(self, tensors: tuple[torch.Tensor, ...], reverse: bool) -> tuple[torch.Tensor, ...]:
        self._check_stream()
        query = tensors[0]
        shapes = tuple(tuple(tensor.shape) for tensor in tensors)
        kind = (reverse, len(tensors))
        plan = self._plans.get(kind)
        plan_miss = plan is None or plan.dtype != query.dtype or plan.shapes != shapes
        self._validate_inputs(tensors, reverse, check_shapes=plan_miss)
        if plan_miss:
            required = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
            if required > self.capacity_bytes:
                raise ValueError(f"Input requires {required} bytes; capacity is {self.capacity_bytes}")
            batch, seq = query.shape[:2]
            seq_local = seq // self.world if reverse else seq
            output_shapes: tuple[tuple[int, ...], ...] = tuple(
                (batch, seq_local, t.shape[2] * self.world, t.shape[3])
                if reverse
                else (batch, seq * self.world, t.shape[2] // self.world, t.shape[3])
                for t in tensors
            )
        else:
            assert plan is not None
            output_shapes = plan.output_shapes
        if query.shape[1] == 0:
            return tuple(tensor.new_empty(shape) for tensor, shape in zip(tensors, output_shapes))
        try:
            outputs = tuple(tensor.new_empty(shape) for tensor, shape in zip(tensors, output_shapes))
            if plan_miss or plan is None:
                interleaved = not reverse and len(tensors) == 3 and shapes[0] == shapes[1] == shapes[2]
                plan = self._make_plan(tensors, outputs, reverse, interleaved)
                self._plans[kind] = plan
            if plan.staging_packed is not None and (packed_source := self._packed_input(tensors)) is not None:
                plan.staging_packed.copy_(packed_source)
            else:
                for target, source in zip(plan.staging, tensors):
                    target.copy_(source)
            q, k, v = (outputs * 3)[:3] if len(outputs) == 1 else outputs
            self._fence()
            plan.launch(self.peer_ptrs, q, k, v, self.rank, *plan.constants, stream=self._raw_stream)
            self._fence()
        except BaseException as exc:
            self._mark_unusable()
            if isinstance(exc, DistributedExecutionError):
                raise
            raise DistributedExecutionError(
                f"NPU symmetric memory Ulysses exchange failed before or during subgroup synchronization ({exc}); "
                "retaining workspace storage until process exit"
            ) from exc
        return outputs

    def __call__(self, tensor: torch.Tensor, *, reverse: bool = False) -> torch.Tensor:
        return self._exchange((tensor,), reverse)[0]

    def qkv(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self._exchange((query, key, value), False)

    def close(self) -> None:
        """Collectively complete peer reads before releasing staging memory."""
        if self._closed:
            return
        self._check_stream()
        try:
            self._fence()
            torch.npu.synchronize(self.device)
        except BaseException as exc:
            self._mark_unusable()
            if isinstance(exc, DistributedExecutionError):
                raise
            raise DistributedExecutionError(
                f"NPU symmetric memory Ulysses teardown failed ({exc}); retaining workspace storage until process exit"
            ) from exc
        self._plans.clear()
        self.peer_ptrs = None
        self.handle = None
        self.allocation = None
        self._closed = True


def _evict_workspace(key: tuple[torch.device, str], workspace: NPUUlyssesSymmetricMemory) -> None:
    workspace.close()
    _WORKSPACES.pop(key, None)


def _get_workspace(
    tensors: tuple[torch.Tensor, ...],
    group_name: str,
    world_size: int,
    *,
    required: int | None = None,
) -> NPUUlyssesSymmetricMemory:
    """Share one workspace per ``(device, group_name)`` across layers.

    Strict Ulysses requires matching tensor shapes across ranks in each group.
    Steady-state cached exchanges synchronize only within the Ulysses subgroup
    via its SHMEM team barrier. Because ``symm_mem.empty`` is WORLD-collective
    on NPUSHMEM, initial allocation and teardown must be reached by all WORLD
    ranks in lockstep; subgroup initial capacity is synchronized across WORLD
    with ``ReduceOp.MAX`` before allocation so every PE passes an identical
    size to ``aclshmem_malloc``. Full-WORLD workspaces grow dynamically on
    larger requests, whereas post-init subgroup exchanges exceeding active
    capacity return the existing workspace so the caller can run a
    subgroup-local HCCL exchange without risking an uncoordinated WORLD
    collective deadlock.
    """
    global _FAILED_INIT_KEY
    if _FAILED_INIT_KEY is not None:
        raise DistributedExecutionError(
            f"NPU symmetric memory Ulysses initialization previously failed for {_FAILED_INIT_KEY}; "
            "refusing standalone retry until process exit"
        )
    for existing in _WORKSPACES.values():
        if existing._unusable:
            existing._check_stream()
    group = _resolve_group(group_name, world_size)
    device = tensors[0].device
    if device.type != "npu":
        raise ValueError("NPU ulysses_a2a_backend='copy_engine' requires NPU tensors")
    key = (device, group_name)
    ranks = tuple(dist.get_process_group_ranks(group))
    if required is None:
        required = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
    workspace = _WORKSPACES.get(key)
    if workspace is not None and workspace.group_ranks == ranks:
        if required <= workspace.capacity_bytes or not workspace._is_world:
            return workspace
    preflight = _preflight_workspace(group)
    if device != preflight.device:
        raise ValueError("Input must be on the current NPU device")
    if workspace is not None:
        _evict_workspace(key, workspace)
    # The first exchange may be a joint-only CFG prefill with zero image
    # tokens. Rendezvous still needs a positive symmetric allocation.
    capacity = max(64 << 20, ((required + (64 << 20) - 1) // (64 << 20)) * (64 << 20))
    try:
        if not preflight.is_world:
            cap_tensor = torch.tensor([capacity], dtype=torch.int64, device=device)
            dist.all_reduce(cap_tensor, op=dist.ReduceOp.MAX)
            capacity = int(cap_tensor.item())
        workspace = NPUUlyssesSymmetricMemory(capacity, group=group, _preflight=preflight)
    except BaseException as exc:
        if _FAILED_INIT_KEY is None:
            _FAILED_INIT_KEY = key
        if isinstance(exc, DistributedExecutionError):
            raise
        raise DistributedExecutionError(
            f"NPU symmetric memory Ulysses collective initialization failed ({exc}); "
            "refusing standalone retry until process exit"
        ) from exc
    _WORKSPACES[key] = workspace
    logger.info(
        "NPU symmetric memory Ulysses initialized (global_rank=%d, group=%s, group_rank=%d/%d, "
        "ranks=%s, team=%d, capacity_bytes=%d)",
        dist.get_rank(),
        group_name,
        workspace.rank,
        workspace.world,
        list(ranks),
        workspace._team,
        capacity,
    )
    return workspace


def _fallback_subgroup_exchange(
    workspace: NPUUlyssesSymmetricMemory,
    tensors: tuple[torch.Tensor, ...],
    *,
    reverse: bool,
    required: int,
) -> tuple[torch.Tensor, ...]:
    from vllm_omni.diffusion.distributed.comm import all_to_all_4D

    workspace._check_stream()
    workspace._validate_inputs(tensors, reverse)
    if not workspace._warned_overflow:
        workspace._warned_overflow = True
        logger.warning(
            "NPU symmetric memory subgroup exchange (%d bytes) exceeds active workspace capacity (%d bytes) "
            "for group %s; using subgroup-local HCCL all_to_all_4D to avoid uncoordinated WORLD reallocation. "
            "Subgroup workspace capacity is sized from the WORLD maximum of the first exchange after initialization "
            "(or after a collective clear_a2a_permute_workspaces() at a WORLD boundary), so if every rank's leading "
            "exchange fits within 64 MiB (such as a gate tensor or zero-token prefill), capacity stays at the 64 MiB "
            "floor.",
            required,
            workspace.capacity_bytes,
            workspace.group_name,
        )
    scatter_idx, gather_idx = (1, 2) if reverse else (2, 1)
    try:
        return tuple(
            all_to_all_4D(tensor, scatter_idx=scatter_idx, gather_idx=gather_idx, group=workspace.group)
            for tensor in tensors
        )
    except BaseException as exc:
        workspace._mark_unusable()
        if isinstance(exc, DistributedExecutionError):
            raise
        raise DistributedExecutionError(
            f"NPU symmetric memory subgroup HCCL overflow exchange failed ({exc}); "
            "retaining workspace storage until process exit"
        ) from exc


def _exchange_or_fallback(
    tensors: tuple[torch.Tensor, ...], group_name: str, world_size: int, *, reverse: bool
) -> tuple[torch.Tensor, ...]:
    required = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
    workspace = _get_workspace(tensors, group_name, world_size, required=required)
    if not workspace._is_world and required > workspace.capacity_bytes:
        return _fallback_subgroup_exchange(workspace, tensors, reverse=reverse, required=required)
    return workspace._exchange(tensors, reverse)


def _resolve_group(group_name: str, world_size: int) -> dist.ProcessGroup:
    group = _resolve_process_group(group_name)
    if dist.get_world_size(group) != world_size:
        raise ValueError("world_size must match the Ulysses process group")
    return group


def clear_ulysses_symmetric_memory_workspace() -> None:
    """Collectively release all cached workspaces before destroying process groups."""
    if _FAILED_INIT_KEY is not None:
        raise DistributedExecutionError(
            f"NPU symmetric memory Ulysses initialization previously failed for {_FAILED_INIT_KEY}; "
            "retaining partial allocations until exit"
        )
    for workspace in _WORKSPACES.values():
        if workspace._unusable:
            workspace._check_stream()
    for key, workspace in list(_WORKSPACES.items()):
        _evict_workspace(key, workspace)


def ulysses_qkv_fwd(x: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
    return _exchange_or_fallback((x,), group_name, world_size, reverse=False)[0]


def ulysses_qkv_fwd_group(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    group_name: str,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = _exchange_or_fallback((query, key, value), group_name, world_size, reverse=False)
    return q, k, v


def ulysses_o_rev(y: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
    return _exchange_or_fallback((y,), group_name, world_size, reverse=True)[0]
