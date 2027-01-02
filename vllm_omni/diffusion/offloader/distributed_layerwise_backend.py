# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Distributed Layerwise Offload backend with double-buffered H2D.

This module implements the RFC-1 "Distributed Layerwise Offload" mechanism that:

* Optionally shards model weights across DP ranks and reconstructs each block
  with AllGather, or streams a complete rank-local block without a collective.
* Can retain compatible checkpoint tensors as node-shared mmap sources instead
  of creating a persistent private host copy in every rank.
* Uses a fixed double-buffer scheme that keeps only two layers' worth of
  weights on each device at any time.
* Pipelines H2D transfers and, when enabled, AllGather communications on
  dedicated streams, overlapping them with computation.
* Is hardware-agnostic, supporting both NVIDIA GPU (CUDA) and Ascend NPU
  (CANN) platforms via vLLM-Omni's platform abstraction layer.
"""

from __future__ import annotations

import os
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import chain
from typing import Any

import torch
import torch.distributed
from torch import nn
from vllm.distributed.parallel_state import get_tp_group, model_parallel_is_initialized
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.utils import sync_stage_errors
from vllm_omni.diffusion.hooks import HookRegistry, ModelHook
from vllm_omni.diffusion.model_loader.host_weight_plan import (
    FusedTensorBinding,
    HostWeightPlan,
)
from vllm_omni.host_weight_runtime import HostWeightLease
from vllm_omni.platforms import current_omni_platform

from .base import OffloadBackend, OffloadConfig, run_cleanup_steps
from .chunked_transport import PartManifest, build_part_manifest, pack_local_shard
from .component_utils import (
    clear_encoder_layerwise_state,
    iter_streamable_dits,
    move_non_block_state_to_device,
    prepare_component,
    prepare_pipeline_components,
    set_encoder_layerwise_state,
)
from .config import DIT_COMPONENT, TEXT_ENCODER_COMPONENT
from .host_registration import (
    HostRegistration,
    HostRegistrationCleanupError,
    HostRegistrationError,
    register_host_mappings,
)
from .offload_plan import BackingKind
from .plan_resolver import BlockStack, ResolvedComponent, resolve_offload_plan
from .tensor_utils import (
    OffloadTensorInventory,
    clear_block_storage,
    clear_tensor_storage,
    describe_tensor_storage,
    flatten_physical_storage,
    group_named_tensors_by_dtype,
    is_materialized_tensor,
    make_offload_placeholder,
    materialization_probe,
    physical_storage_numel,
    restore_tensor_storage,
    set_tensor_storage,
    tensor_storage_metadata,
    zero_tensor_storage,
    zeros_for_storage,
)
from .tensor_utils import (
    dtype_size as _dtype_size,
)

logger = init_logger(__name__)


def _host_copy_lanes(nbytes: int) -> int:
    """Bound large single-threaded staging copies by worker affinity and rank count."""
    if (
        nbytes < (256 << 20)
        or torch.get_num_threads() != 1
        or not hasattr(os, "sched_getaffinity")
        or not current_omni_platform.is_cuda()
    ):
        return 1
    try:
        cpus = len(os.sched_getaffinity(0))
    except OSError:
        return 1
    ranks = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    return max(1, min(4, cpus // ranks, nbytes // (128 << 20)))


def _copy_mmap_tensor(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Join all disjoint CPU writes before handing the pinned slot to H2D."""
    lanes = _host_copy_lanes(src.nbytes)
    if lanes == 1 or src.device.type != "cpu" or dst.device.type != "cpu" or not dst.is_pinned():
        dst.copy_(src)
        return

    @torch.inference_mode()
    def copy_slice(target: torch.Tensor, value: torch.Tensor) -> None:
        target.copy_(value)

    targets, values = dst.chunk(lanes), src.chunk(lanes)
    futures = []
    with ThreadPoolExecutor(max_workers=lanes - 1) as pool:
        for target, source in zip(targets[1:], values[1:], strict=True):
            try:
                futures.append(pool.submit(copy_slice, target, source))
            except (OSError, RuntimeError) as exc:
                logger.warning_once("Unable to start a staging worker (%s), completing on the caller", exc)
                break
        copy_slice(targets[0], values[0])
        for future in futures:
            future.result()
    pending = len(futures) + 1
    for target, source in zip(targets[pending:], values[pending:], strict=True):
        copy_slice(target, source)


# A backend normally owns both objects below. This process-lifetime safety
# owner prevents HostWeightLease.__del__ from unmapping storage when cleanup
# failure unwinds startup and the backend itself becomes unreachable. A clean
# retry removes the pair before closing the lease.
_ACTIVE_HWR_REGISTRATIONS: list[tuple[HostRegistration, HostWeightLease]] = []
_ACTIVE_HWR_REGISTRATIONS_LOCK = threading.Lock()

# PyTorch rounds pinned host blocks up to a power of two and frees them with
# cudaFreeHost. DLO's long-lived ~300 MB shards then pin ~66% more host memory
# than they hold, and releasing it at worker exit can outlast the executor's
# shutdown grace period. Exact-size cudaHostRegister blocks avoid both.
_PINNED_HOST_ALLOCATOR_SETTINGS = {
    "pinned_max_round_threshold_mb": "64",
    "pinned_use_cuda_host_register": "True",
    "pinned_num_register_threads": "8",
}


def _configure_pinned_host_allocator() -> None:
    """Apply DLO's pinned-allocator settings the user has not chosen explicitly."""
    user_conf = torch._C._accelerator_getAllocatorSettings().rstrip().rstrip(",")
    configured = user_conf.replace("pinned_use_hip_host_register", "pinned_use_cuda_host_register")
    settings = [f"{key}:{value}" for key, value in _PINNED_HOST_ALLOCATOR_SETTINGS.items() if key not in configured]
    if settings:
        # The setter resets omitted device options, so replay the full current configuration.
        # Only affects later allocations; blocks pinned earlier keep their own free path.
        torch._C._accelerator_setAllocatorSettings(",".join(filter(None, [user_conf, *settings])))


# Collective backends do not support E8M0 scales or packed FP4 as element
# types. Both are byte-addressable and bit-preserving under a uint8 view, so
# collect the underlying bytes and view the output back to the original dtype.
_BYTE_VIEW_ALLGATHER_DTYPES = frozenset({torch.float8_e8m0fnu, torch.float4_e2m1fn_x2})


def _all_gather_shard(
    output: torch.Tensor,
    input_tensor: torch.Tensor,
    group: torch.distributed.ProcessGroup | None,
) -> None:
    """All-gather a shard, using byte storage for unsupported dtypes."""
    if input_tensor.dtype in _BYTE_VIEW_ALLGATHER_DTYPES:
        output = output.view(torch.uint8)
        input_tensor = input_tensor.view(torch.uint8)
    torch.distributed.all_gather_into_tensor(output, input_tensor, group=group)


def _retain_active_hwr_registration(
    registration: HostRegistration,
    lease: HostWeightLease,
) -> None:
    with _ACTIVE_HWR_REGISTRATIONS_LOCK:
        if not any(
            candidate is registration and candidate_lease is lease
            for candidate, candidate_lease in _ACTIVE_HWR_REGISTRATIONS
        ):
            _ACTIVE_HWR_REGISTRATIONS.append((registration, lease))


def _forget_active_hwr_registration(
    registration: HostRegistration,
    lease: HostWeightLease,
) -> None:
    with _ACTIVE_HWR_REGISTRATIONS_LOCK:
        _ACTIVE_HWR_REGISTRATIONS[:] = [
            (candidate, candidate_lease)
            for candidate, candidate_lease in _ACTIVE_HWR_REGISTRATIONS
            if candidate is not registration or candidate_lease is not lease
        ]


# Threshold (in MB) for deciding whether a non-block DiT submodule should
# use layerwise offload (streaming hooks) or be moved to GPU as a resident
# module.  Submodules larger than this are offloaded to save HBM; smaller
# ones stay resident for lower latency.


def _get_cached_tensor(file_cache: dict[str, Any], file_path: str, checkpoint_key: str) -> torch.Tensor:
    """Return one checkpoint tensor, opening each safetensors file once."""
    from safetensors import safe_open

    handle = file_cache.get(file_path)
    if handle is None:
        handle = safe_open(file_path, framework="pt", device="cpu")
        file_cache[file_path] = handle
    return handle.get_tensor(checkpoint_key)


def _binding_target(pipeline: nn.Module, runtime_name: str) -> torch.Tensor:
    """Resolve a plan runtime name to its live parameter or buffer."""
    parent_path, _, leaf_name = runtime_name.rpartition(".")
    parent = pipeline.get_submodule(parent_path)
    target = parent._parameters.get(leaf_name)
    if target is None:
        target = parent._buffers.get(leaf_name)
    if target is None:
        raise RuntimeError(f"Host-weight plan target tensor {runtime_name!r} no longer exists")
    return target


@dataclass(frozen=True)
class _FusedMmapSource:
    """Checkpoint slices fused into one runtime tensor during bounded staging.

    ``slices`` are file-backed checkpoint views, so retaining them costs no
    anonymous host memory. ``layout`` is a meta tensor describing the fused
    runtime shape and stride, which sizing and copy checks use without
    materializing the fused tensor outside a staging slot.
    """

    slices: tuple[torch.Tensor, ...]
    fuse: Callable[[Sequence[torch.Tensor]], torch.Tensor]
    layout: torch.Tensor

    @classmethod
    def build(
        cls,
        slices: tuple[torch.Tensor, ...],
        fuse: Callable[[Sequence[torch.Tensor]], torch.Tensor],
    ) -> _FusedMmapSource:
        meta_slices = tuple(torch.empty(tuple(s.shape), dtype=s.dtype, device="meta") for s in slices)
        return cls(slices=slices, fuse=fuse, layout=fuse(meta_slices))

    def runtime_layout(self) -> torch.Tensor:
        return self.layout


_MAX_COMPILED_MMAP_SPANS = 4096
_MAX_ELEMENT_PROBE_NUMEL = 1_048_576


def _extract_index_runs(flat_idx: torch.Tensor) -> list[tuple[int, int, int]] | None:
    length = int(flat_idx.numel())
    if length == 0:
        return []
    is_break = torch.ones(length, dtype=torch.bool, device="cpu")
    if length > 1:
        same_run = (flat_idx[1:] > 0) & (flat_idx[:-1] > 0) & (flat_idx[1:] == flat_idx[:-1] + 1)
        zero_run = (flat_idx[1:] == 0) & (flat_idx[:-1] == 0)
        is_break[1:] = ~(same_run | zero_run)
    start_tensor = torch.nonzero(is_break, as_tuple=False).reshape(-1)
    if int(start_tensor.numel()) > _MAX_COMPILED_MMAP_SPANS:
        return None
    starts = start_tensor.tolist()
    vals = flat_idx[start_tensor].tolist()
    return [
        (int(begin), int(starts[idx + 1]) if idx + 1 < len(starts) else length, int(val))
        for idx, (begin, val) in enumerate(zip(starts, vals, strict=True))
    ]


def _verify_runs_and_build_segments(
    runs: Sequence[tuple[int, int, int]],
    raw_units: torch.Tensor,
    out_units: torch.Tensor,
    unit_width: int,
) -> list[tuple[int, int, int]] | None:
    in_count = int(raw_units.shape[0])
    raw_bytes = raw_units.view(torch.uint8)
    out_bytes = out_units.view(torch.uint8)
    segments: list[tuple[int, int, int]] = []
    for u_begin, u_end, u_val in runs:
        if u_val < 0 or u_val > in_count:
            return None
        if u_val == 0:
            if not bool((out_bytes[u_begin:u_end] == 0).all().item()):
                return None
        else:
            s_begin = u_val - 1
            s_end = s_begin + (u_end - u_begin)
            if s_end > in_count or not torch.equal(out_bytes[u_begin:u_end], raw_bytes[s_begin:s_end]):
                return None
            segments.append((u_begin * unit_width, u_end * unit_width, s_begin * unit_width))
    return segments


def _compile_allgather_mmap_segments(
    raw_local: torch.Tensor,
    runtime_local: torch.Tensor,
    transform: Callable[[torch.Tensor], torch.Tensor] | None,
    expected_numel: int,
) -> list[tuple[int, int, int]] | None:
    if not raw_local.is_contiguous():
        return None
    if not callable(transform):
        return [(0, expected_numel, 0)] if expected_numel > 0 else []
    n_elem = int(raw_local.numel())
    if n_elem == 0 or expected_numel == 0:
        return None

    row_compatible = (
        raw_local.ndim >= 2
        and runtime_local.ndim >= 2
        and raw_local.shape[1:] == runtime_local.shape[1:]
        and runtime_local.is_contiguous()
    )
    if row_compatible:
        in_rows = int(raw_local.shape[0])
        out_rows = int(runtime_local.shape[0])
        row_width = int(raw_local[0].numel())
        if in_rows > 0 and row_width > 1 and out_rows * row_width == expected_numel:
            try:
                probe_shape = (in_rows, *(1 for _ in raw_local.shape[1:]))
                expected_probe_shape = (out_rows, *(1 for _ in runtime_local.shape[1:]))
                row_probe = torch.arange(1, in_rows + 1, dtype=torch.int32, device="cpu").reshape(probe_shape)
                row_out = transform(row_probe)
                if (
                    isinstance(row_out, torch.Tensor)
                    and row_out.dtype == torch.int32
                    and tuple(row_out.shape) == expected_probe_shape
                ):
                    row_runs = _extract_index_runs(row_out.reshape(-1))
                    if row_runs is not None:
                        verified = _verify_runs_and_build_segments(
                            row_runs,
                            raw_local.reshape(in_rows, -1),
                            runtime_local.reshape(out_rows, -1),
                            row_width,
                        )
                        if verified is not None:
                            return verified
            except (RuntimeError, TypeError, ValueError, IndexError):
                pass

    if n_elem <= _MAX_ELEMENT_PROBE_NUMEL:
        try:
            expected_stride = tuple(runtime_local.stride())
            elem_probe = torch.arange(1, n_elem + 1, dtype=torch.int32, device="cpu").reshape(raw_local.shape)
            elem_out = transform(elem_probe)
            if (
                isinstance(elem_out, torch.Tensor)
                and elem_out.dtype == torch.int32
                and tuple(elem_out.shape) == tuple(runtime_local.shape)
            ):
                if row_compatible and elem_out.is_contiguous():
                    in_rows = int(raw_local.shape[0])
                    out_rows = int(runtime_local.shape[0])
                    row_width = int(raw_local[0].numel())
                    if in_rows > 0 and row_width > 1 and out_rows * row_width == expected_numel:
                        col0 = elem_out.reshape(out_rows, row_width)[:, 0]
                        row_idx = torch.where(
                            col0 > 0,
                            torch.div(col0 - 1, row_width, rounding_mode="floor") + 1,
                            0,
                        )
                        row_runs = _extract_index_runs(row_idx)
                        if row_runs is not None:
                            verified = _verify_runs_and_build_segments(
                                row_runs,
                                raw_local.reshape(in_rows, -1),
                                runtime_local.reshape(out_rows, -1),
                                row_width,
                            )
                            if verified is not None:
                                return verified
                if (
                    elem_out.is_contiguous()
                    and elem_out.stride() == expected_stride
                    and elem_out.numel() == expected_numel
                ):
                    flat_idx = elem_out.reshape(-1)
                else:
                    flat_idx = torch.zeros(expected_numel, dtype=torch.int32, device="cpu")
                    torch.as_strided(flat_idx, size=elem_out.shape, stride=expected_stride).copy_(elem_out)
                elem_runs = _extract_index_runs(flat_idx)
                if elem_runs is not None:
                    flat_runtime = flatten_physical_storage(runtime_local, expected_numel)
                    return _verify_runs_and_build_segments(
                        elem_runs,
                        raw_local.reshape(n_elem, 1),
                        flat_runtime.reshape(expected_numel, 1),
                        1,
                    )
        except (RuntimeError, TypeError, ValueError, IndexError):
            pass

    return None


def _intersect_copy_spans(
    overlaps: Sequence[tuple[int, int, int]],
    segments: Sequence[tuple[int, int, int]],
) -> tuple[tuple[int, int, int], ...]:
    spans: list[tuple[int, int, int]] = []
    for dst_offset, rel_begin, count in overlaps:
        rel_end = rel_begin + count
        for seg_begin, seg_end, seg_src in segments:
            if seg_end <= rel_begin:
                continue
            if seg_begin >= rel_end:
                break
            lo = max(rel_begin, seg_begin)
            hi = min(rel_end, seg_end)
            cur_dst = dst_offset + (lo - rel_begin)
            cur_src = seg_src + (lo - seg_begin)
            cur_cnt = hi - lo
            if spans and spans[-1][0] + spans[-1][2] == cur_dst and spans[-1][1] + spans[-1][2] == cur_src:
                prev_dst, prev_src, prev_cnt = spans[-1]
                spans[-1] = (prev_dst, prev_src, prev_cnt + cur_cnt)
            else:
                spans.append((cur_dst, cur_src, cur_cnt))
    return tuple(spans)


@dataclass(frozen=True)
class _AllGatherMmapCopyPlan:
    local_numel: int
    sources: tuple[tuple[torch.Tensor, tuple[tuple[int, int, int], ...]], ...]


@dataclass
class _RestoreStatusScratch:
    dev_codes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    dev_out: torch.Tensor
    host_out: torch.Tensor
    host_view: memoryview
    local_has_mmap: bool = False
    any_mmap: bool | None = None

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        dp_size: int,
        *,
        local_has_mmap: bool = False,
    ) -> _RestoreStatusScratch:
        codes: list[torch.Tensor] = []
        for code in range(4):
            tensor = torch.empty(1, dtype=torch.int32, device=device)
            if not tensor.is_meta:
                tensor.fill_(code)
            codes.append(tensor)
        dev_out = torch.empty(dp_size, dtype=torch.int32, device=device)
        if not dev_out.is_meta:
            dev_out.fill_(-1)
        host_out = (
            dev_out
            if device.type == "cpu" and not dev_out.is_meta
            else torch.full((dp_size,), -1, dtype=torch.int32, device="cpu")
        )
        return cls(
            dev_codes=(codes[0], codes[1], codes[2], codes[3]),
            dev_out=dev_out,
            host_out=host_out,
            host_view=memoryview(host_out.numpy()),
            local_has_mmap=local_has_mmap,
        )


class DistributedLayerwiseOffloadHook(ModelHook):
    """Hook for distributed layerwise offloading with fixed double-buffer.

    Each rank stores only a shard of each block's weights on host memory.
    Two device slots alternate: one holds current weights, one holds next weights.
    H2D and AllGather run asynchronously on dedicated streams, overlapped
    with computation.

    Supports both NVIDIA GPU (CUDA) and Ascend NPU (CANN) platforms.
    """

    _HOOK_NAME = "distributed_layerwise_offload"

    def __init__(
        self,
        next_block: nn.Module,
        device: torch.device,
        dp_group: torch.distributed.ProcessGroup | None,
        dp_size: int,
        rank: int,
        copy_stream: Any | None = None,
        comm_stream: Any | None = None,
        pin_memory: bool = True,
        shared_buffers: list[dict[torch.dtype, torch.Tensor] | None] | None = None,
        rank_local_mmap: bool = False,
        tensor_transforms: dict[int, Any] | None = None,
        fused_sources: dict[int, Any] | None = None,
        materialization_probe_tensor: torch.Tensor | None = None,
        chunk_size_bytes: int = 64 * 1024 * 1024,
        tensor_inventory: OffloadTensorInventory = OffloadTensorInventory(),
        pack_rank_local_bf16: bool = False,
        allgather_mmap: bool = False,
        sync_restore_staging: bool | None = None,
        restore_status_scratch: _RestoreStatusScratch | None = None,
    ):
        assert isinstance(next_block, nn.Module), "transformer block must be type `torch.nn.Module`"
        if type(dp_size) is not int or dp_size < 1:
            raise ValueError(f"dp_size must be a positive integer, got {dp_size!r}")
        if type(rank) is not int or not 0 <= rank < dp_size:
            raise ValueError(f"rank must satisfy 0 <= rank < dp_size, got rank={rank!r}, dp_size={dp_size}")
        if dp_size > 1 and dp_group is None:
            raise ValueError("dp_group is required when dp_size is greater than one")
        if rank_local_mmap and allgather_mmap:
            raise ValueError("rank_local_mmap and allgather_mmap are mutually exclusive")
        if rank_local_mmap and dp_size != 1:
            raise ValueError("rank_local_mmap requires dp_size=1")
        if allgather_mmap and dp_size <= 1:
            raise ValueError("allgather_mmap requires dp_size > 1")
        if allgather_mmap and pin_memory:
            raise ValueError("allgather_mmap requires pin_memory=False")

        self.next_block = next_block
        self.device = device
        self.dp_group = dp_group
        self.dp_size = dp_size
        self.rank = rank
        self.pin_memory = pin_memory
        self.rank_local_mmap = rank_local_mmap
        self.allgather_mmap = allgather_mmap
        self._sync_restore_staging = allgather_mmap if sync_restore_staging is None else sync_restore_staging
        self._restore_status_scratch = (
            restore_status_scratch
            if restore_status_scratch is not None
            else (
                _RestoreStatusScratch.allocate(device, dp_size, local_has_mmap=allgather_mmap)
                if self._sync_restore_staging and dp_size > 1
                else None
            )
        )
        self.pack_rank_local_bf16 = pack_rank_local_bf16
        self.packed_bf16: torch.Tensor | None = None
        self.packed_bf16_scratch: torch.Tensor | None = None
        self.registered_mmap = False
        self.tensor_transforms = tensor_transforms or {}
        # Runtime tensors fused from several checkpoint slices during staging;
        # keyed by the id of the placeholder parameter the loader produced.
        self.fused_sources = fused_sources or {}

        self._materialization_probe = materialization_probe_tensor
        self._tensor_inventory = tensor_inventory

        self.chunk_size_bytes = chunk_size_bytes
        self.manifest: PartManifest | None = None
        self._h2d_done_events = [current_omni_platform.Event(), current_omni_platform.Event()]
        self._ag_done_events = [current_omni_platform.Event(), current_omni_platform.Event()]
        # Hook-local events protect chunk-input reuse within this hook. Across
        # hooks, post_forward queues the ready-event wait on the compute stream,
        # and prefetch_layer carries it into the copy stream via wait_stream.
        # Group-first pre_forward must also wait for its previous hook's weights
        # before starting compute or prefetching into the shared buffers.
        self._chunk_reuse_events: list[Any | None] = [None, None]

        self.copy_stream = copy_stream or current_omni_platform.Stream()
        self.comm_stream = comm_stream or current_omni_platform.Stream()

        # Double buffers: either shared (from backend) or self-allocated (lazy)
        if shared_buffers is not None:
            self.gpu_buffers: list[dict[torch.dtype, torch.Tensor] | None] = shared_buffers
            self._owns_buffers = False
        else:
            self.gpu_buffers = [None, None]
            self._owns_buffers = True
        self.ready_events: list[Any | None] = [None, None]

        self.cpu_shards: dict[torch.dtype, torch.Tensor] = {}
        # File-backed source tensors for rank-local mmap.  Unlike cpu_shards,
        # these remain immutable views of the checkpoint and are never pinned
        # or flattened into a model-sized private allocation.
        self.cpu_sources: dict[torch.dtype, list[dict[str, Any]]] = {}
        self._allgather_copy_plans: dict[torch.dtype, _AllGatherMmapCopyPlan] = {}
        self._allgather_baked_bytes: int = 0
        self._last_prefetch_completed_collectives: bool = False
        self._last_restore_completed_collectives: bool = False
        self.metadata: dict[torch.dtype, list[dict[str, Any]]] = {}

        # Rank-local mmap uses two host staging slots shared by every hook in
        # this worker.  They are assigned by the backend after all block sizes
        # are known, mirroring the shared device-buffer allocation.
        self.cpu_staging_buffers: list[dict[torch.dtype, torch.Tensor] | None] = [None, None]
        self.cpu_staging_events: list[Any | None] = [None, None]

        # Current slot index (0 or 1).  Updated dynamically by the previous
        # hook's prefetch_layer call via _prefetched_slot.  This ensures
        # correct slot tracking for ALL block counts (including odd N).
        self.current_slot = 0
        self._prefetched_slot: int | None = None
        self._wait_on_consumer = False

        # Backward link to previous hook for fallback (cache-dit skip)
        self._prev_hook: DistributedLayerwiseOffloadHook | None = None

        # Marks the first hook in a shared-buffer group.  When multiple DiT
        # groups share the same 2 GPU buffers, another group may have
        # overwritten this group's slot between forwards.  The first block
        # must sync-prefetch on entry to ensure it loads the correct
        # weights, even if is_materialized sees a non-empty tensor left by
        # the other group.
        self._is_group_first: bool = False

        # Group ID for per-slot contamination tracking.  Shared across all
        # hooks in the same group.  When a hook prefetches into a slot, it
        # stamps the slot with its group ID.  On group entry, the first
        # hook checks whether the slot was last written by its own group
        # (tail hook's async prefetch) — if so, skip the sync-prefetch.
        self._group_id: int = -1
        self._shared_slot_group: list[int] | None = None  # [-1, -1], shared
        # A skipped block can retain a tensor view after its physical slot
        # was reused. Track the hook owning the actual weights in each slot.
        self._shared_slot_owner: list[int] | None = None

        # Parameters/buffers of the current and next blocks
        self.block_parameters: dict[str, nn.Parameter] = {}
        self.block_buffers: dict[str, torch.Tensor] = {}
        self.next_block_parameters: dict[str, nn.Parameter] = {}
        self.next_block_buffers: dict[str, torch.Tensor] = {}

        # Per-block synchronization primitive: set after H2D copy completes.
        self._prefetch_done: Any | None = None

        # Shared shard (AllGather input) buffers — assigned by backend.
        self.gpu_shard_buffers: list[dict[torch.dtype, torch.Tensor] | None] = [None, None]

        self._cached_repoint: tuple[tuple[Any, ...], ...] = ()

    # ------------------------------------------------------------------ #
    #  DTensor helpers (shared with LayerwiseOffloadHook)                 #
    # ------------------------------------------------------------------ #

    def initialize_hook(self, module: nn.Module) -> nn.Module:
        module = super().initialize_hook(module)

        current = self._tensor_inventory.owned(module)
        self.block_parameters = current.parameters
        self.block_buffers = current.buffers
        if self._materialization_probe is None:
            self._materialization_probe = materialization_probe(self.block_parameters, self.block_buffers)

        following = self._tensor_inventory.owned(self.next_block)
        self.next_block_parameters = following.parameters
        self.next_block_buffers = following.buffers

        if self.rank_local_mmap:
            self.cpu_sources, self.metadata = self._collect_mmap_sources(
                self.next_block_parameters,
                self.next_block_buffers,
                self.tensor_transforms,
                self.fused_sources,
            )
        elif self.allgather_mmap:
            (
                self._allgather_copy_plans,
                self._allgather_baked_bytes,
                self.metadata,
                self.manifest,
            ) = self._collect_allgather_mmap_sources(
                self.next_block_parameters,
                self.next_block_buffers,
            )
        elif self.dp_size > 1:
            self.cpu_shards, self.metadata, self.manifest = self._pack_chunk_shards(
                self.next_block_parameters,
                self.next_block_buffers,
            )
        else:
            # Shard next block's weights and store local shard in pinned CPU memory.
            self.cpu_shards, self.metadata = self._shard_and_pin(
                self.next_block_parameters,
                self.next_block_buffers,
                self.dp_size,
                self.rank,
                self.pin_memory,
                self.tensor_transforms,
                unpinned_bf16=self.pack_rank_local_bf16,
            )
            if self.pack_rank_local_bf16 and torch.bfloat16 in self.cpu_shards:
                from .bf16_transfer import pack_bf16

                master = self.cpu_shards[torch.bfloat16]
                self.packed_bf16 = pack_bf16(master, pin_memory=self.pin_memory)
                if self.packed_bf16 is None:
                    if self.pin_memory:
                        self.cpu_shards[torch.bfloat16] = master.pin_memory()
                else:
                    del self.cpu_shards[torch.bfloat16]

        # Allocate device buffers only if not using shared buffers from backend
        if self._owns_buffers:
            self._allocate_device_buffers()
            if self.packed_bf16 is not None:
                self.packed_bf16_scratch = torch.empty_like(self.packed_bf16, device=self.device)

        # Cache parameter re-pointing metadata to avoid per-layer dict lookups.
        self._cached_repoint = tuple(
            (
                self.next_block_parameters[m["name"]]
                if m["name"] in self.next_block_parameters
                else self.next_block_buffers[m["name"]],
                dtype,
                m["offset"],
                m["numel"],
                m["shape"],
                m["stride"],
            )
            for dtype, metas in self.metadata.items()
            for m in metas
        )

        # Pre-compute AG output sizes (avoid sum() per layer).
        self._ag_output_sizes: dict[torch.dtype, int] = {}

        for dtype, metas in self.metadata.items():
            total_numel = sum(m["numel"] for m in metas)
            if self.rank_local_mmap or (dtype == torch.bfloat16 and self.packed_bf16 is not None):
                self._ag_output_sizes[dtype] = total_numel
            elif self.manifest is not None:
                dtype_manifest = next(dm for dm in self.manifest.dtypes if dm.dtype == dtype)
                self._ag_output_sizes[dtype] = dtype_manifest.padded_numel
            else:
                shard_numel = self.cpu_shards[dtype].numel()
                self._ag_output_sizes[dtype] = shard_numel * self.dp_size

        # Commit the storage mutation only after every allocation and metadata
        # calculation above has succeeded. Until here, hook setup is retryable.
        clear_tensor_storage(chain(self.next_block_parameters.values(), self.next_block_buffers.values()))

        return module

    @staticmethod
    def _collect_mmap_sources(
        params: dict[str, nn.Parameter],
        bufs: dict[str, torch.Tensor],
        tensor_transforms: dict[int, Any] | None = None,
        fused_sources: dict[int, Any] | None = None,
    ) -> tuple[dict[torch.dtype, list[dict[str, Any]]], dict[torch.dtype, list[dict[str, Any]]]]:
        """Retain file-backed tensors and describe their runtime layout.

        The returned sources preserve safetensors mmap storage.  Runtime-layout
        adapters are applied only while packing a bounded staging slot, so no
        full-model anonymous CPU copy is retained by a worker.  A fused runtime
        tensor records its checkpoint slices plus the fusion callable, so the
        same bounded staging slot materializes the runtime layout on demand.
        """
        cpu_sources: dict[torch.dtype, list[dict[str, Any]]] = {}
        metadata: dict[torch.dtype, list[dict[str, Any]]] = {}
        offsets: dict[torch.dtype, int] = {}
        for name, target in chain(params.items(), bufs.items()):
            dtype = target.dtype
            offset = offsets.get(dtype, 0)
            fused = (fused_sources or {}).get(id(target))
            if fused is not None:
                runtime_source = fused.runtime_layout()
                stride = runtime_source.stride()
                storage_numel = physical_storage_numel(runtime_source)
                cpu_sources.setdefault(dtype, []).append(
                    {
                        "name": name,
                        "tensor": None,
                        "transform": None,
                        "fuse": fused.fuse,
                        "slices": fused.slices,
                    }
                )
                metadata.setdefault(dtype, []).append(
                    {
                        "name": name,
                        "offset": offset,
                        "numel": storage_numel,
                        "shape": runtime_source.shape,
                        "stride": stride,
                    }
                )
                offsets[dtype] = offset + storage_numel
                continue

            source = target.to_local() if hasattr(target, "to_local") else target
            if source.device.type != "cpu":
                raise ValueError(
                    f"Rank-local mmap storage requires CPU checkpoint views, but {name!r} is on {source.device}."
                )

            offset = offsets.get(dtype, 0)
            transform = (tensor_transforms or {}).get(id(target))
            runtime_source = transform(source) if callable(transform) else source
            # Rank-local staging is sized from the recorded ``numel``/``shape``
            # of the transformed tensor and re-validated at pack time, so a
            # model-declared runtime layout may legitimately be smaller than the
            # checkpoint tensor; ``_shard_and_pin`` accepts the same transforms.
            # Only dtype must hold, because sources are bucketed by dtype.
            if runtime_source.dtype != dtype:
                raise ValueError(
                    "mmap weight transform changed tensor dtype for "
                    f"{name!r}: expected dtype={dtype}, "
                    f"got dtype={runtime_source.dtype}, shape={tuple(runtime_source.shape)}"
                )
            stride = runtime_source.stride()
            storage_numel = physical_storage_numel(runtime_source)

            cpu_sources.setdefault(dtype, []).append(
                {
                    "name": name,
                    "tensor": source.detach(),
                    "transform": transform,
                }
            )
            metadata.setdefault(dtype, []).append(
                {
                    "name": name,
                    "offset": offset,
                    "numel": storage_numel,
                    "shape": runtime_source.shape,
                    "stride": stride,
                }
            )
            offsets[dtype] = offset + storage_numel

        return cpu_sources, metadata

    @staticmethod
    def _apply_chunked_transform(
        name: str,
        local: torch.Tensor,
        transform: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        dtype, shape = local.dtype, tuple(local.shape)
        transformed = transform(local)
        if transformed.dtype != dtype or tuple(transformed.shape) != shape:
            raise ValueError(
                "chunked weight transform changed tensor metadata for "
                f"{name!r}: expected dtype={dtype}, shape={shape}, "
                f"got dtype={transformed.dtype}, shape={tuple(transformed.shape)}"
            )
        return transformed

    @staticmethod
    def _manifest_to_metadata(manifest: PartManifest) -> dict[torch.dtype, list[dict[str, object]]]:
        return {
            dtype_manifest.dtype: [
                {
                    "name": tensor.name,
                    "offset": tensor.offset,
                    "numel": tensor.numel,
                    "shape": torch.Size(tensor.shape),
                    "stride": tensor.stride,
                }
                for tensor in dtype_manifest.tensors
            ]
            for dtype_manifest in manifest.dtypes
        }

    def _build_block_manifest(
        self,
        specs: list[tuple[str, torch.Tensor, bool]],
    ) -> PartManifest:
        alignment_bytes = 256 if self.device.type != "cpu" else 1
        return build_part_manifest(
            specs,
            block_id=id(self.next_block),
            part_id="block",
            weight_shard_size=self.dp_size,
            weight_shard_rank=self.rank,
            chunk_size_bytes=self.chunk_size_bytes,
            alignment_bytes=alignment_bytes,
        )

    def _pack_chunk_shards(
        self,
        params: dict[str, nn.Parameter],
        bufs: dict[str, torch.Tensor],
    ) -> tuple[dict[torch.dtype, torch.Tensor], dict[torch.dtype, list[dict[str, Any]]], PartManifest]:
        """Pack next-block weights in chunk-major layout for sliced AllGather."""
        specs: list[tuple[str, torch.Tensor, bool]] = []
        for name, target in chain(params.items(), bufs.items()):
            local = target.to_local() if hasattr(target, "to_local") else target
            transform = self.tensor_transforms.get(id(target))
            if callable(transform):
                local = self._apply_chunked_transform(name, local, transform)
            specs.append((name, local, name in bufs))
        manifest = self._build_block_manifest(specs)

        def _alloc(numel: int, dtype: torch.dtype) -> torch.Tensor:
            tensor = torch.empty(numel, dtype=dtype, device="cpu")
            return tensor.pin_memory() if self.pin_memory else tensor

        cpu_shards = pack_local_shard(specs, manifest, allocator=_alloc)
        return cpu_shards, self._manifest_to_metadata(manifest), manifest

    def _collect_allgather_mmap_sources(
        self,
        params: dict[str, nn.Parameter],
        bufs: dict[str, torch.Tensor],
    ) -> tuple[
        dict[torch.dtype, _AllGatherMmapCopyPlan],
        int,
        dict[torch.dtype, list[dict[str, object]]],
        PartManifest,
    ]:
        specs: list[tuple[str, torch.Tensor, bool]] = []
        raw_entries: dict[str, tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor] | None, torch.Tensor]] = {}
        for name, target in chain(params.items(), bufs.items()):
            local = target.to_local() if hasattr(target, "to_local") else target
            if local.device.type != "cpu":
                raise ValueError(
                    f"AllGather mmap storage requires CPU checkpoint views, but {name!r} is on {local.device}."
                )
            transform = self.tensor_transforms.get(id(target))
            raw_detached = local.detach()
            runtime_local = raw_detached
            resolved_transform: Callable[[torch.Tensor], torch.Tensor] | None = None
            if callable(transform):
                with torch.no_grad():
                    runtime_local = self._apply_chunked_transform(name, local, transform).detach()
                resolved_transform = transform
            specs.append((name, runtime_local, name in bufs))
            raw_entries[name] = (raw_detached, resolved_transform, runtime_local)

        manifest = self._build_block_manifest(specs)
        copy_plans: dict[torch.dtype, _AllGatherMmapCopyPlan] = {}
        baked_bytes = 0
        for dtype_manifest in manifest.dtypes:
            plan_sources: list[tuple[torch.Tensor, tuple[tuple[int, int, int], ...]]] = []
            for tensor_meta in dtype_manifest.tensors:
                tensor_begin = tensor_meta.offset
                tensor_end = tensor_begin + tensor_meta.numel
                overlaps: list[tuple[int, int, int]] = []
                for chunk in dtype_manifest.chunks:
                    begin = chunk.full_offset + self.rank * chunk.local_numel
                    end = min(begin + chunk.local_numel, chunk.full_offset + chunk.valid_numel)
                    overlap_begin = max(begin, tensor_begin)
                    overlap_end = min(end, tensor_end)
                    if overlap_begin < overlap_end:
                        count = overlap_end - overlap_begin
                        dst = chunk.cpu_offset + overlap_begin - begin
                        overlaps.append((dst, overlap_begin - tensor_begin, count))
                if not overlaps:
                    continue

                raw_local, resolved_transform, runtime_local = raw_entries[tensor_meta.name]
                segments = _compile_allgather_mmap_segments(
                    raw_local,
                    runtime_local,
                    resolved_transform,
                    tensor_meta.numel,
                )
                if segments is not None:
                    spans = _intersect_copy_spans(overlaps, segments)
                    if spans:
                        plan_sources.append((raw_local.reshape(-1), spans))
                else:
                    flat_runtime = flatten_physical_storage(runtime_local, tensor_meta.numel)
                    total_overlap = sum(cnt for _, _, cnt in overlaps)
                    baked = zeros_for_storage(total_overlap, dtype_manifest.dtype)
                    baked_bytes += int(baked.untyped_storage().nbytes())
                    baked_spans: list[tuple[int, int, int]] = []
                    cursor = 0
                    with torch.no_grad():
                        for dst, rel_begin, cnt in overlaps:
                            baked[cursor : cursor + cnt].copy_(flat_runtime[rel_begin : rel_begin + cnt])
                            baked_spans.append((dst, cursor, cnt))
                            cursor += cnt
                    plan_sources.append((baked, tuple(baked_spans)))

            copy_plans[dtype_manifest.dtype] = _AllGatherMmapCopyPlan(
                local_numel=dtype_manifest.local_numel,
                sources=tuple(plan_sources),
            )

        raw_entries.clear()
        return copy_plans, baked_bytes, self._manifest_to_metadata(manifest), manifest

    @staticmethod
    def _shard_and_pin(
        params: dict[str, nn.Parameter],
        bufs: dict[str, torch.Tensor],
        dp_size: int,
        rank: int,
        pin_memory: bool,
        tensor_transforms: dict[int, Any] | None = None,
        *,
        unpinned_bf16: bool = False,
    ) -> tuple[dict[torch.dtype, torch.Tensor], dict[torch.dtype, list[dict[str, Any]]]]:
        """Flatten params+buffers by dtype, split into DP shards, store local shard.

        Each rank stores only ``1/dp_size`` of the total weights. The full
        tensor is reconstructed at runtime via AllGather.
        """
        dtype_metadata: dict[torch.dtype, list[dict[str, Any]]] = {}
        cpu_shards: dict[torch.dtype, torch.Tensor] = {}

        for dtype, named_weights in group_named_tensors_by_dtype(params, bufs).items():
            # Apply loader-declared layout conversions block by block while
            # preserving the physical tensor layout used by the kernels.
            specs = describe_tensor_storage(named_weights, tensor_transforms)
            total_numel = sum(spec.storage_numel for spec in specs)

            # Equal-sized shards (ceil division) for all_gather_into_tensor
            shard_size = (total_numel + dp_size - 1) // dp_size  # ceil
            shard_start = rank * shard_size
            shard_end = min(shard_start + shard_size, total_numel)

            # Allocate ONLY the shard (1/dp_size), zero-padded to ceil.
            # Avoids materialising the full block on CPU.
            pinnable = pin_memory and (dtype != torch.bfloat16 or not unpinned_bf16)
            shard = zeros_for_storage(shard_size, dtype, pin_memory=pinnable)

            current_offset = 0
            for spec in specs:
                # Offsets remain relative to the FULL flattened buffer
                # (needed for correct AllGather reconstruction).
                dtype_metadata.setdefault(dtype, []).append(tensor_storage_metadata(spec, current_offset))

                # Copy ONLY the portion within [shard_start, shard_end)
                overlap_start = max(current_offset, shard_start)
                overlap_end = min(current_offset + spec.storage_numel, shard_end)
                if overlap_start < overlap_end:
                    flat_storage = flatten_physical_storage(spec.value, spec.storage_numel)
                    src_start = overlap_start - current_offset
                    src_end = overlap_end - current_offset
                    dst_start = overlap_start - shard_start
                    dst_end = overlap_end - shard_start
                    shard[dst_start:dst_end].copy_(flat_storage[src_start:src_end])

                current_offset += spec.storage_numel

            cpu_shards[dtype] = shard

        return cpu_shards, dtype_metadata

    def _allocate_device_buffers(self) -> None:
        """Pre-allocate exactly two device buffers (one per slot)."""
        for slot in range(2):
            gpu_weights: dict[torch.dtype, torch.Tensor] = {}
            for dtype, metas in self.metadata.items():
                total_numel = sum(m["numel"] for m in metas)
                # AllGather output = dp_size * shard_size (padded)
                padded = total_numel
                if self.dp_size > 1:
                    if self.manifest is not None:
                        dtype_manifest = next(dm for dm in self.manifest.dtypes if dm.dtype == dtype)
                        padded = dtype_manifest.padded_numel
                    else:
                        shard_sz = (total_numel + self.dp_size - 1) // self.dp_size
                        padded = shard_sz * self.dp_size
                gpu_weights[dtype] = torch.empty(padded, dtype=dtype, device=self.device)
            self.gpu_buffers[slot] = gpu_weights
            if self.dp_size > 1 and self.manifest is not None and self.gpu_shard_buffers[slot] is None:
                self.gpu_shard_buffers[slot] = {
                    dm.dtype: torch.empty(2 * max(dm.local_chunk_numel, 1), dtype=dm.dtype, device=self.device)
                    for dm in self.manifest.dtypes
                }
            if self.allgather_mmap and self.manifest is not None and self.cpu_staging_buffers[slot] is None:
                self.cpu_staging_buffers[slot] = {
                    dm.dtype: torch.empty(dm.local_numel, dtype=dm.dtype, device="cpu", pin_memory=False)
                    for dm in self.manifest.dtypes
                }

    @property
    def is_materialized(self) -> bool:
        """Check whether this block's parameters hold real data on device."""
        return self._materialization_probe is None or is_materialized_tensor(self._materialization_probe)

    # ------------------------------------------------------------------ #
    #  Prefetch: H2D + AllGather (overlapped on dedicated streams)      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_mmap_source(
        source_info: dict[str, Any],
        meta: dict[str, Any],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        fuse = source_info.get("fuse")
        if callable(fuse):
            # Fused runtime tensors have no single checkpoint entry; build the
            # runtime layout for this block only, inside the bounded staging
            # path, and never retain it beyond the copy that consumes it.
            source = fuse(tuple(source_info["slices"]))
        else:
            source = source_info["tensor"]
            transform = source_info["transform"]
            if callable(transform):
                source = transform(source)
        if source.dtype != dtype or source.shape != meta["shape"] or source.stride() != meta["stride"]:
            raise ValueError(
                "mmap weight transform changed tensor layout for "
                f"{source_info['name']!r}: expected dtype={dtype}, "
                f"shape={tuple(meta['shape'])}, stride={meta['stride']}; "
                f"got dtype={source.dtype}, shape={tuple(source.shape)}, "
                f"stride={source.stride()}"
            )
        return source

    @staticmethod
    def _pack_mmap_sources(
        cpu_sources: dict[torch.dtype, list[dict[str, Any]]],
        metadata: dict[torch.dtype, list[dict[str, Any]]],
        slot_buffers: dict[torch.dtype, torch.Tensor],
    ) -> dict[torch.dtype, torch.Tensor]:
        staged: dict[torch.dtype, torch.Tensor] = {}
        for dtype, metas in metadata.items():
            total_numel = sum(meta["numel"] for meta in metas)
            destination = slot_buffers[dtype][:total_numel]
            sources = cpu_sources[dtype]
            for source_info, meta in zip(sources, metas, strict=True):
                source = DistributedLayerwiseOffloadHook._resolve_mmap_source(source_info, meta, dtype)
                start = meta["offset"]
                physical_storage = destination[start : start + meta["numel"]]
                if source.is_contiguous():
                    _copy_mmap_tensor(physical_storage, source.flatten())
                else:
                    torch.as_strided(
                        physical_storage,
                        size=source.shape,
                        stride=source.stride(),
                    ).copy_(source)
            staged[dtype] = destination
        return staged

    def _stage_mmap_sources(self, slot: int) -> dict[torch.dtype, torch.Tensor]:
        """Pack this block's mmap views into one bounded host staging slot."""
        slot_buffers = self._acquire_cpu_staging_slot(slot)
        return self._pack_mmap_sources(self.cpu_sources, self.metadata, slot_buffers)

    def _acquire_cpu_staging_slot(self, slot: int) -> dict[torch.dtype, torch.Tensor]:
        previous_copy = self.cpu_staging_events[slot]
        if previous_copy is not None:
            synchronize = getattr(previous_copy, "synchronize", None)
            if callable(synchronize):
                synchronize()
            else:
                # Platform events normally expose synchronize().  Retain a
                # correctness fallback for test and non-CUDA platform shims.
                current_omni_platform.synchronize()
            self.cpu_staging_events[slot] = None

        slot_buffers = self.cpu_staging_buffers[slot]
        if slot_buffers is None:
            raise RuntimeError(f"cpu_staging_buffers[{slot}] was not allocated")
        return slot_buffers

    def _stage_allgather_mmap_shard(self, slot: int) -> dict[torch.dtype, torch.Tensor]:
        if self.manifest is None:
            raise RuntimeError("allgather_mmap requires an initialized PartManifest")
        if not self.manifest.dtypes:
            return {}
        slot_buffers = self._acquire_cpu_staging_slot(slot)
        staged: dict[torch.dtype, torch.Tensor] = {}
        for dtype, plan in self._allgather_copy_plans.items():
            destination = slot_buffers[dtype][: plan.local_numel]
            zero_tensor_storage(destination)
            for flat_source, spans in plan.sources:
                for dst_start, src_start, count in spans:
                    destination[dst_start : dst_start + count].copy_(flat_source[src_start : src_start + count])
            staged[dtype] = destination
        return staged

    @staticmethod
    def _copy_mmap_sources_to_device(
        cpu_sources: dict[torch.dtype, list[dict[str, Any]]],
        metadata: dict[torch.dtype, list[dict[str, Any]]],
        gpu_buffers: dict[torch.dtype, torch.Tensor],
        *,
        non_blocking: bool,
    ) -> None:
        """Copy registered source views directly into flattened device buffers."""
        for dtype, metas in metadata.items():
            destination = gpu_buffers[dtype]
            sources = cpu_sources[dtype]
            for source_info, meta in zip(sources, metas, strict=True):
                source = DistributedLayerwiseOffloadHook._resolve_mmap_source(source_info, meta, dtype)
                start = meta["offset"]
                physical_storage = destination[start : start + meta["numel"]]
                async_copy = non_blocking and source.is_pinned()
                if source.is_contiguous():
                    physical_storage.copy_(source.flatten(), non_blocking=async_copy)
                else:
                    torch.as_strided(
                        physical_storage,
                        size=source.shape,
                        stride=source.stride(),
                    ).copy_(source, non_blocking=async_copy)

    def _needs_peer_staging_sync(self) -> bool:
        if not self._sync_restore_staging:
            return False
        scratch = self._restore_status_scratch
        if scratch is None:
            return True
        if scratch.any_mmap is None and all(val >= 0 for val in scratch.host_view):
            scratch.any_mmap = any((val & 1) != 0 for val in scratch.host_view)
        return scratch.any_mmap is not False

    def _exchange_restore_status(self, local_failed: bool) -> bool:
        scratch = self._restore_status_scratch
        if scratch is None or self.dp_group is None:
            return local_failed
        code = (2 if local_failed else 0) | (1 if scratch.local_has_mmap else 0)
        self.comm_stream.wait_stream(self.copy_stream)
        with current_omni_platform.stream(self.comm_stream):
            _all_gather_shard(scratch.dev_out, scratch.dev_codes[code], self.dp_group)
        sync_comm = getattr(self.comm_stream, "synchronize", None)
        if callable(sync_comm):
            sync_comm()
        else:
            current_omni_platform.synchronize()
        if scratch.host_out is not scratch.dev_out:
            scratch.host_out.copy_(scratch.dev_out)
        if scratch.any_mmap is None and all(val >= 0 for val in scratch.host_view):
            scratch.any_mmap = any((val & 1) != 0 for val in scratch.host_view)
        failed = any(val >= 0 and (val & 2) != 0 for val in scratch.host_view)
        if failed:
            scratch.host_out.fill_(-1)
            if scratch.dev_out is not scratch.host_out:
                with current_omni_platform.stream(self.comm_stream):
                    scratch.dev_out.fill_(-1)
        return failed

    @torch.compiler.disable
    def prefetch_layer(self, slot: int, non_blocking: bool = True) -> None:
        """Prepare next block's weights into the shared device buffer for *slot*.

        Uses the pre-allocated ``self.gpu_buffers[slot]`` instead of
        allocating fresh tensors every layer.  This enforces the fixed
        double-buffer memory bound (exactly 2 blocks on device).
        """
        self._last_prefetch_completed_collectives = False
        if self._wait_on_consumer and self._shared_slot_owner is not None:
            self._shared_slot_owner[slot] = -1
        self.copy_stream.wait_stream(current_omni_platform.current_stream())

        evt = current_omni_platform.Event()
        gpu_weights = self.gpu_buffers[slot]
        assert gpu_weights is not None, f"gpu_buffers[{slot}] not allocated"

        if self.dp_size <= 1 or self.dp_group is None:
            if self.rank_local_mmap and self.registered_mmap:
                with current_omni_platform.stream(self.copy_stream):
                    self._copy_mmap_sources_to_device(
                        self.cpu_sources,
                        self.metadata,
                        gpu_weights,
                        non_blocking=non_blocking,
                    )
                    evt.record(self.copy_stream)
            else:
                uses_staging = self.rank_local_mmap and not self.cpu_shards
                cpu_weights = self._stage_mmap_sources(slot) if uses_staging else self.cpu_shards
                with current_omni_platform.stream(self.copy_stream):
                    for dtype, cpu_shard in cpu_weights.items():
                        gw = gpu_weights[dtype]
                        async_copy = non_blocking and cpu_shard.is_pinned()
                        gw[: cpu_shard.numel()].copy_(cpu_shard, non_blocking=async_copy)
                    if self.packed_bf16 is not None:
                        from .bf16_transfer import unpack_bf16

                        assert self.packed_bf16_scratch is not None
                        buffer = self.packed_bf16_scratch[: self.packed_bf16.numel()]
                        buffer.copy_(self.packed_bf16, non_blocking=non_blocking)
                        unpack_bf16(buffer, gpu_weights[torch.bfloat16], self._ag_output_sizes[torch.bfloat16])
                    evt.record(self.copy_stream)
                if uses_staging:
                    # The CPU slot may be overwritten only after this H2D copy has
                    # finished.  The shared event protects reuse by another hook.
                    self.cpu_staging_events[slot] = evt
        else:
            shard_bufs = self.gpu_shard_buffers[slot]
            assert shard_bufs is not None, f"gpu_shard_buffers[{slot}] not allocated"
            if self.manifest is None:
                gpu_shards: dict[torch.dtype, torch.Tensor] = {}
                with current_omni_platform.stream(self.copy_stream):
                    for dtype, cpu_shard in self.cpu_shards.items():
                        gpu_shard = shard_bufs[dtype][: cpu_shard.numel()]
                        gpu_shard.copy_(cpu_shard, non_blocking=non_blocking)
                        gpu_shards[dtype] = gpu_shard
                self.comm_stream.wait_stream(self.copy_stream)
                with current_omni_platform.stream(self.comm_stream):
                    for dtype, local_shard in gpu_shards.items():
                        gw = gpu_weights[dtype][: self._ag_output_sizes[dtype]]
                        _all_gather_shard(
                            gw,
                            local_shard,
                            self.dp_group,
                        )
                    self._last_prefetch_completed_collectives = True
                    evt.record(self.comm_stream)
            else:
                if self._needs_peer_staging_sync():
                    local_error: BaseException | None = None
                    cpu_shards: dict[torch.dtype, torch.Tensor] = {}
                    try:
                        cpu_shards = self._stage_allgather_mmap_shard(slot) if self.allgather_mmap else self.cpu_shards
                    except (RuntimeError, MemoryError, OSError, ValueError, KeyError) as exc:
                        local_error = exc
                    if self._exchange_restore_status(local_error is not None):
                        if local_error is not None:
                            raise local_error
                        raise RuntimeError("Peer rank failed while staging AllGather block")
                else:
                    cpu_shards = self._stage_allgather_mmap_shard(slot) if self.allgather_mmap else self.cpu_shards
                for dtype_manifest in self.manifest.dtypes:
                    cpu_shard = cpu_shards[dtype_manifest.dtype]
                    buf = shard_bufs[dtype_manifest.dtype]
                    for chunk in dtype_manifest.chunks:
                        if buf.numel() >= 2 * chunk.local_numel:
                            width = buf.numel() // 2
                            input_slot = chunk.chunk_id % 2
                        else:
                            width = buf.numel()
                            input_slot = 0
                        reuse = self._chunk_reuse_events[input_slot]
                        if reuse is not None:
                            self.copy_stream.wait_event(reuse)
                        local_input = buf[input_slot * width : input_slot * width + chunk.local_numel]
                        source = cpu_shard[chunk.cpu_offset : chunk.cpu_offset + chunk.local_numel]
                        with current_omni_platform.stream(self.copy_stream):
                            async_copy = non_blocking and not self.allgather_mmap
                            local_input.copy_(source, non_blocking=async_copy)
                            self._h2d_done_events[input_slot].record(self.copy_stream)
                        self.comm_stream.wait_event(self._h2d_done_events[input_slot])
                        with current_omni_platform.stream(self.comm_stream):
                            full_out = gpu_weights[dtype_manifest.dtype][
                                chunk.full_offset : chunk.full_offset + chunk.padded_numel
                            ]
                            _all_gather_shard(
                                full_out,
                                local_input,
                                self.dp_group,
                            )
                            self._ag_done_events[input_slot].record(self.comm_stream)
                        self._chunk_reuse_events[input_slot] = self._ag_done_events[input_slot]
                self._last_prefetch_completed_collectives = True
                if self.allgather_mmap:
                    self.cpu_staging_events[slot] = None
                with current_omni_platform.stream(self.comm_stream):
                    evt.record(self.comm_stream)

        self.ready_events[slot] = evt
        self._prefetch_done = evt
        self._prefetched_slot = slot
        self._bind_next_block(gpu_weights)

        # Stamp the slot with this hook's group ID so that group-first
        # hooks can detect whether another group has overwritten the slot.
        if self._shared_slot_group is not None:
            self._shared_slot_group[slot] = self._group_id
        if self._shared_slot_owner is not None:
            self._shared_slot_owner[slot] = id(self)

    def _bind_next_block(self, gpu_weights: dict[torch.dtype, torch.Tensor]) -> None:
        for target, dtype, offset, numel, shape, stride in self._cached_repoint:
            set_tensor_storage(
                target,
                torch.as_strided(
                    gpu_weights[dtype][offset : offset + numel],
                    size=shape,
                    stride=stride,
                ),
            )

    def prefetch_ready_event(self) -> Any | None:
        """Event signalling that ``next_block``'s shard is on device.

        Recorded by this hook's latest ``prefetch_layer``. ``_wait_for_weights`` makes the
        compute stream wait for it; other streams can wait for the same event here. ``None``
        when this hook has not prefetched anything yet.
        """
        if self._prefetched_slot is None:
            return None
        return self.ready_events[self._prefetched_slot]

    def _wait_for_weights(self, slot: int) -> None:
        """Wait until the slot holding this block is ready for compute.

        The ready event for this slot was set by the *previous* hook's
        prefetch_layer (which prefetched THIS block's weights into the
        shared buffer).  This hook's own ready_events[slot] is None because
        it never prefetched into this slot itself.  Fall back to the
        previous hook's event to ensure the compute stream waits for the
        AllGather (or H2D) to complete before reading the buffer.
        """
        evt = self.ready_events[slot]
        if evt is None and self._prev_hook is not None:
            evt = self._prev_hook.ready_events[slot]
        if evt is not None:
            current_omni_platform.current_stream().wait_event(evt)

    # ------------------------------------------------------------------ #
    #  Offload: free device memory for current block                     #
    # ------------------------------------------------------------------ #

    @torch.compiler.disable
    def offload_layer(self) -> None:
        """Free GPU memory for current block by replacing tensors with placeholders."""
        clear_block_storage(self.block_parameters, self.block_buffers, self._prefetch_done)
        self._prefetch_done = None

    def _release_retained_sources(self) -> None:
        self._prev_hook = None
        self._allgather_copy_plans.clear()
        self._allgather_baked_bytes = 0
        self._restore_status_scratch = None
        self.cpu_sources.clear()
        self.cpu_shards.clear()
        self.cpu_staging_buffers = [None, None]
        self.cpu_staging_events = [None, None]
        self.gpu_buffers = [None, None]
        self.gpu_shard_buffers = [None, None]

    @torch.compiler.disable
    def restore_next_block_to_cpu(self) -> None:
        """Restore hook-owned master weights before removing the hook.

        Every circular hook owns the host backing for its ``next_block``.
        Dropping that hook while the module points at rotating device buffers
        or placeholders would make a later enable shard invalid tensors.
        """

        self._last_restore_completed_collectives = False
        if self.rank_local_mmap:
            for dtype, metas in self.metadata.items():
                for source_info, meta in zip(self.cpu_sources[dtype], metas, strict=True):
                    source = self._resolve_mmap_source(source_info, meta, dtype)
                    target = (
                        self.next_block_parameters[meta["name"]]
                        if meta["name"] in self.next_block_parameters
                        else self.next_block_buffers[meta["name"]]
                    )
                    restore_tensor_storage(target, source, device="cpu")
            return

        if self.dp_size <= 1:
            for dtype, metas in self.metadata.items():
                if dtype == torch.bfloat16 and self.packed_bf16 is not None:
                    from .bf16_transfer import restore_bf16

                    flat = restore_bf16(self.packed_bf16, self._ag_output_sizes[dtype])
                else:
                    flat = self.cpu_shards[dtype]
                for meta in metas:
                    value = torch.as_strided(
                        flat[meta["offset"] : meta["offset"] + meta["numel"]],
                        size=meta["shape"],
                        stride=meta["stride"],
                    )
                    target = (
                        self.next_block_parameters[meta["name"]]
                        if meta["name"] in self.next_block_parameters
                        else self.next_block_buffers[meta["name"]]
                    )
                    restore_tensor_storage(target, value, device="cpu")
            return

        if self.dp_group is None:
            raise RuntimeError("Cannot restore distributed offload weights without the DLO process group")
        self._last_prefetch_completed_collectives = False
        try:
            self.prefetch_layer(0, non_blocking=False)
        finally:
            self._last_restore_completed_collectives = self._last_prefetch_completed_collectives
        current_omni_platform.synchronize()
        for target in chain(self.next_block_parameters.values(), self.next_block_buffers.values()):
            local = target.to_local() if hasattr(target, "to_local") else target
            restore_tensor_storage(target, local, device="cpu")

    # ------------------------------------------------------------------ #
    #  ModelHook interface                                                #
    # ------------------------------------------------------------------ #

    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        # Dynamic slot tracking: read current_slot from the previous hook's
        # _prefetched_slot (the slot where this block's data was actually
        # loaded).  This corrects the initial i%2 assignment for odd block
        # counts, where the circular tail→head prefetch would otherwise
        # collide with the head's read slot.
        if self._prev_hook is not None and self._prev_hook._prefetched_slot is not None:
            self.current_slot = self._prev_hook._prefetched_slot
        weights_overwritten = (
            self._shared_slot_owner is not None
            and self._prev_hook is not None
            and self._shared_slot_owner[self.current_slot] != id(self._prev_hook)
        )

        # Group-first hook: check whether the shared buffer slot was
        # overwritten by another group since our last forward.  If the
        # slot still contains our own data (from the tail hook's async
        # prefetch), skip the sync-prefetch and just wait for the event.
        # A later offload_layer() can release that prefetch without clearing
        # the group stamp, so an unmaterialized block must re-fetch.
        if self._is_group_first and self._prev_hook is not None:
            slot_contaminated = True
            if self._shared_slot_group is not None:
                slot_contaminated = weights_overwritten or self._shared_slot_group[self.current_slot] != self._group_id
            if slot_contaminated or not self.is_materialized:
                # Another group wrote this slot, or the stamped weights were released.
                self._prev_hook.prefetch_layer(self.current_slot, non_blocking=False)
            elif not self.is_materialized:
                # Component offload can clear the bindings while the tail's
                # prefetch still owns this slot (e.g. a retry before denoise).
                weights = self._prev_hook.gpu_buffers[self.current_slot]
                assert weights is not None
                self._prev_hook._bind_next_block(weights)
            # Always wait for data to be ready (handles both sync and async paths)
            self._prev_hook._wait_for_weights(self.current_slot)
        elif (not self.is_materialized or weights_overwritten) and self._prev_hook is not None:
            # A predecessor was skipped, or this block's retained view points
            # at a slot overwritten since its previous prefetch.
            self._prev_hook.prefetch_layer(self.current_slot, non_blocking=False)
            self._prev_hook._wait_for_weights(self.current_slot)
        elif self._wait_on_consumer and self._prev_hook is not None:
            self._prev_hook._wait_for_weights(self.current_slot)

        next_slot = 1 - self.current_slot
        prefetched = False
        try:
            self.prefetch_layer(next_slot, non_blocking=True)
            prefetched = True
        finally:
            if not prefetched:
                self.offload_layer()

        return args, kwargs

    def post_forward(self, module: nn.Module, output: Any) -> Any:
        if self._wait_on_consumer:
            self._prefetch_done = None
        self.offload_layer()
        return output


# ---------------------------------------------------------------------- #
#  Module-level helpers                                                   #
# ---------------------------------------------------------------------- #


def apply_distributed_block_hook(
    module: nn.Module,
    next_block: nn.Module,
    device: torch.device,
    dp_group: torch.distributed.ProcessGroup | None,
    dp_size: int,
    rank: int,
    copy_stream: Any | None = None,
    comm_stream: Any | None = None,
    pin_memory: bool = True,
    shared_buffers: list[dict[torch.dtype, torch.Tensor] | None] | None = None,
    rank_local_mmap: bool = False,
    tensor_transforms: dict[int, Any] | None = None,
    fused_sources: dict[int, Any] | None = None,
    materialization_probe_tensor: torch.Tensor | None = None,
    chunk_size_bytes: int = 64 * 1024 * 1024,
    tensor_inventory: OffloadTensorInventory = OffloadTensorInventory(),
    pack_rank_local_bf16: bool = False,
    allgather_mmap: bool = False,
    sync_restore_staging: bool | None = None,
    restore_status_scratch: _RestoreStatusScratch | None = None,
) -> DistributedLayerwiseOffloadHook:
    """Register a DistributedLayerwiseOffloadHook on *module*."""
    registry = HookRegistry.get_or_create(module)
    hook = DistributedLayerwiseOffloadHook(
        next_block=next_block,
        device=device,
        dp_group=dp_group,
        dp_size=dp_size,
        rank=rank,
        copy_stream=copy_stream,
        comm_stream=comm_stream,
        pin_memory=pin_memory,
        shared_buffers=shared_buffers,
        rank_local_mmap=rank_local_mmap,
        tensor_transforms=tensor_transforms,
        fused_sources=fused_sources,
        materialization_probe_tensor=materialization_probe_tensor,
        chunk_size_bytes=chunk_size_bytes,
        tensor_inventory=tensor_inventory,
        pack_rank_local_bf16=pack_rank_local_bf16,
        allgather_mmap=allgather_mmap,
        sync_restore_staging=sync_restore_staging,
        restore_status_scratch=restore_status_scratch,
    )
    registry.register_hook(DistributedLayerwiseOffloadHook._HOOK_NAME, hook)
    return hook


def remove_distributed_block_hook(module: nn.Module) -> None:
    """Remove the distributed layerwise offload hook from *module*."""
    registry: HookRegistry | None = getattr(module, "_hook_registry", None)
    if registry is not None:
        registry.remove_hook(DistributedLayerwiseOffloadHook._HOOK_NAME)
        logger.debug("Removed distributed offload hook from %s", module.__class__.__name__)


class PinnedResidentLayerGroup:
    """Keep selected layers available for stage-scoped device residency.


    TODO(offload): Extract this alongside PinnedModuleStager after the
    distributed shard-and-pin operation becomes a shared storage primitive.
    It currently remains here because it depends on DLO's local-shard layout.
    Unlike ``module.to(device)``/``module.to("cpu")``, this group retains a
    pinned CPU master copy (or mmap source plus bounded staging) and never
    copies generated device weights back to host. Entering the denoise stage
    performs one asynchronous H2D pass. Leaving it restores zero-sized
    placeholders and releases the device buffers by default. Enabling
    ``retain_device_storage`` keeps those buffers for subsequent requests.

    The resident path is intentionally local-shard only.  With tensor
    parallelism, the regular model loader has already produced each rank's TP
    shard, so no DP AllGather is required or desirable here.
    """

    def __init__(
        self,
        blocks: list[nn.Module],
        device: torch.device,
        copy_stream: Any,
        pin_memory: bool,
        rank_local_mmap: bool = False,
        defer_staging: bool = False,
        tensor_transforms: dict[int, Any] | None = None,
        tensor_inventory: OffloadTensorInventory = OffloadTensorInventory(),
        retain_device_storage: bool = False,
        fused_sources: dict[int, Any] | None = None,
    ) -> None:
        self.device = device
        self.copy_stream = copy_stream
        self.loaded = False
        self.rank_local_mmap = rank_local_mmap
        self.registered_mmap = False
        self.pin_memory = pin_memory
        self.retain_device_storage = retain_device_storage
        self._load_error: str | None = None
        self._states: list[dict[str, Any]] = []
        self._gpu_buffers: list[dict[torch.dtype, torch.Tensor]] = []

        for block in blocks:
            owned = tensor_inventory.owned(block)
            params, bufs = owned.parameters, owned.buffers
            targets: dict[str, torch.Tensor] = {**params, **bufs}
            if rank_local_mmap:
                cpu_sources, metadata = DistributedLayerwiseOffloadHook._collect_mmap_sources(
                    params,
                    bufs,
                    tensor_transforms,
                    fused_sources,
                )
                cpu_shards: dict[torch.dtype, torch.Tensor] = {}
            else:
                cpu_shards, metadata = DistributedLayerwiseOffloadHook._shard_and_pin(
                    params,
                    bufs,
                    dp_size=1,
                    rank=0,
                    pin_memory=pin_memory,
                    tensor_transforms=tensor_transforms,
                )
                cpu_sources = {}
            self._states.append(
                {
                    "targets": targets,
                    "cpu_shards": cpu_shards,
                    "cpu_sources": cpu_sources,
                    "metadata": metadata,
                }
            )

        self._cpu_staging_buffers: list[dict[torch.dtype, torch.Tensor]] = []
        self._cpu_staging_events: list[Any | None] = [None, None]
        if rank_local_mmap and not defer_staging:
            max_sizes: dict[torch.dtype, int] = {}
            for state in self._states:
                for dtype, metas in state["metadata"].items():
                    total = sum(meta["numel"] for meta in metas)
                    max_sizes[dtype] = max(max_sizes.get(dtype, 0), total)
            for _ in range(2):
                buffers = {}
                for dtype, total in max_sizes.items():
                    buffer = torch.empty(
                        total,
                        dtype=dtype,
                        device="cpu",
                        pin_memory=pin_memory,
                    )
                    buffers[dtype] = buffer
                self._cpu_staging_buffers.append(buffers)

        # All host masters and optional staging buffers are now ready. Clear
        # model storage as one final constructor commit so an earlier failure
        # leaves every resident block intact.
        clear_tensor_storage(target for state in self._states for target in state["targets"].values())

    def _bind_device_buffers(
        self,
        gpu_buffers: list[dict[torch.dtype, torch.Tensor]],
    ) -> None:
        for state, block_buffers in zip(self._states, gpu_buffers):
            targets = state["targets"]
            for dtype, metas in state["metadata"].items():
                gpu_buffer = block_buffers[dtype]
                for meta in metas:
                    set_tensor_storage(
                        targets[meta["name"]],
                        torch.as_strided(
                            gpu_buffer[meta["offset"] : meta["offset"] + meta["numel"]],
                            size=meta["shape"],
                            stride=meta["stride"],
                        ),
                    )

    def load(self) -> None:
        if self._load_error is not None:
            raise RuntimeError(self._load_error)
        if self.loaded:
            return
        needs_copy = not self._gpu_buffers
        gpu_buffers = self._allocate_device_buffers() if needs_copy else self._gpu_buffers
        try:
            if needs_copy:
                self._copy_to_device(gpu_buffers)
            self._bind_device_buffers(gpu_buffers)
        except BaseException:
            try:
                current_omni_platform.synchronize()
                clear_tensor_storage(target for state in self._states for target in state["targets"].values())
            except BaseException as rollback_error:
                # Keep transfers' backing alive until disable can drain and restore it.
                self._gpu_buffers = gpu_buffers
                self._load_error = (
                    f"Resident core load rollback failed ({type(rollback_error).__name__}); "
                    "restore CPU weights or disable before loading again"
                )
                raise
            gpu_buffers.clear()
            raise
        self._gpu_buffers = gpu_buffers
        self.loaded = True

    def _allocate_device_buffers(self) -> list[dict[torch.dtype, torch.Tensor]]:
        # Allocate on the compute stream so the caching allocator can reuse
        # blocks released by the encoder stage.  Allocating on the copy stream
        # would create a separate stream-local pool and inflate peak HBM.
        gpu_buffers: list[dict[torch.dtype, torch.Tensor]] = []
        try:
            for state in self._states:
                gpu_buffers.append(
                    {
                        dtype: torch.empty(sum(meta["numel"] for meta in metas), dtype=dtype, device=self.device)
                        for dtype, metas in state["metadata"].items()
                    }
                )
        except BaseException:
            gpu_buffers.clear()
            raise
        return gpu_buffers

    def _copy_to_device(self, gpu_buffers: list[dict[torch.dtype, torch.Tensor]]) -> None:
        self.copy_stream.wait_stream(current_omni_platform.current_stream())
        ready = current_omni_platform.Event()
        with current_omni_platform.stream(self.copy_stream):
            for index, (state, block_buffers) in enumerate(zip(self._states, gpu_buffers)):
                if self.rank_local_mmap and self.registered_mmap:
                    DistributedLayerwiseOffloadHook._copy_mmap_sources_to_device(
                        state["cpu_sources"],
                        state["metadata"],
                        block_buffers,
                        non_blocking=True,
                    )
                    continue
                if self.rank_local_mmap:
                    slot = index % 2
                    previous_copy = self._cpu_staging_events[slot]
                    if previous_copy is not None:
                        synchronize = getattr(previous_copy, "synchronize", None)
                        if callable(synchronize):
                            synchronize()
                        else:
                            current_omni_platform.synchronize()
                    cpu_weights = DistributedLayerwiseOffloadHook._pack_mmap_sources(
                        state["cpu_sources"],
                        state["metadata"],
                        self._cpu_staging_buffers[slot],
                    )
                else:
                    cpu_weights = state["cpu_shards"]

                for dtype, cpu_weight in cpu_weights.items():
                    block_buffers[dtype].copy_(
                        cpu_weight,
                        non_blocking=cpu_weight.is_pinned(),
                    )
                if self.rank_local_mmap:
                    slot_ready = current_omni_platform.Event()
                    slot_ready.record(self.copy_stream)
                    self._cpu_staging_events[slot] = slot_ready
            ready.record(self.copy_stream)

        current_omni_platform.current_stream().wait_event(ready)

    def offload(self, *, release_storage: bool = False) -> None:
        """On group load failure discard successful, partial and already unbound backing."""
        if release_storage and self._gpu_buffers:
            current_omni_platform.synchronize()
            self.discard_retained_storage()
            return
        if not self.loaded:
            return

        # Denoise kernels consume these buffers on the current compute stream.
        # Synchronize once at the stage boundary; no D2H copy is necessary
        # because the pinned CPU master weights were never overwritten.
        current_omni_platform.synchronize()
        for state in self._states:
            for target in state["targets"].values():
                set_tensor_storage(target, make_offload_placeholder(target))
        if not self.retain_device_storage:
            self._gpu_buffers.clear()
        self.loaded = False

    def discard_retained_storage(self) -> None:
        """Unbind even partially loaded blocks after all streams have drained."""
        clear_tensor_storage(target for state in self._states for target in state["targets"].values())
        self._gpu_buffers.clear()
        self.loaded = False

    def restore_to_cpu(self) -> None:
        """Materialize the persistent host masters back into the module.

        Stage-scoped ``offload()`` deliberately leaves placeholders in the
        module while this group owns the CPU backing. ``disable()`` discards
        the group, so it must first restore ordinary CPU tensors to make a
        later enable cycle safe.
        """
        if self._load_error is not None:
            current_omni_platform.synchronize()
        self.offload()

        for state in self._states:
            targets = state["targets"]
            for dtype, metas in state["metadata"].items():
                if self.rank_local_mmap:
                    for source_info, meta in zip(state["cpu_sources"][dtype], metas, strict=True):
                        source = DistributedLayerwiseOffloadHook._resolve_mmap_source(source_info, meta, dtype)
                        restore_tensor_storage(targets[meta["name"]], source, device="cpu")
                    continue

                flat = state["cpu_shards"][dtype]
                for meta in metas:
                    source = torch.as_strided(
                        flat[meta["offset"] : meta["offset"] + meta["numel"]],
                        size=meta["shape"],
                        stride=meta["stride"],
                    )
                    restore_tensor_storage(targets[meta["name"]], source, device="cpu")
        self._gpu_buffers.clear()
        self._load_error = None


# ---------------------------------------------------------------------- #
#  Backend                                                                #
# ---------------------------------------------------------------------- #


class DistributedLayerwiseOffloadBackend(OffloadBackend):
    """Distributed layer-wise (block-level) offloading backend.

    Supports both GPU (CUDA) and NPU (CANN) platforms.
    Device type is determined by the device passed to enable().

    Each rank stores only a shard of each block's weights on host memory.
    Two device slots alternate: one holds current weights, one holds next
    weights. H2D and AllGather run asynchronously on dedicated streams,
    overlapped with computation.
    """

    def __init__(
        self,
        config: OffloadConfig,
        device: torch.device,
        host_weight_plan: HostWeightPlan | None = None,
    ):
        super().__init__(config, device)

        self.copy_stream = current_omni_platform.Stream()
        self.comm_stream = current_omni_platform.Stream()
        self.dp_group: torch.distributed.ProcessGroup | None = None
        self.dp_size = config.dp_size
        self.rank = 0
        self._blocks: list[list[nn.Module]] = []
        self._all_hook_groups: list[list[DistributedLayerwiseOffloadHook]] = []
        self._tensor_inventory = OffloadTensorInventory()
        self._resident_blocks: list[nn.Module] = []
        self._resident_layer_group: PinnedResidentLayerGroup | None = None
        self._residency_pipeline_ref: weakref.ReferenceType[nn.Module] | None = None
        self._encoder_modules: list[nn.Module] = []
        self._staged_components: list[nn.Module] = []
        self._using_mmap = False
        self._using_rank_local_mmap = False
        self._using_allgather_mmap = False
        self._using_registered_mmap = False
        self._pack_rank_local_bf16 = False
        self.host_weight_plan = host_weight_plan
        self._host_weight_lease: HostWeightLease | None = None
        self._host_registration: HostRegistration | None = None
        self._mmap_transforms_by_tensor_id: dict[int, Any] = {}
        self._mmap_fused_by_tensor_id: dict[int, _FusedMmapSource] = {}
        self._poisoned_reason: str | None = None
        self._guard_dit_weights = False
        self._cleanup_pending = False

    @property
    def has_resident_layers(self) -> bool:
        """A cache-only controller guards updates without staging any resident blocks."""
        return self._resident_layer_group is not None

    @property
    def retains_resident_storage(self) -> bool:
        return self._resident_layer_group is not None and self._resident_layer_group.retain_device_storage

    def load_resident_layers(self) -> None:
        """Load the model-declared resident blocks for the denoise stage."""
        if self._cleanup_pending:
            raise RuntimeError("Finish DLO cleanup before loading resident weights")
        resident = self._resident_layer_group
        if resident is None:
            return
        tp = get_tp_group() if model_parallel_is_initialized() else None
        if tp is None or tp.world_size == 1:
            resident.load()
            return

        # A peer may have no device memory left. Agree on the CPU group before
        # any rank enters the DiT's first tensor-parallel collective.
        status = torch.empty((), dtype=torch.int32, device="cpu")
        try:
            with sync_stage_errors("Resident DiT load", tp.cpu_group, status):
                resident.load()
        except Exception:
            resident.offload(release_storage=True)
            raise

    def offload_resident_layers(self, *, release_storage: bool = False) -> None:
        """Unbind stage weights, optionally discarding backing after a failed load."""
        if self._resident_layer_group is not None:
            self._resident_layer_group.offload(release_storage=release_storage)

    def _clear_residency_controller(self) -> None:
        pipeline_ref = self._residency_pipeline_ref
        self._residency_pipeline_ref = None
        pipeline = None if pipeline_ref is None else pipeline_ref()
        if pipeline is not None and getattr(pipeline, "_dlo_residency_controller", None) is self:
            pipeline._dlo_residency_controller = None

    def _rank_local_source_tensors(
        self,
        hooks: list[DistributedLayerwiseOffloadHook],
    ) -> tuple[torch.Tensor, ...]:
        """Return the exact CPU sources that direct H2D would consume."""
        tensors: list[torch.Tensor] = []
        seen: set[int] = set()

        def collect(cpu_sources: dict[torch.dtype, list[dict[str, Any]]]) -> None:
            for sources in cpu_sources.values():
                for source in sources:
                    tensor = source["tensor"]
                    if tensor is None:
                        # Fused tensors are assembled per staging slot, so they
                        # have no persistent host view to register.
                        continue
                    if id(tensor) not in seen:
                        seen.add(id(tensor))
                        tensors.append(tensor)

        for hook in hooks:
            collect(hook.cpu_sources)
        if self._resident_layer_group is not None:
            for state in self._resident_layer_group._states:
                collect(state["cpu_sources"])
        return tuple(tensors)

    def _try_register_hwr_mmap(self, source_tensors: tuple[torch.Tensor, ...]) -> bool:
        """Register the complete final-layout lease under pinned-memory policy."""
        lease = self._host_weight_lease
        if lease is None:
            return False
        if not self.config.pin_cpu_memory:
            logger.info("HWR mmap registration disabled by pin_cpu_memory=False; using bounded host staging")
            return False
        if not lease.mapped_regions or not source_tensors:
            logger.warning("HWR mmap registration found no mapped sources; using bounded host staging")
            return False

        limit_gib = self.config.dlo_host_registration_limit_gib
        max_bytes = int(limit_gib * 1024**3) if limit_gib > 0 else None
        started = time.perf_counter()
        try:
            registration = register_host_mappings(
                lease.mapped_regions,
                device=self.device,
                max_bytes=max_bytes,
            )
            try:
                unpinned = [tensor for tensor in source_tensors if tensor.numel() and not tensor.is_pinned()]
            except Exception as exc:
                errors = registration.close()
                if errors:
                    self._host_registration = registration
                    _retain_active_hwr_registration(registration, lease)
                    raise HostRegistrationCleanupError(
                        "CUDA registration succeeded but pinned-source verification failed, "
                        f"and rollback failed: {errors[:3]}"
                    ) from exc
                raise HostRegistrationError(f"cannot verify registered HWR sources: {exc}") from exc
            if unpinned:
                errors = registration.close()
                if errors:
                    self._host_registration = registration
                    _retain_active_hwr_registration(registration, lease)
                    raise HostRegistrationCleanupError(
                        "CUDA registration succeeded but PyTorch rejected mapped sources, "
                        f"and rollback failed: {errors[:3]}"
                    )
                raise HostRegistrationError(
                    "CUDA registration succeeded but PyTorch did not recognize "
                    f"{len(unpinned)} mapped source(s) as pinned"
                )
        except HostRegistrationCleanupError as exc:
            # Falling back could close a lease while the platform still owns
            # one of its mappings. Fail startup and retain ownership for retry.
            active_registration = exc.active_registration
            if active_registration is not None:
                self._host_registration = active_registration
                _retain_active_hwr_registration(active_registration, lease)
            logger.exception("HWR mmap registration rollback failed")
            raise
        except HostRegistrationError as exc:
            logger.warning("HWR registered direct H2D unavailable (%s); using bounded host staging", exc)
            return False

        self._host_registration = registration
        _retain_active_hwr_registration(registration, lease)
        logger.info(
            "Registered %.2f GiB of HWR mmap in %d range(s) for direct H2D in %.3f s",
            registration.total_bytes / 1024**3,
            registration.region_count,
            time.perf_counter() - started,
        )
        return True

    def _configure_hwr_transfer(self, hooks: list[DistributedLayerwiseOffloadHook]) -> None:
        """Select registered direct H2D or bounded staging once per backend."""
        plan = self.host_weight_plan
        if (
            (not hooks and self._resident_layer_group is None)
            or not self._using_rank_local_mmap
            or plan is None
            or plan.backing_kind != "host_weight_runtime"
        ):
            return

        source_tensors = self._rank_local_source_tensors(hooks)
        self._using_registered_mmap = self._try_register_hwr_mmap(source_tensors)
        for hook in hooks:
            hook.registered_mmap = self._using_registered_mmap
        if self._resident_layer_group is not None:
            self._resident_layer_group.registered_mmap = self._using_registered_mmap
            if self._using_registered_mmap:
                self._resident_layer_group._cpu_staging_buffers.clear()

    def _cache_streamed_dit(self, hooks: list[DistributedLayerwiseOffloadHook], budget: int) -> None:
        """Pack whole streamed blocks once, preserving mmap sources for disable."""
        if (
            self.host_weight_plan is None
            or self.host_weight_plan.backing_kind != "checkpoint_mmap"
            or not self.config.pin_cpu_memory
            or self.config.uses_allgather(DIT_COMPONENT)
            or not (
                current_omni_platform.is_cuda()
                or current_omni_platform.is_npu()
                or current_omni_platform.is_xpu()
                or current_omni_platform.is_musa()
            )
        ):
            logger.info("Skipping DiT host cache: requires pinned CUDA, NPU, XPU or MUSA rank-local checkpoint mmap")
            return

        used = count = 0
        for hook in hooks:
            if not hook.rank_local_mmap or hook.registered_mmap or hook.cpu_shards:
                continue
            sizes = {dtype: sum(m["numel"] for m in metas) for dtype, metas in hook.metadata.items()}
            size = sum(n * _dtype_size(dtype) for dtype, n in sizes.items())
            if not 0 < size <= budget - used:
                continue
            try:
                buffers = {
                    dtype: torch.empty(n, device="cpu", dtype=dtype, pin_memory=True) for dtype, n in sizes.items()
                }
            except (MemoryError, RuntimeError) as exc:
                logger.warning("DiT host cache allocation failed, remaining blocks will use staging: %s", exc)
                break
            hook.cpu_shards = hook._pack_mmap_sources(hook.cpu_sources, hook.metadata, buffers)
            count += 1
            used += size
        logger.info("Cached %d/%d streamed DiT blocks in %d/%d pinned host bytes", count, len(hooks), used, budget)

    def _release_registered_mmap(self) -> None:
        """Release every platform registration before closing the HWR lease."""
        registration = self._host_registration
        if registration is None:
            return
        errors = registration.close()
        if errors:
            lease = self._host_weight_lease
            if lease is not None and not lease.closed:
                _retain_active_hwr_registration(registration, lease)
            logger.error("HWR mmap unregistration failed; retaining lease mappings for retry: %s", errors[:3])
            raise HostRegistrationCleanupError(f"failed to unregister {len(errors)} HWR mmap range(s)")
        lease = self._host_weight_lease
        if lease is not None:
            _forget_active_hwr_registration(registration, lease)
        self._host_registration = None
        logger.info("Unregistered HWR mmap ranges")

    def _load_weights_via_mmap(
        self,
        pipeline: nn.Module,
        components: tuple[ResolvedComponent, ...],
        plan: HostWeightPlan,
    ) -> None:
        """Load planned checkpoint tensors as file-backed safetensors views.

        Every component in ``components`` is converted to the meta device and
        then realized from the loader's prevalidated plan: params become mmap
        views, and fused runtime tensors keep their checkpoint slices so the
        bounded staging path can assemble them on demand. The views point to OS
        page cache shared across ranks. AllGather mode copies only the rank's
        1/dp_size shard to a persistent private buffer; rank-local mode retains
        the views and packs one block at a time into bounded staging storage.

        Components outside the plan (VAEs, non-streamed encoders) are NOT
        affected — they were created with real weights by the ordinary loader.
        """

        logger.info(
            "Loading planned component weights via mmap (meta -> shared page cache): %d tensors",
            len(plan.bindings),
        )

        # --- Convert planned components to meta device ---
        # Each component was created normally (with random weights and correct
        # non-persistent buffers from __init__).  We convert it to meta device
        # to release the random weights (they're useless), then load real
        # weights via mmap.
        #
        # Non-persistent buffers (e.g. RoPE inv_freq, timestep freqs) are
        # NOT in the checkpoint — they are computed from formulas in
        # __init__.  Save them before meta conversion and restore after
        # mmap loading, so we don't need model-specific buffer rebuild code.
        #
        # The loader proved topology, coverage, source metadata, and adapter
        # compatibility before it skipped ordinary weight materialization.
        # This method only realizes that exact plan; it does not select or
        # rediscover a checkpoint layout.

        #
        # Important: when components are nested (e.g. transformer contains
        # transformer.language_model), to_empty("meta") on the parent converts
        # the child's buffers too.  So we must save ALL buffers from ALL planned
        # components BEFORE any to_empty call.
        saved_buffers: dict[int, dict[str, torch.Tensor]] = {}
        for component in components:
            module = component.module
            bufs: dict[str, torch.Tensor] = {}
            for name, buf in module.named_buffers():
                # Check if this buffer is non-persistent on its OWNING module
                owner = module
                parts = name.split(".")
                for part in parts[:-1]:
                    owner = getattr(owner, part)
                buf_name = parts[-1]
                is_non_persistent = buf_name in owner._non_persistent_buffers_set
                # Save if non-persistent OR already meta (shouldn't happen
                # before to_empty, but be safe)
                if is_non_persistent:
                    bufs[name] = buf.detach().clone()
            saved_buffers[id(module)] = bufs

        # Now convert all planned components to meta (after saving all buffers).
        # Skip modules that are already meta (happens when a parent component
        # contains a nested one — to_empty on the parent already converted it).
        for component in components:
            module = component.module
            if any(p.is_meta for p in module.parameters()):
                logger.info(
                    "%s already on meta device (skipping to_empty, %d buffers saved)",
                    module.__class__.__name__,
                    len(saved_buffers.get(id(module), {})),
                )
                continue
            module.to_empty(device="meta")
            logger.info(
                "Converted %s to meta device (%d non-persistent buffers saved)",
                module.__class__.__name__,
                len(saved_buffers.get(id(module), {})),
            )

        # Cache open file handles
        file_cache: dict[str, Any] = {}
        loaded_names: set[str] = set()
        fused_by_name: dict[str, _FusedMmapSource] = {}

        # Realize the loader's exact runtime-name bindings.  In particular,
        # do not reconstruct names from DLO block discovery: storage planning
        # and transfer topology are separate contracts.
        for runtime_name, binding in plan.bindings.items():
            parent_path, _, leaf_name = runtime_name.rpartition(".")
            try:
                parent = pipeline.get_submodule(parent_path)
            except AttributeError as exc:
                raise RuntimeError(f"Host-weight plan target module {parent_path!r} no longer exists") from exc

            target = parent._parameters.get(leaf_name)
            is_parameter = target is not None
            if target is None:
                target = parent._buffers.get(leaf_name)
            if target is None:
                raise RuntimeError(f"Host-weight plan target tensor {runtime_name!r} no longer exists")

            if is_parameter:
                requires_grad = target.requires_grad
            if isinstance(binding, FusedTensorBinding):
                # A fused runtime tensor has no single checkpoint entry, so it
                # cannot be realized as an mmap view. Keep a value-less
                # placeholder with the validated runtime shape; bounded staging
                # fuses the checkpoint slices when the block is prefetched.
                if binding.fuse is None:
                    raise RuntimeError(f"Fused host-weight binding {runtime_name!r} has no fusion callable")
                slices = tuple(
                    _get_cached_tensor(file_cache, file_path, checkpoint_key)
                    for checkpoint_key, file_path in zip(binding.checkpoint_keys, binding.file_paths, strict=True)
                )
                fused_by_name[runtime_name] = _FusedMmapSource.build(slices=slices, fuse=binding.fuse)
                tensor = torch.empty(tuple(target.shape), dtype=target.dtype, device="cpu")
            else:
                tensor = _get_cached_tensor(file_cache, binding.file_path, binding.checkpoint_key)
            if is_parameter:
                replacement = torch.nn.Parameter(tensor, requires_grad=requires_grad)
                parent._parameters[leaf_name] = replacement
            else:
                replacement = tensor
                parent._buffers[leaf_name] = replacement
            loaded_names.add(runtime_name)

        logger.info("Realized %d loader-planned tensors as mmap views", len(loaded_names))

        # Keep file handles open — _shard_and_pin will read from the mmap views.
        # They will be released after _shard_and_pin completes (when params are
        # replaced with offload placeholders).
        self._mmap_file_cache = file_cache
        # The regular loader runs model-specific post-load transforms after
        # assigning checkpoint tensors. The mmap path bypasses that loader, so
        # preserve the same lifecycle for transforms such as Cosmos3's fp32
        # timestep embedder.
        for component in components:
            dit_name, dit_module = component.path, component.module
            # Restore non-persistent buffers before post-load hooks and strict
            # validation. They are constructor-derived and intentionally have
            # no checkpoint binding.
            bufs = saved_buffers.get(id(dit_module), {})
            if bufs:
                has_mmap_flag = bool(getattr(self, "_using_mmap", False))
                use_cpu_mmap_sources = (
                    bool(getattr(self, "_using_rank_local_mmap", False))
                    or (
                        has_mmap_flag
                        and (
                            self._component_mmap_eligible(component, DIT_COMPONENT)
                            or self._component_mmap_eligible(component, TEXT_ENCODER_COMPONENT)
                        )
                    )
                    or self._component_allgather_mmap_eligible(component, plan=plan)
                )
                restore_device = torch.device("cpu") if use_cpu_mmap_sources else self.device
                for name, buf in bufs.items():
                    parent_path, _, leaf_name = name.rpartition(".")
                    parent = dit_module.get_submodule(parent_path)
                    parent._buffers[leaf_name] = buf.to(restore_device)

            post_load_weights = getattr(dit_module, "post_load_weights", None)
            if callable(post_load_weights):
                post_load_weights()

            # Call validate_loaded_weights if the model defines it.
            # This preserves the sound-weight and action-weight validation
            # that AutoWeightsLoader.load_weights() triggers in the regular
            # load path (e.g. Cosmos3 checks for missing audio/action weights).
            validate = getattr(dit_module, "validate_loaded_weights", None)
            if callable(validate):
                local_loaded_names = {
                    name.removeprefix(f"{dit_name}.") for name in loaded_names if name.startswith(f"{dit_name}.")
                }
                validate(local_loaded_names)

        # Post-load hooks may rebind parameters (for example while casting a
        # submodule), so associate deferred bounded transforms with the final
        # runtime tensor objects rather than the initial mmap replacements.
        self._mmap_transforms_by_tensor_id.clear()
        self._mmap_fused_by_tensor_id.clear()
        for runtime_name, binding in plan.bindings.items():
            if isinstance(binding, FusedTensorBinding):
                self._mmap_fused_by_tensor_id[id(_binding_target(pipeline, runtime_name))] = fused_by_name[runtime_name]
                continue
            if binding.transform is None:
                continue
            parent_path, _, leaf_name = runtime_name.rpartition(".")
            parent = pipeline.get_submodule(parent_path)
            target = parent._parameters.get(leaf_name)
            if target is None:
                target = parent._buffers.get(leaf_name)
            if target is None:
                raise RuntimeError(
                    f"Host-weight transform target {runtime_name!r} no longer exists after post-load processing"
                )
            self._mmap_transforms_by_tensor_id[id(target)] = binding.transform

        remaining_meta: list[str] = []
        for dit_name, dit_module in ((component.path, component.module) for component in components):
            remaining_meta.extend(
                f"{dit_name}.{name}" for name, tensor in dit_module.named_parameters() if tensor.is_meta
            )
            for name, tensor in dit_module.named_buffers():
                parent_path, _, leaf_name = name.rpartition(".")
                owner = dit_module.get_submodule(parent_path)
                if leaf_name not in owner._non_persistent_buffers_set and tensor.is_meta:
                    remaining_meta.append(f"{dit_name}.{name}")
        if remaining_meta:
            raise RuntimeError(
                "The prevalidated host-weight plan left "
                f"{len(remaining_meta)} component tensors on the meta device "
                f"(first 5: {remaining_meta[:5]})."
            )

    def _init_dp_group(self) -> None:
        """Reuse the process group initialized by parallel_state.

        When DP > 1, uses the DP group (handles strided groups with SP/CFG/PP).
        When DP = 1 but SP > 1 (and dp_size was set to sp_size in OffloadConfig),
        uses the SP group so weights are sharded across SP ranks.
        """
        if self.dp_size <= 1:
            logger.info("Distributed layerwise offload: dp_size=1, running without AllGather")
            self.dp_group = None
            return

        if not torch.distributed.is_initialized():
            raise RuntimeError(
                "torch.distributed is not initialized. "
                "Distributed layerwise offload with dp_size > 1 requires "
                "an initialized process group."
            )

        from vllm_omni.diffusion.distributed.parallel_state import (
            get_data_parallel_world_size,
            get_dp_group,
        )

        # Determine which parallel group to use for sharding.
        # When data_parallel_size > 1, use the DP group.
        # When data_parallel_size == 1 but dp_size > 1 (set from sp_size in
        # OffloadConfig), use the SP group for weight sharding.
        dp_world = get_data_parallel_world_size()
        if dp_world > 1:
            coord = get_dp_group()
        else:
            from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

            coord = get_sp_group()
            logger.info(
                "Distributed layerwise offload: DP=1, using SP group (world_size=%d) for weight sharding",
                coord.world_size,
            )

        self.dp_group = coord.device_group
        self.rank = coord.rank_in_group
        self.dp_size = coord.world_size

        logger.info(
            "Distributed layerwise offload: dp_size=%d, rank_in_group=%d, global_rank=%d, group_ranks=%s",
            self.dp_size,
            self.rank,
            coord.rank,
            coord.ranks,
        )

    @staticmethod
    def _global_worker_rank() -> int:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return 0

    def _component_transport(
        self,
        component: str,
    ) -> tuple[torch.distributed.ProcessGroup | None, int, int]:
        if self.config.uses_allgather(component):
            return self.dp_group, self.dp_size, self.rank
        return None, 1, 0

    def _has_multirank_allgather(self) -> bool:
        components = self.config.components or frozenset({DIT_COMPONENT})
        return self.dp_size > 1 and any(self.config.uses_allgather(component) for component in components)

    @staticmethod
    def _planned_dits(
        dits: tuple[ResolvedComponent, ...],
        plan: HostWeightPlan,
    ) -> tuple[ResolvedComponent, ...]:
        """DiTs whose checkpoint tensors the loader-owned plan actually realizes.

        The plan can cover only some DiTs when another DiT resolves to
        ``PINNED`` and keeps the ordinary loader. Converting every resolved
        DiT to ``meta`` would discard that DiT's ordinary weights before the
        plan replaces them.
        """
        return tuple(
            component
            for component in dits
            if component.selected
            and component.backing is BackingKind.CHECKPOINT_MMAP
            and any(name.startswith(f"{component.path}.") for name in plan.bindings)
        )

    def _component_mmap_eligible(self, component: ResolvedComponent, component_type: str) -> bool:
        """Whether a resolved component streams its checkpoint-mmap source rank-locally.

        This selects the transport only.  The plan's checkpoint transforms are
        required by every transport, because the loader skipped ordinary
        loading for every planned tensor.

        Eligibility is resolved per component, not inherited from the DiT
        transport. The loader-side rank-local preflight (TP=1, non-quantized,
        HSDP-free, single-rank transfer) is encoded by ``self._using_mmap`` plus
        the resolver-side ``backing`` declaration, while single-rank transfer
        must hold for this component's own transport group. A rank-local
        encoder therefore stays eligible even when the DiT streams via a
        multi-rank AllGather, but only if the loader planned it: the loader's
        ``dit_mmap_ready`` gate keeps that topology on the ordinary loader in
        this release, so the mixed case is reachable only through a plan built
        outside the loader (the direct backend test does that).

        An encoder additionally requires the loader's checkpoint-mmap plan to
        own its weights: the loader only plans the components its own
        resolution selected, so a legacy DLO flag must leave the
        ordinary-loaded encoder unstreamed instead of moving it to ``meta``
        with no bindings to fill it from.
        """
        if not (
            component.selected
            and self._using_mmap
            and component.backing is BackingKind.CHECKPOINT_MMAP
            and self._component_transport(component_type)[1] <= 1
        ):
            return False
        if component_type is TEXT_ENCODER_COMPONENT:
            plan = self.host_weight_plan
            return plan is not None and f"{component.path}." in plan.planned_source_prefixes
        return True

    def _component_allgather_mmap_eligible(
        self,
        component: ResolvedComponent,
        plan: HostWeightPlan | None = None,
    ) -> bool:
        config = getattr(self, "config", None)
        active_plan = getattr(self, "host_weight_plan", None) if plan is None else plan
        return (
            config is not None
            and not config.pin_cpu_memory
            and active_plan is not None
            and active_plan.backing_kind == "checkpoint_mmap"
            and component.selected
            and component.backing is BackingKind.CHECKPOINT_MMAP
            and self._component_transport(DIT_COMPONENT)[1] > 1
            and any(name.startswith(f"{component.path}.") for name in active_plan.bindings)
        )

    def _reject_fused_bindings_on_collective_transport(
        self,
        components: Sequence[ResolvedComponent],
        component_type: str,
        plan: HostWeightPlan,
    ) -> None:
        """Fused runtime tensors are only assembled by rank-local staging.

        A collective transport packs its parameters as they are, so a fused
        binding would be packed from the ``torch.empty`` placeholder the mmap
        loader leaves behind and silently produce garbage weights. Reject the
        combination instead of supporting fused packing on collectives.
        """
        group_size = self._component_transport(component_type)[1]
        if group_size <= 1:
            return
        prefixes = tuple(f"{component.path}." for component in components if component.selected)
        if not prefixes:
            return
        fused = [
            name
            for name, binding in plan.bindings.items()
            if isinstance(binding, FusedTensorBinding) and name.startswith(prefixes)
        ]
        if fused:
            raise RuntimeError(
                f"Fused checkpoint bindings require a rank-local transport, but {component_type} "
                f"uses a {group_size}-rank collective (first fused tensor: {fused[0]!r})"
            )

    def _install_hook_group(
        self,
        blocks: Sequence[nn.Module] | nn.ModuleList,
        component: str,
        *,
        use_dit_mmap: bool = False,
        use_allgather_mmap: bool = False,
    ) -> list[DistributedLayerwiseOffloadHook]:
        """Install one circular block ring with the shared slot protocol.

        ``use_dit_mmap`` selects rank-local staging from the checkpoint mmap
        source.  Plan-owned transforms are passed for every transport: a
        multi-rank AllGather still packs each rank's shard from the raw
        checkpoint view, so it needs the same layout conversion as the
        ordinary loader.  The map is keyed by tensor identity, so tensors
        loaded by the ordinary loader are never transformed.
        """
        block_list = list(blocks)
        if len(block_list) <= 1:
            raise ValueError("A distributed layerwise hook group requires at least two blocks")

        group, group_size, group_rank = self._component_transport(component)
        global_rank = self._global_worker_rank()
        rank_local_mmap = use_dit_mmap
        sync_restore_staging = component == DIT_COMPONENT and not self.config.pin_cpu_memory and group_size > 1
        restore_status_scratch = (
            _RestoreStatusScratch.allocate(self.device, group_size) if sync_restore_staging else None
        )
        hooks: list[DistributedLayerwiseOffloadHook] = []
        self._all_hook_groups.append(hooks)
        self._blocks.append(block_list)
        probes = {
            id(block): materialization_probe(owned.parameters, owned.buffers)
            for block in block_list
            for owned in (self._tensor_inventory.owned(block),)
        }
        started = time.monotonic()
        progress_stride = max(1, len(block_list) // 10)
        packed_buffer_bytes = 0
        logger.info(
            "DLO ring setup: component=%s global_rank=%d transport_rank=%d/%d blocks=%d",
            component,
            global_rank,
            group_rank,
            group_size,
            len(block_list),
        )
        for done, (block, next_block) in enumerate(
            zip(
                chain((block_list[-1],), block_list[:-1]),
                block_list,
                strict=True,
            ),
            start=1,
        ):
            hooks.append(
                apply_distributed_block_hook(
                    block,
                    next_block,
                    self.device,
                    group,
                    group_size,
                    group_rank,
                    self.copy_stream,
                    self.comm_stream,
                    self.config.pin_cpu_memory,
                    shared_buffers=[None, None],
                    rank_local_mmap=rank_local_mmap,
                    tensor_transforms=self._mmap_transforms_by_tensor_id,
                    fused_sources=self._mmap_fused_by_tensor_id if use_dit_mmap else None,
                    materialization_probe_tensor=probes[id(block)],
                    chunk_size_bytes=self.config.chunk_size_bytes,
                    tensor_inventory=self._tensor_inventory,
                    pack_rank_local_bf16=self._pack_rank_local_bf16 and component == DIT_COMPONENT,
                    allgather_mmap=use_allgather_mmap,
                    sync_restore_staging=sync_restore_staging,
                    restore_status_scratch=restore_status_scratch,
                )
            )
            if not rank_local_mmap:
                packed_buffer_bytes += (
                    hooks[-1]._allgather_baked_bytes
                    if use_allgather_mmap
                    else sum(t.numel() * t.element_size() for t in hooks[-1].cpu_shards.values())
                )
            if done % progress_stride and done != len(block_list):
                continue
            elapsed = time.monotonic() - started
            if not rank_local_mmap:
                packed_buffer_mib = packed_buffer_bytes / (1 << 20)
                logger.info(
                    "DLO ring setup progress: component=%s global_rank=%d transport_rank=%d/%d "
                    "blocks=%d/%d packed_buffer_mib=%.3f elapsed=%.2fs packed_buffer_mib_per_s=%.3f",
                    component,
                    global_rank,
                    group_rank,
                    group_size,
                    done,
                    len(block_list),
                    packed_buffer_mib,
                    elapsed,
                    packed_buffer_mib / elapsed if elapsed > 0 else 0.0,
                )
            else:
                logger.info(
                    "DLO ring setup progress: component=%s global_rank=%d transport_rank=%d/%d "
                    "blocks=%d/%d source=rank-local-mmap elapsed=%.1fs",
                    component,
                    global_rank,
                    group_rank,
                    group_size,
                    done,
                    len(block_list),
                    elapsed,
                )

        if restore_status_scratch is not None:
            restore_status_scratch.local_has_mmap = any(h.allgather_mmap for h in hooks)

        logger.info(
            "DLO ring hooks installed: component=%s global_rank=%d transport_rank=%d/%d blocks=%d elapsed=%.1fs",
            component,
            global_rank,
            group_rank,
            group_size,
            len(block_list),
            time.monotonic() - started,
        )

        # hooks = [last -> first, block0 -> block1, ...]. Alternating slots
        # keep a prefetch from overwriting the current block for any ring size.
        for index, hook in enumerate(hooks):
            hook._prev_hook = hooks[index - 1]
            hook.current_slot = index % 2
        hooks[1]._is_group_first = True
        return hooks

    def _try_layerwise_offload_encoder(self, component: ResolvedComponent) -> bool:
        """Apply DLO hooks to a text encoder's resolved block stacks.

        Rank-local transfer is always safe because it preserves the tensors
        produced by the model loader. Multi-rank AllGather is enabled only
        when the model declares that those tensors are replicated across the
        selected DLO group; the resolver rejects every other layout before
        this method installs anything.
        """
        block_groups = [stack.blocks for stack in component.stacks]
        if not block_groups:
            return False

        module = component.module
        encoder_hooks: list[DistributedLayerwiseOffloadHook] = []
        for blocks in block_groups:
            encoder_hooks.extend(
                self._install_hook_group(
                    blocks,
                    TEXT_ENCODER_COMPONENT,
                    use_dit_mmap=self._component_mmap_eligible(component, TEXT_ENCODER_COMPONENT),
                )
            )
        # Track the module before placement, which may fail, so outer rollback
        # also removes its partially-installed block hooks and marker state.
        self._encoder_modules.append(module)
        if not component.on_demand:
            move_non_block_state_to_device(
                module,
                block_groups,
                self.device,
                tensor_inventory=self._tensor_inventory,
            )
        set_encoder_layerwise_state(
            module,
            encoder_hooks,
            block_groups,
        )
        logger.info(
            "Enabled %s DLO transfer for text encoder %s (%d blocks across %d stacks, group_size=%d)",
            self.config.transfer_for(TEXT_ENCODER_COMPONENT).value,
            component.path,
            sum(len(blocks) for blocks in block_groups),
            len(block_groups),
            self._component_transport(TEXT_ENCODER_COMPONENT)[1],
        )
        return True

    def _offload_nested_submodule(self, component: ResolvedComponent) -> None:
        """Stream one resolved DiT submodule through its own hook ring."""
        stack = component.stacks[0]
        logger.info(
            "Distributed layerwise offload for submodule '%s.%s' (%d blocks, %.0f MB total, group_size=%d)",
            component.path,
            stack.attrs[0],
            len(stack.blocks),
            sum(p.nelement() * p.element_size() for p in component.module.parameters()) / 1048576,
            self._component_transport(DIT_COMPONENT)[1],
        )
        # Keep the submodule's own non-block state resident by block identity,
        # so an attribute aliasing a streamed block is not placed with it.
        move_non_block_state_to_device(
            component.module,
            (stack.blocks,),
            self.device,
            tensor_inventory=self._tensor_inventory,
        )
        self._install_hook_group(
            stack.blocks,
            DIT_COMPONENT,
            use_dit_mmap=self._component_mmap_eligible(component, DIT_COMPONENT),
            use_allgather_mmap=self._component_allgather_mmap_eligible(component),
        )

    def _prepare_dit_non_block_modules(
        self,
        component: ResolvedComponent,
        stack: BlockStack,
    ) -> None:
        """Place or hook the DiT parts that are outside its repeated blocks.

        This must run even when every repeated block is resident.  Otherwise
        an all-resident stage skips placement for modules such as H3's token
        refiner and enters the forward pass with CPU or meta tensors.
        """
        dit_module = component.module
        nested = {child.path.rsplit(".", 1)[-1]: child for child in component.children}
        block_ids = {id(block) for block in stack.blocks}
        for name, module in dit_module.named_children():
            if name in stack.attrs:
                logger.debug("Skipped blocks module %s", name)
                continue

            child = nested.get(name)
            if child is not None:
                if not child.selected:
                    logger.info("Submodule '%s' is already a DiT module, skipping layerwise offload", name)
                elif child.stacks:
                    self._offload_nested_submodule(child)
                else:
                    prepare_component(
                        child.module,
                        child.path,
                        device=self.device,
                        stage_on_demand=True,
                        blockwise=False,
                        staged_components=self._staged_components,
                    )
                continue

            if self._tensor_inventory.contains_independent(module):
                move_non_block_state_to_device(module, (stack.blocks,), self.device, self._tensor_inventory)
                continue

            try:
                # Place only this child's non-block tensors. A wrapper can
                # share the streamed layers through another attribute; moving
                # it wholesale would materialize the entire DiT on device.
                if any(id(child) in block_ids for child in module.modules()):
                    move_non_block_state_to_device(
                        module,
                        (stack.blocks,),
                        self.device,
                        tensor_inventory=self._tensor_inventory,
                    )
                else:
                    module.to(self.device)
            except (NotImplementedError, RuntimeError):
                # Non-persistent buffers such as RoPE frequencies do not
                # exist in the checkpoint and must be reconstructed.
                has_meta_buffer = any(getattr(buffer, "is_meta", False) for buffer in module.buffers(recurse=True))
                if not has_meta_buffer:
                    raise
                saved_params = {
                    param_name: param.data.clone()
                    for param_name, param in module.named_parameters()
                    if not getattr(param, "is_meta", False)
                }
                module.to_empty(device=self.device)
                for submodule in module.modules():
                    if hasattr(submodule, "reset_parameters"):
                        submodule.reset_parameters()
                for param_name, param in module.named_parameters():
                    if param_name in saved_params:
                        param.data.copy_(saved_params[param_name])
                module.to(self.device)

        for param in dit_module._parameters.values():
            if param is not None and not getattr(param, "is_meta", False):
                param.data = param.data.to(self.device, non_blocking=True)
        for buffer in dit_module._buffers.values():
            if buffer is not None:
                buffer.data = buffer.data.to(self.device, non_blocking=True)

    def enable(self, pipeline: nn.Module) -> None:
        """Enable DLO and make partial startup failures transactional."""
        if self._poisoned_reason is not None:
            raise RuntimeError(self._poisoned_reason)
        if self._cleanup_pending:
            raise RuntimeError("Finish DLO cleanup before re-enabling the backend")

        # A rank-local rollback can reconstruct ordinary tensors from its host
        # masters. A multi-rank AllGather rollback is unsafe: another rank may
        # never enter the matching restoration collective after startup fails.
        restore_allgather_weights = not self._has_multirank_allgather()
        try:
            self._enable(pipeline)
        except BaseException:
            restore_host_weights = not (
                self._using_rank_local_mmap
                or (self._resident_layer_group is not None and self._resident_layer_group.rank_local_mmap)
                or any(hook.rank_local_mmap for group in self._all_hook_groups for hook in group)
            )
            try:
                self._disable(
                    restore_allgather_weights=restore_allgather_weights,
                    restore_host_weights=restore_host_weights,
                )
            except BaseException:
                logger.exception("DistributedLayerwiseOffloadBackend cleanup failed while handling an enable failure")
            raise

    def _enable(self, pipeline: nn.Module) -> None:
        if self.enabled:
            logger.warning("DistributedLayerwiseOffloadBackend already enabled")
            return

        if self.config.pin_cpu_memory and current_omni_platform.is_cuda():
            _configure_pinned_host_allocator()

        # Initialize DP group (if not already done by early init)
        if self.dp_group is None and self._has_multirank_allgather():
            self._init_dp_group()

        # One resolver call validates the whole topology; an explicit selection
        # has already failed by the time any of the checks below run.
        resolved = resolve_offload_plan(pipeline, self.config)
        if self.host_weight_plan is not None and resolved.tensor_inventory.contains_independent(pipeline):
            raise ValueError("Independent CPU roots cannot use loader-owned host plans")
        self._tensor_inventory = resolved.tensor_inventory
        self._pack_rank_local_bf16 = resolved.pack_rank_local_bf16
        if self._pack_rank_local_bf16:
            from vllm.triton_utils import HAS_TRITON

            if not current_omni_platform.is_cuda() or not HAS_TRITON or self.host_weight_plan is not None:
                raise ValueError("Packed BF16 offload requires CUDA with Triton and ordinary-loader host weights")
        if not resolved.dits and self.config.offloads(DIT_COMPONENT):
            if self.host_weight_plan is not None:
                raise RuntimeError(
                    "DLO received a loader-owned host-weight plan, but no DiT modules were discovered to consume it"
                )
            logger.warning("No DiT/transformer modules found for selected DiT offload")

        global_rank = self._global_worker_rank()
        logger.info("DLO setup phase start: preparing weight sources global_rank=%d", global_rank)
        source_started = time.monotonic()
        # Storage selection belongs to the loader.  DLO consumes the exact
        # prevalidated plan that caused the loader to skip materialization;
        # without a plan, all weights must already come from the ordinary
        # loader.  The transfer protocol is selected independently below.
        host_weight_plan = self.host_weight_plan
        self._using_mmap = host_weight_plan is not None
        # A one-rank AllGather transport is rank-local in practice. Preserve
        # the mmap source as the host master instead of eagerly closing it.
        self._using_rank_local_mmap = self._using_mmap and self._component_transport(DIT_COMPONENT)[1] <= 1
        if host_weight_plan is not None:
            if host_weight_plan.backing_kind == "host_weight_runtime":
                carrier = host_weight_plan.lease_carrier
                if carrier is None:
                    raise RuntimeError("DLO received a Host Weight Runtime plan without a lease carrier")
                self._host_weight_lease = carrier.take()
                if self._host_weight_lease.closed:
                    raise RuntimeError("DLO received a closed Host Weight Runtime lease")
                # The final-layout restorer has already rebound the model to
                # immutable host tensors.  Treat those tensors as mmap-like
                # sources; transport setup below selects registered direct
                # H2D or the bounded two-slot staging fallback.
                self._using_rank_local_mmap = True
                logger.info(
                    "DLO consuming final-layout Host Weight Runtime lease %s",
                    self._host_weight_lease.provenance.resolution_id,
                )
            elif host_weight_plan.backing_kind == "checkpoint_mmap":
                self._reject_fused_bindings_on_collective_transport(resolved.dits, DIT_COMPONENT, host_weight_plan)
                self._reject_fused_bindings_on_collective_transport(
                    resolved.encoders, TEXT_ENCODER_COMPONENT, host_weight_plan
                )
                planned_dits = self._planned_dits(resolved.dits, host_weight_plan)
                planned_encoders = tuple(
                    component
                    for component in resolved.encoders
                    if self._component_mmap_eligible(component, TEXT_ENCODER_COMPONENT)
                )
                if planned_dits or planned_encoders:
                    self._load_weights_via_mmap(
                        pipeline,
                        planned_dits + planned_encoders,
                        host_weight_plan,
                    )
                pinned_dits = [component.path for component in resolved.dits if component not in planned_dits]
                if pinned_dits:
                    logger.info(
                        "Leaving %s on the ordinary loader; the checkpoint-mmap plan does not own their sources",
                        pinned_dits,
                    )
            else:
                raise ValueError(f"Unsupported DLO host-weight backing: {host_weight_plan.backing_kind}")
            if self._using_rank_local_mmap:
                logger.info(
                    "DLO rank-local host storage enabled: source pages are "
                    "node-shared; transfer setup will select registered direct H2D or bounded host staging"
                )
        else:
            remaining_meta = [
                name
                for component in resolved.dits
                for name, tensor in chain(
                    component.module.named_parameters(),
                    component.module.named_buffers(),
                )
                if getattr(tensor, "is_meta", False)
            ]
            if remaining_meta:
                raise RuntimeError(
                    f"DLO received meta tensors without a loader-owned host-weight plan (first 5: {remaining_meta[:5]})"
                )
            logger.info("DLO is using host tensors materialized by the ordinary loader")

        logger.info(
            "DLO setup phase done: weight sources prepared in %.1fs global_rank=%d",
            time.monotonic() - source_started,
            global_rank,
        )

        # Apply each selected encoder transfer while keeping explicit VAEs and
        # unselected components resident.
        logger.info("DLO setup phase start: preparing pipeline components global_rank=%d", global_rank)
        phase_started = time.monotonic()
        prepare_pipeline_components(
            resolved,
            device=self.device,
            staged_components=self._staged_components,
            enable_encoder_blocks=self._try_layerwise_offload_encoder,
        )
        logger.info(
            "DLO setup phase done: pipeline components prepared in %.1fs global_rank=%d",
            time.monotonic() - phase_started,
            global_rank,
        )

        selected_dits = any(component.selected for component in resolved.dits)
        if selected_dits:
            logger.info(
                "Applying distributed layer-wise offloading on %s",
                [component.path for component in resolved.dits],
            )
            logger.info("DLO setup phase start: configuring DiT block placement global_rank=%d", global_rank)

        # Apply hooks for each DiT module
        dit_started = time.monotonic()
        resident_eligibility: set[bool] = set()
        dit_hooks: list[DistributedLayerwiseOffloadHook] = []
        for component, stack in iter_streamable_dits(resolved, self.device):
            streaming = list(stack.streaming)
            if resident := stack.resident:
                self._resident_blocks.extend(resident)
                resident_eligibility.add(self._component_mmap_eligible(component, DIT_COMPONENT))
                logger.info(
                    "Keeping %d blocks resident on %s; streaming %d blocks (%s)",
                    len(resident),
                    component.path,
                    len(streaming),
                    stack.streamed_indices or "tail",
                )

            self._prepare_dit_non_block_modules(component, stack)

            if not streaming:
                logger.info("All blocks for %s are resident; no streaming hooks required", component.path)
                continue

            hooks = self._install_hook_group(
                streaming,
                DIT_COMPONENT,
                use_dit_mmap=self._component_mmap_eligible(component, DIT_COMPONENT),
                use_allgather_mmap=self._component_allgather_mmap_eligible(component),
            )
            if stack.streamed_indices is not None and current_omni_platform.is_cuda():
                for hook in hooks:
                    hook._wait_on_consumer = True
            dit_hooks.extend(hooks)
        if selected_dits:
            logger.info(
                "DLO setup phase done: DiT block placement configured in %.1fs global_rank=%d",
                time.monotonic() - dit_started,
                global_rank,
            )

        logger.info("DLO setup phase start: finalizing offload resources global_rank=%d", global_rank)
        finalization_started = time.monotonic()
        if self._resident_blocks:
            if len(resident_eligibility) > 1:
                # Residents with different host backings cannot share one
                # pinned group: the group keeps either checkpoint views or
                # pinned masters, not both. Fail closed instead of letting the
                # resident head and the streamed tail of one DiT diverge.
                raise RuntimeError(
                    "DLO resident layers come from components with different host backings; "
                    "a single PinnedResidentLayerGroup cannot serve both. Use one backing "
                    "declaration for the resident components or keep them streamed."
                )
            self._resident_layer_group = PinnedResidentLayerGroup(
                self._resident_blocks,
                self.device,
                self.copy_stream,
                self.config.pin_cpu_memory,
                rank_local_mmap=next(iter(resident_eligibility))
                if resident_eligibility
                else self._using_rank_local_mmap,
                defer_staging=bool(self._all_hook_groups),
                tensor_transforms=self._mmap_transforms_by_tensor_id,
                tensor_inventory=self._tensor_inventory,
                retain_device_storage=resolved.retain_resident_storage,
                fused_sources=self._mmap_fused_by_tensor_id,
            )
        self._guard_dit_weights = resolved.retain_resident_storage or bool(resolved.mmap_cache_bytes)
        if self._resident_blocks or self._guard_dit_weights:
            pipeline._dlo_residency_controller = self
            self._residency_pipeline_ref = weakref.ref(pipeline)

        all_hooks = [hook for group in self._all_hook_groups for hook in group]
        self._configure_hwr_transfer(all_hooks)

        if not self._all_hook_groups:
            self.enabled = bool(self._resident_blocks or self._encoder_modules or self._staged_components)
            if self._using_mmap and not self.enabled:
                self._release_mmap_handles()
            logger.info(
                "DLO setup phase done: offload resources finalized in %.1fs "
                "(global_rank=%d, enabled=%s, no streaming groups)",
                time.monotonic() - finalization_started,
                global_rank,
                self.enabled,
            )
            return

        # Unified allocation: 2 shared output buffers + 2 shared shard buffers
        # sized to the max block across ALL module groups (gen_layers +
        # language_model).  Groups execute sequentially, so 2 buffers suffice.
        unified_buffers = self._allocate_shared_buffers(all_hooks)
        packed_hooks = [
            (hook, payload.numel()) for hook in all_hooks if (payload := getattr(hook, "packed_bf16", None)) is not None
        ]
        if packed_hooks:
            scratch_size = max(size for _, size in packed_hooks)
            scratch = torch.empty(scratch_size, dtype=torch.uint8, device=self.device)
            for hook, _ in packed_hooks:
                hook.packed_bf16_scratch = scratch
            original_bytes = sum(2 * hook._ag_output_sizes[torch.bfloat16] for hook, _ in packed_hooks)
            logger.info(
                "Packed rank-local BF16 weights for %d hooks from %.2f to %.2f GiB",
                len(packed_hooks),
                original_bytes / 1024**3,
                sum(size for _, size in packed_hooks) / 1024**3,
            )
        allgather_hooks = [hook for hook in all_hooks if hook.dp_size > 1]
        self._using_allgather_mmap = any(hook.allgather_mmap for hook in all_hooks)
        mmap_hooks = [hook for hook in all_hooks if hook.rank_local_mmap or hook.allgather_mmap]
        unified_shard_buffers = self._allocate_shared_shard_buffers(allgather_hooks) if allgather_hooks else None
        unified_cpu_staging = None
        cpu_staging_events = None
        staging_hooks = [hook for hook in mmap_hooks if hook.allgather_mmap or not self._using_registered_mmap]
        staging_resident = (
            self._resident_layer_group
            if self._resident_layer_group is not None
            and self._resident_layer_group.rank_local_mmap
            and not self._using_registered_mmap
            else None
        )
        if staging_hooks or staging_resident is not None:
            unified_cpu_staging = self._allocate_shared_cpu_staging_buffers(
                staging_hooks,
                staging_resident,
            )
            cpu_staging_events = [None, None]
            if staging_resident is not None:
                # Resident and streamed layers execute in the same stage and
                # reuse the same host slots. Events serialize slot reuse.
                staging_resident._cpu_staging_buffers = [
                    buffers for buffers in unified_cpu_staging if buffers is not None
                ]
                staging_resident._cpu_staging_events = cpu_staging_events

        if resolved.mmap_cache_bytes:
            self._cache_streamed_dit(dit_hooks, resolved.mmap_cache_bytes)

        # Shared slot-group tracker: _shared_slot_group[slot] = group_id
        # that last wrote to that slot.  Group-first hooks use this to
        # skip sync-prefetch when the slot still contains their own data.
        shared_slot_group = [-1, -1]
        shared_slot_owner = [-1, -1]

        for group_idx, group in enumerate(self._all_hook_groups):
            for hook in group:
                hook.gpu_buffers = unified_buffers
                hook._owns_buffers = False
                if unified_shard_buffers is not None and hook.dp_size > 1:
                    hook.gpu_shard_buffers = unified_shard_buffers
                if (
                    (hook.rank_local_mmap or hook.allgather_mmap)
                    and unified_cpu_staging is not None
                    and cpu_staging_events is not None
                ):
                    hook.cpu_staging_buffers = unified_cpu_staging
                    hook.cpu_staging_events = cpu_staging_events
                hook._group_id = group_idx
                hook._shared_slot_group = shared_slot_group
                hook._shared_slot_owner = shared_slot_owner

        # Defer every group's first prefetch until its first forward. DP ranks
        # may intentionally own different rank-local groups (for example only
        # rank 0 owns the text encoder) while sharing DiT AllGather groups.
        # Entering a collective for each rank's locally first group here would
        # give the ranks different collective orders and deadlock startup. The
        # group-first hook treats the initially unowned slot as contaminated
        # and performs the required synchronous prefetch on first use.

        total_blocks = sum(len(b) for b in self._blocks)
        transfer_summary = ", ".join(
            f"{component}: {self.config.transfer_for(component).value}"
            for component in sorted(self.config.components or {DIT_COMPONENT})
        )

        self.enabled = True

        if self._using_mmap and not self._using_rank_local_mmap:
            # AllGather mode copied each rank's persistent shard, so the source
            # mappings are no longer needed. Rank-local mode retains them as
            # the node-shared host master until disable().
            self._release_mmap_handles()

        self._cleanup_after_loading()
        logger.info(
            "Distributed layer-wise offloading enabled on %d blocks across %d group(s), "
            "transfers={%s}, unified shared_buffers=2, finalization=%.1fs, global_rank=%d",
            total_blocks,
            len(self._all_hook_groups),
            transfer_summary,
            time.monotonic() - finalization_started,
            global_rank,
        )

    def _release_mmap_handles(self) -> None:
        """Release source handles and the transport-owned HWR lease."""
        if self._host_registration is not None:
            raise HostRegistrationCleanupError("cannot close HWR mappings while host registration is still active")
        self._mmap_transforms_by_tensor_id.clear()
        self._mmap_fused_by_tensor_id.clear()
        if hasattr(self, "_mmap_file_cache"):
            self._mmap_file_cache.clear()
            del self._mmap_file_cache
            logger.info("Released safetensors mmap file handles")
        lease = self._host_weight_lease
        self._host_weight_lease = None
        if lease is not None and not lease.closed:
            lease.close()
            logger.info("Released Host Weight Runtime lease %s", lease.provenance.resolution_id)
        if self.host_weight_plan is not None and self.host_weight_plan.lease_carrier is not None:
            self.host_weight_plan.lease_carrier.close()

    def _cleanup_after_loading(self) -> None:
        """Synchronize and release freed device/CPU memory after sharding."""
        current_omni_platform.synchronize()
        current_omni_platform.empty_cache()
        import ctypes as _ctypes
        import gc as _gc

        _gc.collect()
        try:
            _ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def _disable(
        self,
        *,
        restore_allgather_weights: bool,
        restore_host_weights: bool = True,
    ) -> None:
        """Tear down hooks, staging state, and plan resources.

        ``restore_allgather_weights`` and ``restore_host_weights`` select
        whether collectivized and rank-local blocks are restored to their host
        masters. Cleanup drops the host-weight plan and its fused sources, so
        a skipped restoration is unrecoverable and poisons the backend; a
        poisoned backend forces both flags off so a cleanup retry cannot
        re-materialize mmap blocks in host memory.
        """
        if self._poisoned_reason is not None:
            restore_allgather_weights = False
            restore_host_weights = False
        has_open_lease = self._host_weight_lease is not None and not self._host_weight_lease.closed
        has_registration = self._host_registration is not None
        has_carrier = (
            self.host_weight_plan is not None
            and self.host_weight_plan.lease_carrier is not None
            and not self.host_weight_plan.lease_carrier.closed
        )
        has_partial_hooks = bool(
            self._blocks
            or self._all_hook_groups
            or self._encoder_modules
            or self._staged_components
            or self._resident_layer_group is not None
            or self._residency_pipeline_ref is not None
        )
        if (
            not self.enabled
            and not hasattr(self, "_mmap_file_cache")
            and not has_open_lease
            and not has_registration
            and not has_carrier
            and not has_partial_hooks
        ):
            return

        if self._guard_dit_weights:
            self._cleanup_pending = True
        else:
            self._clear_residency_controller()

        # A hook can leave the circular tail prefetch queued after the final
        # forward. Drain every transport before releasing hook-owned host or
        # device buffers, including the ordinary rank-local path.
        sync_error = run_cleanup_steps([("synchronizing pending DLO transfers", current_omni_platform.synchronize)])

        unique_hooks: list[DistributedLayerwiseOffloadHook] = []
        seen_blocks: set[int] = set()
        for hook in chain.from_iterable(self._all_hook_groups):
            block_id = id(hook.next_block)
            if block_id not in seen_blocks:
                seen_blocks.add(block_id)
                unique_hooks.append(hook)

        allgather_hooks = [hook for hook in unique_hooks if hook.dp_size > 1]
        rank_local_hooks = [hook for hook in unique_hooks if hook.dp_size <= 1]
        skipped_allgather = bool(allgather_hooks) and not restore_allgather_weights
        orphaned_allgather_sources = (
            not restore_allgather_weights and self._using_mmap and not self._using_rank_local_mmap
        )
        if self._poisoned_reason is None and (skipped_allgather or orphaned_allgather_sources):
            # Startup rollback cannot safely enter a collective that a failed
            # peer may never reach, and shutdown has no later user. Those blocks
            # cannot be reconstructed, so make accidental reuse explicit
            # instead of accepting zero weights.
            self._poisoned_reason = (
                "Distributed layerwise offload skipped AllGather weight restoration; "
                "recreate the backend and reload the pipeline before retrying"
            )
        elif (
            self._poisoned_reason is None
            and not restore_host_weights
            and (rank_local_hooks or self._resident_layer_group is not None or self._using_rank_local_mmap)
        ):
            # Shutdown has no later user either. Restoring a rank-local mmap
            # block re-materializes its runtime weights, fused ones included,
            # in host memory. Leave the placeholders and poison the backend.
            self._poisoned_reason = (
                "Distributed layerwise offload skipped rank-local weight restoration; "
                "recreate the backend and reload the pipeline before retrying"
            )

        if self._cleanup_pending and sync_error is not None:
            raise sync_error

        collective_error: BaseException | None = None
        writeback_error: BaseException | None = None
        if restore_allgather_weights:
            # Run collective-bearing restores before any rank-local operation:
            # a local failure must never keep this rank out of a later AllGather.
            for hook in allgather_hooks:
                try:
                    hook.restore_next_block_to_cpu()
                except (RuntimeError, MemoryError, OSError, ValueError, KeyError) as exc:
                    if getattr(hook, "_last_restore_completed_collectives", False) is True:
                        logger.exception("Cleanup failed while writing restored AllGather block to CPU")
                        if writeback_error is None:
                            writeback_error = exc
                    else:
                        logger.exception("Cleanup failed while restoring an AllGather block")
                        collective_error = exc
                        break
            if collective_error is None:
                sync_hook = next(
                    (
                        hook
                        for hook in allgather_hooks
                        if getattr(hook, "_sync_restore_staging", False) is True and hook.dp_group is not None
                    ),
                    None,
                )
                if sync_hook is not None:
                    try:
                        if sync_hook._exchange_restore_status(writeback_error is not None):
                            collective_error = (
                                writeback_error
                                if writeback_error is not None
                                else RuntimeError("Peer rank failed while writing restored AllGather block to CPU")
                            )
                    except (RuntimeError, MemoryError, OSError, ValueError, KeyError) as exc:
                        logger.exception("Cleanup failed while synchronizing AllGather CPU writeback status")
                        collective_error = writeback_error or exc
            if collective_error is None and writeback_error is not None:
                collective_error = writeback_error
        rank_local_error = None
        if restore_host_weights:
            rank_local_error = run_cleanup_steps(
                ("restoring a rank-local block", hook.restore_next_block_to_cpu) for hook in rank_local_hooks
            )
        elif sync_error is None and self._guard_dit_weights:
            rank_local_error = run_cleanup_steps(
                ("unbinding prefetched DLO weights", hook.offload_layer) for hook in rank_local_hooks
            )
        removal_error = None
        encoder_error = None
        if collective_error is None:
            removal_error = run_cleanup_steps(
                (
                    "removing a distributed block hook",
                    partial(remove_distributed_block_hook, block),
                )
                for blocks in self._blocks
                for block in blocks
            )
            encoder_error = run_cleanup_steps(
                (
                    "clearing distributed encoder state",
                    partial(clear_encoder_layerwise_state, module),
                )
                for module in self._encoder_modules
            )

        resident_error = None
        if restore_host_weights and self._resident_layer_group is not None:
            # Resident layers are always rank-local (the public parser rejects
            # resident DiT layers combined with AllGather).
            resident_error = run_cleanup_steps(
                [("restoring resident DLO blocks", self._resident_layer_group.restore_to_cpu)]
            )
        elif sync_error is None and self._resident_layer_group is not None and self.retains_resident_storage:
            resident_error = run_cleanup_steps(
                [("releasing retained DLO blocks", self._resident_layer_group.discard_retained_storage)]
            )

        lifecycle_error = next(
            (
                error
                for error in (
                    sync_error,
                    collective_error,
                    rank_local_error,
                    removal_error,
                    encoder_error,
                    resident_error,
                )
                if error is not None
            ),
            None,
        )

        # Unregistration is independent once streams have drained, but the
        # lease/file mappings must stay alive if restoration or hook removal
        # needs a retry.
        registration_error = None
        if sync_error is None:
            registration_error = run_cleanup_steps(
                [("releasing registered HWR mappings", self._release_registered_mmap)]
            )
        cleanup_error = lifecycle_error or registration_error
        if cleanup_error is not None:
            raise cleanup_error

        for hook in chain.from_iterable(self._all_hook_groups):
            hook._release_retained_sources()

        release_error = run_cleanup_steps([("releasing DLO mmap handles", self._release_mmap_handles)])

        if release_error is not None and self._cleanup_pending:
            raise release_error
        if release_error is None:
            for hook in chain.from_iterable(self._all_hook_groups):
                hook._prev_hook = None
            if self._cleanup_pending:
                self._clear_residency_controller()
                self._guard_dit_weights = False
                self._cleanup_pending = False
        for hook in rank_local_hooks:
            if hook.rank_local_mmap:
                hook.cpu_shards.clear()
        self._blocks.clear()
        self._all_hook_groups.clear()
        self._tensor_inventory = OffloadTensorInventory()
        self._resident_blocks.clear()
        self._resident_layer_group = None
        self._encoder_modules.clear()
        self._staged_components.clear()
        # Loader plans are single-use (HWR carriers in particular). A clean
        # disable can rebuild from restored CPU tensors; a poisoned backend is
        # guarded above and must be recreated.
        self.host_weight_plan = None
        self._pack_rank_local_bf16 = False
        self._using_mmap = False
        self._using_rank_local_mmap = False
        self._using_allgather_mmap = False
        self._using_registered_mmap = False
        self.enabled = False
        logger.info("Distributed layer-wise offloading disabled")
        if release_error is not None:
            raise release_error

    def disable(self) -> None:
        self._disable(restore_allgather_weights=True)

    def shutdown(self) -> None:
        # Restoring AllGather blocks rebuilds the full DiT in every rank's host
        # memory, and restoring a rank-local mmap block re-materializes its
        # runtime weights. Either can outlast the executor's shutdown grace
        # period, and shutdown has no later user for either.
        self._disable(restore_allgather_weights=False, restore_host_weights=False)

    @staticmethod
    def _allocate_shared_buffers(
        hooks: list[DistributedLayerwiseOffloadHook],
    ) -> list[dict[torch.dtype, torch.Tensor] | None]:
        """Allocate exactly 2 shared device buffers sized to the largest block.

        All hooks share these 2 buffers. At any time, slot 0 holds the current
        layer's weights and slot 1 holds the next layer's weights (or vice
        versa). This ensures only 2 layers' worth of weights reside on device,
        regardless of the total number of blocks.
        """
        max_sizes: dict[torch.dtype, int] = {}
        for hook in hooks:
            dp = hook.dp_size
            for dtype, metas in hook.metadata.items():
                total = sum(m["numel"] for m in metas)
                # AllGather output = dp * ceil(total/dp) (padded for equal shards)
                if dp > 1:
                    if hook.manifest is not None:
                        dtype_manifest = next(
                            (dm for dm in hook.manifest.dtypes if dm.dtype == dtype),
                            None,
                        )
                        total = (
                            dtype_manifest.padded_numel if dtype_manifest is not None else ((total + dp - 1) // dp) * dp
                        )
                    else:
                        total = ((total + dp - 1) // dp) * dp
                if dtype not in max_sizes or total > max_sizes[dtype]:
                    max_sizes[dtype] = total

        device = hooks[0].device
        shared_buffers: list[dict[torch.dtype, torch.Tensor] | None] = [None, None]
        for slot in range(2):
            gpu_weights: dict[torch.dtype, torch.Tensor] = {}
            for dtype, total_numel in max_sizes.items():
                gpu_weights[dtype] = torch.empty(total_numel, dtype=dtype, device=device)
            shared_buffers[slot] = gpu_weights

        logger.info(
            "Allocated 2 shared device buffers (max block size: %s)",
            {str(k): f"{v * _dtype_size(k) / 1024 / 1024:.1f}MB" for k, v in max_sizes.items()},
        )
        return shared_buffers

    @staticmethod
    def _allocate_shared_cpu_staging_buffers(
        hooks: list[DistributedLayerwiseOffloadHook],
        resident_group: PinnedResidentLayerGroup | None = None,
    ) -> list[dict[torch.dtype, torch.Tensor] | None]:
        """Allocate two bounded host slots for rank-local mmap -> device copies."""
        max_sizes: dict[torch.dtype, int] = {}
        for hook in hooks:
            if hook.allgather_mmap and hook.manifest is not None:
                for dtype_manifest in hook.manifest.dtypes:
                    max_sizes[dtype_manifest.dtype] = max(
                        max_sizes.get(dtype_manifest.dtype, 0),
                        dtype_manifest.local_numel,
                    )
            else:
                for dtype, metas in hook.metadata.items():
                    total = sum(meta["numel"] for meta in metas)
                    max_sizes[dtype] = max(max_sizes.get(dtype, 0), total)
        if resident_group is not None:
            for state in resident_group._states:
                for dtype, metas in state["metadata"].items():
                    total = sum(meta["numel"] for meta in metas)
                    max_sizes[dtype] = max(max_sizes.get(dtype, 0), total)

        pin_memory = hooks[0].pin_memory if hooks else bool(resident_group and resident_group.pin_memory)
        shared_staging: list[dict[torch.dtype, torch.Tensor] | None] = [None, None]
        for slot in range(2):
            buffers: dict[torch.dtype, torch.Tensor] = {}
            for dtype, total_numel in max_sizes.items():
                buffer = torch.empty(
                    total_numel,
                    dtype=dtype,
                    device="cpu",
                    pin_memory=pin_memory,
                )
                buffers[dtype] = buffer
            shared_staging[slot] = buffers

        logger.info(
            "Allocated 2 shared host staging buffers for rank-local mmap (max block size: %s, pinned=%s)",
            {str(k): f"{v * _dtype_size(k) / 1024 / 1024:.1f}MB" for k, v in max_sizes.items()},
            pin_memory,
        )
        return shared_staging

    @staticmethod
    def _allocate_shared_shard_buffers(
        hooks: list[DistributedLayerwiseOffloadHook],
    ) -> list[dict[torch.dtype, torch.Tensor] | None]:
        """Allocate 2 shared shard (AllGather input) buffers sized to the
        largest per-rank shard.

        All hooks share these 2 input buffers — the same device address is
        reused for every layer's AllGather so HCCL can reuse its internal
        communication buffers (preventing rank-dependent HBM imbalance).
        Cost: 2 × max_shard_size (~184 MB) instead of 2 × N_hooks × shard.
        """
        max_shard_sizes: dict[torch.dtype, int] = {}
        for hook in hooks:
            if hook.manifest is not None:
                for dtype_manifest in hook.manifest.dtypes:
                    # Two in-flight chunks per output slot (H2D overlaps AllGather).
                    numel = 2 * max(dtype_manifest.local_chunk_numel, 1)
                    if dtype_manifest.dtype not in max_shard_sizes or numel > max_shard_sizes[dtype_manifest.dtype]:
                        max_shard_sizes[dtype_manifest.dtype] = numel
            else:
                for dtype, shard in hook.cpu_shards.items():
                    numel = shard.numel()
                    if dtype not in max_shard_sizes or numel > max_shard_sizes[dtype]:
                        max_shard_sizes[dtype] = numel

        device = hooks[0].device
        shared_shard_buffers: list[dict[torch.dtype, torch.Tensor] | None] = [None, None]
        for slot in range(2):
            shard_bufs: dict[torch.dtype, torch.Tensor] = {}
            for dtype, numel in max_shard_sizes.items():
                shard_bufs[dtype] = torch.empty(numel, dtype=dtype, device=device)
            shared_shard_buffers[slot] = shard_bufs

        logger.info(
            "Allocated 2 shared shard buffers (max shard size: %s)",
            {str(k): f"{v * _dtype_size(k) / 1024 / 1024:.1f}MB" for k, v in max_shard_sizes.items()},
        )
        return shared_shard_buffers
