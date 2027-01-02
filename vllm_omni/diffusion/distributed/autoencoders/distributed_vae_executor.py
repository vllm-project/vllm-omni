# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.diffusion.distributed.utils import sync_stage_errors
from vllm_omni.diffusion.vae_tile_backend import packed_signature

if TYPE_CHECKING:
    from vllm_omni.diffusion.vae_tile_runner import VaeTileRunner

logger = init_logger(__name__)


@dataclass
class GridSpec:
    """The Grid shape split"""

    split_dims: tuple[int, ...]  # For example: (3,4) for (B, C, T, H, W), (2,3) for (B, C, H, W)
    grid_shape: tuple[int, ...]  # For example: (nh, nw) for (B, C, T, H, W), (nh, nw) for (B, C, H, W)
    tile_spec: dict = field(default_factory=dict)
    output_dtype: torch.dtype | None = None


@dataclass
class TileTask:
    tile_id: int
    grid_coord: tuple[int, ...]  # The coordinate of the tile in GridSpec.grid_shape
    tensor: torch.Tensor | list[torch.Tensor]  # The tile tensor
    workload: int | float = 1


@dataclass
class DistributedOperator:
    split: Callable[[torch.Tensor], tuple[list[TileTask], GridSpec]]
    exec: Callable[[TileTask], torch.Tensor] | None
    merge: Callable[[dict[tuple[int, ...], torch.Tensor], GridSpec], torch.Tensor]
    runner: VaeTileRunner | None = None
    tile_output_slice: tuple[slice, ...] | None = None


def is_image_tile(tensor: torch.Tensor) -> bool:
    return tensor.ndim == 4 or (tensor.ndim == 5 and tensor.shape[2] == 1)


def dispatch_tiles(
    tasks: list[TileTask],
    exec_one: Callable[[TileTask], torch.Tensor] | None,
    runner: VaeTileRunner | None = None,
) -> list[tuple[int, torch.Tensor]]:
    if not tasks:
        return []
    if runner is not None:
        return runner.run(tasks)
    if exec_one is None:
        raise ValueError("Native tiling requires a tile callback")
    return [(task.tile_id, exec_one(task)) for task in tasks]


#: Backends whose tile gather runs as an all-gather (see ``gather_tensors``).
_ALL_GATHER_BACKENDS = ("hccl", "xccl")
#: Backends whose all-gather lands in a persistent per-slot workspace. XCCL
#: keeps a registration for every distinct receive-buffer address and never
#: reclaims it; with ``empty_cache()`` between requests a fresh receive buffer
#: per call lands on a new address each request and device memory grows by the
#: buffer size per request on every rank. The MiniMax-H3 VAE adapter works
#: around the same behaviour (``_install_persistent_tile_gather``).
_PERSISTENT_GATHER_BACKENDS = ("xccl",)


class DistributedVaeExecutor:
    """
    Abstract util class for distributed patch/tile parallel VAE decoding.
    """

    #: dtype of the int control tensors (tile counts, padding shape, tile
    #: metadata, output shape) that cross the group's collectives. int64 is what
    #: every backend here was validated with; a backend whose collectives cannot
    #: carry it (Ascend 310P HCCL accepts INT8/INT16/INT32/FP16/FP32 only)
    #: overrides this from its platform patch, so the shared path keeps the
    #: dtype the other backends run with.
    _control_dtype: torch.dtype = torch.int64

    def __init__(self):
        # Use a dedicated process group spanning the complete worker WORLD.
        world_group = get_world_group()
        self.group = world_group.device_group
        self._error_group = world_group.cpu_group
        # Reporting an OOM must not require another device allocation.
        self._error_status = torch.zeros((), dtype=torch.int32, device="cpu")
        self.world_size = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)
        self.parallel_size = 1
        self.parallel_mode = "tile"
        # Grow-only byte workspaces for the persistent all-gather, one per
        # gather slot ("meta", "tile") because both results are live together.
        self._gather_workspaces: dict[str, torch.Tensor] = {}

    def set_parallel_size(self, parallel_size: int, mode: str = "tile"):
        self.parallel_size = parallel_size
        self.parallel_mode = mode

    def _sync_errors(self, stage: str):
        return sync_stage_errors(f"Distributed VAE {stage}", self._error_group, self._error_status)

    def gather_tensors(self, tensor: torch.Tensor, slot: str = "tile"):
        """Gather tile data to WORLD rank zero with guarded receive allocations.

        ``slot`` names the persistent receive workspace on backends that use
        one; results gathered under different slots may be alive together,
        a later call under the same slot overwrites the earlier result.
        """
        # torch_npu implements gather with hidden non-root allocations and
        # all-gather. Keep those allocations inside our error agreement instead.
        # On XPU, oneCCL's first gather on a group is slow (0.5-2 s for ~200 MB
        # tiles on 4 cards, i.e. the first decode on every server); its first
        # all-gather is ~90 ms. Warm, both take ~15 ms.
        backend = dist.get_backend(self.group)
        if backend in _PERSISTENT_GATHER_BACKENDS:
            return self._gather_into_workspace(tensor, slot)
        use_all_gather = backend in _ALL_GATHER_BACKENDS
        with self._sync_errors("gather allocation"):
            gather_list = (
                [torch.empty_like(tensor) for _ in range(self.world_size)] if self.rank == 0 or use_all_gather else None
            )
        if use_all_gather:
            assert gather_list is not None
            dist.all_gather(gather_list, tensor, group=self.group)
        else:
            dist.gather(tensor, gather_list=gather_list, dst=0, group=self.group)
        return gather_list if self.rank == 0 else None

    def _gather_into_workspace(self, tensor: torch.Tensor, slot: str):
        """All-gather into a stable receive address carved from a workspace.

        The workspace for ``slot`` only grows: a call that fits reuses it, a
        larger one drops it before allocating the replacement, so resident
        memory is one buffer per slot for the largest geometry seen. A single
        ``all_gather_into_tensor`` writes into it directly; the list form of
        ``all_gather`` would stage through a fresh flat buffer inside the
        backend and defeat the stable address.
        """
        tensor = tensor.contiguous()
        need_bytes = self.world_size * tensor.numel() * tensor.element_size()
        with self._sync_errors("gather allocation"):
            workspace = self._gather_workspaces.get(slot)
            if workspace is None or workspace.device != tensor.device or workspace.numel() < need_bytes:
                # Never hold the old and the new block at once.
                self._gather_workspaces.pop(slot, None)
                workspace = None
                workspace = torch.empty(need_bytes, dtype=torch.uint8, device=tensor.device)
                self._gather_workspaces[slot] = workspace
        buffer = workspace[:need_bytes].view(tensor.dtype).view(self.world_size, *tensor.shape)
        dist.all_gather_into_tensor(buffer, tensor, group=self.group)
        return list(buffer.unbind(0)) if self.rank == 0 else None

    def _own_storage(self, result: torch.Tensor) -> torch.Tensor:
        """Copy ``result`` out if it is a view of a gather workspace.

        A merge may return a gathered tile as is (single-tile grids); the next
        decode overwrites the workspace, so the caller must not keep a view.
        """
        workspaces = getattr(self, "_gather_workspaces", None)
        if not workspaces or result.numel() == 0:
            return result
        storage = result.untyped_storage().data_ptr()
        if any(storage == ws.untyped_storage().data_ptr() for ws in workspaces.values()):
            return result.clone()
        return result

    def _publish_tensor(self, tensor: torch.Tensor) -> None:
        """Replicate rank 0's ``tensor`` to every rank of the group."""
        dist.broadcast(tensor, src=0, group=self.group)

    def broadcast_tensor(self, tensor: torch.Tensor):
        self._publish_tensor(tensor)
        return tensor

    def _compute_global_padding_shape(self, local_results, output_ndim: int, device):
        with self._sync_errors("shape preparation"):
            local_tile_max_dims = [0] * output_ndim
            for _, tile_tensor in local_results:
                for dim_idx, dim_size in enumerate(tile_tensor.shape):
                    local_tile_max_dims[dim_idx] = max(local_tile_max_dims[dim_idx], dim_size)
            local_shape_stat = torch.tensor(
                [len(local_results), *local_tile_max_dims], device=device, dtype=self._control_dtype
            )
        dist.all_reduce(
            local_shape_stat,
            op=dist.ReduceOp.MAX,
            group=self.group,
        )
        return local_shape_stat.tolist()

    def _pack_local_tiles(self, local_results, global_padding_shape, grid_spec, device, dtype):
        tile_tensor = torch.zeros(global_padding_shape, device=device, dtype=dtype)
        meta_tensor = torch.full(
            (global_padding_shape[0], len(grid_spec.split_dims) + 1), -1, device=device, dtype=self._control_dtype
        )
        for idx, (tid, t_tensor) in enumerate(local_results):
            meta_tensor[idx, 0] = tid
            for i, dim in enumerate(grid_spec.split_dims):
                meta_tensor[idx, i + 1] = t_tensor.shape[dim]
            slices = tuple(slice(0, s) for s in t_tensor.shape)
            tile_tensor[idx][slices] = t_tensor
        return tile_tensor, meta_tensor

    def _unpack_tiles(self, meta_gather, tile_gather, grid_spec, tid_coord_map):
        coord_tensor_map = {}
        for r in range(self.world_size):
            meta_src = meta_gather[r]
            tiles_src = tile_gather[r]
            for idx in range(meta_src.shape[0]):
                tid = int(meta_src[idx, 0])
                if tid < 0:
                    continue
                slices_list = [slice(None)] * tiles_src[idx].ndim
                for i, dim in enumerate(grid_spec.split_dims):
                    slices_list[dim] = slice(0, int(meta_src[idx, i + 1]))
                coord_tensor_map[tid_coord_map[tid]] = tiles_src[idx][tuple(slices_list)]

        return coord_tensor_map

    def _balance_tasks(self, task_list, num_rank):
        workloads = [0] * num_rank
        assigned: list[list[TileTask]] = [[] for _ in range(num_rank)]

        for task in sorted(task_list, key=lambda t: t.workload, reverse=True):
            r = workloads.index(min(workloads))
            assigned[r].append(task)
            workloads[r] += task.workload

        return assigned

    def local_tasks(self, tasks: list[TileTask]) -> list[TileTask]:
        """Assign the same local work for bounded examples and real requests."""
        size = min(self.parallel_size, self.world_size)
        if self.rank >= size:
            return []
        return self._balance_tasks(tasks, size)[self.rank]

    def execute(self, z: torch.Tensor, operator: DistributedOperator, broadcast_result: bool = True):
        with self._sync_errors("tile decode"):
            tiletask_list, grid_spec = operator.split(z)
            tid_coord_map = {task.tile_id: task.grid_coord for task in tiletask_list}
            local_tasks = self.local_tasks(tiletask_list)
            local_results = dispatch_tiles(local_tasks, operator.exec, getattr(operator, "runner", None))
            output_slice = getattr(operator, "tile_output_slice", None)
            if output_slice is not None:
                local_results = [(tid, value[output_slice]) for tid, value in local_results]

        # 3. compute shape per rank
        global_padding_shape = self._compute_global_padding_shape(local_results, z.ndim, z.device)

        # 5. prepare tile tensors
        output_dtype = grid_spec.output_dtype if grid_spec.output_dtype is not None else z.dtype
        with self._sync_errors("tile packing"):
            local_tile_tensor, local_meta_tensor = self._pack_local_tiles(
                local_results, global_padding_shape, grid_spec, z.device, output_dtype
            )
        # Packing copies each decoded tile into independent storage.
        del local_results
        if getattr(self, "release_cache_before_gather", False) and z.is_cuda:
            # Decode activations are free by now; release their allocator cache
            # so NCCL gather has headroom on tight-memory resident pipelines.
            torch.accelerator.empty_cache()

        # 6. gather tiles & meta
        meta_gather = self.gather_tensors(local_meta_tensor, slot="meta")
        tile_gather = self.gather_tensors(local_tile_tensor, slot="tile")
        # The synchronous collective owns separate receive buffers for merging.
        del local_tile_tensor

        with self._sync_errors("tile merge"):
            if self.rank != 0:
                result = torch.empty(0, device=z.device)  # Dummy return for non-zero ranks
            else:
                # 7. reconstruct full tensor (rank 0)
                coord_tensor_map = self._unpack_tiles(meta_gather, tile_gather, grid_spec, tid_coord_map)
                result = self._own_storage(operator.merge(coord_tensor_map, grid_spec))

        if broadcast_result:
            result = self._sync_final_result(result, z.ndim, z.device, output_dtype)
        return result

    def _sync_final_result(self, rank0_result, output_ndim, output_device, output_dtype):
        with self._sync_errors("output shape preparation"):
            shape_tensor = torch.empty((output_ndim,), device=output_device, dtype=self._control_dtype)
            if self.rank == 0:
                shape_tensor.copy_(
                    torch.tensor(tuple(rank0_result.shape), device=output_device, dtype=self._control_dtype)
                )
        self._publish_tensor(shape_tensor)

        with self._sync_errors("output allocation"):
            if self.rank != 0:
                sync_result = torch.empty(tuple(shape_tensor.tolist()), device=output_device, dtype=output_dtype)
            else:
                sync_result = rank0_result
        self._publish_tensor(sync_result)
        return sync_result


ImageForward = Callable[[torch.Tensor], torch.Tensor]


class DistributedVaeMixin:
    supports_tile_batch_decode = False
    supports_tile_batch_encode = False
    tile_input_ndim = 5
    vae_tile_runner: VaeTileRunner | None = None
    vae_tile_encode_runner: VaeTileRunner | None = None

    def tile_input_dtype(self, direction, config, autocast_dtype):
        return None

    def attach_vae_tile_runner(self, runner: VaeTileRunner) -> None:
        if runner.contract.operation == "encode":
            self.vae_tile_encode_runner = runner
        else:
            self.vae_tile_runner = runner

    def tile_batch_input(self, tensor: torch.Tensor, operation: str) -> torch.Tensor | None:
        return tensor if is_image_tile(tensor) else None

    def execute_tiled_encode(self, x: torch.Tensor, native: ImageForward | None = None) -> torch.Tensor:
        return self._execute_image_tiles(x, "encode", native)

    def execute_tiled_decode(self, z: torch.Tensor, native: ImageForward | None = None) -> torch.Tensor:
        return self._execute_image_tiles(z, "decode", native)

    def _execute_image_tiles(
        self,
        tensor: torch.Tensor,
        operation: Literal["encode", "decode"],
        native: ImageForward | None,
        *,
        tile_output_slice: tuple[slice, ...] | None = None,
    ) -> torch.Tensor:
        encode = operation == "encode"
        runner = self.vae_tile_encode_runner if encode else self.vae_tile_runner
        image = self.tile_batch_input(tensor, operation) if runner else None
        distributed = self.is_distributed_enabled()
        profile = getattr(self, f"_tile_{operation}_profile", None)
        if (
            runner is not None
            and profile is not None
            and (runner.prepared_report is None or image is None or packed_signature(image) != profile)
        ):
            image = None

        def check_native_fallback() -> None:
            if runner is not None:
                runner.check_live()
                runner.last_run = dict(
                    mode="native",
                    fallback_reason="unprepared" if runner.prepared_report is None else "profile_miss",
                    graph_batches=0,
                    eager_batches=0,
                    units=0,
                )

        if image is None and not distributed and native is not None:
            check_native_fallback()
            return native(tensor)

        prefix = "encode_tile" if encode else "tile"

        def split(value: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
            if image is None:
                check_native_fallback()
            return getattr(self, f"{prefix}_split")(value)

        exec_one = getattr(self, f"{prefix}_exec", None)
        if exec_one is None and image is None:
            raise ValueError(f"Native tiling requires {prefix}_exec")
        op = DistributedOperator(
            split=split,
            exec=exec_one,
            merge=getattr(self, f"{prefix}_merge"),
            runner=runner if image is not None else None,
            tile_output_slice=tile_output_slice,
        )
        if image is not None:
            tensor = image
        if distributed:
            return self.distributed_executor.execute(tensor, op, broadcast_result=True)
        tasks, grid = op.split(tensor)
        outputs = dict(dispatch_tiles(tasks, op.exec, op.runner))
        return op.merge({task.grid_coord: outputs[task.tile_id] for task in tasks}, grid)

    def init_distributed(self):
        self.distributed_executor = DistributedVaeExecutor()

    def set_parallel_size(self, parallel_size: int, mode: str = "tile") -> None:
        self.distributed_executor.set_parallel_size(parallel_size, mode=mode)

    def is_distributed_enabled(self) -> bool:
        """Whether to use distributed tile/patch execution, not native tiling.

        Batch decode has its own dispatch; in batch mode, encoding and each
        assigned image chunk keep the native tiling/slicing settings.
        """
        if (
            getattr(self, "distributed_executor", None) is None
            or self.distributed_executor.parallel_size <= 1
            or self.distributed_executor.parallel_mode == "batch"
            or not dist.is_initialized()
        ):
            return False
        # Only "tile" mode splits the tiled path's tiles; spatial_shard_* decodes the full frame.
        if self.distributed_executor.parallel_mode == "tile" and not getattr(self, "use_tiling", False):
            return False
        world_size = dist.get_world_size(group=self.distributed_executor.group)
        pp_size = min(int(self.distributed_executor.parallel_size), int(world_size))
        if pp_size <= 1:
            return False
        if self.distributed_executor.parallel_size > pp_size:
            logger.warning(
                f"vae_patch_parallel_size={self.distributed_executor.parallel_size} "
                f"is greater than WORLD={world_size};"
                f" using WORLD size={world_size}"
            )
        return True
