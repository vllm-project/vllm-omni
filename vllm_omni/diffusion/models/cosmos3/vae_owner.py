# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Spread one request's VAE tasks over the sequence-parallel x CFG-parallel grid.

Each task runs on one owner rank. Encode results are broadcast to every grid
rank; decode results are gathered on grid rank 0, the rank that returns the
request output. Without a usable grid every rank runs every task itself.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import os
import time
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.parallel_state import (
    get_cfg_group,
    get_sp_group,
    model_parallel_is_initialized,
)
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator

logger = init_logger(__name__)

_VAE_TRACE = os.environ.get("COSMOS3_VAE_TRACE") == "1"


def _stream_module(device: torch.device):
    """torch.cuda or torch.npu, whichever owns this device."""
    if device.type == "npu":
        import torch_npu  # noqa: F401  (registers torch.npu)

        return torch.npu
    return torch.cuda


@dataclass(frozen=True)
class VaeTask:
    """One VAE call that produces one tensor.

    ``cost`` only decides placement. ``shape`` and ``dtype`` describe the
    result, so ranks that do not own the task can allocate its buffer.
    ``prepare`` is CPU work run one task ahead on a background thread;
    ``run`` receives its result and runs on the owner's main thread.
    """

    key: str
    cost: float
    shape: tuple[int, ...]
    dtype: torch.dtype
    run: Callable[[Any], torch.Tensor]
    prepare: Callable[[], Any] | None = None


class OwnerScheduler:
    """Run VAE tasks on owner ranks of the SP x CFG grid.

    Grid rank = ``cfg_rank * sp_size + sp_rank``. Only the SP and CFG groups
    communicate, never WORLD, so data- and tensor-parallel replicas stay
    independent. Every rank must pass the same tasks in the same order.
    """

    def __init__(
        self, device: torch.device, sp: GroupCoordinator | None = None, cfg: GroupCoordinator | None = None
    ) -> None:
        self.device = device
        self.sp = sp
        self.cfg = cfg
        self.distributed = sp is not None and cfg is not None
        self.rank = cfg.rank_in_group * sp.world_size + sp.rank_in_group if self.distributed else 0
        self.is_output_rank = self.rank == 0
        self.stream = _stream_module(device).Stream(device=device) if self.distributed else None

    @classmethod
    def create(cls, device: torch.device, vae: Any) -> OwnerScheduler:
        groups = _grid_groups(device, vae)
        if groups is None:
            logger.info_once("Cosmos3 multiview VAE tasks run on every rank.")
            return cls(device)
        sp, cfg = groups
        logger.info_once(
            "Cosmos3 multiview VAE tasks are spread over the SP=%d x CFG=%d grid.", sp.world_size, cfg.world_size
        )
        return cls(device, sp, cfg)

    def run_on_all(self, tasks: Sequence[VaeTask]) -> dict[str, torch.Tensor]:
        """Run every task once and return all results on every rank.

        With fewer than two tasks each rank runs them itself: a broadcast
        would take as long as the task.
        """
        distributed = self.distributed and len(tasks) > 1
        order, owners = _place(tasks, self.sp.world_size, self.cfg.world_size) if distributed else (tasks, None)
        mine = [task for task in order if owners is None or owners[task.key] == self.rank]
        if _VAE_TRACE:
            logger.info(
                "VAE plan rank=%d distributed=%s tasks=%d mine=%d owners=%s",
                self.rank, distributed, len(order), len(mine),
                {t.key: (owners[t.key] if owners else self.rank) for t in order},
            )
        results: dict[str, torch.Tensor] = {}
        failures: list[tuple[str, Exception]] = []
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="cosmos3_vae_prepare") as pool:
            prepared = _prefetched(pool, mine)
            local: dict[str, torch.Tensor] = {}
            # Run every locally-owned task first. The old loop interleaved a
            # broadcast after each task, so a rank that did not own the current
            # task blocked until it finished (e.g. the single LiDAR encode on
            # one rank while the other rank idled). Nothing is exchanged until
            # all local work is done.
            for task in mine:
                run = partial(_run_prepared, task, next(prepared))
                _t0 = time.perf_counter()
                local[task.key] = self._run_owned(task, run, failures) if distributed else _checked(task, run())
                if _VAE_TRACE:
                    logger.info(
                        "VAE task %-14s owner=%d rank=%d %.2f s",
                        task.key,
                        self.rank if owners is None else owners[task.key],
                        self.rank,
                        time.perf_counter() - _t0,
                    )
            if not distributed:
                return local
            # Every rank has finished its local work, so these broadcasts are
            # pure data movement instead of waiting for a remote owner.
            for task in order:
                owner = owners[task.key]
                value = (
                    local[task.key]
                    if owner == self.rank
                    else torch.empty(task.shape, dtype=task.dtype, device=self.device)
                )
                value = value.contiguous()
                self._broadcast(value, owner)
                results[task.key] = value
        _stream_module(self.device).current_stream(self.device).wait_stream(self.stream)
        self._raise_if_failed(failures)
        return results

    def run_to_output(self, tasks: Sequence[VaeTask], outputs: Mapping[str, torch.Tensor] | None) -> None:
        """Run every task once and copy each result into ``outputs[key]`` on the output rank.

        ``outputs`` is None on the other ranks. Tasks take no ``prepare``.
        """
        if not self.distributed:
            for task in tasks:
                outputs[task.key].copy_(_checked(task, task.run(None)))
            return
        order, owners = _place(tasks, self.sp.world_size, self.cfg.world_size)
        sp_rank, cfg_rank = self.sp.rank_in_group, self.cfg.rank_in_group
        failures: list[tuple[str, Exception]] = []
        # Run all locally-owned tasks first. A receive blocks the host until
        # its owner finishes decoding, so handling remote tasks before our own
        # serializes the output rank behind a remote owner (on 6-view SP=4
        # rank 0 waited ~17 s before starting its own two view decodes).
        local: dict[str, torch.Tensor] = {}
        for task in order:
            owner = owners[task.key]
            if owner != self.rank:
                continue
            _t0 = time.perf_counter()
            local[task.key] = self._run_owned(task, partial(task.run, None), failures).contiguous()
            if _VAE_TRACE:
                logger.info("VAE out task %-12s owner=%d %.2f s", task.key, owner, time.perf_counter() - _t0)
        # Results already exist on their owners; exchange them in the shared
        # order so point-to-point sends and receives match on every rank.
        for task in order:
            owner = owners[task.key]
            owner_cfg, owner_sp = divmod(owner, self.sp.world_size)
            if owner == self.rank:
                value = local.pop(task.key)
            elif sp_rank == 0 and ((cfg_rank == owner_cfg and owner_sp != 0) or (cfg_rank == 0 and owner_cfg != 0)):
                # This rank receives the result, to relay it or to output it.
                value = torch.empty(task.shape, dtype=task.dtype, device=self.device)
            else:
                continue
            _t1 = time.perf_counter()
            self._gather(value, owner, outputs[task.key] if self.is_output_rank else None)
            if _VAE_TRACE and self.is_output_rank:
                logger.info("VAE gather  %-12s owner=%d %.2f s", task.key, owner, time.perf_counter() - _t1)
            del value
        self.stream.synchronize()
        self._raise_if_failed(failures)

    def _run_owned(
        self, task: VaeTask, run: Callable[[], torch.Tensor], failures: list[tuple[str, Exception]]
    ) -> torch.Tensor:
        """Run an owned task, recording a failure instead of raising it.

        After a failure this rank skips its remaining tasks but still joins
        every collective with an unused buffer, so no other rank waits forever.
        """
        if not failures:
            try:
                return _checked(task, run())
            except Exception as error:
                failures.append((task.key, error))
        return torch.empty(task.shape, dtype=task.dtype, device=self.device)

    def _raise_if_failed(self, failures: list[tuple[str, Exception]]) -> None:
        """Raise the first failure of the grid on every grid rank."""
        message = None
        if failures:
            key, error = failures[0]
            message = f"VAE task {key!r} failed on grid rank {self.rank}: {error!r}"
        for group in (self.sp, self.cfg):
            if group.world_size > 1:
                gathered = [None] * group.world_size
                dist.all_gather_object(gathered, message, group=group.cpu_group)
                message = next((item for item in gathered if item is not None), None)
        if message is not None:
            raise RuntimeError(message) from (failures[0][1] if failures else None)

    def _broadcast(self, tensor: torch.Tensor, owner: int) -> None:
        """Owner to its CFG row along SP, then every SP column along CFG."""
        owner_cfg, owner_sp = divmod(owner, self.sp.world_size)
        with self._on_stream(tensor):
            if self.cfg.rank_in_group == owner_cfg and self.sp.world_size > 1:
                dist.broadcast(tensor, src=self.sp.ranks[owner_sp], group=self.sp.device_group)
            if self.cfg.world_size > 1:
                dist.broadcast(tensor, src=self.cfg.ranks[owner_cfg], group=self.cfg.device_group)

    def _gather(self, tensor: torch.Tensor, owner: int, destination: torch.Tensor | None) -> None:
        """Owner to SP rank 0 of its CFG row, then along CFG to grid rank 0."""
        owner_cfg, owner_sp = divmod(owner, self.sp.world_size)
        sp, cfg = self.sp, self.cfg
        with self._on_stream(tensor):
            if cfg.rank_in_group == owner_cfg and owner_sp != 0:
                if sp.rank_in_group == owner_sp:
                    dist.send(tensor, dst=sp.ranks[0], group=sp.device_group)
                elif sp.rank_in_group == 0:
                    dist.recv(tensor, src=sp.ranks[owner_sp], group=sp.device_group)
            if sp.rank_in_group == 0 and owner_cfg != 0:
                if cfg.rank_in_group == owner_cfg:
                    dist.send(tensor, dst=cfg.ranks[0], group=cfg.device_group)
                elif cfg.rank_in_group == 0:
                    dist.recv(tensor, src=cfg.ranks[owner_cfg], group=cfg.device_group)
            if destination is not None:
                _copy_to_host(destination, tensor)

    @contextmanager
    def _on_stream(self, tensor: torch.Tensor) -> Iterator[None]:
        """Communicate on the side stream after the compute stream's pending work.

        NCCL waits only order the side stream, so the host keeps queuing VAE
        work. ``record_stream`` keeps the allocator from reusing ``tensor``
        while the side stream may still access it.
        """
        stream_module = _stream_module(self.device)
        self.stream.wait_stream(stream_module.current_stream(self.device))
        with stream_module.stream(self.stream):
            yield
        tensor.record_stream(self.stream)


def _grid_groups(device: torch.device, vae: Any) -> tuple[GroupCoordinator, GroupCoordinator] | None:
    """Return the SP and CFG groups to spread VAE tasks over, or None."""
    if device.type not in ("cuda", "npu") or not dist.is_initialized():
        return None
    # A tile-parallel VAE already splits each call over the ranks.
    distributed_vae = getattr(vae, "is_distributed_enabled", None)
    if (callable(distributed_vae) and distributed_vae()) or not model_parallel_is_initialized():
        return None
    sp, cfg = get_sp_group(), get_cfg_group()
    if sp.world_size * cfg.world_size == 1:
        return None
    # NCCL on CUDA, HCCL on Ascend; anything else (gloo, ...) cannot broadcast device tensors.
    allowed_backends = ("nccl", "hccl")
    if device.type == "cuda":
        if any(dist.get_backend(group.device_group) not in allowed_backends for group in (sp, cfg) if group.world_size > 1):
            return None
    return sp, cfg


def _place(tasks: Sequence[VaeTask], sp_size: int, cfg_size: int) -> tuple[list[VaeTask], dict[str, int]]:
    """Longest processing time first; returns the shared task order and owner grid ranks.

    The costliest task goes first, ties keep the given order, onto the least
    loaded rank; load ties prefer fewer hops to grid rank 0, then the lower rank.
    """
    order = sorted(tasks, key=lambda task: -task.cost)
    loads = [0.0] * (sp_size * cfg_size)
    owners = {}
    for task in order:
        owner = min(range(len(loads)), key=lambda r: (loads[r], (r % sp_size != 0) + (r >= sp_size), r))
        owners[task.key] = owner
        loads[owner] += task.cost
    return order, owners


def _prefetched(pool: ThreadPoolExecutor, tasks: Sequence[VaeTask]) -> Iterator[Future | None]:
    """Yield each task's ``prepare()`` future while ``pool`` prepares the following task."""

    def submit(task: VaeTask) -> Future | None:
        return pool.submit(task.prepare) if task.prepare is not None else None

    following = submit(tasks[0]) if tasks else None
    for index in range(len(tasks)):
        current, following = following, submit(tasks[index + 1]) if index + 1 < len(tasks) else None
        yield current


def _run_prepared(task: VaeTask, prepared: Future | None) -> torch.Tensor:
    return task.run(None if prepared is None else prepared.result())


def _checked(task: VaeTask, value: torch.Tensor) -> torch.Tensor:
    if tuple(value.shape) != task.shape or value.dtype != task.dtype:
        raise ValueError(
            f"VAE task {task.key!r} returned {tuple(value.shape)} {value.dtype}, expected {task.shape} {task.dtype}."
        )
    return value


def _copy_to_host(destination: torch.Tensor, tensor: torch.Tensor) -> None:
    if destination.is_contiguous():
        destination.copy_(tensor, non_blocking=True)
        return
    # A camera slice of [B, C, V*F, H, W] is not contiguous. Copy contiguous
    # [F, H, W] spans directly into pinned host memory: a strided D2H copy may
    # stage through a temporary on the host and is then not asynchronous.
    for batch in range(destination.shape[0]):
        for channel in range(destination.shape[1]):
            destination[batch, channel].copy_(tensor[batch, channel], non_blocking=True)
