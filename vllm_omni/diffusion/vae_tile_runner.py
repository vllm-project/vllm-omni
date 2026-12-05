# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared eager VAE tile runner (RFC #10537 PR1).

Owns compatible-tile grouping and optional local batching (K). Graph replay,
budget-derived multi-stream admission and Worker capture windows are deferred
to later PRs. ``run()`` completes all submitted local work before returning so
``DistributedVaeExecutor`` can enter error agreement before gather.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Any

import torch

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask


@dataclass(frozen=True)
class VaeTileContract:
    """Adapter-declared execution capabilities and state ownership.

    Declarations alone are not validation. PR1 only enables eager decode for
    adapters that report independent, stateless image tiles and opt into
    batching explicitly via ``batching_safe``.
    """

    operation: str
    batching_safe: bool
    concurrent_safe: bool
    capture_safe: bool
    mutable_state: str
    resident_weights: bool
    weight_generation: int
    autocast_dtype: torch.dtype | None = None


@dataclass(frozen=True)
class VaeTileLimits:
    """Resource / policy limits for the eager runner.

    ``batch_size`` is K (tiles per local decoder invocation). Multi-stream N
    stays fixed at 1 until PR2 introduces budget-based admission.
    """

    batch_size: int = 1
    streams: int = 1

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size (K) must be a positive integer")
        if self.streams != 1:
            raise ValueError("PR1 eager runner only supports streams=1; multi-stream N is PR2")


@dataclass(frozen=True)
class _PackedBatch:
    tasks: tuple[TileTask, ...]
    tensor: torch.Tensor
    tile_batch_extents: tuple[int, ...]


class VaeTileRunner:
    """Per-device eager tile executor with optional compatible-tile batching."""

    def __init__(
        self,
        *,
        decoder_identity: str,
        device: torch.device | str,
        decode_fn: Callable[[torch.Tensor], torch.Tensor],
        contract: VaeTileContract,
        limits: VaeTileLimits | None = None,
        batch_axis: int = 0,
    ) -> None:
        if contract.operation != "decode":
            raise ValueError("PR1 only supports image decode")
        if contract.mutable_state != "none":
            raise ValueError("PR1 requires mutable_state='none'")
        if not contract.resident_weights:
            raise ValueError("PR1 requires resident weights")
        if contract.concurrent_safe:
            raise ValueError("PR1 does not enable concurrent_safe multi-stream execution")
        if contract.capture_safe:
            raise ValueError("PR1 does not enable capture_safe Graph execution")
        if batch_axis != 0:
            raise ValueError("PR1 concatenation packing only supports batch_axis=0")

        self.decoder_identity = decoder_identity
        self.device = torch.device(device)
        self.decode_fn = decode_fn
        self.contract = contract
        self.limits = limits or VaeTileLimits()
        self.batch_axis = batch_axis
        self._lock = Lock()
        self._invalidated = False
        self.last_run: dict[str, Any] = {}

        if self.limits.batch_size > 1 and not contract.batching_safe:
            raise ValueError("K>1 requires contract.batching_safe=True")

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Runner is already executing")
        try:
            yield
        finally:
            self._lock.release()

    def _check_live(self) -> None:
        if self._invalidated:
            raise RuntimeError("Runner invalidated: construct a new weight generation")

    @staticmethod
    def batch_key(task: TileTask) -> Hashable:
        """Compatibility key for simple single-tensor image tiles."""
        tensor = task.tensor
        if isinstance(tensor, list):
            raise ValueError("PR1 runner does not pack structured/list tile tensors")
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 5 or tensor.shape[2] != 1:
            raise ValueError("PR1 accepts image tiles shaped [B, C, 1, H, W] only")
        return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)

    def _pack(self, tasks: list[TileTask]) -> _PackedBatch:
        tensors = []
        extents: list[int] = []
        for task in tasks:
            tensor = task.tensor
            assert isinstance(tensor, torch.Tensor)
            if tensor.device != self.device:
                raise ValueError("Tile device does not match runner")
            tensors.append(tensor)
            extents.append(tensor.shape[self.batch_axis])
        if len(tensors) == 1:
            packed = tensors[0]
        else:
            packed = torch.cat(tensors, dim=self.batch_axis)
        return _PackedBatch(tuple(tasks), packed, tuple(extents))

    def _unpack(self, output: torch.Tensor, packed: _PackedBatch) -> list[torch.Tensor]:
        if len(packed.tile_batch_extents) == 1:
            # Independently owned storage even for K=1.
            return [output.detach().clone()]
        parts = output.split(list(packed.tile_batch_extents), dim=self.batch_axis)
        # Clone so later batches cannot alias previously returned tiles.
        return [part.detach().clone() for part in parts]

    def _group_tasks(self, tasks: list[TileTask]) -> OrderedDict[Hashable, list[TileTask]]:
        groups: OrderedDict[Hashable, list[TileTask]] = OrderedDict()
        for task in tasks:
            groups.setdefault(self.batch_key(task), []).append(task)
        return groups

    def _batches_for_group(self, group: list[TileTask]) -> list[_PackedBatch]:
        k = self.limits.batch_size
        if k == 1 or len(group) == 1:
            return [self._pack([task]) for task in group]
        full, tail = divmod(len(group), k)
        batches = [self._pack(group[i * k : (i + 1) * k]) for i in range(full)]
        if tail:
            # Actual tail shape; do not pad.
            batches.append(self._pack(group[full * k :]))
        return batches

    def _decode_batch(self, packed: _PackedBatch) -> torch.Tensor:
        if self.contract.autocast_dtype is None or self.device.type == "cpu":
            output = self.decode_fn(packed.tensor)
        else:
            device_type = self.device.type
            with torch.autocast(device_type, dtype=self.contract.autocast_dtype, cache_enabled=False):
                output = self.decode_fn(packed.tensor)
        if not isinstance(output, torch.Tensor):
            raise TypeError("decode_fn must return a torch.Tensor")
        return output

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        elif self.device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.current_stream(self.device).synchronize()

    def run(self, tasks: list[TileTask]) -> list[tuple[int, torch.Tensor]]:
        """Execute local tile tasks and return owned ``(tile_id, tensor)`` pairs.

        Returns only after submitted device work completes. Failures propagate
        without an unconditional native retry.
        """
        with self._exclusive():
            self._check_live()
            if len({task.tile_id for task in tasks}) != len(tasks):
                raise ValueError("Duplicate tile IDs")

            pending: list[_PackedBatch] = []
            raw_outputs: list[torch.Tensor] = []
            full_batches = 0
            tail_batches = 0
            eager_batches = 0
            try:
                with torch.inference_mode():
                    for group in self._group_tasks(tasks).values():
                        batches = self._batches_for_group(group)
                        for packed in batches:
                            raw_outputs.append(self._decode_batch(packed))
                            pending.append(packed)
                            eager_batches += 1
                            if len(packed.tasks) == self.limits.batch_size:
                                full_batches += 1
                            elif self.limits.batch_size > 1:
                                tail_batches += 1
            finally:
                # Drain runner-owned work before materializing owned outputs and
                # before the executor's error-agreement / gather path.
                self._synchronize()

            # Clone outside InferenceMode so callers (e.g. Hunyuan blend_h/v)
            # may safely perform in-place updates on returned storage.
            outputs: dict[int, torch.Tensor] = {}
            for packed, raw in zip(pending, raw_outputs):
                values = self._unpack(raw, packed)
                if len(values) != len(packed.tasks):
                    raise RuntimeError("Unpack produced the wrong number of tiles")
                for task, value in zip(packed.tasks, values):
                    outputs[task.tile_id] = value

            ordered = [(task.tile_id, outputs[task.tile_id]) for task in tasks]
            self.last_run = {
                "tiles": len(tasks),
                "batch_size": self.limits.batch_size,
                "full_batches": full_batches,
                "tail_batches": tail_batches,
                "eager_batches": eager_batches,
                "streams_used": 1,
                "mode": "eager",
            }
            return ordered

    def invalidate(self, reason: str = "manual") -> None:
        """Mark this runner unusable after a weight-generation change."""
        with self._exclusive():
            self._synchronize()
            self._invalidated = True
            self.last_run = {"invalidated": True, "reason": reason}
