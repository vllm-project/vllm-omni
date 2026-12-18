# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stream VAE tile planning, execution and per-generation graph ownership."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any, Protocol

import torch

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask, dispatch_tiles
from vllm_omni.diffusion.vae_tile_admission import (
    AdmissionReport,
    BatchSize,
    SignatureCost,
    VaeTileAdmissionError,
    VaeTileBudget,
    batch_extents,
    check_probe_budget,
    parse_batch_size,
    plan_batches,
)
from vllm_omni.diffusion.vae_tile_runtime import CaptureAuthorization, DeviceSubmissionGate


@dataclass(frozen=True)
class VaeTileContract:
    operation: str
    batching_safe: bool
    capture_safe: bool
    mutable_state: str
    resident_weights: bool
    weight_generation: int
    autocast_dtype: torch.dtype | None = None


@dataclass(frozen=True)
class VaeTileLimits:
    batch_size: BatchSize = 1

    def __post_init__(self):
        if parse_batch_size(self.batch_size) != self.batch_size:
            raise ValueError("batch_size must be a positive integer or auto")


def packed_signature(tensor: torch.Tensor) -> Hashable:
    strides = tuple(0 if size == 1 else stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))
    return tuple(tensor.shape), strides, tensor.dtype, tensor.device


Forward = Callable[[torch.Tensor], torch.Tensor]


class VaeTileBackend(Protocol):
    enable_graph: bool

    def measure(
        self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization
    ) -> SignatureCost: ...
    def capture(self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization) -> int: ...
    def replay(self, tensor: torch.Tensor) -> torch.Tensor: ...
    def synchronize(self) -> None: ...
    def release(self, reason: str) -> None: ...


class EagerTileBackend:
    enable_graph = False

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)

    def measure(self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization) -> SignatureCost:
        authorization.require_active()
        if self.device.type == "cpu":
            raise VaeTileAdmissionError("CPU memory profiling unavailable")
        api = torch.get_device_module(self.device)
        self.synchronize()
        api.reset_peak_memory_stats(self.device)
        baseline = api.memory_allocated(self.device)
        with torch.inference_mode():
            packed = example.clone()
            output = execute(packed)
            owned = output.clone()
            self.synchronize()
            peak = api.max_memory_allocated(self.device) - baseline
            return SignatureCost(peak, owned.nbytes, packed.nbytes + owned.nbytes)

    def capture(self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization) -> int:
        raise NotImplementedError

    def replay(self, tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def synchronize(self) -> None:
        if self.device.type != "cpu":
            torch.accelerator.current_stream(self.device).synchronize()

    def release(self, reason: str) -> None:
        pass


@dataclass(frozen=True)
class _PackedBatch:
    tasks: tuple[TileTask, ...]
    tensor: torch.Tensor
    tile_batch_extents: tuple[int, ...]


@dataclass(frozen=True)
class _Prepared:
    generation: int
    signatures: frozenset[Hashable]
    report: AdmissionReport
    max_tiles: Mapping[Hashable, int]
    extents: Mapping[Hashable, set[int]]


class VaeTileRunner:
    """Per-device tile executor with single-stream batching."""

    def __init__(
        self,
        *,
        runner_id: str,
        device: torch.device | str,
        execute_fn: Callable[[torch.Tensor], torch.Tensor],
        contract: VaeTileContract,
        limits: VaeTileLimits | None = None,
        batch_axis: int = 0,
        backend: VaeTileBackend | None = None,
        native_fallback: bool = False,
    ) -> None:
        if contract.operation not in ("decode", "encode"):
            raise ValueError(
                f"Unqualified operation {contract.operation!r}; image encode/decode only "
                "(each needs its own cost/concurrency qualification)"
            )
        if contract.mutable_state != "none":
            raise ValueError("The runner requires mutable_state='none'")
        if not contract.resident_weights:
            raise ValueError("The runner requires resident weights")
        if batch_axis != 0:
            raise ValueError("Concatenation packing only supports batch_axis=0")

        self.native_fallback = native_fallback
        self.runner_id = runner_id
        self.device = torch.device(device)
        self.execute_fn = execute_fn
        self.limits = limits or VaeTileLimits()
        self.batch_axis = batch_axis
        self.backend: VaeTileBackend = backend or EagerTileBackend(self.device)
        self.contract = replace(contract, capture_safe=contract.capture_safe and self.backend.enable_graph)
        self.generation = contract.weight_generation

        self._lock = Lock()
        self._closed = False
        self._cleanup_failed = False
        self._gate: DeviceSubmissionGate | None = None
        self._prepared: _Prepared | None = None
        self.last_run: dict[str, Any] = {}
        self._replays = 0

        if self.limits.batch_size != 1 and not contract.batching_safe:
            raise ValueError("K>1 requires contract.batching_safe=True")

    def attach_gate(self, gate: DeviceSubmissionGate) -> None:
        """Route ``run()`` through the Worker's submission gate (see ``VaeTileRuntime``)."""
        self._gate = gate

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Runner is already executing")
        try:
            yield
        finally:
            self._lock.release()

    def _check_live(self) -> None:
        if self._closed:
            raise RuntimeError("Runner is closed")
        if self._cleanup_failed:
            raise RuntimeError("Runner is unavailable after failed backend cleanup")

    def _release(self, reason: str) -> None:
        try:
            self.backend.synchronize()
            self.backend.release(reason)
        except BaseException:
            self._cleanup_failed = True
            raise
        self._prepared = None

    @property
    def prepared_report(self) -> AdmissionReport | None:
        return None if self._prepared is None else self._prepared.report

    @staticmethod
    def batch_key(task: TileTask) -> Hashable:
        """Compatibility key for simple single-tensor image tiles."""
        tensor = task.tensor
        if isinstance(tensor, list):
            raise ValueError("The runner does not pack structured/list tile tensors")
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 5 or tensor.shape[2] != 1:
            raise ValueError("The runner accepts image tiles shaped [B, C, 1, H, W] only")
        return packed_signature(tensor)

    def _groups(self, tasks: Sequence[TileTask]) -> dict[Hashable, list[TileTask]]:
        groups: dict[Hashable, list[TileTask]] = {}
        for task in tasks:
            groups.setdefault(self.batch_key(task), []).append(task)
        return groups

    def _plan(self, tasks: Sequence[TileTask]):
        groups = self._groups(tasks)
        prepared = self._prepared
        if prepared is None and self.limits.batch_size != 1:
            raise VaeTileAdmissionError("Tile batching requires preparation")
        sizes = prepared.report.batch_sizes if prepared else {}
        if prepared:
            for key, group in groups.items():
                if len(group) > prepared.max_tiles.get(key, 0):
                    raise VaeTileAdmissionError("Tile group exceeds the prepared profile")
                k = sizes[key]
                if not batch_extents({len(group)}, k).issubset(prepared.extents[key]):
                    raise VaeTileAdmissionError("Unmeasured tile batch extent")
        return (
            (k, group[start : start + k])
            for key, group in groups.items()
            for k in [sizes.get(key, 1)]
            for start in range(0, len(group), k)
        )

    def pack(self, tasks: Sequence[TileTask]) -> _PackedBatch:
        tensors = []
        extents: list[int] = []
        for task in tasks:
            tensor = task.tensor
            assert isinstance(tensor, torch.Tensor)
            if tensor.device != self.device:
                raise ValueError("Tile device does not match runner")
            tensors.append(tensor)
            extents.append(tensor.shape[self.batch_axis])
        packed = tensors[0].contiguous() if len(tensors) == 1 else torch.cat(tensors, dim=self.batch_axis)
        return _PackedBatch(tuple(tasks), packed, tuple(extents))

    def unpack(self, output: torch.Tensor, packed: _PackedBatch) -> list[torch.Tensor]:
        if len(packed.tile_batch_extents) == 1:
            return [output.detach().clone()]
        parts = output.split(list(packed.tile_batch_extents), dim=self.batch_axis)
        return [part.detach().clone() for part in parts]

    def _execute_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.contract.autocast_dtype is None or self.device.type == "cpu":
            output = self.execute_fn(tensor)
        else:
            with torch.autocast(self.device.type, dtype=self.contract.autocast_dtype, cache_enabled=False):
                output = self.execute_fn(tensor)
        if not isinstance(output, torch.Tensor):
            raise TypeError("execute_fn must return a torch.Tensor")
        return output

    def prepare(
        self,
        examples: Sequence[Sequence[TileTask]] | Callable[[], Sequence[Sequence[TileTask]]],
        budget: VaeTileBudget,
        authorization: CaptureAuthorization,
        *,
        margin_ratio: float = 0.10,
        margin_bytes: int = 64 * 1024 * 1024,
    ) -> AdmissionReport:
        """Profile singletons first, then validate actual selected full and tail batches."""
        authorization.require_active()
        with self._exclusive():
            self._check_live()
            self._release("prepare")
            try:
                check_probe_budget(budget, margin_bytes)
                if callable(examples):
                    examples = examples()
                if not examples:
                    raise ValueError("prepare() needs at least one bounded example")
                return self._prepare(examples, budget, authorization, margin_ratio, margin_bytes)
            except BaseException:
                self._release("prepare_failed")
                raise

    def _prepare(
        self,
        examples: Sequence[Sequence[TileTask]],
        budget: VaeTileBudget,
        auth: CaptureAuthorization,
        ratio: float,
        margin: int,
    ) -> AdmissionReport:
        grouped = [self._groups(tasks) for tasks in examples]
        groups: dict[Hashable, list[TileTask]] = {}
        counts: dict[Hashable, set[int]] = {}
        for example in grouped:
            for key, group in example.items():
                counts.setdefault(key, set()).add(len(group))
                if len(group) > len(groups.get(key, ())):
                    groups[key] = group
        if not groups:
            raise VaeTileAdmissionError("No local preparation examples")

        def measure(key: Hashable, count: int) -> SignatureCost:
            packed = self.pack(groups[key][:count])
            return self.backend.measure(packed.tensor, self._execute_tensor, auth)

        report = plan_batches(
            counts, measure, self.limits.batch_size, budget, self.contract.capture_safe, ratio, margin
        )
        samples: dict[Hashable, list[TileTask]] = {}
        extents = {key: batch_extents(lengths, report.batch_sizes[key]) for key, lengths in counts.items()}
        for key, sizes in extents.items():
            for count in sizes:
                chunk = groups[key][:count]
                samples.setdefault(packed_signature(self.pack(chunk).tensor), chunk)
        if self.contract.capture_safe:
            auth.require_active()
            measured = 0
            for chunk in samples.values():
                packed = self.pack(chunk).tensor
                resident = self.backend.capture(packed, self._execute_tensor, auth)
                del packed
                measured = max(measured, report.capture_headroom_bytes + resident)
                if measured > budget.limit_bytes:
                    raise VaeTileAdmissionError(
                        "Captured VAE graphs exceed budget",
                        replace(report, measured_peak_bytes=measured, limited_by="memory"),
                    )
            report = replace(report, measured_peak_bytes=measured)
        self._prepared = _Prepared(
            self.generation, frozenset(samples), report, {key: max(ns) for key, ns in counts.items()}, extents
        )
        return report

    def _run_tensor(self, packed: torch.Tensor) -> torch.Tensor:
        """Execute exactly one packed input. Never plan, profile or capture here."""
        prepared = self._prepared
        if prepared and packed_signature(packed) not in prepared.signatures:
            raise VaeTileAdmissionError("Packed signature was not prepared")
        if prepared and self.contract.capture_safe:
            self._replays += 1
            return self.backend.replay(packed)
        return self._execute_tensor(packed)

    def exec_many(self, packed: torch.Tensor) -> torch.Tensor:
        return self._run_tensor(packed)

    def exec(self, task: TileTask) -> torch.Tensor:
        assert isinstance(task.tensor, torch.Tensor)
        return self._run_tensor(task.tensor)

    def run(self, tasks: list[TileTask]) -> list[tuple[int, torch.Tensor]]:
        return dispatch_tiles(tasks, self.exec, self.exec_many, self)

    def exec_native(self, task: TileTask) -> torch.Tensor:
        assert isinstance(task.tensor, torch.Tensor)
        with torch.inference_mode():
            output = self._execute_tensor(task.tensor)
        with torch.inference_mode(False):
            return output.detach().clone()

    @contextmanager
    def plan_batches(self, tasks: list[TileTask]) -> Iterator[Iterator[list[TileTask]] | None]:
        lease = self._gate.lease() if self._gate is not None else nullcontext()
        with lease, self._exclusive():
            self._check_live()
            if len({t.tile_id for t in tasks}) != len(tasks):
                raise ValueError("Duplicate tile IDs")
            try:
                try:
                    plan = self._plan(tasks)
                except VaeTileAdmissionError:
                    if not self.native_fallback:
                        raise
                    self.last_run = dict(
                        tiles=len(tasks),
                        units=len(tasks),
                        mode="native",
                        graph_batches=0,
                        fallback_reason="profile_miss" if self._prepared else "unprepared",
                    )
                    yield None
                else:
                    yield self._planned_groups(tasks, plan)
            finally:
                self.backend.synchronize()

    def _planned_groups(
        self, tasks: list[TileTask], plan: Iterator[tuple[int, list[TileTask]]]
    ) -> Iterator[list[TileTask]]:
        prepared = self._prepared
        reason = None if prepared else "unprepared"
        full = tail = self._replays = 0
        for k, group in plan:
            yield group
            full += int(len(group) == k)
            tail += int(len(group) < k)
        total = full + tail
        self.last_run = dict(
            tiles=len(tasks),
            batch_size=self.limits.batch_size,
            full_batches=full,
            tail_batches=tail,
            graph_batches=self._replays,
            eager_batches=total - self._replays,
            units=total,
            prepared=prepared is not None,
            generation=self.generation,
            fallback_reason=reason,
            mode=("graph" if total == self._replays else "mixed") if self._replays else "eager",
        )

    def invalidate(self, reason: str = "manual", generation: int | None = None) -> None:
        """Advance to a new weight generation and drop prepared state.

        The weight owner closes admission and drains active leases first (see
        ``VaeTileRuntime.weight_mutation``); a runner that is still executing
        here means that ordering was bypassed and is rejected, not waited on.
        Afterwards the runner serves without replay until a new
        authorized preparation re-admits it: replay eligibility is never kept
        across generations.
        """
        with self._exclusive():
            self._check_live()
            new_generation = self.generation + 1 if generation is None else generation
            if new_generation <= self.generation:
                raise ValueError(f"generation must advance: {new_generation} <= {self.generation}")
            self.generation = new_generation
            self._prepared = None
            self._release(reason)
            self.last_run = {"invalidated": True, "reason": reason, "generation": new_generation}

    def close(self) -> None:
        """Release backend resources permanently."""
        with self._exclusive():
            if self._closed:
                return
            self._release("close")
            self._closed = True
