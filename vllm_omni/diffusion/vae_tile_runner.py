# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stream VAE tile planning, execution and per-generation graph ownership."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any

import torch

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    TileTask,
    is_image_tile,
)
from vllm_omni.diffusion.vae_tile_admission import (
    AdmissionReport,
    BatchSize,
    SignatureCost,
    VaeTileAdmissionError,
    VaeTileBudget,
    batch_extents,
    check_probe_budget,
    select_batch_sizes,
)
from vllm_omni.diffusion.vae_tile_backend import EagerTileBackend, VaeTileBackend, packed_signature
from vllm_omni.diffusion.vae_tile_runtime import CaptureAuthorization, DeviceSubmissionGate, _Registration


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
        if self.batch_size != "auto" and (type(self.batch_size) is not int or self.batch_size < 1):
            raise ValueError("batch_size must be a positive integer or auto")


@dataclass(frozen=True)
class _Prepared:
    replay: Mapping[Hashable, bool]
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
        backend: VaeTileBackend | None = None,
    ) -> None:
        if contract.operation not in ("decode", "encode"):
            raise ValueError(f"Unqualified operation {contract.operation!r}; image encode/decode only")
        if contract.mutable_state != "none":
            raise ValueError("The runner requires mutable_state='none'")
        if not contract.resident_weights:
            raise ValueError("The runner requires resident weights")

        self.runner_id = runner_id
        self.device = torch.device(device)
        self.execute_fn = execute_fn
        self.limits = limits or VaeTileLimits()
        self.backend: VaeTileBackend = backend or EagerTileBackend(self.device)
        self.contract = replace(contract, capture_safe=contract.capture_safe and self.backend.enable_graph)
        self.generation = contract.weight_generation

        self._lock = Lock()
        self._closed = False
        self._cleanup_failed = False
        self._budget_managed = False
        self._registration: _Registration | None = None
        self._prepared: _Prepared | None = None
        self.last_run: dict[str, Any] = {}
        self._replays = 0

        if self.limits.batch_size != 1 and not contract.batching_safe:
            raise ValueError("K>1 requires contract.batching_safe=True")

    def attach_gate(self, gate: DeviceSubmissionGate, *, generation: int | None = None) -> _Registration:
        """Bind once, before admission under the runtime's budget."""
        with self._exclusive():
            self.check_live()
            if generation is not None and self.generation != generation:
                raise ValueError(f"Runner generation {self.generation} does not match runtime generation {generation}")
            if self._registration is not None:
                raise ValueError(f"Runner '{self.runner_id}' is already registered")
            if self._prepared is not None:
                raise ValueError("Cannot register a prepared runner")
            self._budget_managed = True
            self._registration = _Registration(gate)
            return self._registration

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Runner is already executing")
        try:
            yield
        finally:
            self._lock.release()

    def check_live(self) -> None:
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
        if not isinstance(tensor, torch.Tensor) or not is_image_tile(tensor):
            raise ValueError("Expected image tiles shaped [B, C, H, W] or [B, C, 1, H, W]")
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
        return [(sizes.get(key, 1), group) for key, group in groups.items()]

    def pack(self, tasks: Sequence[TileTask]) -> torch.Tensor:
        tensors: list[torch.Tensor] = []
        for task in tasks:
            if not isinstance(task.tensor, torch.Tensor) or task.tensor.device != self.device:
                raise ValueError("Expected a tensor on the runner device")
            tensors.append(task.tensor)
        return tensors[0].contiguous() if len(tensors) == 1 else torch.cat(tensors)

    @staticmethod
    def unpack(output: torch.Tensor, tasks: Sequence[TileTask]) -> list[torch.Tensor]:
        first = tasks[0].tensor
        assert isinstance(first, torch.Tensor)
        parts = output.split([first.shape[0]] * len(tasks))
        return [part.detach().clone() for part in parts]

    def _execute_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        dtype = self.contract.autocast_dtype
        with torch.autocast(self.device.type, dtype=dtype, enabled=dtype is not None, cache_enabled=False):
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
        with self._exclusive():
            registration = self._registration
            authorization.require_active(registration.gate if registration is not None else None)
            if registration is not None and registration.allocation != (authorization, budget):
                raise RuntimeError("Registered runner preparation requires a runtime allocation")
            self.check_live()
            self._budget_managed = True
            self._release("prepare")
            try:
                check_probe_budget(budget, margin_ratio, margin_bytes)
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
        groups: dict[Hashable, list[TileTask]] = {}
        counts: dict[Hashable, set[int]] = {}
        for tasks in examples:
            for key, group in self._groups(tasks).items():
                counts.setdefault(key, set()).add(len(group))
                if len(group) > len(groups.get(key, ())):
                    groups[key] = group
        if not groups:
            raise VaeTileAdmissionError("No local preparation examples")

        signatures: dict[tuple[Hashable, int], tuple] = {}

        def batch_signature(key: Hashable, n: int) -> Hashable:
            if (key, n) in signatures:
                return signatures[key, n]
            tensor = groups[key][0].tensor
            assert isinstance(tensor, torch.Tensor)
            if not tensor.is_contiguous():
                return key, n
            shape, strides, dtype, device = signatures[key, 1]
            return (shape[0] * n, *shape[1:]), (math.prod(shape[1:]), *strides[1:]), dtype, device

        def measure(key: Hashable, count: int) -> SignatureCost | None:
            try:
                packed = self.pack(groups[key][:count])
                measured = self.backend.measure(packed, self._execute_tensor, auth)
                signatures[key, count] = packed_signature(packed)
                return measured
            except torch.OutOfMemoryError:
                packed = None
            self.backend.synchronize()
            if self.device.type != "cpu":
                torch.accelerator.empty_cache()
            return None

        signature_fn = batch_signature if self.contract.capture_safe else None
        report = select_batch_sizes(counts, measure, self.limits.batch_size, budget, signature_fn, ratio, margin)
        extents = {key: batch_extents(lengths, report.batch_sizes[key]) for key, lengths in counts.items()}
        replay: dict[Hashable, bool] = {signatures[key, n]: False for key, sizes in extents.items() for n in sizes}
        if self.contract.capture_safe:
            auth.require_active()
            measured = 0
            for key, size in report.batch_sizes.items():
                signature = signatures[key, size]
                if replay[signature]:
                    continue
                resident = self.backend.capture(self.pack(groups[key][:size]), self._execute_tensor, auth)
                replay[signature] = True
                measured = max(measured, report.capture_headroom_bytes + resident)
                if measured > budget.limit_bytes:
                    raise VaeTileAdmissionError(
                        "Captured VAE graphs exceed budget",
                        replace(report, measured_peak_bytes=measured, limited_by="memory"),
                    )
            report = replace(report, measured_peak_bytes=measured)
        self._prepared = _Prepared(replay, report, {key: max(ns) for key, ns in counts.items()}, extents)
        return report

    def exec_many(self, packed: torch.Tensor) -> torch.Tensor:
        """Execute exactly one packed input. Never plan, profile or capture here."""
        replay = self._prepared.replay.get(packed_signature(packed)) if self._prepared else False
        if replay is None:
            raise VaeTileAdmissionError("Packed signature was not prepared")
        if replay:
            self._replays += 1
            return self.backend.replay(packed)
        return self._execute_tensor(packed)

    def run(self, tasks: list[TileTask]) -> list[tuple[int, torch.Tensor]]:
        registration = self._registration
        lease = registration.gate.lease() if registration is not None else nullcontext()
        with lease, self._exclusive():
            self.check_live()
            if registration is not self._registration:
                raise VaeTileAdmissionError("Runner gate changed during submission")
            if self._budget_managed and (self._prepared is None or (registration is not None and registration.revoked)):
                raise VaeTileAdmissionError("Budget-managed tiles require successful admission")
            if len({t.tile_id for t in tasks}) != len(tasks):
                raise ValueError("Duplicate tile IDs")
            try:
                return self._run_local(tasks)
            finally:
                self.backend.synchronize()

    def _run_local(self, tasks: list[TileTask]) -> list[tuple[int, torch.Tensor]]:
        prepared = self._prepared
        plan = self._plan(tasks)
        outputs = {}
        full = tail = self._replays = 0
        for k, group in plan:
            for start in range(0, len(group), k):
                batch = group[start : start + k]
                packed = self.pack(batch)
                with torch.inference_mode():
                    raw = self.exec_many(packed)
                with torch.inference_mode(False):
                    parts = self.unpack(raw, batch)
                for task, value in zip(batch, parts, strict=True):
                    outputs[task.tile_id] = value
                del raw, packed
                full += int(len(batch) == k)
                tail += int(len(batch) < k)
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
            fallback_reason=None if prepared else "unprepared",
            mode=("graph" if total == self._replays else "mixed") if self._replays else "eager",
        )
        return [(task.tile_id, outputs[task.tile_id]) for task in tasks]

    def invalidate(self, reason: str = "manual", generation: int | None = None) -> None:
        """After the owner drains submissions, disable replay until the next authorized preparation."""
        with self._exclusive():
            self.check_live()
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
