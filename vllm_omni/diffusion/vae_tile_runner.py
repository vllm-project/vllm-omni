# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared VAE tile runner (RFC #10537).

PR1: compatible-tile grouping and optional local batching (K).
PR2: Worker-authorized preparation, budget-derived stream count N through a
backend boundary, and an explicit weight-generation lifecycle.
PR3: CUDA/NPU backends implement streams, optional Graph capture/replay and
cost measurement; the runner calls ``capture_replicas`` only inside an
authorized window when ``capture_safe`` is set.

``run()`` completes all submitted local work before returning so
``DistributedVaeExecutor`` can enter error agreement before gather. N is never
a user option: it is derived in :meth:`VaeTileRunner.prepare`, fixed for the
prepared profile and weight generation, and serving never captures or profiles.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any, Protocol

import torch

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import (
    DEFAULT_QUALIFIED_STREAM_CAP,
    AdmissionReport,
    SignatureCost,
    VaeTileAdmissionError,
    VaeTileBudget,
    VaeTileCostProfile,
    WorkShape,
    select_streams,
)
from vllm_omni.diffusion.vae_tile_runtime import CaptureAuthorization, DeviceSubmissionGate


@dataclass(frozen=True)
class VaeTileContract:
    """Adapter-declared execution capabilities and state ownership.

    Declarations alone are not validation. The runner enables eager execution for
    adapters that report independent, stateless image tiles. ``batching_safe``
    gates K>1 and ``concurrent_safe`` gates N>1; both must be validated by the
    adapter's tests, not merely declared.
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
    """Resource / policy limits for the runner.

    ``batch_size`` is K (tiles per local encoder or decoder invocation). ``max_streams`` is
    the model/backend-qualified cap on N, not a user-selected N: the effective N
    is derived from the budget during preparation.
    """

    batch_size: int = 1
    max_streams: int = DEFAULT_QUALIFIED_STREAM_CAP

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size (K) must be a positive integer")
        if self.max_streams < 1:
            raise ValueError("max_streams must be a positive integer")


def packed_signature(shape: Sequence[int], dtype: torch.dtype, device: torch.device) -> Hashable:
    """One key for predicted batches and actual replay inputs, including tails."""
    return tuple(shape), dtype, str(device)


class VaeTileBackend(Protocol):
    """Device operations behind the runner (CUDA/NPU implementations are PR3).

    The runner owns policy; the backend owns device handles. ``submit`` may
    return before the device finishes; ``finish`` returns the unit's output only
    after its device work completed. Set owns_output only when finish
    transfers fresh, mutable storage independent of inputs and later submissions.
    """

    max_streams: int
    enable_graph: bool
    allow_batch_and_streams: bool
    owns_output: bool

    def measure_costs(
        self,
        representatives: Mapping[Hashable, torch.Tensor],
        *,
        authorization: CaptureAuthorization,
        execute: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> VaeTileCostProfile:
        """Measure shared/replica costs. Only valid inside an authorized window."""
        ...

    def open(self, streams: int) -> None:
        """Make ``streams`` slots available (idempotent; may shrink)."""
        ...

    def submit(self, slot: int, execute: Callable[[torch.Tensor], torch.Tensor], packed: torch.Tensor) -> Any: ...

    def finish(self, handle: Any) -> torch.Tensor: ...

    def discard(self, handle: Any) -> None:
        """Release a submitted unit that will not be finished (error/cancel)."""
        ...

    def synchronize(self) -> None: ...

    def release(self, reason: str) -> None:
        """Drop prepared resources (replicas, pools) for a generation change."""
        ...


def supports_concurrency(backend: VaeTileBackend, batch_size: int) -> bool:
    """Apply the platform's batch/stream qualification to a concrete batch limit."""
    return backend.max_streams > 1 and (batch_size == 1 or backend.allow_batch_and_streams)


class EagerTileBackend:
    """Serial in-stream backend: PR1 behavior, N is always 1."""

    max_streams = 1
    enable_graph = False
    allow_batch_and_streams = False
    owns_output = False

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)

    def measure_costs(
        self,
        representatives: Mapping[Hashable, torch.Tensor],
        *,
        authorization: CaptureAuthorization,
        execute: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> VaeTileCostProfile:
        authorization.require_active()
        signatures = {}
        for sig, example in representatives.items():
            cost = 0
            output_bytes = 0
            if self.device.type != "cpu" and execute is not None:
                api = torch.get_device_module(self.device)
                self.synchronize()
                api.reset_peak_memory_stats(self.device)
                baseline = api.memory_allocated(self.device)
                with torch.inference_mode():
                    packed = example.detach().clone()
                    output = execute(packed)
                    owned = output.detach().clone()
                    self.synchronize()
                    cost = api.max_memory_allocated(self.device) - baseline
                    output_bytes = owned.nbytes
                    del packed, output, owned
            signatures[sig] = SignatureCost(cost, cost, output_bytes=output_bytes)
        return VaeTileCostProfile(shared_bytes=0, signatures=signatures, max_streams=1)

    def open(self, streams: int) -> None:
        if streams != 1:
            raise ValueError("EagerTileBackend only provides one slot")

    def submit(self, slot: int, execute: Callable[[torch.Tensor], torch.Tensor], packed: torch.Tensor) -> torch.Tensor:
        return execute(packed)

    def synchronize(self) -> None:
        if self.device.type != "cpu":
            torch.accelerator.current_stream(self.device).synchronize()

    def finish(self, handle: torch.Tensor) -> torch.Tensor:
        self.synchronize()
        return handle

    def discard(self, handle: Any) -> None:
        return None

    def release(self, reason: str) -> None:
        return None


@dataclass(frozen=True)
class _PackedBatch:
    tasks: tuple[TileTask, ...]
    tensor: torch.Tensor
    tile_batch_extents: tuple[int, ...]


@dataclass(frozen=True)
class _Unit:
    """One planned execution unit: a full or tail batch of one compatibility group."""

    signature: Hashable
    tasks: tuple[TileTask, ...]


@dataclass(frozen=True)
class _Prepared:
    generation: int
    selected_n: int
    replicas: Mapping[Hashable, int]
    report: AdmissionReport


class VaeTileRunner:
    """Per-device tile executor with compatible-tile batching and derived N."""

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

        self.runner_id = runner_id
        self.device = torch.device(device)
        self.execute_fn = execute_fn
        self.contract = contract
        self.limits = limits or VaeTileLimits()
        self.batch_axis = batch_axis
        self.backend: VaeTileBackend = backend or EagerTileBackend(self.device)
        self.generation = contract.weight_generation

        self._lock = Lock()
        self._closed = False
        self._cleanup_failed = False
        self._gate: DeviceSubmissionGate | None = None
        self._prepared: _Prepared | None = None
        self.last_run: dict[str, Any] = {}
        self.last_prepare_capture: dict[str, Any] = {}

        if self.limits.batch_size > 1 and not contract.batching_safe:
            raise ValueError("K>1 requires contract.batching_safe=True")
        if contract.concurrent_safe and self.backend.max_streams < 2:
            raise ValueError("concurrent_safe requires a backend with max_streams >= 2")
        if contract.capture_safe and not callable(getattr(self.backend, "capture_replicas", None)):
            raise ValueError("capture_safe requires a backend that implements capture_replicas()")
        if contract.capture_safe and not self.backend.enable_graph:
            raise ValueError("capture_safe requires backend.enable_graph=True")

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

    @property
    def selected_n(self) -> int:
        """Prepared stream count; 1 until an authorized preparation admitted more."""
        return 1 if self._prepared is None else self._prepared.selected_n

    @staticmethod
    def batch_key(task: TileTask) -> Hashable:
        """Compatibility key for simple single-tensor image tiles."""
        tensor = task.tensor
        if isinstance(tensor, list):
            raise ValueError("The runner does not pack structured/list tile tensors")
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 5 or tensor.shape[2] != 1:
            raise ValueError("The runner accepts image tiles shaped [B, C, 1, H, W] only")
        return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)

    def _unit_signature(self, tasks: Sequence[TileTask]) -> Hashable:
        """Actual packed full/tail shape; this is the admission/replica key."""
        first = tasks[0].tensor
        assert isinstance(first, torch.Tensor)
        extent = sum(t.tensor.shape[self.batch_axis] for t in tasks)  # type: ignore[union-attr]
        shape = list(first.shape)
        shape[self.batch_axis] = extent
        return packed_signature(shape, first.dtype, first.device)

    def _plan(self, tasks: Sequence[TileTask]) -> list[_Unit]:
        """Group compatible tasks and split into full K batches plus an unpadded tail."""
        groups: OrderedDict[Hashable, list[TileTask]] = OrderedDict()
        for task in tasks:
            groups.setdefault(self.batch_key(task), []).append(task)
        k = self.limits.batch_size
        units: list[_Unit] = []
        for group in groups.values():
            if k == 1 or len(group) == 1:
                chunks = [[task] for task in group]
            else:
                chunks = [group[i : i + k] for i in range(0, len(group), k)]
            for chunk in chunks:
                units.append(_Unit(self._unit_signature(chunk), tuple(chunk)))
        return units

    def _pack(self, tasks: Sequence[TileTask]) -> _PackedBatch:
        tensors = []
        extents: list[int] = []
        for task in tasks:
            tensor = task.tensor
            assert isinstance(tensor, torch.Tensor)
            if tensor.device != self.device:
                raise ValueError("Tile device does not match runner")
            tensors.append(tensor)
            extents.append(tensor.shape[self.batch_axis])
        packed = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=self.batch_axis)
        return _PackedBatch(tuple(tasks), packed, tuple(extents))

    def _unpack(self, output: torch.Tensor, packed: _PackedBatch) -> list[torch.Tensor]:
        if len(packed.tile_batch_extents) == 1:
            if self.backend.owns_output and not output.is_inference():
                return [output.detach()]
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

    def _derive_work(self, examples: Sequence[Sequence[TileTask]]) -> tuple[WorkShape, dict[Hashable, torch.Tensor]]:
        """Largest per-signature unit counts over bounded deployment examples."""
        units: dict[Hashable, int] = {}
        representatives: dict[Hashable, torch.Tensor] = {}
        for example in examples:
            per_example: Counter[Hashable] = Counter()
            for unit in self._plan(example):
                per_example[unit.signature] += 1
                if unit.signature not in representatives:
                    representatives[unit.signature] = self._pack(unit.tasks).tensor
            for sig, count in per_example.items():
                units[sig] = max(units.get(sig, 0), count)
        return WorkShape(units), representatives

    def prepare(
        self,
        examples: Sequence[Sequence[TileTask]],
        budget: VaeTileBudget,
        authorization: CaptureAuthorization,
        *,
        margin_ratio: float = 0.10,
        margin_bytes: int = 64 * 1024 * 1024,
    ) -> AdmissionReport:
        """Derive and fix N for this weight generation inside an authorized window.

        Raises :class:`VaeTileAdmissionError` when even N=1 does not fit; the
        runner then stays unprepared. No OOM-driven retries, no latency search.
        """
        authorization.require_active()
        with self._exclusive():
            self._check_live()
            if not examples:
                raise ValueError("prepare() needs at least one bounded example")
            work, representatives = self._derive_work(examples)
            self.last_prepare_capture = {}
            self._release("prepare")
            try:
                profile = self.backend.measure_costs(
                    representatives,
                    authorization=authorization,
                    execute=self._execute_tensor,
                )
                report = select_streams(
                    work,
                    profile,
                    budget,
                    concurrent_safe=self.contract.concurrent_safe,
                    qualified_cap=min(self.limits.max_streams, self.backend.max_streams),
                    margin_ratio=margin_ratio,
                    margin_bytes=margin_bytes,
                )
                if report.selected_n > 1 and not supports_concurrency(self.backend, self.limits.batch_size):
                    raise RuntimeError("Multi-stream batching is not combination-qualified on this backend")
                self.backend.open(report.selected_n)
                if self.contract.capture_safe:
                    capture = getattr(self.backend, "capture_replicas")
                    capture_report = capture(
                        representatives,
                        self._execute_tensor,
                        report.replicas,
                        authorization=authorization,
                    )
                    staging = sum(
                        count * profile.signatures[sig].replay_staging_bytes for sig, count in report.replicas.items()
                    )
                    observed_peak = (
                        capture_report["capture_peak_bytes"]
                        + profile.shared_bytes
                        + budget.peak_headroom_bytes
                        + work.retained_output_bytes(profile)
                        + staging
                    )
                    if observed_peak > budget.limit_bytes:
                        raise VaeTileAdmissionError(
                            f"Measured graph peak with headroom {observed_peak} exceeds budget {budget.limit_bytes}"
                        )
                    report = replace(report, measured_peak_bytes=observed_peak)
                    self.last_prepare_capture = capture_report
            except BaseException:
                self._release("prepare_failed")
                raise
            self._prepared = _Prepared(
                generation=self.generation,
                selected_n=report.selected_n,
                replicas=dict(report.replicas),
                report=report,
            )
            return report

    def run(self, tasks: list[TileTask]) -> list[tuple[int, torch.Tensor]]:
        """Execute local tile tasks and return owned ``(tile_id, tensor)`` pairs.

        Returns only after submitted device work completes. Failures propagate
        without an unconditional native retry. Never captures or profiles.
        """
        lease = self._gate.lease() if self._gate is not None else nullcontext()
        with lease, self._exclusive():
            self._check_live()
            if len({task.tile_id for task in tasks}) != len(tasks):
                raise ValueError("Duplicate tile IDs")
            return self._run_locked(tasks)

    def _admission_for(self, units: Sequence[_Unit]) -> tuple[int, Mapping[Hashable, int], str | None]:
        """Active slots, per-signature replica caps and fallback reason for one run."""
        prepared = self._prepared
        if prepared is None or prepared.generation != self.generation:
            return 1, {}, "unprepared"
        if any(unit.signature not in prepared.replicas for unit in units):
            return 1, {}, "signature_miss"
        ready = len(units)
        compatible = sum(prepared.replicas.values())
        return max(1, min(prepared.selected_n, ready, compatible)), prepared.replicas, None

    def _run_locked(self, tasks: list[TileTask]) -> list[tuple[int, torch.Tensor]]:
        units = self._plan(tasks)
        active_slots, replica_caps, fallback_reason = self._admission_for(units)
        if units and fallback_reason == "unprepared":
            self.backend.open(1)
        k = self.limits.batch_size

        in_flight: deque[tuple[int, Any, _PackedBatch, Hashable]] = deque()
        free_slots = list(range(active_slots))
        per_signature: Counter[Hashable] = Counter()
        outputs: dict[int, torch.Tensor] = {}
        stats = {"full": 0, "tail": 0, "max_in_flight": 0, "graph": 0}

        def retire_oldest() -> None:
            slot, handle, packed, signature = in_flight.popleft()
            try:
                raw = self.backend.finish(handle)
            except BaseException:
                self.backend.discard(handle)
                raise
            with torch.inference_mode(False):
                values = self._unpack(raw, packed)
            if len(values) != len(packed.tasks):
                raise RuntimeError("Unpack produced the wrong number of tiles")
            for task, value in zip(packed.tasks, values):
                outputs[task.tile_id] = value
            free_slots.append(slot)
            per_signature[signature] -= 1

        try:
            for unit in units:
                cap = replica_caps.get(unit.signature, 1)
                while not free_slots or per_signature[unit.signature] >= cap:
                    retire_oldest()
                packed = self._pack(unit.tasks)
                slot = free_slots.pop(0)
                with torch.inference_mode():
                    handle = self.backend.submit(slot, self._execute_tensor, packed.tensor)
                in_flight.append((slot, handle, packed, unit.signature))
                if getattr(handle, "replica", None) is not None:
                    stats["graph"] += 1
                del packed, handle
                per_signature[unit.signature] += 1
                stats["max_in_flight"] = max(stats["max_in_flight"], len(in_flight))
                if len(unit.tasks) == k:
                    stats["full"] += 1
                elif k > 1:
                    stats["tail"] += 1
            while in_flight:
                retire_oldest()
        finally:
            try:
                for _, handle, _, _ in in_flight:
                    self.backend.discard(handle)
            finally:
                self.backend.synchronize()

        self.last_run = {
            "tiles": len(tasks),
            "batch_size": k,
            "full_batches": stats["full"],
            "tail_batches": stats["tail"],
            "eager_batches": len(units) - stats["graph"],
            "graph_batches": stats["graph"],
            "units": len(units),
            "selected_n": self.selected_n,
            "active_slots": active_slots,
            "streams_used": stats["max_in_flight"],
            "prepared": self._prepared is not None and self._prepared.generation == self.generation,
            "generation": self.generation,
            "fallback_reason": fallback_reason,
            "mode": ("mixed" if stats["graph"] < len(units) else "graph") if stats["graph"] else "eager",
            "capture_peak_bytes": getattr(self.backend, "last_capture_peak_bytes", None),
        }
        return [(task.tile_id, outputs[task.tile_id]) for task in tasks]

    def invalidate(self, reason: str = "manual", generation: int | None = None) -> None:
        """Advance to a new weight generation and drop prepared state.

        The weight owner closes admission and drains active leases first (see
        ``VaeTileRuntime.weight_mutation``); a runner that is still executing
        here means that ordering was bypassed and is rejected, not waited on.
        Afterwards the runner serves serially (N=1, unprepared) until a new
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
