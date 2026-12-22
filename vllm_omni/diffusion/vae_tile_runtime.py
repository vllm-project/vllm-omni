# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Gate device submissions, authorize calibration and invalidate runners on weight changes."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm_omni.diffusion.vae_tile_admission import VaeTileAdmissionError, VaeTileBudget

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
    from vllm_omni.diffusion.vae_tile_runner import VaeTileRunner

DEFAULT_DRAIN_TIMEOUT_S = 60.0
DEFAULT_MARGIN_RATIO = 0.10
DEFAULT_MARGIN_BYTES = 64 * 1024 * 1024


class VaeTileGateClosedError(RuntimeError):
    """A submitter tried to enter while a preparation window or mutation is open."""


class VaeTileDrainTimeoutError(TimeoutError):
    """In-flight leases did not drain in time; the gate has been reopened."""


class CaptureAuthorization:
    """Gate-bound capture permission, revoked before submissions resume."""

    def __init__(self, reason: str, gate: DeviceSubmissionGate) -> None:
        self._gate = gate
        self.reason = reason
        self._active = True
        self._owner = threading.get_ident()

    @property
    def active(self) -> bool:
        return self._active

    def require_active(self, gate: DeviceSubmissionGate | None = None) -> None:
        if gate is not None and gate is not self._gate:
            raise RuntimeError("Capture authorization belongs to a different gate")
        if not self._active:
            raise RuntimeError(
                f"Capture authorization for '{self.reason}' was revoked; serving-time capture is not allowed"
            )
        if threading.get_ident() != self._owner:
            raise RuntimeError("Capture authorization is bound to the thread that opened the window")

    def _revoke(self) -> None:
        self._active = False


@dataclass(frozen=True, eq=False)
class GateClosure:
    """Handle for an explicitly opened closure (used across RPC boundaries)."""

    reason: str


class DeviceSubmissionGate:
    """Shared-lease / exclusive-closure gate for one device's submitters.

    ``lease()`` never blocks: if a closure is open it raises
    :class:`VaeTileGateClosedError`, which cannot deadlock a single-threaded RPC loop
    that holds a weight-update session open across calls. A thread that already
    holds a lease may nest further leases (the runner inside ``execute_model``)
    even while a closure is draining.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._leases = 0
        self._exclusive = False
        self._closure: GateClosure | None = None
        self._tls = threading.local()

    @property
    def closed_reason(self) -> str | None:
        with self._cond:
            return None if self._closure is None else self._closure.reason

    @contextmanager
    def lease(self) -> Iterator[None]:
        """Only the outermost submission on each thread participates in draining."""
        if getattr(self._tls, "leased", False):
            if self._exclusive:
                raise VaeTileGateClosedError("Cannot nest a submission inside an exclusive window")
            yield
            return
        with self._cond:
            if self._closure is not None:
                raise VaeTileGateClosedError(f"Device submissions are closed for '{self._closure.reason}'")
            self._leases += 1
        self._tls.leased = True
        try:
            yield
        finally:
            self._tls.leased = False
            with self._cond:
                self._leases -= 1
                if self._closure is not None:
                    self._cond.notify_all()

    def close(
        self,
        reason: str,
        *,
        timeout: float | None = DEFAULT_DRAIN_TIMEOUT_S,
        drain_hooks: Sequence[Callable[[float | None], None]] = (),
    ) -> GateClosure:
        """Block new submissions, then drain in-flight leases and extra work.

        ``drain_hooks`` cover work that does not hold a lease (for example the
        Worker's asynchronous output / D2H copies). On failure the gate reopens.
        """
        own = int(getattr(self._tls, "leased", False))
        with self._cond:
            if self._closure is not None:
                raise RuntimeError(f"Gate already closed for '{self._closure.reason}'; cannot close for '{reason}'")
            closure = GateClosure(reason)
            self._closure = closure
        try:
            deadline = None if timeout is None else time.monotonic() + timeout
            with self._cond:
                remaining = None if deadline is None else deadline - time.monotonic()
                if not self._cond.wait_for(lambda: self._leases <= own, remaining):
                    raise VaeTileDrainTimeoutError(
                        f"{self._leases - own} submission lease(s) still active after {timeout}s "
                        f"while closing for '{reason}'"
                    )
                self._exclusive = True
            for hook in drain_hooks:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                hook(remaining)
        except BaseException:
            self.reopen(closure)
            raise
        return closure

    def reopen(self, closure: GateClosure) -> None:
        with self._cond:
            if self._closure is closure:
                self._exclusive = False
                self._closure = None

    @contextmanager
    def closed(
        self,
        reason: str,
        *,
        timeout: float | None = DEFAULT_DRAIN_TIMEOUT_S,
        drain_hooks: Sequence[Callable[[float | None], None]] = (),
    ) -> Iterator[GateClosure]:
        closure = self.close(reason, timeout=timeout, drain_hooks=drain_hooks)
        try:
            yield closure
        finally:
            self.reopen(closure)

    @contextmanager
    def authorize_capture(
        self,
        reason: str,
        *,
        timeout: float | None = DEFAULT_DRAIN_TIMEOUT_S,
        drain_hooks: Sequence[Callable[[float | None], None]] = (),
    ) -> Iterator[CaptureAuthorization]:
        """Close, drain, then issue authorization; revoke before reopening."""
        with self.closed(reason, timeout=timeout, drain_hooks=drain_hooks):
            authorization = CaptureAuthorization(reason, self)
            try:
                yield authorization
            finally:
                authorization._revoke()


@dataclass
class _Registration:
    gate: DeviceSubmissionGate
    allocation: tuple[CaptureAuthorization, VaeTileBudget] | None = None
    revoked: bool = False


@dataclass
class _Entry:
    runner: VaeTileRunner
    registration: _Registration
    examples: Callable[[], Sequence[Sequence[TileTask]]]


class VaeTileRuntime:
    """Per-device Worker runtime: gate, budget, preparation and generations."""

    def __init__(
        self,
        *,
        gate: DeviceSubmissionGate | None = None,
        generation: int = 0,
        margin_ratio: float = DEFAULT_MARGIN_RATIO,
        margin_bytes: int = DEFAULT_MARGIN_BYTES,
    ) -> None:
        self.gate = gate or DeviceSubmissionGate()
        self.generation = generation
        self.margin_ratio = margin_ratio
        self.margin_bytes = margin_bytes
        self.budget: VaeTileBudget | None = None
        self._entries: dict[str, _Entry] = {}
        self._drain_hooks: list[Callable[[float | None], None]] = []
        self._lock = threading.Lock()
        self._mutation: GateClosure | None = None
        self.last_prepare: dict[str, Any] = {}

    def set_budget(self, budget: VaeTileBudget) -> None:
        """Revoke execution on tighter budgets, retaining resources until the next drain."""
        with self.gate.lease(), self._lock:
            old = self.budget
            if old is not None and (
                budget.limit_bytes < old.limit_bytes or budget.peak_headroom_bytes > old.peak_headroom_bytes
            ):
                for entry in self._entries.values():
                    entry.registration.revoked = True
            self.budget = budget

    def add_drain_hook(self, hook: Callable[[float | None], None]) -> None:
        """Register work to complete after leases drain (e.g. async output copies)."""
        self._drain_hooks.append(hook)

    def register(self, runner: VaeTileRunner, examples: Callable[[], Sequence[Sequence[TileTask]]]) -> None:
        """Register a runner with the bounded examples used to prepare it."""
        with self.gate.lease(), self._lock:
            if runner.runner_id in self._entries:
                raise ValueError(f"Runner '{runner.runner_id}' is already registered")
            registration = runner.attach_gate(self.gate, generation=self.generation)
            self._entries[runner.runner_id] = _Entry(runner, registration, examples)

    def unregister_many(self, identities: set[str]) -> None:
        self._retire(identities)

    def _retire(self, identities: set[str] | None) -> None:
        with self._lock:
            if not self._entries or (identities is not None and identities.isdisjoint(self._entries)):
                return

        with self.gate.closed("vae_tile_retire", drain_hooks=self._drain_hooks):
            with self._lock:
                entries = [
                    (name, entry) for name, entry in self._entries.items() if identities is None or name in identities
                ]
            errors: list[Exception] = []
            for name, entry in entries:
                try:
                    entry.runner.close()
                except Exception as exc:
                    errors.append(exc)
                else:
                    with self._lock:
                        del self._entries[name]
            if errors:
                raise errors[0]

    def submission(self):
        """Lease for any device submitter (inference, copies, tile runner)."""
        return self.gate.lease()

    def prepare(self, *, timeout: float | None = DEFAULT_DRAIN_TIMEOUT_S) -> dict[str, Any]:
        """Drain submissions and admit registered runners under one shared budget."""
        if self.budget is None:
            raise RuntimeError("VaeTileRuntime budget is not set; the Worker must assign a per-device budget first")
        prepared: dict[str, dict[str, Any]] = {}
        failed: dict[str, dict[str, Any]] = {}
        with self.gate.authorize_capture("vae_tile_prepare", timeout=timeout, drain_hooks=self._drain_hooks) as auth:
            with self._lock:
                budget = self.budget
                entries = dict(self._entries)
            for entry in entries.values():
                entry.runner.check_live()
            reservations = {
                name: report.budget_charge_bytes
                for name, entry in entries.items()
                if (report := entry.runner.prepared_report) is not None
            }
            for name, entry in entries.items():
                reservations.pop(name, None)
                available = max(0, budget.limit_bytes - sum(reservations.values()))
                allocation = VaeTileBudget(available, budget.peak_headroom_bytes)
                entry.registration.allocation = (auth, allocation)
                try:
                    report = entry.runner.prepare(
                        entry.examples,
                        allocation,
                        auth,
                        margin_ratio=self.margin_ratio,
                        margin_bytes=self.margin_bytes,
                    )
                except VaeTileAdmissionError as exc:
                    failed[name] = {"error": str(exc), "report": None if exc.report is None else exc.report.as_dict()}
                else:
                    entry.registration.revoked = False
                    reservations[name] = report.budget_charge_bytes
                    prepared[name] = report.as_dict()
                finally:
                    entry.registration.allocation = None
        self.last_prepare = {"generation": self.generation, "prepared": prepared, "failed": failed}
        return self.last_prepare

    def begin_weight_mutation(self, reason: str, *, timeout: float | None = DEFAULT_DRAIN_TIMEOUT_S) -> GateClosure:
        """Block admission and drain active leases before weights change.

        For sessions that span RPC calls (``start_weight_update`` ...
        ``finish_weight_update``). Pair with :meth:`end_weight_mutation`.
        """
        with self._lock:
            if self._mutation is not None:
                raise RuntimeError(f"A weight mutation for '{self._mutation.reason}' is already open")
        closure = self.gate.close(reason, timeout=timeout, drain_hooks=self._drain_hooks)
        with self._lock:
            self._mutation = closure
        return closure

    def end_weight_mutation(self, closure: GateClosure | None = None) -> int:
        """Advance the generation, invalidate runners, then resume admission.

        Always advances: after a failed or aborted write the weights may already
        be partially changed, and a stable address does not prove they are not.
        """
        with self._lock:
            if self._mutation is None:
                raise RuntimeError("No weight mutation is open")
            open_closure = self._mutation
            if closure is not None and closure is not open_closure:
                raise RuntimeError("Closure does not match the open weight mutation")
            self._mutation = None
            entries = list(self._entries.values())
        try:
            self.generation += 1
            errors: list[BaseException] = []
            for entry in entries:
                try:
                    entry.runner.invalidate(open_closure.reason, self.generation)
                except BaseException as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]
        finally:
            self.gate.reopen(open_closure)
        return self.generation

    @contextmanager
    def weight_mutation(self, reason: str, *, timeout: float | None = DEFAULT_DRAIN_TIMEOUT_S) -> Iterator[GateClosure]:
        closure = self.begin_weight_mutation(reason, timeout=timeout)
        try:
            yield closure
        finally:
            self.end_weight_mutation(closure)

    @property
    def has_runners(self) -> bool:
        with self._lock:
            return bool(self._entries)

    @property
    def mutation_open(self) -> bool:
        with self._lock:
            return self._mutation is not None

    def close(self) -> None:
        self._retire(None)
