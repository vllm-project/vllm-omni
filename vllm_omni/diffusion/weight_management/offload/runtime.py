# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serialized Unit execution, ring scheduling, role-driven yielding and local cleanup."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from threading import Lock, get_ident
from typing import TYPE_CHECKING

import torch

from vllm_omni.platforms import current_omni_platform

from ..errors import RuntimeFault
from ..startup import ResourceLedger, fail_weight_runtime, weight_runtime_failed
from .plan import Transport, Trigger
from .ring import BlockRing
from .transfer import UnitTransfer, complete

if TYPE_CHECKING:
    from .plan import PlacementPlan

logger = logging.getLogger(__name__)


class UnifiedOffloadRuntime:
    """Own a transferred ledger and permit one local operation at a time."""

    def __init__(self, plan: PlacementPlan, transfer: UnitTransfer | None = None) -> None:
        """Prepare runtime state before the transaction transfers its ledger."""
        self._ledger: ResourceLedger | None = None
        self._lock = Lock()
        self._closed = False
        self._asleep = False
        self._transfer = transfer
        self._plan = plan
        self._execution_thread: int | None = None
        self._last_component: str | None = None
        self._depths = dict.fromkeys(plan.units, 0)
        self._active_streaming: str | None = None
        self._unavailable: str | None = None
        self._rings = (
            {transport: BlockRing(plan, transport, transfer) for transport in plan.rings}
            if transfer is not None
            else {}
        )

    def grad_mode(self) -> AbstractContextManager[None]:
        """Preserve ring/HSDP version counters; use inference mode for module paths."""
        return (
            torch.no_grad()
            if self._plan.rings or any(c.hsdp_managed for c in self._plan.components.values())
            else torch.inference_mode()
        )

    def _require_execution(self, component: str, path: str) -> None:
        """Authorize hooks only on the thread owning the active execution scope."""
        self._require_live()
        if self._execution_thread != get_ident():
            raise RuntimeFault("managed module called outside runtime.execution()", component=component, where=path)

    def _yield_component(self, component: str) -> None:
        """Release an idle component and empty allocator cache once after its Units."""
        if self._transfer is None:
            return
        released = False
        for unit_id in self._plan.components[component].units:
            if self._depths[unit_id]:
                raise RuntimeFault("cannot yield an executing Unit", component=component, where=unit_id)
            if self._transfer.resident(unit_id):
                self._transfer.release(unit_id)
                released = True
        if released and not self._transfer.unsafe_assembly:
            current_omni_platform.empty_cache()

    def use_component(self, component: str, path: str) -> None:
        """Yield all local victims before recording a changed component use."""
        self._require_execution(component, path)
        self._switch_component(component, path)

    def _switch_component(self, component: str, path: str) -> None:
        """Check all victims before yielding any of them."""
        if self._transfer is None or component == self._last_component:
            return
        victims = {
            self._plan.units[unit_id].component
            for unit_id, yielders in self._plan.yielders.items()
            if component in yielders and self._transfer.resident(unit_id)
        }
        for victim in victims:
            if any(self._depths[unit_id] for unit_id in self._plan.components[victim].units):
                raise RuntimeFault(
                    f"component {component!r} cannot yield executing component {victim!r}",
                    component=component,
                    where=path,
                )
        if victims and current_omni_platform.is_graph_capturing():
            raise RuntimeFault("component yielding is unavailable during capture", component=component, where=path)
        for victim in sorted(victims):
            self._yield_component(victim)
        self._last_component = component

    def enter_unit(self, unit_id: str, path: str, *, embedding_ids: torch.Tensor | None = None) -> torch.Tensor | None:
        """Authorize a managed owner, load ready bytes and balance nested Unit depth.

        Ring Units are globally exclusive across Transports. A failed prefetch
        recovers immediately because HookRegistry has not yet entered this hook.
        """
        unit = self._plan.units[unit_id]
        self._require_execution(unit.component, path)
        if current_omni_platform.is_graph_capturing():
            raise RuntimeFault("managed Unit use is unavailable during capture", component=unit.component, where=path)
        if unit.trigger is Trigger.RING and self._active_streaming not in (None, unit_id):
            raise RuntimeFault(
                f"streaming Unit {unit_id!r} cannot enter while {self._active_streaming!r} is active",
                component=unit.component,
                where=path,
            )
        self._switch_component(unit.component, path)
        rows = None
        assert self._transfer is not None
        if unit.trigger is Trigger.RING:
            ring = self._rings[unit.transport]
            if self._active_streaming == unit_id:
                if ring.position(unit_id) is None:
                    raise RuntimeFault("nested streaming Unit is not resident", component=unit.component, where=path)
            else:
                try:
                    ring.enter(unit_id)
                except BaseException as exc:
                    self._recover_rings(exc)
                    raise
                self._active_streaming = unit_id
        elif embedding_ids is not None:
            rows = torch.nn.functional.embedding(embedding_ids.cpu(), self._transfer.record(unit_id).sources[0])
            rows = rows.to(embedding_ids.device)
        else:
            gathered = self._rings.get(Transport.ALLGATHER)
            if (
                unit_id in self._transfer.ring_borrowers
                and self._active_streaming is None
                and not self._transfer.resident(unit_id)
                and (gathered is None or gathered.at_boundary())
            ):
                self._transfer.drain()
                self._clear_rings()
                self._transfer.load(unit_id, borrow_rings=True)
            else:
                self._transfer.load(unit_id)
        self._depths[unit_id] += 1
        return rows

    def exit_unit(self, unit_id: str) -> None:
        """Leave exactly one successful pre-forward entry, including exceptional exits."""
        if self._depths[unit_id] <= 0:
            raise RuntimeFault("module Unit depth underflow", where=unit_id)
        self._depths[unit_id] -= 1
        unit = self._plan.units[unit_id]
        if unit.trigger is Trigger.RING and self._depths[unit_id] == 0:
            try:
                self._rings[unit.transport].exit(unit_id)
            finally:
                self._active_streaming = None

    def _clear_rings(self, transport: Transport | None = None, *, keep_done: bool = False) -> None:
        """Reset selected drained rings and continue cleanup after a detachment failure."""
        complete(
            partial(ring.clear, keep_done=keep_done)
            for kind, ring in self._rings.items()
            if transport is None or kind is transport
        )

    def _recover_rings(self, failure: BaseException) -> None:
        """Drain and clear failed ring entry without yielding an enclosing use Unit."""
        if self._transfer is not None:
            try:
                self._transfer.prepare_failure(str(failure))
                self._transfer.drain()
            except BaseException as exc:
                self._unavailable = str(exc)
                logger.exception("runtime transfer recovery failed")
            if self._transfer.unsafe_assembly:
                self._unavailable = str(failure)
        try:
            self._clear_rings()
        except BaseException as exc:
            self._unavailable = str(exc)
            logger.exception("runtime ring recovery failed")

    def _recover(self, failure: BaseException) -> None:
        """Reset an escaping execution without replacing its original forward error."""
        self._recover_rings(failure)
        self._active_streaming = None
        self._depths = dict.fromkeys(self._plan.units, 0)
        try:
            self._yield_all()
        except BaseException:
            logger.exception("runtime forward recovery failed")

    def _yield_all(self) -> None:
        """Attempt all local releases and preserve cleanup cancellation precedence."""
        try:
            complete((partial(self._yield_component, name) for name in self._plan.components), log_secondary=logger)
        except Exception as exc:
            raise RuntimeFault("module release cleanup failed") from exc
        finally:
            self._last_component = None

    @contextmanager
    def _operation(self, *, closing: bool = False) -> Iterator[None]:
        """Reject overlapping lifecycle/execution operations without waiting."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeFault("resident runtime is already executing or changing state")
        try:
            if not closing:
                self._require_live()
            yield
        finally:
            self._lock.release()

    def _require_live(self) -> None:
        """Reject operations before ledger transfer or after terminal close."""
        if self._closed or self._ledger is None:
            raise RuntimeFault("resident runtime is closed or uncommitted")
        if self._unavailable is not None:
            raise RuntimeFault(f"runtime is unavailable after: {self._unavailable}")
        if weight_runtime_failed():
            raise RuntimeFault("weight runtime failed; restart the process")

    @contextmanager
    def execution(self) -> Iterator[None]:
        """Hold the execution lock and preserve any original forward exception."""
        with self._operation():
            if self._asleep:
                raise RuntimeFault("resident runtime is asleep")
            self._execution_thread = get_ident()
            collective_start = 0 if self._transfer is None else self._transfer.collective_count
            try:
                yield
                self._require_live()
                if self._active_streaming is not None or any(self._depths.values()):
                    raise RuntimeFault("execution ended with an active Unit or nonzero depth")
                if self._transfer is not None and self._transfer.collective_count != collective_start:
                    self._transfer.finish_assembly()
                self._clear_rings(Transport.ALLGATHER, keep_done=True)
            except BaseException as exc:
                if self._transfer is not None and self._transfer.collective_count != collective_start:
                    if self._unavailable is None:
                        self._unavailable = str(exc)
                    fail_weight_runtime(str(exc))
                self._recover(exc)
                raise
            finally:
                self._execution_thread = None

    def before_sleep(self) -> None:
        """Drain and clear transient bindings while retaining host and fixed allocations."""
        with self._operation():
            if self._asleep:
                raise RuntimeFault("resident runtime is already asleep")
            if self._transfer is not None:
                self._transfer.drain()
            self._clear_rings()
            self._yield_all()
            current_omni_platform.empty_cache()
            self._asleep = True

    def after_wake(self) -> None:
        """Resume service after the weights pool restores permanent allocations."""
        with self._operation():
            if not self._asleep:
                raise RuntimeFault("resident runtime is not asleep")
            self._asleep = False

    def close(self) -> None:
        """Release local resources once, rejecting an active execution."""
        with self._operation(closing=True):
            if self._closed:
                return
            self._closed = True
            self._active_streaming = None
            self._last_component = None
            ledger, self._ledger = self._ledger, None
            try:
                if ledger is not None:
                    ledger.close()
            finally:
                self._transfer = None
                self._rings.clear()
                self._depths.clear()
                from ..observability import record_device_resources

                record_device_resources()
