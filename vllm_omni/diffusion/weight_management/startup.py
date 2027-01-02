# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Selector, process state, resource ledger, and startup driver (RFC 01)."""

from __future__ import annotations

import ctypes
import enum
import gc
import logging
import secrets
import traceback
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from threading import Lock
from typing import TYPE_CHECKING, Any

from vllm_omni.diffusion.weight_management.errors import (
    BackendUnavailableError,
    ConfigError,
    LifecycleError,
    WeightManagementError,
    wrap_step_error,
)
from vllm_omni.diffusion.weight_management.interfaces import (
    ExecutionOffloadFacts,
    LoadState,
    ParallelCoordinate,
    RankCoordinates,
    RankFingerprints,
    WeightBackend,
)

if TYPE_CHECKING:
    from torch import nn

    from vllm_omni.diffusion.weight_management.components import ComponentCatalog
    from vllm_omni.diffusion.weight_management.group import GroupConfirmation
    from vllm_omni.diffusion.weight_management.interfaces import (
        Elections,
        HostStorage,
        HostWeightManager,
        Loader,
        LoadTransaction,
        Offloader,
        OffloadRuntime,
        StartupContext,
        Topology,
    )

logger = logging.getLogger(__name__)

_runtime_failure: str | None = None
_device_quarantine: list[tuple[object, ...]] = []
_retain_until_exit = ctypes.PYFUNCTYPE(None, ctypes.py_object)(("Py_IncRef", ctypes.pythonapi))


def fail_weight_runtime(reason: str, retained: tuple[object, ...] = ()) -> None:
    """Reject reuse and deliberately leak unsafe device owners until process exit.

    The unmatched CPython reference outlives module globals and native pool
    shutdown callbacks, which must not free a pending collective's targets.
    """
    global _runtime_failure
    if _runtime_failure is None:
        _runtime_failure = reason
        logger.error("Weight runtime failed after collective participation: %s", reason)
    if retained:
        _device_quarantine.append(retained)
        _retain_until_exit(retained)


def weight_runtime_failed() -> bool:
    """Report terminal collective-order failure without probing the device."""
    return _runtime_failure is not None


def require_healthy_weight_process() -> None:
    """Reject another engine in a process whose collective order is untrusted."""
    if _runtime_failure is not None:
        raise LifecycleError(f"weight runtime failed; restart the process: {_runtime_failure}")


def parse_weight_backend(value: object) -> WeightBackend:
    """Validate the implementation selector, retaining legacy as the default."""
    if value is None:
        return WeightBackend.LEGACY
    if isinstance(value, str):
        try:
            return WeightBackend(value)
        except ValueError:
            pass
    raise ConfigError(
        f"weight_backend must be 'legacy' or 'unified', got {value!r}",
        fix="use --weight-backend legacy",
    )


def is_unified(config: object) -> bool:
    """Check whether a config explicitly selects the unified implementation."""
    value = getattr(config, "weight_backend", None)
    return isinstance(value, str) and parse_weight_backend(value) is WeightBackend.UNIFIED


def execution_offload_facts(config: object) -> ExecutionOffloadFacts:
    """Return offload facts for legacy or unified configuration."""
    if is_unified(config):
        from vllm_omni.diffusion.weight_management.policy import cached_policy

        policy = cached_policy(config)
        if policy is not None:
            return policy.execution_facts()

        return ExecutionOffloadFacts(
            enabled=False,
            weight_collectives=False,
            text_encoder_allgather=False,
            whole_component_offload=False,
            pin_memory=bool(getattr(config, "pin_cpu_memory", True)),
            host_runtime=getattr(config, "host_weight_runtime_mode", "disabled") != "disabled",
        )
    from vllm_omni.diffusion.offloader.config import (
        DIT_COMPONENT,
        TEXT_ENCODER_COMPONENT,
        OffloadStrategy,
        host_weight_runtime_enabled,
        resolve_offload,
    )

    resolved = resolve_offload(config)
    return ExecutionOffloadFacts(
        enabled=resolved.strategy is not OffloadStrategy.NONE,
        weight_collectives=resolved.any_allgather,
        text_encoder_allgather=resolved.offloads(TEXT_ENCODER_COMPONENT)
        and resolved.uses_allgather(TEXT_ENCODER_COMPONENT),
        whole_component_offload=resolved.strategy is OffloadStrategy.MODEL_LEVEL,
        requires_version_counters=resolved.strategy
        in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE),
        layerwise=resolved.strategy in (OffloadStrategy.LAYER_WISE, OffloadStrategy.DISTRIBUTED_LAYER_WISE),
        distributed_layerwise=resolved.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        dit_only=resolved.components == {DIT_COMPONENT},
        pin_memory=resolved.pin_memory,
        resident_layers=resolved.resident_layers,
        host_runtime=host_weight_runtime_enabled(config),
    )


_process_owners: dict[int, tuple[weakref.ref[object] | None, int | None, WeightBackend]] = {}
_process_lock = Lock()


def _prune_dead_owners() -> None:
    """Discard selectors belonging to owners that have been collected."""
    for owner_id in [k for k, (ref, _, _) in _process_owners.items() if ref is not None and ref() is None]:
        _process_owners.pop(owner_id, None)


def set_process_weight_backend(value: WeightBackend, *, owner: object) -> bool:
    """Claim the selector and return whether this is the first live worker."""
    require_healthy_weight_process()
    value = parse_weight_backend(value)
    owner_id = id(owner)
    stage_id = getattr(owner, "stage_id", None)
    try:
        ref: weakref.ref[object] | None = weakref.ref(owner)
    except TypeError:
        ref = None
    with _process_lock:
        _prune_dead_owners()
        for current_id, (_, current_stage, current_value) in _process_owners.items():
            if current_id != owner_id and current_value is not value:
                raise ConfigError(
                    f"stage {stage_id} selects {value.value!r}, but "
                    f"stage {current_stage} already owns {current_value.value!r} "
                    "in this process",
                    fix="use the same weight_backend for all workers in one process",
                )
        _process_owners[owner_id] = (ref, stage_id, value)
        return len(_process_owners) == 1


def clear_process_weight_backend(*, owner: object) -> None:
    """Remove the process selector registered by this owner."""
    with _process_lock:
        _process_owners.pop(id(owner), None)


def process_weight_backend() -> WeightBackend:
    """Return the live process selector, defaulting to legacy without owners."""
    with _process_lock:
        _prune_dead_owners()
        return next((value for _, _, value in _process_owners.values()), WeightBackend.LEGACY)


class ResourceKind(enum.IntEnum):
    """Resource categories, closed in ascending order (RFC 01 section 5.2)."""

    EXECUTION = 1  # stop accepting new executions
    INFLIGHT = 2  # wait for device copies and collectives to finish
    HOOKS = 3  # remove hooks and model references
    DEVICE = 4  # device slots, events, streams, collective workspaces
    REGISTRATION = 5  # undo memory registration
    STAGING = 6  # release the staging area
    PLACEHOLDER = 7  # repoint parameters at placeholders
    HOST_STORAGE = 8  # close this process's host storage mapping


@dataclass
class _LedgerEntry:
    """One retained resource and its kind-specific close callback."""

    handle: object
    kind: ResourceKind
    close: Callable[[], None]


class ResourceLedger:
    """Resources owned by one startup transaction or one ``OffloadRuntime``.

    Every resource handle is registered exactly once (by object identity).  The
    ledger owns the handle until it is handed over to an owner outside the
    ledger (:meth:`hand_over`) or moved to another ledger (:meth:`transfer`).

    :meth:`close` releases the remaining entries in ``ResourceKind`` order and,
    within one kind, in reverse registration order.  Closing is idempotent: the
    second call does nothing, and every callback runs at most once even when one
    of them fails.  A failing close callback does not stop the other callbacks;
    after all of them have run, one :class:`LifecycleError` reports the ordinary
    failures with the first one as ``__cause__``.  A cancellation
    (``KeyboardInterrupt``, ``SystemExit`` or another ``BaseException`` that is
    not an ``Exception``) is re-raised in its own type once the remaining
    callbacks have run, and takes precedence over ordinary failures.
    """

    def __init__(self) -> None:
        """Create a mutable ledger that has not transferred ownership."""
        self._entries: list[_LedgerEntry] = []
        self._closed = False
        self._transferred = False

    def register(self, handle: object, kind: ResourceKind, close: Callable[[], None]) -> None:
        """Register one resource handle; registering the same handle twice is an error."""
        self._check_mutable("register")
        if any(entry.handle is handle for entry in self._entries):
            raise LifecycleError(
                "resource handle is already registered in this ledger",
                where="ResourceLedger.register",
            )
        self._entries.append(_LedgerEntry(handle=handle, kind=kind, close=close))

    def hand_over(self, handle: object) -> None:
        """Remove one entry and hand the handle over to an owner outside the ledger."""
        self._check_mutable("hand_over")
        for index, entry in enumerate(self._entries):
            if entry.handle is handle:
                del self._entries[index]
                return
        raise LifecycleError(
            "resource handle is not registered in this ledger",
            where="ResourceLedger.hand_over",
        )

    def transfer(self) -> ResourceLedger:
        """Move every entry into a new ledger and leave this ledger empty."""
        if self._closed:
            raise LifecycleError(
                "cannot transfer resources after the ledger is closed",
                where="ResourceLedger.transfer",
            )
        if self._transferred:
            raise LifecycleError(
                "resource ledger was already transferred",
                where="ResourceLedger.transfer",
            )
        target = ResourceLedger()
        target._entries = self._entries
        self._entries = []
        self._transferred = True
        return target

    def close(self) -> None:
        """Close every remaining resource; safe to call more than once.

        The ledger is marked closed and emptied before the first callback runs, so
        every registered callback runs exactly once even when one of them raises or
        is interrupted, and a retried ``close()`` cannot run a callback twice.
        """
        if self._closed:
            return
        self._closed = True
        entries = self._entries
        self._entries = []

        # ResourceKind ascending, then reverse registration order inside one kind.
        ordered = sorted(enumerate(entries), key=lambda item: (int(item[1].kind), -item[0]))
        failures: list[tuple[_LedgerEntry, BaseException]] = []
        for _, entry in ordered:
            try:
                entry.close()
            except BaseException as close_error:  # noqa: BLE001 - every callback must run
                failures.append((entry, close_error))

        if not failures:
            return

        # A cancellation keeps its own type and wins over ordinary cleanup failures:
        # RFC 01 section 6.2 requires ``KeyboardInterrupt``/``SystemExit`` to bypass
        # confirmation and stop the worker immediately, which a ``LifecycleError``
        # wrapper would prevent.  Ordinary failures are logged instead of raised.
        cancellation = next(((entry, exc) for entry, exc in failures if not isinstance(exc, Exception)), None)
        first_entry, first_error = failures[0] if cancellation is None else cancellation
        for entry, exc in failures:
            if exc is first_error:
                continue
            logger.error(
                "resource close callback failed (kind=%s): %s",
                entry.kind.name,
                exc,
                exc_info=exc,
            )
        if cancellation is not None:
            logger.error(
                "resource close was interrupted by %s while closing %s; "
                "the remaining callbacks were attempted and the interruption is re-raised",
                type(first_error).__name__,
                first_entry.kind.name,
                exc_info=first_error,
            )
            raise first_error
        raise LifecycleError(
            f"{len(failures)} resource close callback(s) failed; "
            f"first failure was {first_entry.kind.name}: {type(first_error).__name__}: {first_error}",
            where="ResourceLedger.close",
        ) from first_error

    def _check_mutable(self, action: str) -> None:
        """Reject mutations after resource ownership closes or transfers."""
        if self._closed:
            raise LifecycleError(
                f"cannot {action} resources after the ledger is closed",
                where=f"ResourceLedger.{action}",
            )
        if self._transferred:
            raise LifecycleError(
                f"cannot {action} resources after the ledger was transferred",
                where=f"ResourceLedger.{action}",
            )


_VALID_TRANSITIONS: dict[LoadState | None, frozenset[LoadState]] = {
    None: frozenset({LoadState.STRUCTURE_READY, LoadState.FAILED}),
    LoadState.STRUCTURE_READY: frozenset({LoadState.PLANNED, LoadState.FAILED}),
    LoadState.PLANNED: frozenset({LoadState.SOURCES_PREPARED, LoadState.FAILED}),
    LoadState.SOURCES_PREPARED: frozenset({LoadState.ADMITTED, LoadState.FAILED}),
    LoadState.ADMITTED: frozenset({LoadState.TRANSACTION_READY, LoadState.FAILED}),
    LoadState.TRANSACTION_READY: frozenset({LoadState.WEIGHTS_READY, LoadState.FAILED}),
    LoadState.WEIGHTS_READY: frozenset({LoadState.FINALIZED, LoadState.FAILED}),
    LoadState.FINALIZED: frozenset({LoadState.COMMITTED, LoadState.FAILED}),
    LoadState.COMMITTED: frozenset({LoadState.IN_SERVICE, LoadState.FAILED, LoadState.CLOSED}),
    LoadState.IN_SERVICE: frozenset({LoadState.CLOSED}),
    LoadState.FAILED: frozenset(),
    LoadState.CLOSED: frozenset(),
}


def _transition(current: LoadState | None, target: LoadState) -> LoadState:
    """Validate a state transition before publishing its target state."""
    if target not in _VALID_TRANSITIONS[current]:
        raise LifecycleError(
            f"illegal weight runtime state transition {current} -> {target}",
            where="LoadState",
        )
    return target


class WeightRuntime:
    """Service-time handle returned by :func:`run_unified_startup`."""

    def __init__(
        self,
        *,
        state: LoadState,
        model: nn.Module,
        catalog: ComponentCatalog,
        runtime: OffloadRuntime,
    ) -> None:
        """Take ownership of a committed model, catalog and execution runtime."""
        self.state = state
        self.model: nn.Module | None = model
        self.catalog: ComponentCatalog | None = catalog
        self.runtime: OffloadRuntime | None = runtime

    def mark_in_service(self) -> None:
        """Advance a committed handle after engine admission succeeds."""
        self.state = _transition(self.state, LoadState.IN_SERVICE)

    def close(self) -> None:
        """Close runtime locally, discard references, and enter ``CLOSED``. Idempotent."""
        if self.state is LoadState.CLOSED:
            return
        runtime = self.runtime
        self.runtime = None
        self.model = None
        self.catalog = None
        try:
            if runtime is not None:
                runtime.close()
        finally:
            self.state = LoadState.CLOSED


def _attach_context(err: WeightManagementError, ctx: StartupContext) -> WeightManagementError:
    """Fill missing stage and rank context without replacing error details."""
    if err.stage_id is None:
        err.stage_id = getattr(ctx.od_config, "stage_id", None)
    if err.rank is None:
        err.rank = ctx.rank
    if err.world_size is None:
        err.world_size = ctx.world_size
    return err


def _close_owner(owner: object | None) -> None:
    """Abort a partial owner when supported, otherwise close it."""
    if owner is None:
        return
    if hasattr(owner, "abort"):
        owner.abort()
    elif hasattr(owner, "close"):
        owner.close()


def _local_coordinates(ctx: StartupContext) -> RankCoordinates:
    """Read initialized parallel coordinates or construct the local fallback."""
    from vllm_omni.diffusion.distributed import parallel_state as diff_ps
    from vllm_omni.diffusion.weight_management.group import read_rank_coordinates

    if not diff_ps.model_parallel_is_initialized():
        one = ParallelCoordinate(1, 0)
        return RankCoordinates(
            tp=one,
            sp=one,
            ulysses=one,
            ring=one,
            cfg=one,
            dp=ParallelCoordinate(ctx.world_size, ctx.rank),
            pp=one,
            ep=None,
            fs=None,
        )
    return read_rank_coordinates()


class _Startup:
    """Explicit state and ownership holder for one unified startup transaction."""

    def __init__(
        self,
        ctx: StartupContext,
        group: GroupConfirmation,
    ) -> None:
        """Track one startup transaction and its current resource owner."""
        self.ctx = ctx
        self.group = group
        self.state: LoadState | None = None
        self.owner: Any = None
        self.pending: WeightManagementError | None = None
        self.loader: Loader | None = None
        self.hwm: HostWeightManager | None = None
        self.offloader: Offloader | None = None
        self.model: nn.Module | None = None
        self.catalog: Any = None
        self.topology: Topology | None = None
        self.plan_: Any = None
        self.preflight_: Any = None
        self.layout: Any = None
        self.fingerprints: RankFingerprints | None = None
        self.share_plan: Any = None
        self.election: Any = None
        self.elections: Elections | None = None
        self.storage: HostStorage | None = None
        self.transaction: LoadTransaction | None = None
        self.final_manifest: Any = None
        self.runtime: OffloadRuntime | None = None

    def enter(self, target: LoadState) -> None:
        """Publish the next legal startup state."""
        self.state = _transition(self.state, target)

    def local(self, phase: str, fn: Callable[[], None]) -> None:
        """Run local work once, retaining ordinary failures for confirmation."""
        if self.pending is not None:
            return
        try:
            fn()
        except Exception as exc:
            self.fail(exc, phase)

    def round(self, point: str, compute: Callable[[], object] | None = None) -> tuple[Any, ...]:
        """Exchange pending failures or computed payloads and surface replica errors."""
        from vllm_omni.diffusion.weight_management.group import RoundMessage, raise_if_any_failed

        payload: object | None = None
        if self.pending is None:
            try:
                payload = compute() if compute is not None else None
            except Exception as exc:
                self.fail(exc, point)
        message = RoundMessage.of(point, self.ctx.rank, self.pending, payload)
        try:
            gathered = self.group.exchange(point, message)
            raise_if_any_failed(gathered, self.pending)
        except WeightManagementError as exc:
            raise _attach_context(exc, self.ctx) from exc.__cause__
        return tuple(m.payload for m in gathered)

    def fail(self, exc: Exception, phase: str) -> None:
        """Retain the phase error and release local resources before confirmation."""
        self.pending = _attach_context(wrap_step_error(phase, exc), self.ctx)
        seen: set[int] = set()
        chain: list[BaseException] = [exc]
        while chain:
            error = chain.pop()
            if id(error) in seen:
                continue
            seen.add(id(error))
            if error.__traceback__ is not None:
                traceback.clear_frames(error.__traceback__)
            chain.extend(e for e in (error.__cause__, error.__context__) if e is not None)
        self.release()

    def release(self) -> None:
        """Attempt every local cleanup, preserving startup errors and cancellation."""
        owner, loader = self.owner, self.loader
        self.owner = self.loader = None
        self.model = None
        self.catalog = None
        self.transaction = None
        self.storage = None
        self.runtime = None
        self.state = LoadState.FAILED
        cancellation: BaseException | None = None
        for resource in (owner, loader):
            try:
                _close_owner(resource)
            except BaseException as exc:
                if resource is owner and owner is not None:
                    fail_weight_runtime("startup owner cleanup failed", retained=(owner, exc))
                if isinstance(exc, Exception):
                    logger.exception("startup resource cleanup failed")
                elif cancellation is None:
                    cancellation = exc
        try:
            gc.collect()
            from vllm_omni.platforms import current_omni_platform

            current_omni_platform.empty_cache()
        except BaseException as exc:
            if isinstance(exc, Exception):
                logger.exception("startup cache cleanup failed")
            elif cancellation is None:
                cancellation = exc
        if cancellation is not None:
            raise cancellation

    def construct_modules(self) -> None:
        """Load the concrete implementations only after selecting the unified backend."""
        try:
            create_loader = import_module(".loader", __package__).create_loader
            create_host_weight_manager = import_module(".host", __package__).create_host_weight_manager
            create_offloader = import_module(".offload", __package__).create_offloader
        except (ImportError, AttributeError) as exc:
            raise BackendUnavailableError(str(exc), fix="use --weight-backend legacy") from exc

        self.loader = create_loader(self.ctx)
        self.hwm = create_host_weight_manager(self.ctx)
        self.offloader = create_offloader(self.ctx)

    def build_structure(self) -> None:
        """Build a complete model catalog before planning any storage."""
        assert self.loader is not None
        from vllm_omni.diffusion.attention.strategy import validate_pipeline_attention_strategy

        self.model, self.catalog = self.loader.build_structure()
        validate_pipeline_attention_strategy(self.model, self.ctx.od_config)
        self.enter(LoadState.STRUCTURE_READY)

    def confirm_topology(self) -> None:
        """Confirm replica topology and choose one shared startup identity."""
        from vllm_omni.diffusion.weight_management.group import Point0Payload, assemble_topology

        gathered = self.round(
            "point0_topology",
            lambda: Point0Payload(
                record=self.hwm.local_record(),  # type: ignore[union-attr]
                coordinates=_local_coordinates(self.ctx),
                deployment=self.hwm.deployment_id(),  # type: ignore[union-attr]
                startup_id=secrets.token_hex(16) if self.ctx.rank == 0 else None,
            ),
        )
        try:
            self.topology = assemble_topology(gathered, self.ctx)
        except WeightManagementError as exc:
            raise _attach_context(exc, self.ctx) from exc.__cause__

    def plan(self) -> None:
        """Resolve offload placement from the complete catalog and confirmed topology."""
        assert self.offloader is not None and self.topology is not None
        self.plan_ = self.offloader.plan(self.catalog, self.topology, self.ctx.policy)
        self.enter(LoadState.PLANNED)

    def preflight(self) -> None:
        """Prepare source metadata and enter SOURCES_PREPARED without payload reads.

        Publish declared write groups and exact local-host tensor membership for
        replica confirmation and producer assignment.
        """
        assert self.loader is not None and self.hwm is not None
        self.preflight_ = self.loader.preflight(self.catalog, self.plan_)
        self.layout = self.hwm.layout(self.plan_, self.preflight_.expected_manifest)
        self.fingerprints = RankFingerprints(
            rank=self.ctx.rank,
            content_identities=self.preflight_.content_identities,
            plan_fingerprint=self.layout.plan_fingerprint,
            collective=self.plan_.collective_signature(),
            write_groups=self.preflight_.expected_manifest.write_groups,
            local_host_tensors=tuple(
                sorted(tensor.name for file in self.layout.local_files for tensor in file.tensors)
            ),
        )
        self.enter(LoadState.SOURCES_PREPARED)

    def confirm_admission(self) -> None:
        """Confirm strict selector matches and replica admission before allocation."""
        from vllm_omni.diffusion.weight_management.group import (
            Point1Payload,
            check_collective_parts,
            check_unmatched_policy_keys,
            create_allgather_groups,
            group_table_keys,
        )

        gathered = self.round(
            "point1_fingerprints",
            lambda: Point1Payload(
                fingerprints=self.fingerprints,  # type: ignore[arg-type]
                group_keys=group_table_keys(),
                unmatched_policy_keys=self.plan_.unmatched_policy_keys(),
            ),
        )
        all_fps = tuple(p.fingerprints for p in gathered)
        try:
            check_unmatched_policy_keys(
                gathered,
                pipeline=self.ctx.custom_pipeline_name
                or getattr(self.ctx.od_config, "model_class_name", None)
                or "<unknown>",
                declared=tuple((name, entry.decl.role) for name, entry in getattr(self.catalog, "entries", {}).items()),
            )
            check_collective_parts(all_fps)
            groups = create_allgather_groups(all_fps, gathered)
        except Exception as exc:
            self.fail(exc, "confirm")
        else:
            self.local("confirm", lambda: self._bind_and_elect(groups, all_fps))
        if any(group.collective == "tp" for fingerprint in all_fps for group in fingerprint.write_groups):
            claims = self.round("point1_cohorts", lambda: self.election.cohort_record())
            self.local("confirm", lambda: self.election.complete(claims))
        records = self.round("point1_elections", lambda: self.election.record())
        self.local("admit", lambda: self._admit(records))

    def _bind_and_elect(self, groups: Any, all_fps: tuple[RankFingerprints, ...]) -> None:
        """Bind confirmed groups and elect producers for the finalized sharing plan."""
        assert self.hwm is not None and self.topology is not None
        self.layout.bind_groups(groups)
        self.plan_.bind_groups(groups)
        self.share_plan = self.hwm.share_plan(self.topology, all_fps)
        self.election = self.hwm.elect(self.share_plan)
        self.owner = self.election

    def _admit(self, records: tuple[Any, ...]) -> None:
        """Admit the confirmed host layout before allocating its storage."""
        from vllm_omni.diffusion.weight_management.interfaces import Elections

        assert self.hwm is not None and self.topology is not None
        self.elections = Elections(local=self.election, records=records)
        self.hwm.admit(self.topology, self.share_plan, self.elections, self.layout)
        self.enter(LoadState.ADMITTED)

    def allocate(self) -> None:
        """Allocate admitted host storage and make it the current cleanup owner."""
        assert self.hwm is not None and self.elections is not None
        self.storage = self.hwm.allocate(self.layout, self.share_plan, self.elections)
        self.owner = self.storage

    def prepare(self) -> None:
        """Prepare device materialization and transfer cleanup ownership to it."""
        assert self.offloader is not None and self.model is not None and self.storage is not None
        self.transaction = self.offloader.prepare_materialization(self.model, self.plan_, self.storage)
        self.owner = self.transaction

    def confirm_ready(self) -> None:
        """Confirm that every rank is ready before connecting any writer."""
        self.round("point2_ready")
        self.enter(LoadState.TRANSACTION_READY)

    def connect_writer(self) -> None:
        """Connect the admitted storage to its local writing endpoint."""
        assert self.storage is not None
        self.storage.connect_writer()

    def write(self) -> None:
        """Write model weights through the connected storage and transaction."""
        assert self.loader is not None and self.model is not None
        assert self.storage is not None and self.transaction is not None
        self.loader.write(self.model, self.storage, self.transaction)
        self.enter(LoadState.WEIGHTS_READY)

    def finalize(self) -> None:
        """Finalize the manifest and close the Loader before commit."""
        assert self.loader is not None and self.model is not None and self.storage is not None
        self.final_manifest = self.loader.finalize(self.model, self.storage)
        loader = self.loader
        self.loader = None
        loader.close()
        self.enter(LoadState.FINALIZED)

    def commit(self) -> None:
        """Commit materialization and transfer resource ownership to the runtime."""
        assert self.transaction is not None
        self.runtime = self.transaction.commit(self.final_manifest)
        self.owner = self.runtime
        self.enter(LoadState.COMMITTED)

    def confirm_commit(self) -> None:
        """Confirm that every rank committed or exchange its retained error."""
        self.round("point3_commit")

    def compile_setup(self) -> None:
        """Allow eager fallback only when no strategy requires compiled forwards."""
        config = self.ctx.od_config
        if getattr(getattr(config, "diffusion_attention_config", None), "strategy", None) is not None:
            from vllm_omni.diffusion.attention.strategy import (
                iter_attention_strategy_runners,
                validate_compiled_attention_strategy,
            )

            if config.enforce_eager:
                return
            if not self.ctx.compile_enabled or hasattr(self.model, "setup_compile"):
                raise ValueError("Attention strategies require the shared transformer compiler")
            for _, runner in iter_attention_strategy_runners(self.model):
                runner.compile(
                    dynamic=config.diffusion_compile_dynamic, granularity=config.diffusion_compile_granularity
                )
            validate_compiled_attention_strategy(self.model)
            return
        if not self.ctx.compile_enabled:
            return
        assert self.offloader is not None and self.model is not None and self.runtime is not None
        try:
            self.offloader.setup_compile(self.model, self.catalog, self.runtime)
        except Exception as exc:
            logger.warning("setup_compile failed (%s); running without compile", exc)

    def handle(self) -> WeightRuntime:
        """Return the committed model and runtime as one lifecycle owner."""
        assert self.state is LoadState.COMMITTED
        assert self.model is not None and self.runtime is not None
        return WeightRuntime(
            state=self.state,
            model=self.model,
            catalog=self.catalog,
            runtime=self.runtime,
        )


def run_unified_startup(ctx: StartupContext) -> WeightRuntime:
    """Run the unified startup transaction (RFC 01 section 6)."""
    from .group import GroupConfirmation

    require_healthy_weight_process()
    group = (
        GroupConfirmation(world_size=1, timeout_seconds=getattr(ctx.od_config, "dist_timeout", None))
        if ctx.world_size == 1
        else GroupConfirmation.from_config(ctx.od_config)
    )
    driver = _Startup(ctx, group)
    try:
        driver.local("construct_modules", driver.construct_modules)
        driver.local("build_structure", driver.build_structure)
        driver.confirm_topology()
        driver.local("plan", driver.plan)
        driver.local("preflight", driver.preflight)
        driver.confirm_admission()
        driver.local("allocate", driver.allocate)
        driver.local("prepare", driver.prepare)
        driver.confirm_ready()
        driver.local("connect_writer", driver.connect_writer)
        driver.local("write", driver.write)
        driver.local("finalize", driver.finalize)
        driver.local("commit", driver.commit)
        driver.confirm_commit()
        driver.compile_setup()
        return driver.handle()
    except BaseException:
        driver.release()
        raise
