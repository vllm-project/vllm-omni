# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare and commit fixed transport resources with single-owner host storage."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from inspect import getattr_static
from operator import attrgetter
from types import FunctionType
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm_omni.platforms import current_omni_platform

from ..components import ComponentCatalog, pipeline_of, weight_generation
from ..errors import (
    CommitError,
    DeviceCapacityError,
    LifecycleError,
    PrepareError,
)
from ..interfaces import (
    HostStorage,
    StartupContext,
    WritePartition,
    storage_span,
    valid_layout,
)
from ..startup import ResourceKind, ResourceLedger
from .guard import _direct_tensors, install_guard, owned_modules
from .hooks import install_hooks
from .plan import PlacementPlan, Transport
from .registration import (
    RegistrationResult,
    commit_registration,
    intersect_ranges,
    prepare_registration,
    validate_ranges,
)
from .runtime import UnifiedOffloadRuntime
from .transfer import UnitTransfer, complete

if TYPE_CHECKING:
    from ..interfaces import FinalManifest

logger = logging.getLogger(__name__)


def _bind_cache_generations(catalog: ComponentCatalog, ledger: ResourceLedger) -> None:
    """Bind passive Python cache methods and release their model ownership during HOOKS cleanup."""
    model = pipeline_of(catalog)
    roots = [
        model,
        *(attrgetter(path)(model) if path else model for entry in catalog.entries.values() for path in entry.roots),
    ]
    modules = dict.fromkeys(module for root in roots for module in root.modules())
    generation = partial(weight_generation, model)
    seen: set[int] = set()
    for module in modules:
        for value in tuple(vars(module).values()):
            if id(value) in seen:
                continue
            method = getattr_static(type(value), "bind_weight_generation", None)
            if type(method) is not FunctionType:
                continue
            seen.add(id(value))
            bind = method.__get__(value, type(value))
            cleanup = partial(bind, lambda: 0)
            ledger.register(cleanup, ResourceKind.HOOKS, cleanup)
            bind(generation)


def _detach(module: nn.Module, key: str, device: torch.device) -> None:
    tensor = getattr(module, key, None)
    if isinstance(tensor, torch.Tensor) and not tensor.is_meta and tensor.numel():
        tensor.data = torch.empty(0, dtype=tensor.dtype, device=device)


def _unsourced_buffers(
    owned: tuple[tuple[str, str, nn.Module], ...],
    plan: PlacementPlan,
) -> dict[int, tuple[torch.Tensor, list[tuple[nn.Module, str]]]]:
    """Group nonpersistent uncataloged buffer bindings by tensor identity."""
    buffers: dict[int, tuple[torch.Tensor, list[tuple[nn.Module, str]]]] = {}
    for _, path, module in owned:
        for name, tensor in module._buffers.items():
            full_name = f"{path}.{name}" if path else name
            if tensor is None or name not in module._non_persistent_buffers_set or full_name in plan._placements:
                continue
            buffers.setdefault(id(tensor), (tensor, []))[1].append((module, name))
    return buffers


def _validate_host_request(plan: PlacementPlan) -> None:
    """Require exact host Unit coverage before acquiring resources."""
    requested = []
    requests = plan.host_request().units
    ids = [request.unit_id for request in requests]
    if len(ids) != len(set(ids)) or set(ids) != set(plan.units):
        raise PrepareError("host request Unit coverage differs from placement")
    for request in requests:
        unit = plan.units[request.unit_id]
        if request.tensors != unit.tensors or request.component != unit.component:
            raise PrepareError("host request differs from transfer Units", where=request.unit_id)
        for name in request.tensors:
            placement = plan.placement(name)
            if (
                placement.residency != "host"
                or placement.unit_id != request.unit_id
                or placement.backend != request.backend
            ):
                raise PrepareError("host request placement mismatch", where=name)
            requested.append(name)
    expected = {name for name in plan._tensors if plan.placement(name).residency == "host"}
    if len(requested) != len(set(requested)) or set(requested) != expected:
        raise PrepareError("host request canonical tensor coverage differs from placement")


def _host_keys(plan: PlacementPlan) -> dict[str, str]:
    """Index every writable alias by its canonical host key."""
    return {
        alias: tensor.name
        for tensor in plan._tensors.values()
        if plan.placement(tensor.name).residency == "host"
        for alias in (tensor.name, *tensor.aliases)
    }


def prepare_resident(
    ctx: StartupContext,
    model: nn.Module,
    plan: PlacementPlan,
    storage: HostStorage,
) -> UnifiedLoadTransaction:
    """Admit permanent/use demand before acquiring preparation-owned allocations."""
    if not plan._bound:
        raise LifecycleError("placement groups must be bound before preparation")
    ledger = ResourceLedger()
    slots: dict[str, torch.Tensor] = {}
    moved: list[torch.Tensor] = []
    rollback: list[tuple[nn.Module, str, torch.Tensor]] = []
    tensor: torch.Tensor | None = None
    transfer: UnitTransfer | None = None
    host_cleanups: list[Callable[[], None]] = []
    host_keys: dict[str, str] = {}

    try:
        _validate_host_request(plan)
        support, staging = prepare_registration(plan, current_omni_platform)
        owned = owned_modules(model, plan._catalog)
        buffers = _unsourced_buffers(owned, plan)
        unsourced = sum(storage_span(tuple(t.shape), t.dtype, tuple(t.stride())) for t, _ in buffers.values())
        demand = plan.device_demand
        permanent_extra = sum(unit.transport is Transport.ALLGATHER for unit in plan.units.values()) * 8
        total = (
            demand.resident_bytes
            + demand.overlay_bytes
            + demand.ring_bytes
            + demand.shard_slot_bytes
            + max(demand.write_transient_bytes, demand.service_use_bytes)
            + unsourced
            + permanent_extra
        )
        current_omni_platform.empty_cache()
        free = current_omni_platform.get_free_memory(ctx.device)
        if total > free:
            raise DeviceCapacityError(
                f"device capacity exceeded: resident={demand.resident_bytes}, overlay={demand.overlay_bytes}, "
                f"ring={demand.ring_bytes}, shard_slot={demand.shard_slot_bytes}, "
                f"write_transient={demand.write_transient_bytes}, service_use={demand.service_use_bytes}, "
                f"unsourced={unsourced}, permanent_extra={permanent_extra}, total={total}, free={free}",
                fix="reduce the model recipe or select an offload policy",
            )
        if plan.units:
            transfer = UnitTransfer(ctx, plan, ledger=ledger)
            transfer.prepare_fixed()
            host_keys = _host_keys(plan)
            for name in host_keys:
                path, _, slot_key = name.rpartition(".")
                module = attrgetter(path)(model) if path else model
                host_cleanups.append(partial(_detach, module, slot_key, ctx.device))
        ledger.register(slots, ResourceKind.DEVICE, slots.clear)
        with ctx.memory_pools.weights() if plan._catalog.overlay_slots else nullcontext():
            for slot in plan._catalog.overlay_slots:
                tensor = torch.zeros(slot.shape, dtype=slot.dtype, device=ctx.device)
                slots[slot.name] = tensor
        if transfer is not None:
            transfer.prepare_copies(staging=staging)
        with ctx.memory_pools.weights():
            ledger.register(moved, ResourceKind.DEVICE, moved.clear)
            for original, bindings in buffers.values():
                tensor = original.to(device=ctx.device, copy=True)
                moved.append(tensor)
                for module, name in bindings:
                    rollback.append((module, name, original))
                    module._buffers[name] = tensor
        if transfer is not None:
            transfer.track_device_tensors(moved)
            transfer.prepare_views()
        transaction = UnifiedLoadTransaction(ctx, plan, owned, slots, ledger, storage, transfer, support, host_keys)
        ledger.register(storage, ResourceKind.HOST_STORAGE, storage.close)
        if host_cleanups:
            ledger.register(host_cleanups, ResourceKind.PLACEHOLDER, lambda: complete(reversed(host_cleanups)))
        return transaction
    except BaseException as exc:
        tensor = None
        for module, name, original in reversed(rollback):
            module._buffers[name] = original
        try:
            ledger.close()
        except Exception:
            logger.exception("resident preparation cleanup failed")
        if isinstance(exc, (DeviceCapacityError, PrepareError)) or not isinstance(exc, Exception):
            raise
        raise PrepareError("resident materialization failed") from exc


class UnifiedLoadTransaction:
    """Own prepared resources until one successful commit or explicit abort."""

    def __init__(
        self,
        ctx: StartupContext,
        plan: PlacementPlan,
        owned: tuple[tuple[str, str, nn.Module], ...],
        slots: dict[str, torch.Tensor],
        ledger: ResourceLedger,
        storage: HostStorage,
        transfer: UnitTransfer | None,
        registration_support: tuple[bool, bool],
        host_keys: dict[str, str],
    ) -> None:
        """Retain only resources already acquired by resident preparation."""
        self._ctx = ctx
        self._plan = plan
        self._owned = owned
        self._slots = slots
        self._ledger = ledger
        self._state = "open"
        self._storage: HostStorage | None = storage
        self._transfer = transfer
        self._registration_support = registration_support
        self._host_keys = host_keys

    def _require_open(self) -> None:
        """Reject targets and commits once any terminal transition starts."""
        if self._state != "open":
            raise LifecycleError(f"load transaction is {self._state}")

    def target(self, tensor_key: str) -> torch.Tensor | None:
        """Resolve resident/HSDP targets or canonical writable host views while open."""
        self._require_open()
        if self._plan.placement(tensor_key).residency == "host":
            assert self._storage is not None
            return self._storage.view(self._host_keys[tensor_key])
        return None

    def write_partition(self, tensor_key: str) -> WritePartition | None:
        """Pair storage's thin ownership with the existing confirmed transport group."""
        self._require_open()
        if self._plan.placement(tensor_key).residency != "host":
            return None
        assert self._storage is not None
        interval = self._storage.owned_interval(self._host_keys[tensor_key])
        if interval is None:
            return None
        component = self._plan._catalog.owner(self._host_keys[tensor_key])
        return WritePartition(*interval, self._plan.group(component))

    def _validate(self, manifest: FinalManifest) -> None:
        """Validate every entry and live alias before publishing any catalog fact."""
        entries = {}
        for entry in manifest.entries:
            if entry.name in entries:
                raise CommitError("duplicate manifest name", where=entry.name)
            entries[entry.name] = entry
        expected_names = self._plan._tensors.keys()
        if entries.keys() != expected_names:
            raise CommitError(
                f"manifest names differ: missing={sorted(expected_names - entries.keys())}, "
                f"extra={sorted(entries.keys() - expected_names)}",
                where="final_manifest.entries",
            )
        for component, catalog_entry in self._plan._catalog.entries.items():
            for declared in catalog_entry.tensors:
                entry = entries[declared.name]
                placement = self._plan.placement(declared.name)
                residency = placement.residency
                expected: dict[str, object] = {
                    "component": component,
                    "aliases": declared.aliases,
                    "residency": residency,
                    "storage_key": declared.name if residency == "host" else None,
                }
                if declared.name not in catalog_entry.finalize_replaced:
                    expected.update(shape=declared.shape, dtype=declared.dtype, stride=declared.stride)
                for field, value in expected.items():
                    if getattr(entry, field) != value:
                        raise CommitError(f"manifest {field} mismatch", where=declared.name)
                if not valid_layout(entry.shape, entry.stride):
                    raise CommitError("invalid final shape/stride", where=declared.name)
                canonical: torch.Tensor | None = None
                for name in (declared.name, *declared.aliases):
                    try:
                        live = manifest.live(name)
                    except Exception as exc:
                        raise CommitError("manifest live lookup failed", where=name) from exc
                    if not live:
                        raise CommitError("manifest live references are empty", where=name)
                    for tensor in live:
                        if not isinstance(tensor, torch.Tensor):
                            raise CommitError("manifest live reference is not a tensor", where=name)
                        for field, value, actual in (
                            ("shape", entry.shape, tuple(tensor.shape)),
                            ("dtype", entry.dtype, tensor.dtype),
                            ("stride", entry.stride, tuple(tensor.stride())),
                        ):
                            if actual != value:
                                raise CommitError(f"live {field} mismatch", where=name)
                        if catalog_entry.hsdp_managed:
                            continue
                        if tensor.is_meta:
                            if placement.transport is not Transport.ALLGATHER:
                                raise CommitError("live device mismatch", where=name)
                            if canonical is not None and canonical is not tensor:
                                raise CommitError("live meta alias identity mismatch", where=name)
                        elif tensor.device != (torch.device("cpu") if residency == "host" else self._ctx.device):
                            raise CommitError("live device mismatch", where=name)
                        elif canonical is not None and (
                            canonical.is_meta
                            or tensor.untyped_storage().data_ptr() != canonical.untyped_storage().data_ptr()
                            or tensor.storage_offset() != canonical.storage_offset()
                        ):
                            raise CommitError("live alias storage mismatch", where=name)
                        canonical = tensor
        if self._transfer is not None:
            self._transfer.rebuild(
                {
                    name: replace(self._plan._tensors[name], shape=entry.shape, dtype=entry.dtype, stride=entry.stride)
                    for name, entry in entries.items()
                    if entry.residency == "host"
                }
            )

    def _register(self, manifest: FinalManifest) -> tuple[RegistrationResult, dict[str, tuple[torch.Tensor, ...]]]:
        """Validate/register sealed sources and allocate staging for final fallback Units."""
        if self._transfer is None:
            return RegistrationResult(frozenset(), 0), {}
        assert self._storage is not None
        ranges = {
            unit_id: self._storage.ranges(unit)
            for unit_id, unit in self._plan.units.items()
            if self._plan.pin_cpu_memory or unit.transport is Transport.ALLGATHER
        }
        mapped = {
            key: spans
            for key, spans in ranges.items()
            if self._plan.units[key].transport is Transport.ALLGATHER
            and any(span.mapping.kind == "checkpoint" for span in spans)
        }
        shards = self._transfer.shard_sources({key: spans for key, spans in ranges.items() if key not in mapped})
        sources = {}
        for key in ranges:
            if key in shards:
                sources[key] = tuple((t.data_ptr(), t.numel()) for t in shards[key])
            else:
                sources[key] = tuple(
                    (t.data_ptr(), storage_span(tuple(t.shape), t.dtype, tuple(t.stride())))
                    for t in (manifest.live(name)[0] for name in self._plan.units[key].tensors)
                )
        if mapped:
            validate_ranges(mapped, sources)
            for key, spans in mapped.items():
                sources[key] = self._transfer.mapped_shard_source(key, manifest.live)
                ranges[key] = intersect_ranges(spans, sources[key])
        result = commit_registration(
            self._plan,
            ranges,
            sources,
            self._registration_support,
            self._ledger,
            current_omni_platform,
        )
        if result.registered_units != self._plan.units.keys():
            self._transfer.ensure_staging()
        return result, shards

    def commit(self, final_manifest: FinalManifest) -> UnifiedOffloadRuntime:
        """Publish validated residency/guards, then transfer the ledger last."""
        self._require_open()
        try:
            self._validate(final_manifest)
            plan, transfer = self._plan, self._transfer
            catalog = plan._catalog
            registration, shards = self._register(final_manifest)
            runtime = UnifiedOffloadRuntime(plan, transfer)
            owners: dict[str, dict[int, tuple[str, nn.Module]]] = {}
            layouts = {}
            for component, path, module in self._owned:
                owners.setdefault(component, {})[id(module)] = (path, module)
                for tensor in _direct_tensors(module):
                    layouts[id(tensor)] = tensor.dtype, tuple(tensor.stride())
            if transfer is not None:
                transfer.bind(final_manifest.live, registration.registered_units, shards)
                for key in registration.registered_units:
                    transfer.record(key).split_at_registrations(registration.registered_ends)
                assert self._storage is not None
                for key in plan.units.keys() - registration.registered_units:
                    if any(span.mapping.kind == "checkpoint" for span in self._storage.ranges(plan.units[key])):
                        transfer.prepare_staged_checkpoint(key)
                transfer.track_device_tensors(
                    tensor for entry in final_manifest.entries for tensor in final_manifest.live(entry.name)
                )
                transfer.track_device_tensors(self._slots.values())
            overlay_bytes = sum(t.numel() * t.element_size() for t in self._slots.values())
            for name, tensor in tuple(self._slots.items()):
                catalog.bind_overlay_slot(name, tensor)
                del self._slots[name]
            for name, placement in plan.components.items():
                catalog.set_fully_resident(name, placement.fully_resident)
                from ..observability import log_event

                log_event(logger, "fully_resident", component=name, value=placement.fully_resident)
            restores: list[Callable[[], None]] = []
            self._ledger.register(restores, ResourceKind.HOOKS, lambda: complete(reversed(restores)))
            for component, path, module in self._owned:
                restores.append(install_guard(module, component, path, owners[component], self._ctx.device, layouts))
            if plan.units or plan.triggers:
                install_hooks(pipeline_of(catalog), plan, runtime, restores)
            from .compile_setup import register_residency

            register_residency(catalog, self._ledger)
            _bind_cache_generations(catalog, self._ledger)
            self._owned = ()
            runtime._ledger = self._ledger.transfer()
            from ..observability import record_device_resources

            staging, slots = (0, {}) if transfer is None else transfer.memory_resources()
            slots["overlay"] = overlay_bytes
            record_device_resources(registered=registration.registered_bytes, staging=staging, slots=slots)
            self._state = "committed"
            self._storage = None
            self._transfer = None
            return runtime
        except BaseException as exc:
            self._state = "commit_failed"
            if isinstance(exc, CommitError) or not isinstance(exc, Exception):
                raise
            raise CommitError("resident commit failed", where="final_manifest or catalog/guards") from exc

    def abort(self) -> None:
        """Close owned resources once without restoring permanent model weights."""
        if self._state in ("committed", "aborted"):
            return
        self._state = "aborted"
        self._owned = ()
        self._storage = None
        self._transfer = None
        self._ledger.close()
