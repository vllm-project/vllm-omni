# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure Unit partitioning, transport selection and placement admission estimates.

UnifiedOffloader consumes catalog ownership and policy selection without retaining
model graphs or allocating payloads. Runtime preparation remains a separate step.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING

from torch import float64, nn

from ..components import ComponentCatalog, pipeline_of
from ..errors import PlanningError
from ..interfaces import (
    HostRequest,
    HostStorage,
    HostUnitRequest,
    OffloadRuntime,
    ShardedComponentRequest,
    StartupContext,
    Topology,
)
from ..policy import (
    ComponentRef,
    Mode,
    OffloadPolicy,
    SelectedComponent,
    Selection,
    WeightTransfer,
    resolve_selection,
)
from .discovery import _OwnedGraph, discover_blocks
from .layout import ENCODERS, plan_rings, service_use_bytes, shard_layout
from .plan import (
    ComponentPlacement,
    DeviceDemand,
    PlacementPlan,
    PlanEvent,
    TensorPlacement,
    Transport,
    Trigger,
    Unit,
    UnitKind,
    unit_layout,
)

if TYPE_CHECKING:
    from .transaction import UnifiedLoadTransaction

logger = logging.getLogger(__name__)
_FP8_SCALAR_SCRATCH_BYTES = 8 * float64.itemsize
_CONTAINERS = (nn.ModuleList, nn.ModuleDict, nn.ParameterList)


def _yielders(component: str, role: str, refs: Sequence[ComponentRef], selected: set[str]) -> frozenset[str]:
    """Apply the local role table without making unselected VAE/other evictors."""
    return frozenset(
        ref.name
        for ref in refs
        if ref.name != component
        and (
            ref.role == "dit"
            or role not in ENCODERS
            and (ref.role in ENCODERS or ref.role == "vae" and ref.name in selected)
        )
    )


def _validate_alias_owners(catalog: ComponentCatalog, movable: set[tuple[str, str]]) -> None:
    """A movable tensor cannot back a module in another component."""
    for component, entry in catalog.entries.items():
        for tensor in entry.tensors:
            if (component, tensor.name) not in movable:
                continue
            for alias in tensor.aliases:
                try:
                    owner = catalog.module_owner(alias.rpartition(".")[0])
                except PlanningError:
                    continue
                if owner != component:
                    raise PlanningError(
                        f"cross-component alias {alias!r} in {owner!r} refers to {component!r}/{tensor.name!r}; "
                        "shared tensors must remain resident"
                    )


def _estimate_group(catalog: ComponentCatalog, name: str, topology: Topology, rank: int) -> ShardedComponentRequest:
    """Estimate same-TP/EP modulo-shard peers, rejecting inconsistent declarations."""
    coordinate = topology.coordinates[rank]
    candidates = [
        index
        for index, other in enumerate(topology.coordinates)
        if other.tp == coordinate.tp and other.ep == coordinate.ep
    ]
    spec = catalog.entries[name].decl.shard_group
    size, index = (spec.size, spec.rank) if spec is not None else (1, 0)
    position = candidates.index(rank)
    if len(candidates) % size or position % size != index:
        raise PlanningError(
            f"inconsistent shard coordinates size={size}, rank={index}, candidates={candidates}", component=name
        )
    peers = candidates[index::size]
    entry = catalog.entries[name]
    return ShardedComponentRequest(
        name,
        len(peers),
        peers.index(rank),
        "thin" if entry.shapes_final and not entry.finalize_replaced else "full_then_trim",
    )


def _check_component_fit(topology: Topology, rank: int, units: dict[str, Unit]) -> None:
    """Reject rank-local host content exceeding this machine's known capacity."""
    local = next((record for record in topology.records if record.rank == rank), None)
    if local is None:
        return
    observations = [
        record.available_bytes
        for record in topology.records
        if record.machine == local.machine and record.available_bytes is not None
    ]
    if not observations:
        return
    sizes: dict[str, int] = {}
    for unit in units.values():
        if unit.transport is Transport.RANK_LOCAL:
            sizes[unit.component] = sizes.get(unit.component, 0) + unit.nbytes
    for name, total in sizes.items():
        if total > min(observations):
            raise PlanningError(
                f"{name}: unsharded host component part {total} exceeds local capacity {min(observations)}",
                component=name,
            )


def _quant_scratch(catalog: ComponentCatalog) -> int:
    """Bound FP8 preweights, padded and unpadded outputs and scalar reductions."""
    outputs: dict[str, int] = {}
    for entry in catalog.entries.values():
        for tensor in entry.tensors:
            if tensor.kind == "quant_output":
                outputs[tensor.module] = outputs.get(tensor.module, 0) + tensor.nbytes
    extra = 2 * max(outputs.values()) + _FP8_SCALAR_SCRATCH_BYTES if outputs else 0
    return catalog.write_transient.quant_layer_bytes + extra


def _descendants(graph: _OwnedGraph, root: int) -> set[int]:
    """Return temporary registered identities beneath one owned module."""
    result = {root}
    for child in graph.children[root]:
        result.update(_descendants(graph, child))
    return result


def _make_unit(
    graph: _OwnedGraph,
    kind: UnitKind,
    roots: Sequence[int],
    names: set[str],
    transport: Transport,
    order: int = -1,
) -> Unit:
    """Build one canonical metadata-only Unit from owned graph membership."""
    paths = tuple(graph.paths[root] for root in roots)
    suffix = kind.value if kind in (UnitKind.MODULE, UnitKind.RESIDENT_LAYERS) else f"{kind.value}/{paths[0]}"
    tensors = [tensor for tensor in graph.entry.tensors if tensor.name in names]
    layout, device_bytes = unit_layout(tensors, kind=kind)
    hooks = dict.fromkeys(paths)
    for identity, path in graph.paths.items():
        if names.intersection(graph.members.get(identity, ())):
            hooks[path] = None
    streaming = kind in (UnitKind.BLOCK, UnitKind.GROUP)
    return Unit(
        f"{graph.component}/{suffix}",
        graph.component,
        kind,
        Trigger.RING if streaming else Trigger.USE,
        transport if streaming else Transport.RANK_LOCAL,
        paths,
        tuple(hooks),
        tuple(extent.name for extent, _ in layout),
        sum(extent.nbytes for extent, _ in layout),
        device_bytes,
        order,
    )


def _partition(
    graph: _OwnedGraph,
    choice: SelectedComponent,
    containers: tuple[str, ...],
    counts: dict[str, int],
    transport: Transport,
    events: list[PlanEvent],
) -> list[Unit]:
    """Partition tensor owners, merging ties and rejecting block/outside splits."""
    eligible = {tensor.name for tensor in graph.entry.tensors if tensor.kind != "data"}
    if choice.setting.mode is Mode.MODULE:
        if transport is not Transport.RANK_LOCAL or choice.setting.units or choice.setting.resident_layers:
            raise PlanningError(
                "module settings require rank-local transfer without layer settings", component=choice.name
            )
        return [_make_unit(graph, UnitKind.MODULE, graph.roots, eligible, transport)] if eligible else []
    positive = {name for name in eligible if graph.extents[name] > 0}

    def transferable(identity: int) -> bool:
        """Require a callable block owning at least one positive extent."""
        module = graph.modules[identity]
        return not isinstance(module, _CONTAINERS) and not positive.isdisjoint(graph.tensors(identity))

    groups = choice.setting.units
    decl = graph.entry.decl
    if not groups and not choice.setting.resident_layers and decl.repeated_blocks == () and len(decl.unit_groups) == 1:
        groups = tuple(decl.unit_groups)
    grouped = bool(groups)
    if grouped:
        selected: set[int] = set()
        for group in groups:
            patterns = graph.entry.decl.unit_groups.get(group)
            if patterns is None:
                raise PlanningError("unknown unit-group name", component=choice.name, where=group)
            for pattern in patterns:
                segments = pattern.split(".") if pattern else []
                matches = set()
                for identity, path in graph.relative.items():
                    parts = path.split(".") if path else []
                    if len(parts) != len(segments):
                        continue
                    matched = all(want in ("*", actual) for want, actual in zip(segments, parts))
                    if matched and transferable(identity):
                        matches.add(identity)
                if not matches:
                    raise PlanningError(
                        "unit-group pattern has no tensor-owning matches", component=choice.name, where=pattern
                    )
                selected.update(matches)
        targets = [identity for identity in graph.modules if identity in selected]
        for identity in targets:
            if len(selected.intersection(_descendants(graph, identity))) > 1:
                raise PlanningError("nested unit-group matches", component=choice.name, where=graph.paths[identity])
    else:
        children = (child for _, container in graph.expand(containers) for child in graph.children[id(container)])
        targets = list(dict.fromkeys(child for child in children if transferable(child)))
    if not targets:
        if choice.if_no_blocks == "error":
            raise PlanningError(
                "no repeated blocks with positive transferable tensors; use module mode or exclude the component",
                component=choice.name,
            )
        events.append(PlanEvent("component_skipped", {"component": choice.name, "reason": "no_repeated_blocks"}))
        return []
    for wrapped in graph.catalog.wrapped_layers:
        for identity in targets:
            if graph.paths[identity].startswith(wrapped + "."):
                raise PlanningError("Unit would split an atomic wrapper", component=choice.name, where=wrapped)
    covered = set().union(*(_descendants(graph, identity) for identity in targets))
    block_names = set().union(*(graph.tensors(identity) & eligible for identity in targets))
    outside = set().union(
        *(graph.members.get(identity, set()) for identity in graph.modules if identity not in covered)
    )
    tied = block_names & outside
    if tied:
        raise PlanningError(f"block/outside-block tie: {sorted(tied)}", component=choice.name)
    resident = 0 if grouped or transport is Transport.ALLGATHER else min(counts.get(choice.role, 0), len(targets))
    if transport is Transport.ALLGATHER and choice.setting.resident_layers:
        raise PlanningError("AllGather cannot use resident layers", component=choice.name)
    result = []
    if resident:
        counts[choice.role] -= resident
        roots = targets[:resident]
        names = set().union(*(graph.tensors(identity) & eligible for identity in roots))
        result.append(_make_unit(graph, UnitKind.RESIDENT_LAYERS, roots, names, transport))
        if resident == len(targets):
            events.append(_resident_event(result[-1], "resident_layers_cover_all_blocks"))
    kind = UnitKind.GROUP if grouped else UnitKind.BLOCK
    for order, identity in enumerate(targets[resident:]):
        names = set(graph.tensors(identity) & eligible)
        result.append(_make_unit(graph, kind, (identity,), names, transport, order))
    if choice.role != "dit" and not grouped:
        remainder = eligible - block_names
        for root in graph.roots:
            remainder.difference_update(graph.members.get(root, ()))

        pending = [child for root in graph.roots for child in graph.children[root]]
        pending.reverse()
        while pending:
            identity = pending.pop()
            if identity in covered:
                continue
            if isinstance(graph.modules[identity], _CONTAINERS) or _descendants(graph, identity) & covered:
                pending.extend(reversed(graph.children[identity]))
                continue
            names = remainder.intersection(graph.tensors(identity))
            if any(graph.extents[name] for name in names):
                result.append(_make_unit(graph, UnitKind.REMAINDER, (identity,), names, Transport.RANK_LOCAL))
    return _merge_ties(graph, result)


def _resident_event(unit: Unit, reason: str) -> PlanEvent:
    """Report why a Unit stays resident."""
    return PlanEvent("unit_resident", {"component": unit.component, "unit": unit.unit_id, "reason": reason})


def _merge_ties(graph: _OwnedGraph, units: list[Unit]) -> list[Unit]:
    """Merge intersecting canonical memberships, preserving the earliest Unit ID."""
    merged: list[Unit] = []
    for unit in units:
        names = set(unit.tensors)
        overlaps = [index for index, previous in enumerate(merged) if not names.isdisjoint(previous.tensors)]
        if not overlaps:
            merged.append(unit)
            continue
        first = overlaps[0]
        members = [merged[index] for index in overlaps] + [unit]
        earliest = members[0]
        roots = {path for member in members for path in member.roots}
        names = {name for member in members for name in member.tensors}
        root_ids = [identity for identity in graph.modules if graph.paths[identity] in roots]
        combined = _make_unit(graph, earliest.kind, root_ids, names, earliest.transport, earliest.order)
        merged[first] = replace(combined, unit_id=earliest.unit_id)
        merged = [previous for index, previous in enumerate(merged) if index not in overlaps[1:]]
    streaming_order = 0
    for index, unit in enumerate(merged):
        if unit.trigger is Trigger.RING:
            merged[index] = replace(unit, order=streaming_order)
            streaming_order += 1
    return merged


class UnifiedOffloader:
    """Plan placement without holding any model or runtime resources."""

    def __init__(self, ctx: StartupContext, *, select: Callable[..., Selection] = resolve_selection) -> None:
        """Keep the startup context until planning and preparation are requested."""
        self.ctx = ctx
        self._select = select

    def plan(self, catalog: ComponentCatalog, topology: Topology, policy: OffloadPolicy | None) -> PlacementPlan:
        """Plan from catalog metadata, rejecting invalid groups, ties and local fit."""
        catalog.require_complete()
        refs = [
            ComponentRef(name, catalog.entries[name].decl.role, catalog.entries[name].hsdp_managed)
            for name in catalog.declaration_order
        ]
        selected: dict[str, SelectedComponent] = {}
        unmatched: frozenset[str] = frozenset()
        resident_counts: dict[str, int] = {}
        if policy is not None:
            if policy.pending_resident_layers:
                raise PlanningError("pending resident layers must be resolved by startup before planning")
            selection = self._select(
                policy,
                refs,
                pipeline=self.ctx.custom_pipeline_name or self.ctx.od_config.model_class_name or "",
                data_parallel_size=self.ctx.od_config.parallel_config.data_parallel_size or 1,
                enable_prompt_embed_cache=self.ctx.od_config.enable_prompt_embed_cache,
            )
            selected = {item.name: item for item in selection.selected}
            unmatched = frozenset(selection.unmatched)
            resident_counts = dict(selection.resident_layers)
        discovered = discover_blocks(catalog)
        units: dict[str, Unit] = {}
        events: list[PlanEvent] = []
        estimates: dict[str, ShardedComponentRequest] = {}
        tensors = {tensor.name: tensor for entry in catalog.entries.values() for tensor in entry.tensors}
        yielders = {}
        shard_bytes = {}
        resident_events = []
        for ref in refs:
            choice = selected.get(ref.name)
            if choice is None:
                continue
            transport = Transport(choice.setting.weight_transfer.value)
            estimate = None
            if choice.setting.mode is Mode.LAYER and transport is Transport.ALLGATHER:
                estimate = _estimate_group(catalog, ref.name, topology, self.ctx.rank)
                if estimate.group_size == 1:
                    estimate = None
                    transport = Transport.RANK_LOCAL
                    local_setting = replace(choice.setting, weight_transfer=WeightTransfer.RANK_LOCAL)
                    selected[ref.name] = replace(choice, setting=local_setting)
            graph = _OwnedGraph(pipeline_of(catalog), catalog, ref.name)
            local = _yielders(ref.name, ref.role, refs, set(selected))
            for unit in _partition(graph, choice, discovered[ref.name], resident_counts, transport, events):
                if unit.trigger is Trigger.USE:
                    if not local:
                        resident_events.append(_resident_event(unit, "no_yielding_component"))
                        continue
                    yielders[unit.unit_id] = local
                if unit.transport is Transport.ALLGATHER:
                    assert estimate is not None
                    estimates[ref.name] = estimate
                    size, shard_bytes[unit.unit_id] = shard_layout(
                        [tensors[name] for name in unit.tensors], estimate.group_size
                    )
                    unit = replace(unit, device_bytes=size)
                units[unit.unit_id] = unit
        events.extend(resident_events)
        _validate_alias_owners(catalog, {(u.component, name) for u in units.values() for name in u.tensors})
        movable = {unit.component for unit in units.values()}
        triggers = frozenset(name for names in yielders.values() for name in names if name not in movable)
        if estimates:
            _check_component_fit(topology, self.ctx.rank, units)
        rings = plan_rings(units, shard_bytes)
        components = {}
        placements = {}
        resident_bytes = 0
        fs = topology.coordinates[self.ctx.rank].fs
        owners = {name: unit for unit in units.values() for name in unit.tensors}
        for name, entry in catalog.entries.items():
            component_units = tuple(unit.unit_id for unit in units.values() if unit.component == name)
            estimate = estimates.get(name)
            choice_for_name = selected.get(name)
            setting = choice_for_name.setting if choice_for_name else None
            components[name] = ComponentPlacement(
                name,
                entry.decl.role,
                setting is not None,
                setting.mode.value if setting else None,
                Transport(setting.weight_transfer.value) if setting else None,
                component_units,
                tuple(t.name for t in entry.tensors if t.name not in owners),
                entry.hsdp_managed,
                estimate.cold_start if estimate else None,
                estimate.group_size if estimate else None,
                estimate.group_index if estimate else None,
                not entry.hsdp_managed and not component_units,
                discovered[name],
            )
            divisor = fs.size if entry.hsdp_managed and fs is not None else 1
            for tensor in entry.tensors:
                owner = owners.get(tensor.name)
                placement = (
                    TensorPlacement(
                        "host",
                        owner.unit_id,
                        owner.transport,
                        "sharded" if owner.transport is Transport.ALLGATHER else "local",
                    )
                    if owner
                    else TensorPlacement("hsdp" if entry.hsdp_managed else "device", None, None, None)
                )
                for alias in (tensor.name, *tensor.aliases):
                    placements[alias] = placement
                if owner is None:
                    span = tensor.nbytes
                    resident_bytes += (span + divisor - 1) // divisor
            if policy is not None:
                facts = components[name]
                fields = {
                    "component": name,
                    "role": facts.role,
                    "key": choice_for_name.key if choice_for_name else "none",
                    "mode": facts.mode or "none",
                    "transfer": facts.weight_transfer.value if facts.weight_transfer else "none",
                    "units": len(component_units),
                    "unit_kinds": tuple(dict.fromkeys(units[u].kind.value for u in component_units)),
                    "trigger": tuple(dict.fromkeys(units[u].trigger.value for u in component_units)),
                    "cold_path": facts.cold_start or "none",
                    "backend": "shard" if estimate else "local" if component_units else "none",
                    "cold_start": facts.cold_start or "none",
                    "fully_resident": facts.fully_resident,
                }
                events.append(PlanEvent("component_plan", fields))
        demand = DeviceDemand(
            resident_bytes,
            sum(prod(slot.shape) * slot.dtype.itemsize for slot in catalog.overlay_slots),
            sum(ring.buffer_bytes for ring in rings.values()),
            2 * max(shard_bytes.values(), default=0) + sum(spec.group_size * 8 for spec in estimates.values()),
            catalog.write_transient.adapter_delta_bytes + _quant_scratch(catalog),
            service_use_bytes(units, components),
        )
        request = HostRequest(
            tuple(
                HostUnitRequest(
                    u.unit_id, u.component, "sharded" if u.transport is Transport.ALLGATHER else "local", u.tensors
                )
                for u in units.values()
            ),
            MappingProxyType(estimates),
            2 * 256 * 1024**2 if units else 0,
            max(
                catalog.write_transient.quant_layer_bytes,
                max((tensors[name].nbytes for name in owners), default=0) + catalog.write_transient.adapter_delta_bytes,
            ),
            all(entry.shapes_final for entry in catalog.entries.values() if not entry.hsdp_managed),
        )
        streaming = [u.unit_id for u in units.values() if u.trigger is Trigger.RING]
        resident = [u.unit_id for u in units.values() if u.kind is UnitKind.RESIDENT_LAYERS]
        registration = (*streaming, *resident, *sorted(set(units).difference(streaming, resident)))
        result = PlacementPlan(
            components,
            units,
            rings,
            yielders,
            triggers,
            demand,
            registration,
            policy.host.pin_cpu_memory if policy is not None else True,
            policy.host.registration_limit_bytes if policy is not None else 0,
            catalog,
            tensors,
            placements,
            request,
            unmatched,
            rank=self.ctx.rank,
            _events=tuple(events),
        )
        for event in result.describe():
            from ..observability import log_event

            log_event(logger, event.event, level=logging.INFO, **event.fields)
        return result

    def prepare_materialization(
        self, model: nn.Module, plan: PlacementPlan, storage: HostStorage
    ) -> UnifiedLoadTransaction:
        """Admit device capacity and return the owning resident/module transaction."""
        from .transaction import prepare_resident

        return prepare_resident(self.ctx, model, plan, storage)

    def setup_compile(self, model: nn.Module, catalog: ComponentCatalog, runtime: OffloadRuntime) -> None:
        """Compile committed catalog targets through the generic setup boundary."""
        from .compile_setup import setup_compile

        setup_compile(self.ctx, model, catalog, runtime)
