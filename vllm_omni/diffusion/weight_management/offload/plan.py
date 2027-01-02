# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Immutable placement records, deterministic signatures and atomic group binding."""

from __future__ import annotations

import enum
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import torch

from ..components import ComponentCatalog, TensorDecl
from ..errors import GroupConfirmationError, LifecycleError
from ..interfaces import AllGatherGroups, HostRequest
from ..interfaces import storage_span as storage_span

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


class UnitKind(enum.Enum):
    """Partition represented by a transfer Unit."""

    MODULE = "module"
    BLOCK = "block"
    GROUP = "group"
    RESIDENT_LAYERS = "resident"
    REMAINDER = "remainder"


class Trigger(enum.Enum):
    """Event that makes a Unit available."""

    USE = "use"
    RING = "ring"


class Transport(enum.Enum):
    """Source-to-device transfer mechanism."""

    RANK_LOCAL = "rank-local"
    ALLGATHER = "allgather"


@dataclass(frozen=True)
class Unit:
    """Disjoint transfer partition with canonical roots and tensor names."""

    unit_id: str
    component: str
    kind: UnitKind
    trigger: Trigger
    transport: Transport
    roots: tuple[str, ...]
    hook_targets: tuple[str, ...]
    tensors: tuple[str, ...]
    nbytes: int
    device_bytes: int
    order: int


@dataclass(frozen=True)
class ComponentPlacement:
    """Placement facts published for one catalog component."""

    name: str
    role: str
    selected: bool
    mode: Literal["module", "layer"] | None
    weight_transfer: Transport | None
    units: tuple[str, ...]
    resident_tensors: tuple[str, ...]
    hsdp_managed: bool
    cold_start: Literal["thin", "full_then_trim"] | None
    group_size: int | None
    group_index: int | None
    fully_resident: bool
    discovered_blocks: tuple[str, ...]


@dataclass(frozen=True)
class RingPlan:
    """Fixed Transport ring layout and expected successors."""

    transport: Transport
    buffer_bytes: int
    units: tuple[str, ...]
    successors: Mapping[str, str | None]
    shard_slot_bytes: int

    def __post_init__(self) -> None:
        """Snapshot successors so caller mutation cannot change a plan."""
        object.__setattr__(self, "successors", MappingProxyType(dict(self.successors)))


@dataclass(frozen=True)
class DeviceDemand:
    """Independent permanent and peak transient device admission terms."""

    resident_bytes: int
    overlay_bytes: int
    ring_bytes: int
    shard_slot_bytes: int
    write_transient_bytes: int
    service_use_bytes: int


@dataclass(frozen=True)
class TensorPlacement:
    """Residency and optional transfer ownership of one canonical tensor."""

    residency: Literal["host", "device", "hsdp"]
    unit_id: str | None
    transport: Transport | None
    backend: Literal["local", "sharded"] | None


@dataclass(frozen=True)
class PlanEvent:
    """Immutable structured planning message for description and logging."""

    event: str
    fields: Mapping[str, object]

    def __post_init__(self) -> None:
        """Snapshot event fields independently of the planner's dictionaries."""
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))


@dataclass(frozen=True)
class PlacementPlan:
    """Placement snapshot with an explicit replica rank and one-time group binding.

    The rank uses the same replica coordinates as Topology and AllGatherGroup.
    """

    components: Mapping[str, ComponentPlacement]
    units: Mapping[str, Unit]
    rings: Mapping[Transport, RingPlan]
    yielders: Mapping[str, frozenset[str]]
    triggers: frozenset[str]
    device_demand: DeviceDemand
    registration_order: tuple[str, ...]
    pin_cpu_memory: bool
    registration_limit_bytes: int
    _catalog: ComponentCatalog = field(repr=False)
    _tensors: Mapping[str, TensorDecl] = field(repr=False)
    _placements: Mapping[str, TensorPlacement] = field(repr=False)
    _request: HostRequest = field(repr=False)
    _unmatched: frozenset[str] = field(default=frozenset(), repr=False)
    rank: int = field(kw_only=True)
    _events: tuple[PlanEvent, ...] = field(default=(), repr=False)
    _bound: bool = field(default=False, init=False, repr=False)
    _groups: Mapping[str, ProcessGroup] = field(default_factory=lambda: MappingProxyType({}), init=False, repr=False)

    def __post_init__(self) -> None:
        """Freeze all mapping snapshots independently of their input dictionaries."""
        for name in ("components", "units", "rings", "yielders", "_tensors", "_placements"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def placement(self, tensor_name: str) -> TensorPlacement:
        """Resolve a canonical or alias name, failing on unknown tensors."""
        try:
            return self._placements[tensor_name]
        except KeyError as exc:
            raise LifecycleError("unknown placement tensor", where=tensor_name) from exc

    def host_request(self) -> HostRequest:
        """Return private host Units and bounded staging/transient demand."""
        return self._request

    def collective_signature(self) -> dict[str, str]:
        """Return a detached transport-picklable signature snapshot."""
        signatures = {}
        for name, component in self.components.items():
            if component.group_size is None:
                continue
            from ..host.layout import flatten_shard_unit

            metadata = []
            for unit_id in component.units:
                unit = self.units[unit_id]
                if unit.transport is not Transport.ALLGATHER:
                    continue
                extents, _ = unit_layout([self._tensors[tensor] for tensor in unit.tensors])
                flat = flatten_shard_unit([extent for extent, _ in extents], component.group_size)
                metadata.append(
                    (
                        unit.unit_id,
                        unit.transport.value,
                        [(e.name, e.shape, str(e.dtype), e.stride, e.nbytes) for e, _ in extents],
                        [
                            (str(g.dtype), g.elements, g.segment_elements, g.segment_bytes, g.padded_bytes)
                            for g in flat.groups
                        ],
                    )
                )
            raw = json.dumps((component.group_size, metadata), sort_keys=True, separators=(",", ":")).encode()
            signatures[name] = hashlib.blake2b(raw, digest_size=16).hexdigest()
        return signatures

    def unmatched_policy_keys(self) -> frozenset[str]:
        """Return local strict misses for replica-wide point-1 confirmation."""
        return self._unmatched

    def bind_groups(self, groups: AllGatherGroups) -> None:
        """Validate local membership and coordinates, then publish all groups atomically.

        Raise GroupConfirmationError on any mismatch; failure leaves the plan unbound.
        A successful second call raises LifecycleError.
        """
        if self._bound:
            raise LifecycleError("placement groups already bound")
        bindings = {}
        for name, component in self.components.items():
            if component.group_size is None:
                continue
            candidates = groups.get(name, ())
            local = [group for group in candidates if self.rank in group.ranks]
            if (
                len(local) != 1
                or any((group.group is not None) != (self.rank in group.ranks) for group in candidates)
                or local[0].component != name
                or local[0].group is None
            ):
                raise GroupConfirmationError(f"{name}: expected one actual local group", component=name)
            actual = local[0]
            size = torch.distributed.get_world_size(actual.group)
            index = torch.distributed.get_rank(actual.group)
            if (
                tuple(sorted(set(actual.ranks))) != actual.ranks
                or (len(actual.ranks), actual.ranks.index(self.rank)) != (size, index)
                or (size, index) != (component.group_size, component.group_index)
            ):
                raise GroupConfirmationError(
                    f"{name}: estimated N={component.group_size}, r={component.group_index}; "
                    f"actual N={size}, r={index}, ranks={actual.ranks}",
                    component=name,
                )
            bindings[name] = actual.group
        object.__setattr__(self, "_groups", MappingProxyType(bindings))
        object.__setattr__(self, "_bound", True)

    def group(self, component: str) -> ProcessGroup:
        """Return a confirmed AllGather group; raise LifecycleError if unavailable."""
        if not self._bound or component not in self._groups:
            raise LifecycleError("component has no bound AllGather group", component=component)
        return self._groups[component]

    def cold_start(self, component: str) -> Literal["thin", "full_then_trim"] | None:
        """Return a known component's cold path, or fail for unknown components."""
        try:
            return self.components[component].cold_start
        except KeyError as exc:
            raise LifecycleError("unknown placement component", component=component) from exc

    def describe(self) -> tuple[PlanEvent, ...]:
        """Return immutable planning events in emission order."""
        return self._events


def unit_layout(
    tensors: Sequence[TensorDecl], *, kind: UnitKind | None = None
) -> tuple[tuple[tuple[TensorDecl, int], ...], int]:
    """Pack canonical extents in dtype/name order with 256-byte dtype groups."""
    offset = 0
    previous = None
    layout = []
    for tensor in sorted(tensors, key=lambda tensor: (str(tensor.dtype), tensor.name)):
        if tensor.dtype != previous:
            offset = (offset + 255) // 256 * 256
            previous = tensor.dtype
        boundary = 16 if kind is UnitKind.MODULE and len(tensor.shape) >= 3 else tensor.dtype.itemsize
        offset = (offset + boundary - 1) // boundary * boundary
        layout.append((tensor, offset))
        offset += tensor.nbytes
    alignment = 2 << 20 if kind is UnitKind.MODULE and offset >= 10 << 20 else 256
    return tuple(layout), (offset + alignment - 1) // alignment * alignment
