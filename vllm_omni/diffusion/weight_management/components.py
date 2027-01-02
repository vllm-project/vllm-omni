# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Component declarations and catalog contracts shared by weight management components.

ComponentDecl describes model roots; ComponentCatalog owns metadata and the
single-assignment planning/commit writes. Declaration and catalog lookups use
weak pipeline registration. Concrete loading, placement, and host storage stay
outside this module."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from operator import attrgetter
from types import MappingProxyType
from typing import Literal
from weakref import WeakKeyDictionary

import torch
from torch import nn

from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError, PlanningError
from vllm_omni.diffusion.weight_management.interfaces import storage_span

Role = Literal["dit", "text_encoder", "image_encoder", "audio_encoder", "vae", "other"]


@dataclass(frozen=True)
class ShardGroupSpec:
    """Named group size and this rank's local coordinate, validated during assembly."""

    name: str
    size: int
    rank: int


@dataclass(frozen=True)
class AdapterLocation:
    """Adapter path or Hub repository, optional file/revision, and format; no file reads."""

    location: str
    filename: str | None
    revision: str | None
    format: str


@dataclass(frozen=True)
class FixedAdapter:
    """Component-local adapter name and source with root-relative target patterns.

    The apply mode selects fusion or a fixed overlay."""

    name: str
    source: AdapterLocation
    targets: tuple[str, ...]
    apply: Literal["fuse", "overlay"]


@dataclass(frozen=True)
class ComponentDecl:
    """Named component role, one or more pipeline roots, and closed planning fields.

    Repeated blocks, unit groups and adapter targets are relative to roots.
    An empty unit-group path targets each root itself. A wildcard consumes
    exactly one child path segment."""

    name: str
    role: Role
    path: str | tuple[str, ...]
    repeated_blocks: tuple[str, ...] | None = None
    unit_groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    shard_group: ShardGroupSpec | None = None
    fixed_adapters: tuple[FixedAdapter, ...] = ()


@dataclass(frozen=True)
class TensorDecl:
    """Canonical tensor name, aliases, layout, and write-source metadata.

    The owning module path is canonical. Required/source describe write coverage;
    no live tensor is retained."""

    name: str
    aliases: tuple[str, ...]
    module: str
    kind: Literal["parameter", "buffer", "data", "quant_output", "fixed_overlay"]
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    required: bool
    source: str | None

    @cached_property
    def nbytes(self) -> int:
        """Storage span including any gaps between strided elements."""
        return storage_span(self.shape, self.dtype, self.stride)


@dataclass
class CatalogEntry:
    """One component's canonical roots, carved subtrees, tensors, and loading facts.

    Residency is None until commit; the catalog sets it once. Other facts describe
    the structure before writing."""

    decl: ComponentDecl
    roots: tuple[str, ...]
    carved: tuple[str, ...]
    tensors: tuple[TensorDecl, ...]
    rule_tables: tuple[str, ...]
    hsdp_managed: bool
    shapes_final: bool
    finalize_replaced: tuple[str, ...]
    fully_resident: bool | None


@dataclass(frozen=True)
class TransientNeed:
    """Bound adapter reconstruction/read scratch and one layer's pre-quantization parameters.

    Adapter bytes conservatively bound both device fusion and host factor reads.
    """

    adapter_delta_bytes: int
    quant_layer_bytes: int


@dataclass(frozen=True)
class OverlaySlotDecl:
    """Permanent dynamic slot name, canonical layer path, shape, and dtype; no component owner."""

    name: str
    layer: str
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class DynamicLoraSpec:
    """Slot rank, whether it came from a flag, and an optional startup adapter path."""

    slot_rank: int
    from_flag: bool
    startup_adapter: str | None


class ComponentCatalog:
    """Component/tensor metadata with read-only indexes and single-assignment writes.

    Ownership and dtype diagnostics remain deferred until require_complete().
    The catalog retains no pipeline reference; bound overlay tensors are separate
    runtime resources."""

    entries: Mapping[str, CatalogEntry]
    declaration_order: tuple[str, ...]
    overlay_slots: tuple[OverlaySlotDecl, ...]
    wrapped_layers: tuple[str, ...]
    dynamic_lora: DynamicLoraSpec | None
    write_transient: TransientNeed
    ownership_violations: tuple[str, ...]
    dtype_violations: tuple[str, ...]

    def __init__(
        self,
        entries: Mapping[str, CatalogEntry],
        declaration_order: tuple[str, ...],
        *,
        overlay_slots: tuple[OverlaySlotDecl, ...] = (),
        wrapped_layers: tuple[str, ...] = (),
        dynamic_lora: DynamicLoraSpec | None = None,
        write_transient: TransientNeed = TransientNeed(0, 0),
        ownership_violations: tuple[str, ...] = (),
        dtype_violations: tuple[str, ...] = (),
        module_owners: Mapping[str, str] | None = None,
    ) -> None:
        """Index entries in name order while preserving declaration selection order.

        Slot, wrapper, transient, and violation arguments are construction facts.
        module_owners maps canonical and alias paths to unique component names.
        Raise ConstructionError for duplicate overlay slot names."""
        self._invalidated = False
        self.entries = MappingProxyType(dict(sorted(entries.items())))
        self.declaration_order = declaration_order
        self.overlay_slots = overlay_slots
        self.wrapped_layers = wrapped_layers
        self.dynamic_lora = dynamic_lora
        self.write_transient = write_transient
        self.dtype_violations = dtype_violations
        self._module_owners = dict(module_owners or {})
        self._owners: dict[str, str | None] = {}
        violations = list(ownership_violations)
        for component, entry in self.entries.items():
            for tensor in entry.tensors:
                for name in (tensor.name, *tensor.aliases):
                    if name in self._owners:
                        violations.append(f"duplicate tensor name or alias: {name}")
                        self._owners[name] = None
                    else:
                        self._owners[name] = component
        self.ownership_violations = tuple(violations)
        self._discovered_blocks: dict[str, tuple[str, ...]] = {}
        self._weight_generation = 0
        self._bound_overlay_slots: dict[str, torch.Tensor] = {}
        self._slot_decls = {slot.name: slot for slot in overlay_slots}
        if len(self._slot_decls) != len(overlay_slots):
            raise ConstructionError("overlay slot names must be unique")

    @property
    def discovered_blocks(self) -> Mapping[str, tuple[str, ...]]:
        """Return a read-only view of component block paths recorded by planning."""
        return MappingProxyType(self._discovered_blocks)

    @property
    def bound_overlay_slots(self) -> Mapping[str, torch.Tensor]:
        """Return a read-only view of committed slot names and their live tensors."""
        return MappingProxyType(self._bound_overlay_slots)

    def require_complete(self) -> None:
        """Raise PlanningError with every recorded ownership and dtype violation."""
        if self._invalidated:
            raise LifecycleError("component catalog was invalidated")
        violations = self.ownership_violations + self.dtype_violations
        if violations:
            raise PlanningError("incomplete component catalog:\n" + "\n".join(violations))

    def owner(self, tensor_name: str) -> str:
        """Return the owner of a canonical/alias tensor name, or raise PlanningError."""
        owner = self._owners.get(tensor_name)
        if owner is None:
            raise PlanningError("tensor has no unique component owner", where=tensor_name)
        return owner

    def module_owner(self, module_path: str) -> str:
        """Return a module path's unique component owner, or raise PlanningError."""
        try:
            return self._module_owners[module_path]
        except KeyError as exc:
            raise PlanningError("module has no unique component owner", where=module_path) from exc

    def set_discovered_blocks(self, component: str, paths: tuple[str, ...]) -> None:
        """Record component block paths once during planning.

        Raise LifecycleError for an unknown component or a repeated write."""
        self._entry(component)
        if component in self._discovered_blocks:
            raise LifecycleError("discovered blocks already recorded", component=component)
        self._discovered_blocks[component] = paths

    def bind_overlay_slot(self, name: str, tensor: torch.Tensor) -> None:
        """Bind a named slot once to a tensor with its declared shape and dtype.

        Raise LifecycleError for an unknown/already-bound slot or a shape/dtype mismatch."""
        if name not in self._slot_decls:
            raise LifecycleError("unknown overlay slot", where=name)
        if name in self._bound_overlay_slots:
            raise LifecycleError("overlay slot already bound", where=name)
        slot = self._slot_decls[name]
        if tuple(tensor.shape) != slot.shape or tensor.dtype != slot.dtype:
            raise LifecycleError("overlay slot shape/dtype mismatch", where=name)
        if self.wrapped_layers:
            layer = attrgetter(slot.layer)(pipeline_of(self))
            kind, index = name[len(slot.layer) + 1 :].split(".")
            layer.bind_lora_slot(kind, int(index), tensor)
        self._bound_overlay_slots[name] = tensor

    def set_fully_resident(self, component: str, value: bool) -> None:
        """Commit component residency once to a boolean value.

        Raise LifecycleError for an unknown component, repeated write, or non-bool."""
        entry = self._entry(component)
        if entry.fully_resident is not None:
            raise LifecycleError("component residency already committed", component=component)
        if not isinstance(value, bool):
            raise LifecycleError("component residency must be bool", component=component)
        entry.fully_resident = value

    def _entry(self, component: str) -> CatalogEntry:
        """Return a named entry, or raise LifecycleError for an unknown component."""
        try:
            return self.entries[component]
        except KeyError as exc:
            raise LifecycleError("unknown component", component=component) from exc


_DECLARATIONS: WeakKeyDictionary[nn.Module, tuple[ComponentDecl, ...]] = WeakKeyDictionary()
_CATALOGS: WeakKeyDictionary[nn.Module, ComponentCatalog] = WeakKeyDictionary()


def declare_components(pipeline: nn.Module, decls: Sequence[ComponentDecl]) -> None:
    """Record this pipeline instance's declaration sequence without attaching state.

    Explicit declarations replace inference, including an empty sequence.
    Raise ConstructionError on a repeated call; field checks occur at assembly."""
    if pipeline in _DECLARATIONS:
        raise ConstructionError("declare_components may be called only once")
    _DECLARATIONS[pipeline] = tuple(decls)


def invalidate_catalog(pipeline: nn.Module) -> None:
    """Retire the registered snapshot before structural edits, retaining declarations."""
    previous = _CATALOGS.pop(pipeline, None)
    if previous is not None:
        previous._invalidated = True


def catalog(pipeline: nn.Module) -> ComponentCatalog:
    """Return the registered pipeline catalog, or raise LifecycleError if absent."""
    if not using_unified_weights():
        raise LifecycleError("catalog is unavailable in legacy mode")
    try:
        return _CATALOGS[pipeline]
    except KeyError as exc:
        raise LifecycleError("pipeline has no unified catalog") from exc


def pipeline_of(catalog: ComponentCatalog) -> nn.Module:
    """Return the live pipeline registered for this catalog.

    Raise LifecycleError if no matching pipeline remains; lookup does not retain it."""
    for pipeline, candidate in _CATALOGS.items():
        if candidate is catalog:
            return pipeline
    raise LifecycleError("catalog has no live pipeline")


def using_unified_weights() -> bool:
    """Read the process selector lazily for the mode-aware catalog queries."""
    from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
    from vllm_omni.diffusion.weight_management.startup import process_weight_backend

    return process_weight_backend() is WeightBackend.UNIFIED


def layer_unit_groups(config: object, *, allgather: bool) -> dict[str, tuple[str, ...]]:
    """Expose layer selectors and requested unit groups before component declaration.

    Keys are the configured names or roles. A selector without groups requests
    the default repeated blocks and is included with an empty tuple.
    """
    from .policy import Mode, cached_policy

    policy = cached_policy(config)
    if policy is None:
        return {}
    return {
        selector.key: selector.setting.units
        for selector in policy.selectors
        if selector.setting is not None and selector.setting.mode is Mode.LAYER and selector.uses_allgather == allgather
    }


def repeated_block_paths(
    pipeline: nn.Module, component: str, *, legacy: Callable[[], Sequence[str]]
) -> tuple[str, ...]:
    """Read explicit or planned paths; call the original expression only in legacy mode."""
    if not using_unified_weights():
        return tuple(legacy())
    registered = catalog(pipeline)
    entry = registered._entry(component)
    if entry.decl.repeated_blocks is not None:
        return entry.decl.repeated_blocks
    if entry.hsdp_managed:
        return ()
    try:
        return registered.discovered_blocks[component]
    except KeyError as exc:
        raise LifecycleError("repeated blocks have not been planned", component=component) from exc


def component_paths(pipeline: nn.Module, role: Role, *, legacy: Callable[[], Sequence[str]]) -> tuple[str, ...]:
    """Return canonical role roots in declaration order, or the lazy legacy result."""
    if not using_unified_weights():
        return tuple(legacy())
    registered = catalog(pipeline)
    return tuple(
        root
        for name in registered.declaration_order
        if registered.entries[name].decl.role == role
        for root in registered.entries[name].roots
    )


def lora_target_paths(pipeline: nn.Module, *, legacy: Callable[[], Sequence[str]]) -> tuple[str, ...]:
    """Combine canonical DiT roots with explicit LoRA modules, preserving order."""
    if not using_unified_weights():
        return tuple(legacy())
    registered = catalog(pipeline)
    paths = list(component_paths(pipeline, "dit", legacy=legacy))
    for path in getattr(pipeline, "_lora_components", ()) or ():
        if path not in registered._module_owners:
            if any(not path or child.startswith(path + ".") for child in registered._module_owners):
                paths.append(path)
            continue
        entry = registered.entries[registered.module_owner(path)]
        target = attrgetter(path)(pipeline) if path else pipeline
        for root in entry.roots:
            module = attrgetter(root)(pipeline) if root else pipeline
            for relative, child in module.named_modules():
                if child is target:
                    paths.append(".".join(part for part in (root, relative) if part))
                    break
            else:
                continue
            break
    return tuple(dict.fromkeys(paths))


def fully_resident(pipeline: nn.Module, component: str, *, legacy: Callable[[], bool]) -> bool:
    """Read committed residency, rejecting a component queried before commit."""
    if not using_unified_weights():
        return legacy()
    value = catalog(pipeline)._entry(component).fully_resident
    if value is None:
        raise LifecycleError("component residency has not been committed", component=component)
    return value


def execution_device() -> torch.device:
    """Return the distributed rank's execution device through the existing resolver."""
    from vllm_omni.diffusion.distributed.utils import get_local_device

    return get_local_device()


def weight_generation(pipeline: nn.Module) -> int:
    """Return this catalog's write generation, initially zero across startup commit."""
    return catalog(pipeline)._weight_generation


def bump_weight_generation(pipeline: nn.Module) -> None:
    """Advance generation once after a dynamic manager finishes a slot write."""
    catalog(pipeline)._weight_generation += 1
