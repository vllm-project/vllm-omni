# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Model component declarations and the tensor ownership index."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType
from typing import Literal
from weakref import WeakKeyDictionary

import torch
from torch import nn

from vllm_omni.diffusion.weight_management.errors import ConstructionError, PlanningError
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

    Repeated-block and adapter targets are relative to roots. Assembly validates
    fields; declaration registration alone does not consume them."""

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


class ComponentCatalog:
    """Index component metadata and report deferred ownership and dtype errors."""

    entries: Mapping[str, CatalogEntry]
    declaration_order: tuple[str, ...]

    ownership_violations: tuple[str, ...]
    dtype_violations: tuple[str, ...]

    def __init__(
        self,
        entries: Mapping[str, CatalogEntry],
        declaration_order: tuple[str, ...],
        *,
        ownership_violations: tuple[str, ...] = (),
        dtype_violations: tuple[str, ...] = (),
        module_owners: Mapping[str, str] | None = None,
    ) -> None:
        """Keep deterministic lookup order separate from declaration order."""
        self.entries = MappingProxyType(dict(sorted(entries.items())))
        self.declaration_order = declaration_order
        self.ownership_violations = ownership_violations
        self.dtype_violations = dtype_violations
        self._module_owners = dict(module_owners or {})
        self._owners = {
            name: component
            for component, entry in self.entries.items()
            for tensor in entry.tensors
            for name in (tensor.name, *tensor.aliases)
        }

    def require_complete(self) -> None:
        """Raise PlanningError with every recorded ownership and dtype violation."""
        violations = self.ownership_violations + self.dtype_violations
        if violations:
            raise PlanningError("incomplete component catalog:\n" + "\n".join(violations))

    def owner(self, tensor_name: str) -> str:
        """Return the owner of a canonical/alias tensor name, or raise PlanningError."""
        try:
            return self._owners[tensor_name]
        except KeyError as exc:
            raise PlanningError("tensor has no unique component owner", where=tensor_name) from exc

    def module_owner(self, module_path: str) -> str:
        """Return a module path's unique component owner, or raise PlanningError."""
        try:
            return self._module_owners[module_path]
        except KeyError as exc:
            raise PlanningError("module has no unique component owner", where=module_path) from exc


_DECLARATIONS: WeakKeyDictionary[nn.Module, tuple[ComponentDecl, ...]] = WeakKeyDictionary()


def declare_components(pipeline: nn.Module, decls: Sequence[ComponentDecl]) -> None:
    """Record this pipeline instance's declaration sequence without attaching state.

    Explicit declarations replace inference, including an empty sequence.
    Raise ConstructionError on a repeated call; field checks occur at assembly."""
    if pipeline in _DECLARATIONS:
        raise ConstructionError("declare_components may be called only once")
    _DECLARATIONS[pipeline] = tuple(decls)
