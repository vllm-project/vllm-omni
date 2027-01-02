# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Assemble component ownership metadata from a constructed diffusion pipeline.

build_catalog resolves declared or inferred roots, carves nested components,
and records completeness diagnostics. It reads no checkpoints, moves no weights,
and leaves ownership/dtype rejection to ComponentCatalog.require_complete()."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from operator import attrgetter
from typing import TYPE_CHECKING, Literal, NoReturn

import torch
from torch import nn

from vllm_omni.diffusion.models.interface import (
    FALLBACK_DIT_ATTRS,
    FALLBACK_ENCODER_ATTRS,
    FALLBACK_VAE_ATTRS,
    SupportsComponentDiscovery,
)

from ..components import (
    _CATALOGS,
    _DECLARATIONS,
    AdapterLocation,
    CatalogEntry,
    ComponentCatalog,
    ComponentDecl,
    FixedAdapter,
    OverlaySlotDecl,
    Role,
    ShardGroupSpec,
    TensorDecl,
    TransientNeed,
    invalidate_catalog,
)
from ..errors import ConstructionError

if TYPE_CHECKING:
    from .overlay import OverlayPlan

_IMAGE_ENCODERS = frozenset(
    ("image_encoder", "vision_encoder", "vision_model", "gen_image_condition_refiner", "conditioning")
)


def _resolve(root: nn.Module, path: str) -> object:
    """Resolve a dotted attribute path, including ordinary objects; return None if missing."""
    try:
        return attrgetter(path)(root) if path else root
    except AttributeError:
        return None


def _infer(pipeline: nn.Module) -> tuple[ComponentDecl, ...]:
    """Return declarations in legacy discovery attribute order, without typed fields.

    Skip missing/non-module attributes and duplicate module objects within a role
    group; encoder roles follow the last path segment."""
    groups: tuple[tuple[Sequence[str], Role], ...]
    if isinstance(pipeline, SupportsComponentDiscovery):
        groups = (
            (pipeline._dit_modules, "dit"),
            (pipeline._encoder_modules, "text_encoder"),
            (pipeline._vae_modules, "vae"),
            (pipeline._resident_modules, "other"),
        )
    else:
        groups = ((FALLBACK_DIT_ATTRS, "dit"), (FALLBACK_ENCODER_ATTRS, "text_encoder"), (FALLBACK_VAE_ATTRS, "vae"))
    declarations = []
    for paths, default_role in groups:
        seen: set[int] = set()
        for path in paths:
            module = _resolve(pipeline, path)
            if not isinstance(module, nn.Module) or id(module) in seen:
                continue
            seen.add(id(module))
            role: Role = default_role
            if role == "text_encoder":
                last = path.rsplit(".", 1)[-1]
                if last in _IMAGE_ENCODERS:
                    role = "image_encoder"
                elif last == "vae":
                    role = "vae"
            declarations.append(ComponentDecl(path, role, path))
    return tuple(declarations)


@dataclass(frozen=True)
class ComponentFacts:
    """Rule/quantization facts supplied before catalog indexes are assembled."""

    rule_tables: tuple[str, ...] = ()
    hsdp_managed: bool = False
    shapes_final: bool = True
    finalize_replaced: tuple[str, ...] = ()


def _declarations(pipeline: nn.Module) -> tuple[ComponentDecl, ...]:
    declared = _DECLARATIONS.get(pipeline)
    return _infer(pipeline) if declared is None else declared


def _index_modules(
    pipeline: nn.Module, declarations: Iterable[ComponentDecl]
) -> tuple[dict[str, nn.Module], dict[str, list[str]]]:
    """Visit declared roots first, including those behind ordinary objects."""
    modules: dict[str, nn.Module] = {}
    resolved: dict[str, list[str]] = {}
    for decl in declarations:
        paths = (decl.path,) if isinstance(decl.path, str) else decl.path
        resolved[decl.name] = []
        for path in paths:
            root = _resolve(pipeline, path)
            if isinstance(root, nn.Module):
                resolved[decl.name].append(path)
                for name, module in root.named_modules(prefix=path, remove_duplicate=False):
                    modules.setdefault(name, module)
    for name, module in pipeline.named_modules(remove_duplicate=False):
        modules.setdefault(name, module)
    return modules, resolved


def _canonical(modules: Mapping[str, nn.Module]) -> dict[int, str]:
    """The first path to each module wins, including tied subtrees."""
    paths: dict[int, str] = {}
    for path, module in modules.items():
        paths.setdefault(id(module), path)
    return paths


def build_catalog(
    pipeline: nn.Module,
    *,
    sources: Mapping[str, str] | None = None,
    overlay_slots: tuple[OverlaySlotDecl, ...] = (),
    dtype_violations: tuple[str, ...] = (),
    adapter_formats: Mapping[str, Callable[[nn.Module], bool]] | None = None,
    component_facts: Mapping[str, ComponentFacts] | None = None,
    write_transient: TransientNeed = TransientNeed(0, 0),
    tensor_replacements: Mapping[str, tuple[TensorDecl, ...]] | None = None,
    overlay: OverlayPlan | None = None,
) -> ComponentCatalog:
    """Register canonical ownership under declared or inferred component roots.

    Validate declaration syntax here. Defer ownership and dtype diagnostics to
    require_complete() so callers can report them together before allocation.
    """
    invalidate_catalog(pipeline)
    sources = sources or {}
    component_facts = component_facts or {}
    tensor_replacements = tensor_replacements or {}
    wrapped_layers = () if overlay is None else overlay.wrapped_layers
    wrapper_paths = () if overlay is None else overlay.wrapper_paths
    wrapper_depths = {} if overlay is None else overlay.wrapper_depths

    def normalize(path: str) -> str:
        """Canonicalize only recorded overlay wrapper boundaries."""
        if not wrapped_layers:
            return path
        from .overlay import canonical_name

        return canonical_name(path, wrapper_paths, wrapper_depths)

    declarations = _declarations(pipeline)
    ownership_violations: list[str] = []
    source_by_id: dict[int, tuple[str, str]] = {}
    for source_path, binding in sources.items():
        value = _resolve(pipeline, source_path)
        if isinstance(value, torch.Tensor):
            first_path, first_binding = source_by_id.setdefault(id(value), (source_path, binding))
            if first_binding != binding:
                ownership_violations.append(
                    f"conflicting sources for one tensor: {first_path} -> {first_binding}, {source_path} -> {binding}"
                )
    targets: list[tuple[str, str, nn.Module]] = []
    present: dict[str, bool] = {}
    shard_groups: dict[str, ShardGroupSpec] = {}
    for decl in declarations:
        if not isinstance(decl, ComponentDecl):
            raise ConstructionError("declarations must be ComponentDecl values")
        if not isinstance(decl.name, str) or not decl.name or decl.name in present:
            raise ConstructionError("component names must be nonempty and unique")
        present[decl.name] = _validate_fields(pipeline, decl, shard_groups, adapter_formats, source_by_id, targets)
    modules, resolved = _index_modules(pipeline, (decl for decl in declarations if present[decl.name]))
    canonical = _canonical(modules)
    roots = {
        name: tuple(dict.fromkeys(canonical[id(modules[path])] for path in paths)) for name, paths in resolved.items()
    }
    descendants = {
        path: {id(child) for child in modules[path].modules()} for own_roots in roots.values() for path in own_roots
    }
    carved_paths: dict[str, dict[str, None]] = {name: {} for name in roots}
    for name, own_roots in roots.items():
        for inner in own_roots:
            enclosing = [
                (other, outer)
                for other, other_roots in roots.items()
                if other != name
                for outer in other_roots
                if outer != inner and id(modules[inner]) in descendants[outer]
            ]
            for other, _ in enclosing:
                carved_paths[other][inner] = None
            nearest = {
                other
                for other, outer in enclosing
                if not any(outer != deeper and id(modules[deeper]) in descendants[outer] for _, deeper in enclosing)
            }
            if len(nearest) > 1:
                ownership_violations.append(f"nested root {inner} has multiple enclosing components: {sorted(nearest)}")

    candidates = {
        path: tuple(
            name
            for name, own_roots in roots.items()
            if any(id(module) in descendants[root] for root in own_roots)
            and not any(id(module) in descendants[inner] for inner in carved_paths[name])
        )
        for path, module in modules.items()
    }
    module_owners = {path: owners[0] for path, owners in candidates.items() if len(owners) == 1}
    for component, field, target in targets:
        path = canonical.get(id(target))
        if path is None or module_owners.get(path) != component:
            raise ConstructionError(f"{field} must belong to its declaring component", component=component)
    observed: dict[int, _Tensor] = {}
    for module_path, module in modules.items():
        canonical_module = canonical[id(module)]
        for name, tensor in module.named_parameters(recurse=False, remove_duplicate=False):
            path = _join(module_path, name)
            record = observed.setdefault(id(tensor), _Tensor(tensor, canonical_module, "parameter", [], False))
            record.paths.append(path)
            record.persistent = True
        for name, tensor in module.named_buffers(recurse=False, remove_duplicate=False):
            path = _join(module_path, name)
            persistent = name not in module._non_persistent_buffers_set
            record = observed.setdefault(id(tensor), _Tensor(tensor, canonical_module, "buffer", [], False))
            record.paths.append(path)
            record.persistent |= persistent

    component_tensors: dict[str, list[TensorDecl]] = {name: [] for name in present}
    for record in observed.values():
        paths = tuple(dict.fromkeys(record.paths))
        source_info = source_by_id.get(id(record.tensor))
        source = source_info[1] if source_info is not None else None
        if source is not None and source.startswith("declared:"):
            source = "declared:" + normalize(source.removeprefix("declared:"))
        if not record.persistent and source is None:
            continue
        module_paths = {path.rpartition(".")[0] for path in paths}
        owners = {owner for path in module_paths for owner in candidates[path]}
        if len(owners) != 1:
            reason = "missing ownership" if not owners else f"multiple ownership {sorted(owners)}"
            ownership_violations.append(f"{reason}: {', '.join(paths)}")
            continue
        replaced = {normalize(canonical[id(modules[path])]) in tensor_replacements for path in module_paths}
        if True in replaced:
            if False in replaced:
                ownership_violations.append(f"partial tensor replacement: {', '.join(paths)}")
            continue
        owner = next(iter(owners))
        tensor = record.tensor
        primary, *aliases = dict.fromkeys(map(normalize, paths))
        component_tensors[owner].append(
            TensorDecl(
                primary,
                tuple(aliases),
                normalize(record.module),
                "fixed_overlay"
                if overlay is not None and id(tensor) in overlay.fixed_tensors
                else record.kind
                if record.persistent
                else "data",
                tuple(tensor.shape),
                tensor.dtype,
                tuple(tensor.stride()),
                True,
                source,
            )
        )
    for path, tensors in tensor_replacements.items():
        if path in modules and canonical[id(modules[path])] != path:
            ownership_violations.append(f"quantization outputs require a canonical module path: {path}")
            continue
        output_owners = candidates.get(path, ())
        if len(output_owners) != 1:
            ownership_violations.append(f"quantization outputs have no unique ownership: {path}")
            continue
        output_by_attribute: dict[str, str] = {}
        for output in tensors:
            if (
                output.module != path
                or output.name.rpartition(".")[0] != path
                or any(modules.get(alias.rpartition(".")[0]) is not modules[path] for alias in output.aliases)
            ):
                ownership_violations.append(
                    f"quantization output {output.name} (module {output.module}, aliases {output.aliases}) "
                    f"must belong to replacement module {path}"
                )
                continue
            for name in (output.name, *output.aliases):
                attribute = name.rpartition(".")[2]
                previous = output_by_attribute.setdefault(attribute, output.name)
                if previous != output.name:
                    ownership_violations.append(
                        f"conflicting quantization outputs {previous} and {output.name} for {_join(path, attribute)}"
                    )
        component_tensors[output_owners[0]].extend(tensors)
    entries = {}
    for decl in declarations:
        name = decl.name
        if not component_tensors[name]:
            continue
        facts = component_facts.get(name, ComponentFacts())
        entries[name] = CatalogEntry(
            decl,
            roots[name],
            tuple(carved_paths[name]),
            tuple(component_tensors[name]),
            facts.rule_tables,
            facts.hsdp_managed,
            facts.shapes_final,
            facts.finalize_replaced,
            None,
        )
    result = ComponentCatalog(
        entries,
        tuple(entries),
        overlay_slots=overlay_slots or (() if overlay is None else overlay.overlay_slots),
        wrapped_layers=wrapped_layers,
        dynamic_lora=None if overlay is None else overlay.dynamic_lora,
        ownership_violations=tuple(ownership_violations),
        dtype_violations=dtype_violations,
        write_transient=write_transient,
        module_owners={path: owner for path, owner in module_owners.items() if owner in entries},
    )
    _CATALOGS[pipeline] = result
    return result


def _join(parent: str, name: str) -> str:
    """Return a child name qualified by parent, treating an empty parent as the root."""
    return f"{parent}.{name}" if parent else name


def _contains(root: str, path: str) -> bool:
    """Return whether path equals or descends from root at a dot-segment boundary."""
    return not root or root == path or path.startswith(root + ".")


@dataclass
class _Tensor:
    """Temporary live tensor, canonical module, kind, aliases, and persistence facts.

    Assembly groups occurrences by tensor identity; this record never enters the
    returned catalog."""

    tensor: torch.Tensor
    module: str
    kind: Literal["parameter", "buffer"]
    paths: list[str]
    persistent: bool


_ADAPTER_FORMATS = frozenset(("diffusers", "kohya", "fasth3", "vdn", "ltx_phase", "longcat_dmd"))
_ROLES = frozenset(("dit", "text_encoder", "image_encoder", "audio_encoder", "vae", "other"))


def _valid_path(path: object, *, wildcard: bool = False, empty: bool = False) -> bool:
    """Return whether a literal or single-segment-wildcard path has valid syntax.

    empty allows the root path. wildcard permits * only as a whole segment;
    literal attribute names retain attrgetter semantics."""
    return isinstance(path, str) and (
        (empty and not path)
        or bool(path)
        and all(bool(segment) and (not wildcard or "*" not in segment or segment == "*") for segment in path.split("."))
    )


def _validate_fields(
    pipeline: nn.Module,
    decl: ComponentDecl,
    shard_groups: dict[str, ShardGroupSpec],
    adapter_formats: Mapping[str, Callable[[nn.Module], bool]] | None,
    source_tensor_ids: Mapping[int, tuple[str, str]],
    targets: list[tuple[str, str, nn.Module]],
) -> bool:
    """Check syntax for all roots, and subtree constraints only for populated ones."""

    def fail(what: str) -> NoReturn:
        """Raise ConstructionError for this declaration with the supplied diagnostic."""
        raise ConstructionError(what, component=decl.name)

    if not isinstance(decl.role, str) or decl.role not in _ROLES:
        fail(f"invalid component role: {decl.role!r}")
    paths = (decl.path,) if isinstance(decl.path, str) else decl.path
    if not isinstance(paths, tuple) or not paths or not all(_valid_path(path, empty=True) for path in paths):
        fail("path must be a root path or a nonempty tuple of root paths")
    roots = [_resolve(pipeline, path) for path in paths]
    for path, root in zip(paths, roots):
        if root is not None and not isinstance(root, nn.Module):
            fail(f"component root {path} must resolve to nn.Module or None")
    present = any(
        tensor is not None and (name not in module._non_persistent_buffers_set or id(tensor) in source_tensor_ids)
        for root in roots
        if isinstance(root, nn.Module)
        for module in root.modules()
        for name, tensor in module._buffers.items()
    ) or any(next(root.parameters(), None) is not None for root in roots if isinstance(root, nn.Module))
    if decl.repeated_blocks is not None:
        repeated = decl.repeated_blocks
        if not isinstance(repeated, tuple) or not all(_valid_path(path, empty=True) for path in repeated):
            fail("repeated_blocks must be a tuple of relative paths")
        if any(_contains(left, right) for i, left in enumerate(repeated) for j, right in enumerate(repeated) if i != j):
            fail("repeated_blocks paths must be nonnested and unique")
        for path in repeated if present else ():
            containers = [_resolve(root, path) for root in roots if isinstance(root, nn.Module)]
            containers = [container for container in containers if container is not None]
            if not containers or any(
                not isinstance(container, (nn.ModuleList, nn.Sequential)) for container in containers
            ):
                fail(f"repeated_blocks {path} must resolve to nn.ModuleList or nn.Sequential")
            for container in containers:
                if isinstance(container, (nn.ModuleList, nn.Sequential)):
                    targets.extend((decl.name, f"repeated_blocks {path}", target) for target in container.modules())
                    if len({type(child) for child in container}) > 1:
                        fail("repeated_blocks containers require equal element classes")
    if not isinstance(decl.unit_groups, Mapping):
        fail("unit_groups must be a mapping")
    for name, patterns in decl.unit_groups.items():
        if not isinstance(name, str) or not name.isidentifier():
            fail("unit_groups names must be identifiers")
        if not isinstance(patterns, tuple) or not all(
            _valid_path(pattern, wildcard=True, empty=True) for pattern in patterns
        ):
            fail("unit_groups pattern must be a relative path with * matching one segment")
    group = decl.shard_group
    if group is not None:
        if (
            not isinstance(group, ShardGroupSpec)
            or not isinstance(group.name, str)
            or not group.name
            or type(group.size) is not int
            or type(group.rank) is not int
            or group.size < 1
            or not 0 <= group.rank < group.size
        ):
            fail("invalid shard_group size/rank")
        previous = shard_groups.setdefault(group.name, group)
        if previous != group:
            fail(f"shard_group {group.name} has inconsistent size/rank")
    if not isinstance(decl.fixed_adapters, tuple):
        fail("fixed_adapters must be a tuple")
    adapter_names: set[str] = set()
    for adapter in decl.fixed_adapters:
        if not isinstance(adapter, FixedAdapter):
            fail("fixed_adapters must contain FixedAdapter values")
        if not isinstance(adapter.name, str) or not adapter.name or adapter.name in adapter_names:
            fail("fixed adapter names must be nonempty and unique")
        adapter_names.add(adapter.name)
        if adapter.apply not in ("fuse", "overlay"):
            fail("fixed adapter apply must be fuse or overlay")
        if not isinstance(adapter.source, AdapterLocation):
            fail("fixed adapter source must be AdapterLocation")
        formats = adapter_formats if adapter_formats is not None else _ADAPTER_FORMATS
        if adapter.source.format not in formats:
            fail(f"unregistered fixed adapter format {adapter.source.format}")
        if not isinstance(adapter.targets, tuple) or not adapter.targets:
            fail("fixed adapter targets must be a nonempty tuple")
        for pattern in adapter.targets:
            if not isinstance(pattern, str) or not pattern or any(not part for part in pattern.split(".")):
                fail("invalid fixed adapter target pattern")
            if not present:
                continue
            matches = [
                module
                for root in roots
                if isinstance(root, nn.Module)
                for path, module in root.named_modules(remove_duplicate=False)
                if _matches(pattern, path)
            ]
            if not matches:
                fail(f"fixed adapter target {pattern} matches no layer")
            targets.extend((decl.name, f"fixed adapter target {pattern}", module) for module in matches)
            supported = adapter_formats[adapter.source.format] if adapter_formats is not None else _linear_layer
            if any(not supported(module) for module in matches):
                fail(f"fixed adapter target {pattern} must match a supported layer")
    return present


def _matches(pattern: str, path: str) -> bool:
    """Return whether a glob matches path segment by segment; wildcards cannot cross dots."""
    parts, segments = pattern.split("."), path.split(".")
    return len(parts) == len(segments) and all(fnmatchcase(segment, part) for part, segment in zip(parts, segments))


def _linear_layer(module: nn.Module) -> bool:
    """Return whether a target is nn.Linear or a vLLM LinearBase subclass."""
    from vllm.model_executor.layers.linear import LinearBase

    while hasattr(module, "base_layer"):
        module = module.base_layer
    return isinstance(module, (nn.Linear, LinearBase))
