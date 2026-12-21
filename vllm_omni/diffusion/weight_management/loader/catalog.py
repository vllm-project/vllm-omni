# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Resolve component declarations before catalog assembly."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fnmatch import fnmatchcase
from operator import attrgetter
from typing import NoReturn

from torch import nn

from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery

from ..components import (
    _DECLARATIONS,
    AdapterLocation,
    ComponentDecl,
    FixedAdapter,
    Role,
    ShardGroupSpec,
)
from ..errors import ConstructionError

_FALLBACK_DIT_ATTRS = ("transformer", "transformer_2", "dit", "sr_dit", "language_model", "transformer_blocks", "model")
_FALLBACK_ENCODER_ATTRS = (
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "image_encoder",
    "vision_encoder",
    "mllm",
)
_FALLBACK_VAE_ATTRS = ("vae", "audio_vae", "sound_tokenizer")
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
        groups = ((_FALLBACK_DIT_ATTRS, "dit"), (_FALLBACK_ENCODER_ATTRS, "text_encoder"), (_FALLBACK_VAE_ATTRS, "vae"))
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


def _declarations(pipeline: nn.Module) -> tuple[ComponentDecl, ...]:
    declared = _DECLARATIONS.get(pipeline)
    return _infer(pipeline) if declared is None else declared


def _contains(root: str, path: str) -> bool:
    """Return whether path equals or descends from root at a dot-segment boundary."""
    return not root or root == path or path.startswith(root + ".")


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
    source_tensor_ids: set[int],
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
                    if len({type(child) for child in container}) > 1:
                        fail("repeated_blocks containers require equal element classes")
    if not isinstance(decl.unit_groups, Mapping):
        fail("unit_groups must be a mapping")
    for name, patterns in decl.unit_groups.items():
        if not isinstance(name, str) or not name.isidentifier():
            fail("unit_groups names must be identifiers")
        if not isinstance(patterns, tuple) or not all(_valid_path(pattern, wildcard=True) for pattern in patterns):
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
