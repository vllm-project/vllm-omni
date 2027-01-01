# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ordered header-only adapter preparation, owned by the unified Loader."""

from __future__ import annotations

import fnmatch
from collections import defaultdict
from dataclasses import replace
from types import MappingProxyType

from torch import nn
from vllm.logger import init_logger

from ...components import AdapterLocation, CatalogEntry, ComponentCatalog
from ...errors import PreflightError
from ...interfaces import StartupContext
from ..catalog import _contains, _join
from .diffusers import DiffusersFormat
from .kohya import KohyaFormat
from .types import (
    AdapterEntry,
    AdapterFormat,
    AdapterManifest,
    Operation,
    PreparedAdapters,
    peak_bytes,
)

logger = init_logger(__name__)


def formats() -> tuple[AdapterFormat, ...]:
    """Claim native release identities before broader factor signatures."""
    from .fasth3 import FastH3Format
    from .fixed import LongcatDmdFormat, LtxPhaseFormat
    from .vdn import VDNFormat

    return VDNFormat(), FastH3Format(), LtxPhaseFormat(), LongcatDmdFormat(), KohyaFormat(), DiffusersFormat()


def prepare_adapters(ctx: StartupContext, model: nn.Module, catalog: ComponentCatalog) -> PreparedAdapters:
    """Resolve fusion headers before placement and retain their original provenance.

    User fusion precedes component-declared fixed fusion. Dynamic and overlay
    adapters remain separate producers and cannot be silently fused here.
    """
    if not getattr(ctx.od_config, "lora_path", None) and not any(
        adapter.apply == "fuse" for entry in catalog.entries.values() for adapter in entry.decl.fixed_adapters
    ):
        return PreparedAdapters(MappingProxyType({}), (), (), 0)
    registry = formats()
    operations: dict[str, list[Operation]] = defaultdict(list)
    assignments: dict[str, AdapterEntry] = {}
    manifests: list[AdapterManifest] = []
    requests: list[tuple[AdapterLocation, CatalogEntry | None, tuple[str, ...], str | None, bool]] = []
    paths = getattr(ctx.od_config, "lora_path", None)
    if catalog.dynamic_lora is not None and catalog.dynamic_lora.startup_adapter is not None:
        paths = None
    transformers = (
        getattr(model, "transformer_name", "transformer"),
        getattr(model, "transformer_2_name", "transformer_2"),
    )
    if paths:
        paths = [paths] if isinstance(paths, str) else list(paths)
        scales = getattr(ctx.od_config, "lora_scale", 1.0)
        scales = scales if isinstance(scales, (list, tuple)) else [scales]
        if any(scale != 1.0 for scale in scales):
            raise PreflightError("fusion requires lora_scale=1; intrinsic alpha/rank is applied once")
        backend = getattr(ctx.od_config, "lora_backend", "peft")
        distill = getattr(backend, "value", backend) == "distill"
        for index, path in enumerate(paths):
            positional = None
            if getattr(model, "has_transformer_2", False):
                if len(paths) != 2:
                    raise PreflightError("two-transformer fusion requires two positional adapter paths")
                positional = transformers[index]
            requests.append((AdapterLocation(path, None, None, ""), None, (), positional, distill))
    for component_name in catalog.declaration_order:
        entry = catalog.entries[component_name]
        for fixed in entry.decl.fixed_adapters:
            if fixed.apply != "fuse":
                continue
            requests.append((fixed.source, entry, fixed.targets, None, True))
    roots = tuple(root for entry in catalog.entries.values() for root in entry.roots)
    dit_roots = [root for entry in catalog.entries.values() if entry.decl.role == "dit" for root in entry.roots]
    component_names = {root.partition(".")[0] for root in roots}
    component_names.update(catalog.entries)
    component_names.update(("transformer", "transformer_2", "text_encoder", "text_encoder_2", "text_encoder_3"))
    component_names.update(transformers)
    unloaded = []
    for location, component, targets, positional, distill in requests:
        converter = next(
            (
                candidate
                for candidate in registry
                if (candidate.name == location.format if location.format else candidate.claim(location, catalog))
            ),
            None,
        )
        if converter is None:
            raise PreflightError("no adapter format claims this source", where=location.location)
        if not converter.fusable:
            raise PreflightError("adapter format requires a fixed overlay declaration", where=location.location)
        if not distill and converter.name not in ("fasth3", "vdn"):
            raise PreflightError("ordinary PEFT requires the dynamic adapter producer", where=location.location)
        manifest = converter.manifest(location, catalog)
        retained = []
        for item in manifest.entries:
            name = item.checkpoint_name
            qualified = name.partition(".")[0] in component_names
            if positional is not None:
                name = positional + "." + (name.partition(".")[2] if qualified else name)
            prefix, _, relative = name.partition(".")
            public = catalog.entries.get(prefix)
            if public is not None and not any(root and _contains(root, name) for root in roots):
                if len(public.roots) != 1:
                    raise PreflightError("adapter component has multiple roots", where=name)
                name = _join(public.roots[0], relative)
            if component is not None:
                if not any(_contains(root, name) for root in component.roots):
                    if qualified or len(component.roots) != 1:
                        raise PreflightError("fixed adapter target is outside its component", where=name)
                    name = _join(component.roots[0], name)
                relative = next(
                    (name[len(root) + 1 :] for root in component.roots if name.startswith(root + ".")), name
                )
                if not any(
                    fnmatch.fnmatchcase(relative.removesuffix(".weight").removesuffix(".bias"), pattern)
                    for pattern in targets
                ):
                    raise PreflightError("fixed adapter key is outside declared targets", where=name)
            elif positional is None and not qualified:
                if len(dit_roots) != 1:
                    raise PreflightError("adapter key needs an unambiguous component prefix", where=name)
                name = _join(dit_roots[0], name)
            if not any(_contains(root, name) for root in roots):
                unloaded.append(name)
                continue
            item = replace(item, checkpoint_name=name)
            retained.append(item)
            if item.assignment:
                if name in operations or name in assignments:
                    raise PreflightError("duplicate adapter assignment", where=name)
                assignments[name] = item
            else:
                operations[name].append(Operation(converter, item))
        if not retained:
            raise PreflightError("adapter matches no loaded weights", where=location.location)
        manifests.append(replace(manifest, entries=tuple(retained)))
    if unloaded:
        logger.warning("Skipping adapter keys for unloaded components: %s", sorted(set(unloaded)))
    return PreparedAdapters(
        MappingProxyType({name: tuple(items) for name, items in operations.items()}),
        tuple(assignments.values()),
        tuple(manifests),
        max((peak_bytes(item) for manifest in manifests for item in manifest.entries), default=0),
    )


__all__ = ["prepare_adapters"]
