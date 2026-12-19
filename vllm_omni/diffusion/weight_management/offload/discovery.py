# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Discover repeated blocks from component-owned module graphs and catalog metadata.

_OwnedGraph isolates aliases and nested ownership; discover_blocks
records paths without retaining modules or reading tensor payloads.
"""

from __future__ import annotations

from operator import attrgetter

from torch import nn

from ..components import ComponentCatalog, pipeline_of
from ..errors import PlanningError


def _resolve(pipeline: nn.Module, path: str) -> object:
    """Resolve a registered or ordinary-object path without iterating a module."""
    try:
        return attrgetter(path)(pipeline) if path else pipeline
    except AttributeError:
        return None


class _OwnedGraph:
    """Keep temporary canonical module paths and alias-aware subtree tensor sets."""

    def __init__(self, pipeline: nn.Module, catalog: ComponentCatalog, component: str) -> None:
        """Index owned registrations without retaining tensors or entering foreign roots."""
        self.pipeline = pipeline
        self.catalog = catalog
        self.component = component
        self.entry = catalog.entries[component]
        self.modules: dict[int, nn.Module] = {}
        self.paths: dict[int, str] = {}
        self.relative: dict[int, str] = {}
        self.children: dict[int, tuple[int, ...]] = {}
        self.roots: list[int] = []
        self.members: dict[int, set[str]] = {}
        self.subtrees: dict[int, frozenset[str]] = {}
        for path in self.entry.roots:
            root = _resolve(pipeline, path)
            if not isinstance(root, nn.Module):
                raise PlanningError("component root no longer resolves to nn.Module", component=component, where=path)
            identity = self._visit(path, "", root)
            if identity is not None and identity not in self.roots:
                self.roots.append(identity)
        self.extents = {tensor.name: tensor.nbytes for tensor in self.entry.tensors}
        for tensor in self.entry.tensors:
            bindings = (tensor.module, *(name.rpartition(".")[0] for name in (tensor.name, *tensor.aliases)))
            for path in bindings:
                module = _resolve(pipeline, path)
                if id(module) in self.modules:
                    self.members.setdefault(id(module), set()).add(tensor.name)

    def _visit(self, path: str, relative: str, module: nn.Module) -> int | None:
        """Record every owned edge, canonicalizing module identities on first encounter."""
        try:
            owner = self.catalog.module_owner(path)
        except PlanningError:
            return None
        if owner != self.component:
            return None
        identity = id(module)
        if identity in self.modules:
            return identity
        self.modules[identity] = module
        self.paths[identity] = path
        self.relative[identity] = relative
        children = []
        for name, child in module._modules.items():
            if child is None:
                continue
            child_path = f"{path}.{name}" if path else name
            child_relative = f"{relative}.{name}" if relative else name
            child_id = self._visit(child_path, child_relative, child)
            if child_id is not None:
                children.append(child_id)
        self.children[identity] = tuple(children)
        return identity

    def tensors(self, identity: int) -> frozenset[str]:
        """Return canonical tensor membership, counting ties once per subtree."""
        if identity not in self.subtrees:
            names = set(self.members.get(identity, ()))
            for child in self.children[identity]:
                names.update(self.tensors(child))
            self.subtrees[identity] = frozenset(names)
        return self.subtrees[identity]

    def size(self, identity: int) -> int:
        """Sum final strided storage extents without reading live tensor storage."""
        return sum(self.extents[name] for name in self.tensors(identity))

    def containers(self, paths: tuple[str, ...]) -> tuple[tuple[str, nn.Module], ...]:
        """Expand paths to canonical containers and revalidate declared overrides."""
        containers: dict[int, tuple[str, nn.Module]] = {}
        for relative in paths:
            found = False
            for root in self.entry.roots:
                path = f"{root}.{relative}" if root and relative else root or relative
                module = _resolve(self.pipeline, path)
                if module is None:
                    continue
                found = True
                if not isinstance(module, (nn.ModuleList, nn.Sequential)):
                    raise PlanningError(
                        "repeated_blocks must resolve to ModuleList or Sequential", component=self.component, where=path
                    )
                if (
                    self.entry.decl.repeated_blocks is not None
                    and len({type(child) for child in module._modules.values() if child is not None}) > 1
                ):
                    raise PlanningError(
                        "repeated_blocks containers require equal element classes", component=self.component, where=path
                    )
                if any(id(child) not in self.modules for child in module.modules()):
                    raise PlanningError(
                        "repeated_blocks enters foreign or carved ownership", component=self.component, where=path
                    )
                containers.setdefault(id(module), (self.paths[id(module)], module))
            if not found:
                raise PlanningError("repeated_blocks path is missing", component=self.component, where=relative)
        return tuple(containers.values())

    def automatic(self) -> tuple[tuple[str, nn.Module], ...]:
        """Apply the component-wide quarter-size threshold, then prune nested output."""
        candidates = {}
        for identity, module in self.modules.items():
            if not isinstance(module, nn.ModuleList):
                continue
            elements = [
                (type(child), self.size(id(child)))
                for child in module._modules.values()
                if child is not None and id(child) in self.modules and self.size(id(child)) > 0
            ]
            if (
                len(elements) >= 2
                and len({cls for cls, _ in elements}) == 1
                and elements[0][0].forward is not nn.Module.forward
            ):
                candidates[identity] = max(size for _, size in elements)
        largest = max(candidates.values(), default=0)
        qualified = {identity for identity, size in candidates.items() if 4 * size >= largest}
        containers: list[tuple[str, nn.Module]] = []
        seen: set[int] = set()

        def walk(identity: int) -> None:
            """Emit containers in registration order without entering qualified lists."""
            if identity in seen:
                return
            seen.add(identity)
            if identity in qualified:
                containers.append((self.paths[identity], self.modules[identity]))
                return
            for child in self.children[identity]:
                walk(child)

        for root in self.roots:
            walk(root)
        return tuple(containers)

    def expand(self, paths: tuple[str, ...]) -> tuple[tuple[str, nn.Module], ...]:
        """Resolve eligible containers against this graph's ownership index."""
        if self.entry.decl.repeated_blocks is not None:
            return self.containers(paths)
        return tuple((path, module) for path, module in self.automatic() if self.relative[id(module)] in paths)


def _expand_containers(
    catalog: ComponentCatalog, component: str, paths: tuple[str, ...]
) -> tuple[tuple[str, nn.Module], ...]:
    """Resolve paths to eligible canonical containers for later block partitioning."""
    return _OwnedGraph(pipeline_of(catalog), catalog, component).expand(paths)


def discover_blocks(catalog: ComponentCatalog) -> dict[str, tuple[str, ...]]:
    """Validate overrides and record automatic paths once for every non-HSDP entry."""
    result: dict[str, tuple[str, ...]] = {}
    for component in catalog.declaration_order:
        entry = catalog.entries[component]
        if entry.hsdp_managed:
            result[component] = ()
            continue
        graph = _OwnedGraph(pipeline_of(catalog), catalog, component)
        if entry.decl.repeated_blocks is not None:
            graph.containers(entry.decl.repeated_blocks)
            result[component] = entry.decl.repeated_blocks
        else:
            paths = tuple(dict.fromkeys(graph.relative[id(module)] for _, module in graph.automatic()))
            catalog.set_discovered_blocks(component, paths)
            result[component] = paths
    return result
