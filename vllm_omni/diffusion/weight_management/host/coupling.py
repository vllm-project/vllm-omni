# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure TP input dependencies and whole-rank sharing eligibility closure."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..errors import PreflightError
from .assignment import collective_groups, select_collective_producers

if TYPE_CHECKING:
    from ..interfaces import Fingerprints, Topology
    from .share import ShareSet


def canonical(value: object) -> str:
    """Encode process-independent metadata deterministically."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest(value: object) -> str:
    """Return a bounded 16-byte contract identity."""
    return hashlib.blake2b(canonical(value).encode(), digest_size=16).hexdigest()


@dataclass(frozen=True)
class CohortPlan:
    """One connected physical component with a common kernel-held anchor."""

    digest: str
    socket_name: bytes
    anchor_rank: int
    share_fingerprints: tuple[str, ...]


def input_dependencies(topology: Topology, fingerprints: Fingerprints) -> tuple[tuple[str, ...], ...]:
    """Include opaque peer source identities for every locally produced TP output."""
    dependencies: list[set[str]] = [set() for _ in fingerprints]
    if not any(group.collective == "tp" for fp in fingerprints for group in fp.write_groups):
        return tuple(() for _ in fingerprints)
    for key, group, tiles in collective_groups(topology, fingerprints):
        for tile in tiles:
            inputs = sorted(
                (topology.coordinates[rank].tp.rank, sorted(fingerprints[rank].content_identities.items()))
                for rank in tile
            )
            identity = canonical((key, sorted(group.tensors), len(tile), inputs))
            for rank in tile:
                if set(group.tensors).intersection(fingerprints[rank].local_host_tensors):
                    dependencies[rank].add(identity)
    return tuple(tuple(sorted(values)) for values in dependencies)


def close_and_couple(
    topology: Topology, fingerprints: Fingerprints, sets: Sequence[ShareSet]
) -> tuple[dict[str, str], tuple[CohortPlan, ...]]:
    """Close forced materializers through whole-rank sets and declared TP edges."""
    if not any(group.collective == "tp" for fp in fingerprints for group in fp.write_groups):
        return {}, ()
    groups = collective_groups(topology, fingerprints)
    by_rank = {rank: item.share_fingerprint for item in sets for rank in item.members}
    physical = {item.share_fingerprint: item for item in sets}
    adjacency: dict[str, set[str]] = {}
    forced: dict[str, str] = {}
    edges: list[tuple[set[str], str]] = []
    by_group: dict[str, list[tuple[tuple[int, ...], set[str]]]] = {}
    for key, group, tiles in groups:
        tensors = set(group.tensors)
        for tile in tiles:
            semantic = [
                (
                    topology.coordinates[rank].tp.rank,
                    by_rank.get(rank) if tensors.issubset(fingerprints[rank].local_host_tensors) else None,
                )
                for rank in tile
            ]
            vertices = {vertex for _, vertex in semantic if vertex is not None}
            if not vertices:
                continue
            for vertex in vertices:
                adjacency.setdefault(vertex, set()).update(vertices)
            reason = None
            if any(vertex is None for _, vertex in semantic):
                reason = "TP dependency requires private whole-rank host storage"
            elif len(tile) != len(vertices):
                reason = "TP tile repeats a whole-rank sharing set; exact single-writer coverage is impossible"
            if reason is not None:
                forced.update((vertex, reason) for vertex in vertices)
            by_group.setdefault(key, []).append((tile, vertices))
            edges.append((vertices, canonical((key, sorted(tensors), len(tile), sorted(semantic)))))
    removed: dict[str, str] = {}
    cohorts = []
    remaining = set(adjacency)
    while remaining:
        pending = {min(remaining)}
        component: set[str] = set()
        while pending:
            vertex = pending.pop()
            if vertex not in component:
                component.add(vertex)
                pending.update(adjacency[vertex] - component)
        remaining.difference_update(component)
        causes = component.intersection(forced)
        reason = "; ".join(sorted({forced[vertex] for vertex in causes})) if causes else None
        if reason is None:
            for key, candidates in by_group.items():
                active = [tile for tile, vertices in candidates if vertices & component]
                if not active:
                    continue
                required: dict[str, list[int]] = {}
                for tile in active:
                    for rank in tile:
                        required.setdefault(by_rank[rank], []).append(rank)
                try:
                    select_collective_producers(active, [tuple(ranks) for ranks in required.values()])
                except PreflightError:
                    reason = f"TP placement for {key!r} has no coherent single-writer assignment"
                    break
        if reason is not None:
            removed.update((vertex, reason) for vertex in component)
            continue
        physical_vertices = tuple(sorted(component))
        contract = digest((physical_vertices, sorted({edge for members, edge in edges if members & component})))
        anchor = physical[physical_vertices[0]].representative
        local_key = topology.records[anchor].local_key
        assert local_key is not None
        name = b"\0vllm-omni-hwm-cohort/" + digest((topology.deployment_id, local_key.canonical(), contract)).encode()
        cohorts.append(CohortPlan(contract, name, anchor, physical_vertices))
    return removed, tuple(sorted(cohorts, key=lambda cohort: cohort.digest))
