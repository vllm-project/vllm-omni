# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure producer selection under actual collective-cohort ownership constraints."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..errors import PreflightError

if TYPE_CHECKING:
    from ..interfaces import Fingerprints, ParallelCoordinate, Topology
    from ..loader.manifest import WriteGroup
    from .election import ElectionRecord
    from .share import SharePlan


def select_collective_producers(
    cohorts: Sequence[tuple[int, ...]],
    share_sets: Sequence[tuple[int, ...]],
    *,
    forced: frozenset[int] = frozenset(),
    forbidden: frozenset[int] = frozenset(),
    rotation: int = 0,
) -> tuple[int, ...]:
    """Select whole cohorts while covering each writable sharing set exactly once.

    Forced ranks materialize private or device outputs. Forbidden ranks consume
    remote host outputs. Cohorts and sharing sets are explicit confirmed metadata;
    this function never interprets model names, tensor names, or quantization.
    Raise PreflightError when no coherent collective producer projection exists.
    """
    tiles = tuple(map(frozenset, cohorts))
    sets = tuple(map(frozenset, share_sets))
    ranks = frozenset(rank for tile in tiles for rank in tile)
    shared = frozenset(rank for members in sets for rank in members)
    if (
        not all(tiles)
        or sum(map(len, cohorts)) != len(ranks)
        or not all(sets)
        or sum(map(len, share_sets)) != len(shared)
        or (forced | forbidden | shared) - ranks
        or forced & forbidden
    ):
        raise PreflightError("invalid collective producer constraints")
    choices = tuple(
        index
        for index, tile in enumerate(tiles)
        if not tile & forbidden and all(len(tile & members) <= 1 for members in sets)
    )
    mandatory = frozenset(index for index, tile in enumerate(tiles) if tile & forced)
    if mandatory - set(choices):
        raise PreflightError("no coherent collective producer assignment")
    ordered = choices[rotation % len(choices) :] + choices[: rotation % len(choices)] if choices else ()

    coverage = {i: frozenset(j for j, members in enumerate(sets) if tiles[i] & members) for i in choices}
    covered = [j for i in mandatory for j in coverage[i]]
    if len(covered) != len(set(covered)):
        raise PreflightError("no coherent collective producer assignment")

    def solve(missing: frozenset[int], selected: frozenset[int]) -> frozenset[int] | None:
        """Extend an exact cover, preserving rotation and sharing-set order on ties."""
        if not missing:
            return selected
        candidates: dict[int, list[int]] = {j: [] for j in sorted(missing)}
        for i in ordered:
            if coverage[i] <= missing:
                for j in coverage[i]:
                    candidates[j].append(i)
        for choice in min(candidates.values(), key=len):
            result = solve(missing - coverage[choice], selected | {choice})
            if result is not None:
                return result
        return None

    selected = solve(frozenset(range(len(sets))).difference(covered), mandatory)
    if selected is None:
        raise PreflightError("no coherent collective producer assignment")
    return tuple(sorted(rank for index in selected for rank in tiles[index]))


def collective_groups(
    topology: Topology, fingerprints: Fingerprints
) -> tuple[tuple[str, WriteGroup, tuple[tuple[int, ...], ...]], ...]:
    """Validate declared TP groups and return their complete independent tiles."""
    if len(topology.coordinates) != topology.world_size or tuple(fp.rank for fp in fingerprints) != tuple(
        range(topology.world_size)
    ):
        raise PreflightError("collective assignment requires complete confirmed rank metadata")
    tiles_by_axes: dict[tuple[ParallelCoordinate, ...], list[int]] = {}
    for rank, coordinate in enumerate(topology.coordinates):
        axes = (coordinate.sp, coordinate.pp, coordinate.cfg, coordinate.dp)
        tiles_by_axes.setdefault(axes, []).append(rank)
    cohorts = tuple(tuple(ranks) for ranks in tiles_by_axes.values())
    for ranks in cohorts:
        sizes = {topology.coordinates[rank].tp.size for rank in ranks}
        coordinates = {topology.coordinates[rank].tp.rank for rank in ranks}
        if sizes != {len(ranks)} or coordinates != set(range(len(ranks))):
            raise PreflightError("confirmed coordinates do not form complete TP cohorts")
    declared: dict[str, dict[int, WriteGroup]] = {}
    for fingerprint in fingerprints:
        for group in fingerprint.write_groups:
            members = declared.setdefault(group.key, {})
            if fingerprint.rank in members:
                raise PreflightError("duplicate confirmed write group", where=group.key)
            members[fingerprint.rank] = group
    result = []
    for key, groups in sorted(declared.items()):
        if not any(group.collective == "tp" for group in groups.values()):
            continue
        exemplar = next(iter(groups.values()))
        if any(group.collective != "tp" or set(group.tensors) != set(exemplar.tensors) for group in groups.values()):
            raise PreflightError("collective write group declarations disagree", where=key)
        participants = frozenset(groups)
        active_cohorts = tuple(cohort for cohort in cohorts if participants.intersection(cohort))
        if any(not set(cohort) <= participants for cohort in active_cohorts):
            raise PreflightError("collective write group is absent on part of a TP cohort", where=key)
        result.append((key, exemplar, active_cohorts))
    return tuple(result)


def assign_collective_groups(
    topology: Topology,
    share_plan: SharePlan,
    records: Sequence[ElectionRecord],
    fingerprints: Fingerprints,
) -> dict[str, tuple[int, ...]]:
    """Resolve declared TP groups from confirmed presence, placement and elections.

    TP cohorts use the independent sp/pp/cfg/dp coordinates of the established
    RankGenerator. EP and FS may overlap TP, so they do not split its cohorts.
    Return selected replica ranks per collective group, before host allocation.
    """
    from .share import resolve_roles

    roles = resolve_roles(share_plan, records)
    result: dict[str, tuple[int, ...]] = {}
    for rotation, (key, exemplar, active_cohorts) in enumerate(collective_groups(topology, fingerprints)):
        participants = frozenset(rank for cohort in active_cohorts for rank in cohort)
        tensors = set(exemplar.tensors)
        local: set[int] = set()
        for rank in participants:
            selected = tensors.intersection(fingerprints[rank].local_host_tensors)
            if selected and selected != tensors:
                raise PreflightError("collective outputs mix local-host and independent targets", where=key)
            if selected:
                local.add(rank)
        forced = participants - local
        forced |= frozenset(rank for rank in local if roles[rank] in ("private", "none"))
        forbidden = frozenset(rank for rank in local if roles[rank] == "waiter")
        required = []
        for share_set in share_plan.sets:
            members = tuple(rank for rank in share_set.members if rank in local)
            if not members:
                continue
            if len(members) != len(share_set.members):
                raise PreflightError("sharing members disagree on collective local-host targets", where=key)
            if roles[members[0]] in ("coordinator", "producer"):
                required.append(members)
        result[key] = select_collective_producers(
            active_cohorts,
            required,
            forced=forced,
            forbidden=forbidden,
            rotation=rotation,
        )
    return result
