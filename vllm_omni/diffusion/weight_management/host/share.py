# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure whole-weight sharing identities, replica membership and fixed roles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from ..errors import LifecycleError, PreflightError
from .coupling import CohortPlan, close_and_couple, input_dependencies
from .coupling import digest as identity_digest
from .record import LocalKey

if TYPE_CHECKING:
    from ..interfaces import Fingerprints, RankFingerprints, Topology
    from ..loader import ExpectedManifest
    from .election import ElectionRecord

LocalRole = Literal["none", "private", "coordinator", "producer", "waiter"]


@dataclass(frozen=True)
class ShareSet:
    """Equivalent local content represented by the lowest replica-local rank."""

    share_fingerprint: str
    socket_name: bytes
    machine: str
    members: tuple[int, ...]
    representative: int


@dataclass(frozen=True)
class SharePlan:
    """Rank-ordered immutable shared membership and private fallback reasons."""

    deployment_id: str
    deployment_scoped: bool
    sets: tuple[ShareSet, ...]
    set_index: tuple[int | None, ...]
    private_reasons: tuple[str | None, ...]
    startup_id: str = ""
    cohorts: tuple[CohortPlan, ...] = ()

    def set_for(self, rank: int) -> ShareSet | None:
        """Return a rank's sharing set; reject negative and out-of-range ranks."""
        if not 0 <= rank < len(self.set_index):
            raise IndexError(rank)
        index = self.set_index[rank]
        return None if index is None else self.sets[index]


def _is_digest(value: str) -> bool:
    """Recognize the eligible 16-byte lowercase hexadecimal fingerprint form."""
    return len(value) == 32 and all(char in "0123456789abcdef" for char in value)


def sharing_fingerprint(key: LocalKey, fingerprint: RankFingerprints, dependencies: tuple[str, ...] = ()) -> str:
    """Hash complete content/layout and kernel identities without deployment ID."""
    value = [1, key.canonical(), sorted(fingerprint.content_identities.items()), fingerprint.plan_fingerprint]
    if dependencies:
        value.append(dependencies)
    return identity_digest(value)


def build_share_plan(topology: Topology, fingerprints: Fingerprints) -> SharePlan:
    """Group eligible ranks without opening sockets or observing machine state."""
    ranks = tuple(range(topology.world_size))
    if tuple(fp.rank for fp in fingerprints) != ranks or tuple(record.rank for record in topology.records) != ranks:
        raise LifecycleError("host sharing inputs must cover replica ranks in order")
    if not _is_digest(topology.deployment_id):
        raise LifecycleError("host sharing requires a 32-character lowercase deployment ID")
    grouped: dict[str, list[int]] = {}
    reasons: list[str | None] = [None] * topology.world_size
    indices: list[int | None] = [None] * topology.world_size
    dependencies = input_dependencies(topology, fingerprints)
    for record, fingerprint in zip(topology.records, fingerprints):
        if not fingerprint.plan_fingerprint:
            continue
        if record.local_key is None:
            reasons[record.rank] = "; ".join(record.unreadable) or "local sharing identity unavailable"
        elif not _is_digest(fingerprint.plan_fingerprint):
            reasons[record.rank] = "host layout is not shareable"
        else:
            digest = sharing_fingerprint(record.local_key, fingerprint, dependencies[record.rank])
            grouped.setdefault(digest, []).append(record.rank)
    prefix = b"\0vllm-omni-hwm/" + topology.deployment_id.encode() + b"/"
    sets: list[ShareSet] = []
    for digest, members in grouped.items():
        if len(members) == 1 and not topology.deployment_scoped:
            reasons[members[0]] = "unscoped singleton uses private host storage"
            continue
        first = members[0]
        sets.append(ShareSet(digest, prefix + digest.encode(), topology.records[first].machine, tuple(members), first))
    removed, cohorts = close_and_couple(topology, fingerprints, sets)
    folded = {
        fingerprint: identity_digest((fingerprint, cohort.digest))
        for cohort in cohorts
        for fingerprint in cohort.share_fingerprints
    }
    eligible: list[ShareSet] = []
    for item in sets:
        if item.share_fingerprint in removed:
            for rank in item.members:
                reasons[rank] = removed[item.share_fingerprint]
            continue
        for rank in item.members:
            indices[rank] = len(eligible)
        if item.share_fingerprint in folded:
            digest = folded[item.share_fingerprint]
            item = replace(item, share_fingerprint=digest, socket_name=prefix + digest.encode())
        eligible.append(item)
    cohorts = tuple(
        replace(cohort, share_fingerprints=tuple(folded[value] for value in cohort.share_fingerprints))
        for cohort in cohorts
    )
    return SharePlan(
        topology.deployment_id,
        topology.deployment_scoped,
        tuple(eligible),
        tuple(indices),
        tuple(reasons),
        topology.replica_startup_id,
        cohorts,
    )


def data_endpoint(share_set: ShareSet, owner_startup_id: str) -> bytes:
    """Address one selected epoch without letting stale listeners block rebuilding."""
    if not owner_startup_id:
        return share_set.socket_name
    return b"\0vllm-omni-hwm-data/" + identity_digest((share_set.socket_name.hex(), owner_startup_id)).encode()


def resolve_roles(plan: SharePlan, records: Sequence[ElectionRecord]) -> tuple[LocalRole, ...]:
    """Assign contributions only to members of this replica's elected writer."""
    if tuple(record.rank for record in records) != tuple(range(len(plan.set_index))):
        raise LifecycleError("host elections must cover replica ranks in order")
    for cohort in plan.cohorts:
        representatives = [
            records[item.representative] for item in plan.sets if item.share_fingerprint in cohort.share_fingerprints
        ]
        owners = {record.owner_startup_id for record in representatives}
        if len(owners) != 1 or not all(
            record.component_digest == cohort.digest
            and _is_digest(record.owner_startup_id)
            and record.outcome == ("writer" if record.owner_startup_id == plan.startup_id else "remote")
            for record in representatives
        ):
            raise LifecycleError("coupled election violates the confirmed cohort owner")
    roles: list[LocalRole] = ["private" if record.demand.local_bytes else "none" for record in records]
    for share_set in plan.sets:
        representative = records[share_set.representative]
        if representative.outcome not in ("writer", "remote", "private"):
            raise LifecycleError("sharing representative has no election decision")
        if representative.share_fingerprint != share_set.share_fingerprint:
            raise LifecycleError("sharing election fingerprint mismatch")
        for rank in share_set.members:
            if representative.outcome == "writer":
                roles[rank] = "coordinator" if rank == share_set.representative else "producer"
            elif representative.outcome == "remote":
                roles[rank] = "waiter"
            else:
                roles[rank] = "private"
    return tuple(roles)


def contribution_groups(local_names: frozenset[str], expected: ExpectedManifest) -> tuple[tuple[str, ...], ...]:
    """Keep Loader-declared outputs atomic and reject mixed host/device groups."""
    groups = []
    grouped: set[str] = set()
    for group in expected.write_groups:
        selected = local_names.intersection(group.tensors)
        if selected and selected != set(group.tensors):
            raise PreflightError("write group mixes local host and other targets", where=group.key)
        if selected:
            groups.append(tuple(sorted(selected)))
            grouped.update(selected)
    groups.extend((name,) for name in sorted(local_names - grouped))
    return tuple(sorted(groups))


def assign_groups(
    groups: tuple[tuple[str, ...], ...],
    members: tuple[int, ...],
    sizes: Mapping[str, int],
    fixed: Mapping[str, int],
) -> dict[str, int]:
    """Balance whole writes by final bytes after accounting for TP cohort ownership."""
    owners = dict(fixed)
    loads = dict.fromkeys(members, 0)
    for name, rank in fixed.items():
        loads[rank] += sizes[name]
    jobs = [(sum(sizes[name] for name in group), group) for group in groups if group[0] not in fixed]
    for size, group in sorted(jobs, key=lambda job: (-job[0], job[1])):
        rank = min(members, key=loads.__getitem__)
        owners.update((name, rank) for name in group)
        loads[rank] += size
    return owners
