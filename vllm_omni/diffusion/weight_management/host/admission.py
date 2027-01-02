# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure per-machine admission of shared/private weights and host transients."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..errors import HostCapacityError
from ..observability import log_event
from .election import ElectionRecord
from .share import SharePlan, resolve_roles

if TYPE_CHECKING:
    from ..interfaces import Topology

logger = logging.getLogger(__name__)


def admit(topology: Topology, share_plan: SharePlan, elections: tuple[ElectionRecord, ...]) -> None:
    """Compare role-resolved demand with collected machine capacity observations."""
    ranks = tuple(range(topology.world_size))
    if tuple(e.rank for e in elections) != ranks or tuple(r.rank for r in topology.records) != ranks:
        raise HostCapacityError("topology and election records must cover each replica rank exactly once")
    roles = resolve_roles(share_plan, elections)
    machines: dict[str, list[int]] = {}
    external: dict[str, int] = {}
    for record in topology.records:
        machines.setdefault(record.machine, []).append(record.rank)
    for shared in share_plan.sets:
        representative = elections[shared.representative]
        if representative.outcome == "remote" and representative.remote_sealed is not True:
            remaining = representative.remote_bytes_remaining
            if remaining is None:
                raise HostCapacityError("external unsealed writer has no remaining-byte observation")
            external[shared.machine] = external.get(shared.machine, 0) + remaining
    for machine, members in machines.items():
        shared_local = private_local = shard = cold_extra = staging = transient = 0
        observations: list[tuple[int, str]] = []
        for rank in members:
            election = elections[rank]
            terms = election.demand
            role = roles[rank]
            if role == "coordinator":
                shared_local += terms.local_bytes
            elif role == "private":
                private_local += terms.local_bytes
            shard += terms.shard_bytes
            cold_extra += terms.cold_extra_bytes
            staging += terms.staging_bytes
            if role in ("coordinator", "producer", "private") or terms.shard_bytes or terms.cold_extra_bytes:
                transient += terms.transient_bytes
            record = topology.records[rank]
            if record.available_bytes is not None:
                observations.append((record.available_bytes, f"rank={rank}:{record.memory_source}"))
            if election.available_bytes is not None:
                observations.append((election.available_bytes, f"rank={rank}:election"))
        file_pages = sorted(span for rank in members for span in elections[rank].demand.file_pages)
        mapped = end = 0
        previous = None
        for identity, start, stop in file_pages:
            if identity != previous:
                previous, end = identity, 0
            mapped += max(0, stop - max(start, end))
            end = max(stop, end)
        demand = shared_local + private_local + shard + cold_extra + staging + transient + mapped
        remaining = external.get(machine, 0)
        hostnames = sorted({topology.records[rank].hostname for rank in members})
        breakdown = (
            f"machine={machine}, hostnames={hostnames}, ranks={members}, demand={demand}, "
            f"shared_local={shared_local}, private_local={private_local}, checkpoint={mapped}, shard={shard}, "
            f"cold_extra={cold_extra}, staging={staging}, transient={transient}, external_remaining={remaining}"
        )
        fields = dict(
            machine=machine,
            hostnames=hostnames,
            ranks=members,
            demand=demand,
            shared_local=shared_local,
            checkpoint_bytes=mapped,
            private_local=private_local,
            shard=shard,
            cold_extra=cold_extra,
            staging=staging,
            transient=transient,
            external_remaining=remaining,
        )
        if not observations:
            log_event(
                logger,
                "host_admission",
                level=logging.WARNING,
                **fields,
                available_bytes=None,
                memory_source="unavailable",
                reason="capacity unavailable, skipping admission",
            )
            continue
        observed, source = min(observations, key=lambda item: item[0])
        available = observed - remaining
        log_event(
            logger,
            "host_admission",
            level=logging.INFO,
            **fields,
            available_bytes=available,
            memory_source=source,
            observed=observed,
        )
        if demand > available:
            raise HostCapacityError(
                f"host capacity exceeded: {breakdown}, available={available}, observed={observed}, source={source}",
                fix="use distributed-layerwise offload or reduce local replicas",
            )
