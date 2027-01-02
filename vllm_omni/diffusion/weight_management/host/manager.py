# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resource-free host manager entry point and local record sampling."""

from __future__ import annotations

import secrets
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

from ..errors import BackendUnavailableError, ConfigError, LifecycleError
from ..observability import bind_context
from . import forksafe
from .admission import admit
from .assignment import assign_collective_groups
from .cohort import CohortClaim, elect_anchor
from .election import Election, ElectionRecord, ElectionResources, elect_shared
from .layout import HostLayout, build_layout
from .local_storage import PrivateHostStorage
from .record import LocalRecord, read_local_record
from .share import SharePlan, assign_groups, build_share_plan, contribution_groups, resolve_roles
from .storage import CompositeHostStorage
from .sysapi import SysApi

if TYPE_CHECKING:
    from ..interfaces import Elections, Fingerprints, HostRequest, HostStorage, StartupContext, Topology
    from ..loader import ExpectedManifest


class HostPlacement(Protocol):
    """The host-facing part of a placement plan."""

    def host_request(self) -> HostRequest:
        """Return the host units and transient allocation requirements."""
        ...


class HostWeightManagerImpl:
    """Coordinate observations, sharing elections, admission and local storage ownership."""

    def __init__(self, ctx: StartupContext, *, sysapi: SysApi | None = None) -> None:
        """Keep ctx and the chosen OS boundary without sampling or acquiring resources."""
        forksafe.install()
        bind_context(getattr(ctx.od_config, "stage_id", 0), ctx.rank, ctx.world_size, restart=False)
        self._ctx = ctx
        self._sysapi = sysapi if sysapi is not None else SysApi()
        self._layout: HostLayout | None = None
        self._election: Election | None = None
        self._topology: Topology | None = None
        self._share_plan: SharePlan | None = None
        self._fingerprints: Fingerprints | None = None
        self._expected_digest = ""
        self._groups: tuple[tuple[str, ...], ...] = ()
        self._group_digest = ""
        self._admission = "pending"

    def local_record(self) -> LocalRecord:
        """Sample fresh values on every call, including the memfd capability probe."""
        return read_local_record(self._ctx.rank, self._sysapi)

    def deployment_id(self) -> tuple[str, bool]:
        """Read a validated deployment ID, or propose a replica-local random ID."""
        value = getattr(self._ctx.od_config, "deployment_id", None)
        if value is None:
            return secrets.token_hex(16), False
        if not isinstance(value, str) or len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
            raise ConfigError("deployment_id must contain exactly 32 lowercase hexadecimal characters")
        return value, True

    def layout(self, plan: HostPlacement, expected_manifest: ExpectedManifest) -> HostLayout:
        """Cache one validated private layout before election or allocation."""
        if self._layout is not None:
            raise LifecycleError("host layout already computed")
        layout = build_layout(plan.host_request(), expected_manifest)
        names = frozenset(layout.local_tensors)
        groups = contribution_groups(names, expected_manifest)
        self._expected_digest = expected_manifest.digest(names)
        self._group_digest = expected_manifest.write_groups_digest()
        self._groups = groups
        self._layout = layout
        return layout

    def _require_layout(self) -> HostLayout:
        """Return the confirmed layout or reject an out-of-order lifecycle call."""
        if self._layout is None or not self._layout._bound:
            raise LifecycleError("host operation requires a confirmed layout")
        return self._layout

    def share_plan(self, topology: Topology, fingerprints: Fingerprints) -> SharePlan:
        """Retain confirmed topology and compute pure local sharing membership."""
        self._require_layout()
        if self._share_plan is not None:
            raise LifecycleError("host sharing plan already computed")
        plan = build_share_plan(topology, fingerprints)
        self._topology = topology
        self._fingerprints = fingerprints
        self._share_plan = plan
        return plan

    def elect(self, share_plan: SharePlan) -> Election:
        """Sample fresh availability and cache the fixed local election decision."""
        layout = self._require_layout()
        if self._election is not None:
            raise LifecycleError("host election already created")
        if share_plan is not self._share_plan or self._topology is None:
            raise LifecycleError("host election requires its confirmed sharing plan")
        topology = self._topology
        rank = self._ctx.rank
        shared = share_plan.set_for(rank)
        record = ElectionRecord(
            rank,
            "private" if shared is None and layout.local_files else "none",
            shared.share_fingerprint if shared else None,
            None,
            None,
            None,
            None,
            self.local_record().available_bytes,
            layout.demand(),
            share_plan.private_reasons[rank] if shared is None else None,
        )
        if shared is None:
            self._election = Election(record, cohort_plans=share_plan.cohorts)
        else:
            cohort = next(
                (item for item in share_plan.cohorts if shared.share_fingerprint in item.share_fingerprints), None
            )

            def finish(claims: Mapping[str, CohortClaim]) -> Election:
                """Complete this set only in the startup selected by its common anchor."""
                claim = None if cohort is None else claims[cohort.digest]
                return elect_shared(
                    shared,
                    deployment_id=share_plan.deployment_id,
                    expected_digest=self._expected_digest,
                    rank=rank,
                    stage_id=topology.stage_id,
                    demand=record.demand,
                    available_bytes=record.available_bytes,
                    file_count=len(layout.local_files),
                    member_pids={r.rank: r.pid for r in topology.records},
                    component_digest="" if claim is None else claim.component_digest,
                    owner_startup_id="" if claim is None else claim.owner_startup_id,
                    owner=None if claim is None else claim.owner_startup_id == share_plan.startup_id,
                    cohort_plans=share_plan.cohorts,
                )

            if cohort is None:
                self._election = finish({})
            else:
                anchor = (
                    elect_anchor(cohort, share_plan.deployment_id, share_plan.startup_id)
                    if rank == cohort.anchor_rank
                    else None
                )
                self._election = Election(
                    record,
                    shared,
                    ElectionResources(anchor=anchor),
                    cohort_plans=share_plan.cohorts,
                    claims=(anchor.claim,) if anchor else (),
                    finish=finish,
                )
        return self._election

    def allocate(self, layout: HostLayout, share_plan: SharePlan, elections: Elections) -> HostStorage:
        """Allocate once and take election resources only after allocation succeeds."""
        if layout is not self._require_layout() or elections.local is not self._election:
            raise LifecycleError("host allocation does not match confirmed layout and election")
        if self._admission != "admitted":
            raise LifecycleError("host allocation requires unused successful admission")
        if share_plan is not self._share_plan or self._topology is None:
            raise LifecycleError("host allocation requires its confirmed sharing plan")
        role = resolve_roles(share_plan, elections.records)[self._ctx.rank]
        shared = share_plan.set_for(self._ctx.rank)
        assert self._fingerprints is not None
        selected = {}
        if any(g.collective == "tp" for fp in self._fingerprints for g in fp.write_groups):
            selected = assign_collective_groups(self._topology, share_plan, elections.records, self._fingerprints)
        owners: dict[str, int] = {}
        if shared is not None and role in ("coordinator", "producer"):
            sizes = {name: t.nbytes for name, t in layout.local_tensors.items()}
            for group in self._fingerprints[self._ctx.rank].write_groups:
                if group.collective == "tp" and set(group.tensors) <= sizes.keys():
                    (owner,) = set(shared.members).intersection(selected[group.key])
                    owners.update((name, owner) for name in group.tensors)
            owners = assign_groups(self._groups, shared.members, sizes, owners)
        if role in ("none", "private") and not layout.sharded and not layout.checkpoint:
            private = PrivateHostStorage(layout)
            elections.local.take_resources().close()
            self._admission = "allocated"
            return private
        storage = CompositeHostStorage(
            self._ctx,
            layout,
            self._topology,
            share_plan,
            elections.records,
            self._expected_digest,
            owners,
            self._group_digest,
            self._sysapi,
        )
        storage.adopt_resources(elections.local.take_resources())
        self._admission = "allocated"
        return storage

    def admit(self, topology: Topology, share_plan: SharePlan, elections: Elections, layout: HostLayout) -> None:
        """Admit role-resolved demand using only collected capacity observations."""
        if layout is not self._require_layout() or elections.local is not self._election:
            raise LifecycleError("host admission does not match confirmed layout and election")
        if self._admission != "pending":
            raise LifecycleError("host capacity already admitted")
        admit(topology, share_plan, elections.records)
        self._admission = "admitted"


def create_host_weight_manager(ctx: StartupContext) -> HostWeightManagerImpl:
    """Create the Linux host manager without acquiring system resources."""
    if sys.platform != "linux":
        raise BackendUnavailableError("Unified host weight management requires Linux; use --weight-backend legacy")
    return HostWeightManagerImpl(ctx)
