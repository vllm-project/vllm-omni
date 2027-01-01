# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real Gloo and memfd coupled elections across two single-host logical hosts."""

from __future__ import annotations

import os
import secrets
import socket
import time
from datetime import timedelta
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Literal, cast

import pytest
import torch
import torch.distributed as dist
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_layout import HostPlan, ShardRequest, ShardUnitRequest
from tests.helpers.distributed import collective_context, configure_cpu_collective_worker
from vllm_omni.diffusion.weight_management.errors import WeightManagementError, wrap_step_error
from vllm_omni.diffusion.weight_management.group import (
    GroupConfirmation,
    Point0Payload,
    RoundMessage,
    assemble_topology,
    raise_if_any_failed,
)
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl, LocalKey, LocalRecord
from vllm_omni.diffusion.weight_management.host.assignment import assign_collective_groups
from vllm_omni.diffusion.weight_management.host.share import data_endpoint, resolve_roles
from vllm_omni.diffusion.weight_management.interfaces import (
    Elections,
    ParallelCoordinate,
    RankCoordinates,
    RankFingerprints,
    StartupContext,
)
from vllm_omni.diffusion.weight_management.loader import (
    ExpectedManifest,
    FinalEntry,
    FinalManifest,
    ManifestEntry,
    WriteGroup,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]

NAMES = tuple(f"dit.{layer}.{kind}" for layer in ("a", "b") for kind in ("weight", "scale"))
MANIFEST = ExpectedManifest(
    1,
    tuple(ManifestEntry(name, "dit", "parameter", (1,), torch.float64, (1,), 8, (), False) for name in NAMES),
    tuple(
        WriteGroup(f"layer-{layer}", tuple(name for name in NAMES if f".{layer}." in name), "tp")
        for layer in ("a", "b")
    ),
)


class FixedManager(HostWeightManagerImpl):
    """Use explicit logical-host observations while retaining the real backend."""

    def __init__(self, ctx: StartupContext, record: LocalRecord, deployment: str) -> None:
        """Keep deterministic observations while using production election and storage."""
        super().__init__(ctx)
        self.observation = record
        self.deployment = deployment

    def local_record(self) -> LocalRecord:
        """Return the process's deterministic local identity and capacity."""
        return self.observation

    def deployment_id(self) -> tuple[str, bool]:
        """Scope all test replicas to one explicit deployment."""
        return self.deployment, True


def exchange(channel: GroupConfirmation, point: str, payload=None, pending: WeightManagementError | None = None):
    """Exercise the production bounded replica control round."""
    rows = channel.exchange(point, RoundMessage.of(point, channel.rank, pending, payload))
    raise_if_any_failed(rows, pending)
    return tuple(row.payload for row in rows)


def worker(global_rank, replicas, port, deployment, scenario, early, late, finish, claims_ready, results):
    """Run actual point-0/point-1, memfd allocation, scalar MAX and sealed handoff."""
    configure_cpu_collective_worker()
    from vllm_omni.diffusion.weight_management.host import election as election_module

    election_module.ELECTION_TIMEOUT_SECONDS = 2.0
    replica, rank = divmod(global_rank, 2)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=global_rank,
        world_size=2 * replicas,
        timeout=timedelta(seconds=30),
    )
    groups = [
        dist.new_group((2 * item, 2 * item + 1), backend="gloo", timeout=timedelta(seconds=5))
        for item in range(replicas)
    ]
    channel = GroupConfirmation(world_size=2, rank=rank, cpu_group=groups[replica], timeout_seconds=3)
    decision = storage = None
    sharing = None
    reported = False
    phase = "topology"
    try:
        delayed = scenario in ("late", "mismatch") and replica == replicas - 1
        if delayed:
            assert late.wait(30), "late replica was not released"
        ctx = make_startup_context(rank=rank, world_size=2)
        one = ParallelCoordinate(1, 0)
        coordinate = RankCoordinates(ParallelCoordinate(2, rank), one, one, one, one, one, one, None, None)
        host = f"logical-host-{rank}"
        if scenario == "mismatch" and replica == replicas - 1 and rank == 0:
            host += "-different-placement"
        record = LocalRecord(
            rank, os.getpid(), host, host, LocalKey(host, (1, 2), (3, 4), (5, 6), os.geteuid()), (), 2**40, "test"
        )
        manager = FixedManager(ctx, record, deployment)
        topology = assemble_topology(
            exchange(
                channel,
                "point0_topology",
                Point0Payload(
                    record,
                    coordinate,
                    (deployment, True),
                    secrets.token_hex(16) if rank == 0 else None,
                ),
            ),
            ctx,
        )
        plan = HostPlan(ShardRequest((ShardUnitRequest("dit", "dit", "local", NAMES),), {}, staging_bytes=0))
        layout = manager.layout(plan, MANIFEST)
        layout.bind_groups({})
        fingerprint = RankFingerprints(
            rank, {"dit": f"source-{rank}"}, layout.plan_fingerprint, {}, MANIFEST.write_groups, NAMES
        )
        fingerprints = exchange(channel, "point1_fingerprints", fingerprint)
        sharing = manager.share_plan(topology, fingerprints)
        if not delayed and replicas == 2 and scenario == "success":
            first = (replica, rank) in ((0, 0), (1, 1))
            if not first:
                assert all(event.wait(20) for event in early)
            decision = manager.elect(sharing)
            if first:
                early[replica].set()
                assert all(event.wait(20) for event in early)
        else:
            decision = manager.elect(sharing)
        claims = exchange(channel, "point1_cohorts", decision.cohort_record())
        if scenario == "death":
            claims_ready.wait()
            owner = next(claim.owner_startup_id for row in claims for claim in row)
            if topology.replica_startup_id == owner and rank == 1:
                assert late.wait(30)
        pending = None
        phase = "complete"
        try:
            decision.complete(claims)
            if scenario == "death" and decision.record().outcome == "writer" and rank == 0:
                results.send(
                    (
                        global_rank,
                        "partial",
                        (
                            tuple(data_endpoint(item, decision.record().owner_startup_id) for item in sharing.sets),
                            sharing.cohorts[0].socket_name,
                        ),
                    )
                )
                time.sleep(30)
                raise AssertionError("parent did not terminate the selected owner")
        except Exception as error:
            pending = wrap_step_error("confirm", error)
        phase = "point1_elections"
        records = exchange(channel, "point1_elections", None if pending else decision.record(), pending)
        phase = "assignment"
        selected = assign_collective_groups(topology, sharing, records, fingerprints)
        roles = resolve_roles(sharing, records)
        elections = Elections(decision, records)
        phase = "admit"
        manager.admit(topology, sharing, elections, layout)
        phase = "allocate"
        storage = manager.allocate(layout, sharing, elections)
        decision.close()
        phase = "point2_ready"
        exchange(channel, "point2_ready")
        phase = "connect_writer"
        storage.connect_writer()
        tensors = {name: nn.Parameter(storage.view(name), requires_grad=False) for name in NAMES}
        phase = "write"
        trace = []
        for group in MANIFEST.write_groups:
            real = not tensors[group.tensors[0]].is_meta
            statistic = torch.tensor(float(2 + 6 * rank) if real else 0.0)
            dist.all_reduce(statistic, op=dist.ReduceOp.MAX, group=groups[replica])
            trace.append((real, statistic.item()))
            with torch.no_grad():
                for name in group.tensors:
                    if real:
                        tensors[name].fill_(statistic.item() if name.endswith("scale") else 2 + 6 * rank)
                    storage.note_written(name)
        final = FinalManifest(
            1,
            MANIFEST.digest(),
            tuple(
                FinalEntry(
                    name, "dit", (1,), torch.float64, (1,), "host", name, (), "self" if not tensor.is_meta else "shared"
                )
                for name, tensor in tensors.items()
            ),
            _live={name: (tensor,) for name, tensor in tensors.items()},
        )
        phase = "seal"
        storage.seal(final)
        values = {name: tensor.item() for name, tensor in tensors.items()}
        pointer = tensors[NAMES[0]].data_ptr()
        inode = next(
            int(fields[4])
            for line in Path("/proc/self/maps").read_text().splitlines()
            if (fields := line.split())
            and int(fields[0].split("-")[0], 16) <= pointer < int(fields[0].split("-")[1], 16)
        )
        results.send(
            (
                global_rank,
                "ready",
                (
                    decision.outcome,
                    decision.record().owner_startup_id,
                    trace,
                    values,
                    inode,
                    selected,
                    roles,
                    tuple(data_endpoint(item, decision.record().owner_startup_id) for item in sharing.sets),
                    sharing.cohorts[0].socket_name,
                ),
            )
        )
        reported = True
        assert finish.wait(90)
    except Exception as error:
        if decision is not None:
            decision.close()
        results.send(
            (
                global_rank,
                "error",
                (
                    type(error).__name__,
                    str(error),
                    phase,
                    storage is not None,
                    None if decision is None else decision.outcome,
                ),
            )
        )
        reported = True
    finally:
        if storage is not None:
            storage.close()
        if decision is not None:
            decision.close()
        if not reported:
            results.send((global_rank, "error", ("unreported", "worker left without evidence")))
        dist.destroy_process_group()


def run_case(replicas: int, scenario: Literal["success", "late", "mismatch", "death"] = "success"):
    """Bound every process and reclaim every abstract name after all owners exit."""
    context = collective_context("cpu")
    early = (context.Event(), context.Event())
    late, finish = context.Event(), context.Event()
    claims_ready = context.Barrier(2 * replicas, timeout=30) if scenario == "death" else None
    deployment = secrets.token_hex(16)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    connections: list[tuple[Connection, Connection]] = [context.Pipe(duplex=False) for _ in range(2 * replicas)]
    processes = [
        context.Process(
            target=worker,
            args=(rank, replicas, port, deployment, scenario, early, late, finish, claims_ready, connections[rank][1]),
        )
        for rank in range(2 * replicas)
    ]
    rows: dict[int, tuple[str, tuple[object, ...]]] = {}
    names: set[bytes] = set()
    killed: int | None = None
    try:
        for process, (_, child) in zip(processes, connections):
            process.start()
            child.close()
        deadline = time.monotonic() + 60
        while len(rows) < 2 * replicas - int(scenario == "death"):
            readable = cast(
                list[Connection],
                wait(
                    [
                        parent
                        for index, (parent, _) in enumerate(connections)
                        if index not in rows and not parent.closed
                    ],
                    timeout=max(0.0, deadline - time.monotonic()),
                ),
            )
            assert readable, ("coupled worker result deadline", rows)
            try:
                rank, status, payload = readable[0].recv()
            except EOFError:
                readable[0].close()
                continue
            if status == "partial":
                killed = rank
                names.update(payload[0])
                names.add(payload[1])
                processes[rank].kill()
                processes[rank].join(5)
                connections[rank][0].close()
                late.set()
                continue
            rows[rank] = (status, payload)
            if status == "ready":
                names.update(payload[-2])
                names.add(payload[-1])
            if scenario in ("late", "mismatch") and len(rows) == 2 * (replicas - 1):
                assert all(row[0] == "ready" for row in rows.values()), rows
                late.set()
        if scenario == "death":
            assert killed is not None, ("no intermediate listener owner was killed", rows)
        finish.set()
        for rank, process in enumerate(processes):
            process.join(10)
            assert not process.is_alive(), (rank, rows)
            assert process.exitcode == (-9 if rank == killed else 0), (rank, process.exitcode, rows)
        for name in names:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC) as probe:
                probe.bind(name)
        return rows
    finally:
        finish.set()
        late.set()
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join(5)
        for parent, child in connections:
            parent.close()
            child.close()


@pytest.mark.parametrize("replicas,scenario", [(2, "success"), (3, "success"), (3, "late")])
def test_coupled_replicas_use_one_complete_tp_producer_and_same_sealed_files(replicas, scenario):
    """Two logical hosts use one startup's MAX=8; remote tiles are wholly dummy."""
    rows = run_case(replicas, scenario)
    assert all(status == "ready" for status, _ in rows.values()), rows
    owners = {payload[1] for _, payload in rows.values()}
    assert len(owners) == 1
    assert sum(payload[0] == "writer" for _, payload in rows.values()) == 2
    for replica in range(replicas):
        pair = [rows[2 * replica + rank][1] for rank in range(2)]
        assert pair[0][0] == pair[1][0]
        assert pair[0][2] == pair[1][2]
        assert pair[0][2] == ([(True, 8.0)] * 2 if pair[0][0] == "writer" else [(False, 0.0)] * 2)
        for rank, payload in enumerate(pair):
            assert payload[3] == {name: 8.0 if name.endswith("scale") else float(2 + 6 * rank) for name in NAMES}
            assert payload[4] == rows[rank][1][4]


def test_different_partial_placement_graphs_have_independent_eligible_storage():
    """Different TP contracts allocate independently even where physical slices overlap."""
    rows = run_case(2, "mismatch")
    assert all(status == "ready" for status, _ in rows.values()), rows
    assert all(payload[0] == "writer" for _, payload in rows.values()), rows
    assert rows[0][1][1] != rows[2][1][1]
    assert rows[1][1][4] != rows[3][1][4]


def test_owner_death_between_listeners_fails_bounded_and_releases_names():
    """Consumers retain their fixed losing role when the selected owner dies."""
    rows = run_case(2, "death")
    assert len(rows) == 3 and all(status == "error" for status, _ in rows.values()), rows
    assert all(payload[4] != "private" for _, payload in rows.values()), rows
    assert all(
        payload[2] in {"complete", "point1_elections", "point2_ready", "connect_writer", "write", "seal"}
        for _, payload in rows.values()
    ), rows
