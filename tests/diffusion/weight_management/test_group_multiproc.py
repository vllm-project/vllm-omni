# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Multiprocess Gloo tests for RFC 01-4 replica confirmation and AllGather groups."""

from __future__ import annotations

import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.helpers.distributed import collective_context, configure_cpu_collective_worker
from vllm_omni.diffusion.weight_management import group
from vllm_omni.diffusion.weight_management.errors import (
    ConfirmationTimeoutError,
    GroupConfirmationError,
    PeerFailureError,
    PlanningError,
    WeightManagementError,
    wrap_step_error,
)
from vllm_omni.diffusion.weight_management.interfaces import (
    ParallelCoordinate,
    RankCoordinates,
    RankFingerprints,
)
from vllm_omni.diffusion.weight_management.loader.manifest import WriteGroup

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def _coords(rank: int, world_size: int) -> RankCoordinates:
    one = ParallelCoordinate(1, 0)
    return RankCoordinates(
        tp=ParallelCoordinate(2, rank % 2) if world_size == 4 else one,
        sp=one,
        ulysses=one,
        ring=one,
        cfg=one,
        dp=ParallelCoordinate(world_size // 2, rank // 2) if world_size == 4 else ParallelCoordinate(world_size, rank),
        pp=one,
        ep=None,
        fs=None,
    )


def _round(ch: group.GroupConfirmation, point: str, payload=None, pending=None):
    msgs = ch.exchange(point, group.RoundMessage.of(point, ch.rank, pending, payload))
    group.raise_if_any_failed(msgs, pending)
    return tuple(m.payload for m in msgs)


def init_gloo(rank, world_size, ports):
    configure_cpu_collective_worker()
    torch.set_num_threads(1)
    if world_size == 1:
        return
    port = 0 if rank == 0 else ports.get(timeout=30)
    store = dist.TCPStore("127.0.0.1", port, world_size, rank == 0, wait_for_workers=False)
    if rank == 0:
        for _ in range(world_size - 1):
            ports.put(store.port)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size, timeout=timedelta(seconds=30))


def _worker(rank: int, world_size: int, ports, scenario: str, timeout: float, results) -> None:
    init_gloo(rank, world_size, ports)
    cpu_group = dist.new_group(list(range(world_size)), backend="gloo")
    ch = group.GroupConfirmation(world_size=world_size, rank=rank, cpu_group=cpu_group, timeout_seconds=timeout)
    try:
        if scenario == "disconnect" and rank == 1:
            time.sleep(0.2)
            dist.destroy_process_group(cpu_group)
            results.put((rank, {"exited": True}))
            return
        if scenario == "after-confirmation":
            if rank == 1:
                time.sleep(timeout * 0.6)
                barrier = dist.monitored_barrier
                calls = 0

                def pause_after_confirmation(*args, **kwargs):
                    nonlocal calls
                    barrier(*args, **kwargs)
                    calls += 1
                    if calls == 2:
                        time.sleep(timeout * 0.6)

                dist.monitored_barrier = pause_after_confirmation
            _round(ch, "point3_commit")
            if rank == 1:
                assert calls == 2
            results.put((rank, {"committed": True}))
            return
        if scenario in ("late-gather", "late-confirm", "late-store", "late-leader", "disconnect"):
            delayed_rank = 0 if scenario == "late-leader" else 1
            if scenario in ("late-store", "late-leader") and rank == delayed_rank:
                if scenario == "late-leader":
                    time.sleep(timeout * 0.6)
                confirm = ch._confirm

                def delayed_reply(exchange_id, deadline):
                    decision = confirm(exchange_id, deadline)
                    time.sleep(timeout * (0.6 if scenario == "late-leader" else 1.2))
                    return decision

                ch._confirm = delayed_reply  # type: ignore[method-assign]
            elif rank == delayed_rank:
                time.sleep(timeout * 0.6)
                gather = dist.all_gather_object

                def delayed(*args, **kwargs):
                    if scenario == "late-gather":
                        time.sleep(timeout * 0.6)
                    gather(*args, **kwargs)
                    if scenario == "late-confirm":
                        time.sleep(timeout * 0.6)

                dist.all_gather_object = delayed
            try:
                _round(ch, "point3_commit")
                results.put((rank, {"committed": True}))
            except Exception as exc:
                results.put((rank, {"error": type(exc).__name__, "message": str(exc)}))
            if scenario != "disconnect" and rank != delayed_rank:
                time.sleep(timeout)
            return
        if scenario in ("hang-last", "hang-zero", "hang-gather"):
            missing = 0 if scenario == "hang-zero" else world_size - 1
            if rank == missing:
                if scenario == "hang-gather":
                    dist.monitored_barrier(group=cpu_group, timeout=ch.timeout, wait_all_ranks=True)
                time.sleep(timeout + 2.0)
                results.put((rank, {"hung": True}))
                return
            started = time.monotonic()
            try:
                _round(ch, "point0_topology")
            except ConfirmationTimeoutError as exc:
                results.put(
                    (rank, {"error": type(exc).__name__, "message": str(exc), "elapsed": time.monotonic() - started})
                )
                return
            raise AssertionError("expected ConfirmationTimeoutError")

        if scenario in ("fail-preflight", "fail-confirm"):
            if scenario == "fail-confirm":
                fps = tuple(RankFingerprints(r, {"dit": "same"}, "local", {"dit": "sig"}) for r in range(world_size))
                payloads = tuple(group.Point1Payload(fp, frozenset(), frozenset()) for fp in fps)
                group.create_allgather_groups(fps, payloads, backend="gloo")
            point = "point1_fingerprints" if scenario == "fail-preflight" else "point1_elections"
            phase = "preflight" if scenario == "fail-preflight" else "confirm"
            pending = wrap_step_error(phase, RuntimeError(f"boom {phase}")) if rank == world_size - 1 else None
            if pending is not None:
                pending.rank = rank
            try:
                _round(ch, point, pending=pending)
            except WeightManagementError as exc:
                results.put((rank, {"error": type(exc).__name__, "own": exc is pending, "message": str(exc)}))
                return
            raise AssertionError("expected WeightManagementError")

        dep = ("a" * 32 if rank == 0 else "b" * 32, False)
        if scenario == "deployment-mismatch" and rank == world_size - 1:
            dep = ("d" * 32, True)
        p0_gathered = _round(ch, "point0_topology", group.Point0Payload(f"host-{rank}", _coords(rank, world_size), dep))
        topo = group.assemble_topology(p0_gathered, make_startup_context(rank=rank, world_size=world_size))

        tp_id = f"tp{rank % 2}" if world_size == 4 else "shared"
        identities = {"dit": tp_id}
        sigs = {"dit": tp_id}
        if world_size == 4 and rank >= 2:
            identities["vae"], sigs["vae"] = "vae", "vae-sig"
        if scenario == "digest-mismatch" and rank == world_size - 1:
            sigs["dit"] = "diverged"
        declared_groups: tuple[WriteGroup, ...] = (
            WriteGroup("dit.layer", ("dit.layer.weight", "dit.layer.scale"), "tp"),
        )
        if rank >= 2:
            declared_groups += (WriteGroup("vae.layer", ("vae.layer.weight",)),)
        local_host = ("dit.layer.weight", "dit.layer.scale") if rank < 2 else ()
        fp = RankFingerprints(rank, identities, f"local-{rank}", sigs, declared_groups, local_host)
        unmatched = frozenset({"vae"}) if world_size == 4 and rank < 2 else frozenset()
        if scenario == "unmatched":
            unmatched |= {"typo"}

        p1_gathered = _round(ch, "point1_fingerprints", group.Point1Payload(fp, group.group_table_keys(), unmatched))
        all_fps = tuple(p.fingerprints for p in p1_gathered)
        for peer in all_fps:
            assert peer.write_groups[0] == WriteGroup("dit.layer", ("dit.layer.weight", "dit.layer.scale"), "tp")
            assert len(peer.write_groups) == (2 if peer.rank >= 2 else 1)
            assert peer.local_host_tensors == (("dit.layer.weight", "dit.layer.scale") if peer.rank < 2 else ())
        group.check_unmatched_policy_keys(p1_gathered)
        group.check_collective_parts(all_fps)
        groups = group.create_allgather_groups(all_fps, p1_gathered, backend="gloo")

        collected = {}
        for comp, comp_groups in groups.items():
            for entry in comp_groups:
                if entry.group is not None:
                    out = [None] * len(entry.ranks)
                    dist.all_gather_object(out, rank, group=entry.group)
                    collected[(comp, entry.ranks)] = tuple(out)

        new_group_calls = 0
        orig_new_group = dist.new_group

        def _counting_new_group(*args, **kwargs):
            nonlocal new_group_calls
            new_group_calls += 1
            return orig_new_group(*args, **kwargs)

        dist.new_group = _counting_new_group
        try:
            p1_again = _round(ch, "point1_fingerprints", group.Point1Payload(fp, group.group_table_keys(), unmatched))
            group.create_allgather_groups(tuple(p.fingerprints for p in p1_again), p1_again, backend="gloo")
        finally:
            dist.new_group = orig_new_group

        results.put(
            (
                rank,
                {
                    "deployment_id": topo.deployment_id,
                    "groups": {c: [g.ranks for g in gs] for c, gs in groups.items()},
                    "collected": collected,
                    "reinit_new_group_calls": new_group_calls,
                },
            )
        )
    except Exception as exc:
        results.put((rank, {"error": type(exc).__name__, "message": str(exc)}))
    finally:
        group.destroy_allgather_groups()
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(world_size: int, scenario: str, timeout: float = 10.0) -> dict[int, dict]:
    return launch_workers(_worker, world_size, scenario, timeout)


def launch_workers(target, world_size, *args):
    ctx = collective_context("cpu")
    queue = ctx.Queue()
    ports = ctx.Queue()
    procs = []
    try:
        for rank in range(world_size):
            proc = ctx.Process(target=target, args=(rank, world_size, ports, *args, queue))
            proc.start()
            procs.append(proc)
        deadline = time.monotonic() + 60
        for proc in procs:
            proc.join(max(0, deadline - time.monotonic()))
            assert proc.exitcode == 0, f"worker exited with {proc.exitcode}"
        return dict(queue.get(timeout=5) for _ in procs)
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
                proc.join()
        queue.close()
        ports.close()


def test_four_rank_topology_groups_and_reinit_reuse():
    res = _run(4, "success")
    for rank in range(4):
        assert res[rank]["deployment_id"] == "a" * 32
        assert res[rank]["groups"] == {"dit": [(0, 2), (1, 3)], "vae": [(2, 3)]}
        assert res[rank]["reinit_new_group_calls"] == 0
    assert res[0]["collected"] == {("dit", (0, 2)): (0, 2)}
    assert res[3]["collected"] == {("dit", (1, 3)): (1, 3), ("vae", (2, 3)): (2, 3)}


@pytest.mark.parametrize("scenario", ["fail-preflight", "fail-confirm"])
def test_single_rank_failure_fails_all_ranks(scenario):
    res = _run(2, scenario)
    assert res[1]["own"] is True
    assert res[0]["error"] == PeerFailureError.__name__
    assert "rank 1" in res[0]["message"]


@pytest.mark.parametrize("scenario", ["hang-last", "hang-zero", "hang-gather"])
def test_hanging_rank_times_out_within_bound(scenario):
    res = _run(2, scenario, timeout=1.5)
    active = 1 if scenario == "hang-zero" else 0
    assert res[active]["error"] == ConfirmationTimeoutError.__name__
    assert res[active]["elapsed"] < 5.0
    assert "point0_topology" in res[active]["message"]


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [
        ("deployment-mismatch", GroupConfirmationError.__name__),
        ("digest-mismatch", GroupConfirmationError.__name__),
        ("unmatched", PlanningError.__name__),
    ],
)
def test_point0_and_point1_validation_fails_all_ranks(scenario, expected_error):
    res = _run(2, scenario)
    for rank in range(2):
        assert res[rank]["error"] == expected_error


@pytest.mark.parametrize("scenario", ["late-gather", "late-confirm", "late-store", "late-leader"])
def test_late_peer_cannot_confirm_a_rolled_back_commit(scenario):
    res = _run(2, scenario, timeout=1.5)
    early = 1 if scenario == "late-leader" else 0
    assert res[early]["error"] == ConfirmationTimeoutError.__name__
    assert "error" in res[1 - early]


def test_final_confirmation_survives_delayed_return():
    res = _run(2, "after-confirmation", timeout=1.5)
    assert res == {0: {"committed": True}, 1: {"committed": True}}


def test_disconnect_before_deadline_is_a_transport_failure():
    res = _run(2, "disconnect", timeout=10)
    assert res[1]["exited"]
    assert res[0]["error"] in {"RuntimeError", "DistNetworkError", "DistBackendError"}


def _driver_worker(rank: int, world_size: int, ports, failed_rank: int | None, timeout: float, results) -> None:
    from tests.diffusion.weight_management.fakes import FakeRuntimeFactory, run_startup

    init_gloo(rank, world_size, ports)
    cpu_group = dist.new_group(list(range(world_size)), backend="gloo")
    ch = group.GroupConfirmation(world_size=world_size, rank=rank, cpu_group=cpu_group, timeout_seconds=timeout)
    factory = FakeRuntimeFactory()
    ctx = make_startup_context(rank=rank, world_size=world_size)
    try:
        handle = run_startup(ctx, factory, ch, fail_at="prepare" if rank == failed_rank else None)
        handle.mark_in_service()
        state = handle.state.value
        handle.close()
        results.put((rank, {"state": state, "closed": handle.state.value}))
    except Exception as exc:
        results.put(
            (
                rank,
                {
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "slot_closed": factory.offloader.slot_closed if factory.offloader is not None else 0,
                },
            )
        )
    finally:
        group.destroy_allgather_groups()
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_driver(world_size: int, failed_rank: int | None, timeout: float = 10.0) -> dict[int, dict]:
    return launch_workers(_driver_worker, world_size, failed_rank, timeout)


def test_driver_two_rank_startup_and_single_rank_fault():
    ok = _run_driver(2, None)
    for rank in range(2):
        assert ok[rank] == {"state": "in_service", "closed": "closed"}

    failed = _run_driver(2, 1)
    assert failed[1]["error"] == "PrepareError"
    assert failed[0]["error"] == PeerFailureError.__name__
    assert failed[0]["slot_closed"] == 1
