# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Draining one stage replica: new work goes elsewhere, assigned work stays."""

from __future__ import annotations

import asyncio
import queue
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_omni.distributed.omni_coordinator import ReplicaInfo, ReplicaList, ReplicaStatus, RoundRobinBalancer
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.engine.messages import ReplicaDrainMessage, ReplicaDrainResultMessage, ReplicaDrainStatus
from vllm_omni.engine.rpc_result_router import CorrelatedRpcClient
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.errors import OmniClientError
from vllm_omni.experimental.ar_diffusion.tick_protocol import AR_DIFFUSION_TICK_KEY

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Hub:
    def __init__(self, replicas: int) -> None:
        self.replicas = [
            ReplicaInfo(
                input_addr=f"tcp://replica-{i}",
                output_addr=f"tcp://replica-{i}-out",
                stage_id=0,
                status=ReplicaStatus.UP,
                queue_length=0,
                last_heartbeat=0.0,
                registered_at=0.0,
            )
            for i in range(replicas)
        ]

    def get_replicas_for_stage(self, _stage_id: int) -> ReplicaList:
        return ReplicaList(replicas=self.replicas, timestamp=0.0)


class _Client:
    final_output = False

    def __init__(self, stage_type: str, request_address: str) -> None:
        self.stage_type = stage_type
        self.request_address = request_address


def _pool(*, distributed: bool = False, replicas: int = 2, stage_id: int = 0, stage_type: str = "llm", **options):
    clients = [_Client(stage_type, f"tcp://replica-{i}") for i in range(replicas)]
    config = SimpleNamespace(model_config=SimpleNamespace(), additional_config=options)
    pool = StagePool(stage_id, clients, stage_vllm_config=config)
    if distributed:
        pool.attach_hub(_Hub(replicas))
        pool.attach_load_balancer(RoundRobinBalancer())
    return pool


def _route(pool: StagePool, request_id: str, **kwargs) -> int:
    return asyncio.run(pool._pick_or_select(request_id, **kwargs))


def _status(pool: StagePool, replica_id: int) -> ReplicaDrainStatus:
    return next(status for status in pool.replica_drain_statuses() if status.replica_id == replica_id)


@pytest.mark.parametrize("distributed", [False, True])
def test_drain_moves_new_requests_and_keeps_assigned_ones(distributed):
    pool = _pool(distributed=distributed)
    running = next(f"r{i}" for i in range(2) if _route(pool, f"r{i}") == 1)

    pool.set_replica_draining(1, True)

    assert {_route(pool, f"new{i}") for i in range(4)} == {0}
    assert pool.preselect_replica_id("preselected") == 0
    assert _route(pool, running) == 1
    assert _route(pool, "companion", affinity_request_id=running) == 1

    pool.set_replica_draining(1, False)
    assert {_route(pool, f"resumed{i}") for i in range(4)} == {0, 1}


@pytest.mark.parametrize("distributed", [False, True])
def test_replica_is_safe_to_remove_only_once_its_work_is_released(distributed):
    pool = _pool(distributed=distributed, stage_type="diffusion")
    running = next(f"r{i}" for i in range(2) if _route(pool, f"r{i}") == 1)
    pool.reserve_requested_replica("queued", 1)
    pool.bind_session_replica("session", 1)
    assert not _status(pool, 1).safe_to_remove
    pool.set_replica_draining(1, True)

    status = _status(pool, 1)
    assert (status.in_flight_requests, status.bound_sessions, status.safe_to_remove) == (2, 1, False)

    pool.release_bindings(["queued", running])
    assert not _status(pool, 1).safe_to_remove
    pool.release_session("session")
    assert _status(pool, 1).safe_to_remove
    assert not _status(pool, 0).safe_to_remove


def test_explicit_route_to_a_draining_replica_needs_existing_ownership():
    pool = _pool(stage_type="diffusion")
    pool.reserve_requested_replica("queued", 1)
    pool.bind_session_replica("held", 1)
    pool.set_replica_draining(1, True)

    with pytest.raises(OmniClientError, match="is draining") as error:
        pool.reserve_requested_replica("new", 1)
    assert error.value.status_code == 409
    malformed = {AR_DIFFUSION_TICK_KEY: "not a mapping"}
    for extra_args in ({"session_id": "elsewhere"}, malformed):
        with pytest.raises(OmniClientError, match="is draining"):
            pool.reserve_requested_replica("new", 1, params=SamplingParams(extra_args=extra_args))

    assert pool.bind_requested_replica("queued", 1) == 1
    held = SamplingParams(extra_args={"session_id": "held"})
    assert pool.reserve_requested_replica("continuation", 1, params=held) == 1


def test_multimodal_preflight_rejects_a_draining_replica():
    """It runs before preprocessing, which would fill a sender cache the replica never reads."""
    pool = _pool()
    pool.set_replica_draining(1, True)

    with pytest.raises(OmniClientError, match="is draining"):
        pool.validate_requested_replica(1)

    diffusion = _pool(stage_type="diffusion")
    diffusion.set_replica_draining(1, True)
    diffusion.validate_requested_replica(1)


@pytest.mark.parametrize("distributed", [False, True])
def test_last_accepting_replica_cannot_be_drained(distributed):
    pool = _pool(distributed=distributed)
    pool.set_replica_draining(0, True)
    pool.set_replica_draining(0, True)

    with pytest.raises(OmniClientError, match="last replica") as error:
        pool.set_replica_draining(1, True)
    assert error.value.status_code == 409
    assert not _status(pool, 1).draining


def test_new_work_fails_at_once_when_only_draining_replicas_are_up():
    """Waiting would block the queue that carries the undrain."""
    pool = _pool(distributed=True)
    pool.bind_requested_replica("running", 1)
    pool.set_replica_draining(1, True)
    pool._hub.replicas[0].status = ReplicaStatus.DOWN

    with pytest.raises(StageUnavailableError, match="is draining"):
        _route(pool, "new")
    assert _route(pool, "running") == 1


def test_replica_that_comes_up_during_routing_takes_the_request(monkeypatch):
    pool = _pool(distributed=True, replicas=1)
    replica = pool._hub.replicas[0]
    replica.status = ReplicaStatus.DOWN

    def come_up_after_read(stage_id: int) -> ReplicaList:
        snapshot = ReplicaList(replicas=[replace(replica)], timestamp=0.0)
        replica.status = ReplicaStatus.UP
        return snapshot

    monkeypatch.setattr(pool._hub, "get_replicas_for_stage", come_up_after_read)
    assert _route(pool, "new") == 0


@pytest.mark.parametrize("distributed", [False, True])
def test_preselection_moves_off_a_replica_drained_before_the_binding(distributed, monkeypatch):
    """Stage-0 preprocessing selects on the caller's thread while the orchestrator drains."""
    pool = _pool(distributed=distributed)

    def drain_after_choice(live: list[int]) -> int | None:
        if 1 not in live:
            return None
        pool.set_replica_draining(1, True)
        return 1

    monkeypatch.setattr(pool, "_select_talker_replica", drain_after_choice)
    assert pool.preselect_replica_id("new") == 0
    assert _status(pool, 1).safe_to_remove


def test_a_down_peer_does_not_count_as_accepting():
    pool = _pool(distributed=True)
    pool._hub.replicas[0].status = ReplicaStatus.DOWN

    with pytest.raises(OmniClientError, match="last replica"):
        pool.set_replica_draining(1, True)


def test_reattached_replica_takes_new_requests():
    pool = _pool(distributed=True)
    pool.set_replica_draining(1, True)
    pool.remove_client("tcp://replica-1")
    assert [status.replica_id for status in pool.replica_drain_statuses()] == [0]
    with pytest.raises(OmniClientError) as error:
        pool.set_replica_draining(1, True)
    assert error.value.status_code == 404

    pool.add_client("tcp://replica-1", _Client("llm", "tcp://replica-1"), replica_id=1)
    assert not _status(pool, 1).draining


def test_code2wav_placement_policies_skip_a_draining_replica():
    adaptive = _pool(stage_id=2, replica_routing_policy="adaptive_secondary")
    by_reference = _pool(stage_id=2, replicas=3, replica_routing_policy="reference")
    ref = torch.ones(4)
    previous = by_reference.select_reference_replica("first", ref)
    while len(by_reference._used_reference_replicas) < 3:
        by_reference.select_reference_replica("warmup", torch.rand(4))
    assert by_reference.select_reference_replica("repeat", ref) == previous
    adaptive.set_replica_draining(0, True)
    by_reference.set_replica_draining(previous, True)

    assert adaptive.select_code2wav_replica("new") is None
    assert _route(adaptive, "new") == 1
    assert by_reference.select_reference_replica("second", ref) != previous


def test_duplex_deployment_refuses_drain_and_status():
    """Its sessions hold replicas between turns in ledgers the pools cannot see."""
    orchestrator = object.__new__(DuplexOrchestrator)
    orchestrator.stage_pools = [_pool()]
    orchestrator.num_stages = 1
    orchestrator.rpc_async_queue = asyncio.Queue()

    async def run(draining: bool | None) -> ReplicaDrainResultMessage:
        await orchestrator._handle_replica_drain(
            ReplicaDrainMessage(rpc_id="rpc", stage_id=0, replica_id=1, draining=draining)
        )
        return orchestrator.rpc_async_queue.get_nowait()

    for draining in (True, None):
        result = asyncio.run(run(draining))
        assert (result.status_code, result.replicas) == (409, [])
    assert not _status(orchestrator.stage_pools[0], 1).draining


def test_engine_raises_the_refusal_with_its_status():
    requests: queue.Queue = queue.Queue()
    results: queue.Queue = queue.Queue()
    engine = object.__new__(AsyncOmniEngine)
    engine._correlated_rpc_client = CorrelatedRpcClient(requests, results)

    async def run() -> None:
        call = asyncio.create_task(engine.replica_drain_async(stage_id=0, replica_id=1, draining=True, timeout=5))
        msg = await asyncio.to_thread(requests.get, True, 5)
        results.put(ReplicaDrainResultMessage(rpc_id=msg.rpc_id, replicas=[], error="refused", status_code=409))
        await call

    try:
        with pytest.raises(OmniClientError, match="refused") as error:
            asyncio.run(run())
        assert error.value.status_code == 409
    finally:
        engine._correlated_rpc_client.close()
