# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Headless HTTP probes exercise the actual registration and routing state."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from http.client import HTTPConnection

import pytest
from vllm.utils.network_utils import get_open_port

from vllm_omni.distributed.omni_coordinator import OmniCoordClientForStage, OmniCoordinator, RoundRobinBalancer
from vllm_omni.distributed.omni_coordinator.messages import ReplicaList
from vllm_omni.distributed.omni_coordinator.omni_coord_client_for_hub import OmniCoordClientForHub
from vllm_omni.engine.headless_health import HeadlessHealthServer
from vllm_omni.engine.membership_controller import MembershipController
from vllm_omni.engine.stage_engine_startup import (
    OmniMasterServer,
    StageRegistrationResponse,
    register_stage_with_omni_master,
)
from vllm_omni.engine.stage_pool import StagePool

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class TransportClient:
    stage_type = "diffusion"
    final_output = False

    def __init__(self, address):
        self.request_address = address

    def shutdown(self):
        pass


@pytest.fixture(autouse=True)
def fast_master_poll(monkeypatch):
    monkeypatch.setattr("vllm_omni.engine.stage_engine_startup._POLL_PERIOD_MS", 20)


@contextmanager
def probe(master, replica_count=1):
    server = HeadlessHealthServer(
        host="127.0.0.1",
        port=0,
        master_address=master.address,
        master_port=master.port,
        stage_id=0,
        replica_count=replica_count,
    )
    server.start()
    try:
        yield server
    finally:
        server.close()


def health(server, path="/health"):
    host, port = server.address
    with closing(HTTPConnection(host, port, timeout=3)) as conn:
        conn.request("GET", path)
        response = conn.getresponse()
        body = response.read()
        return response.status, json.loads(body) if path == "/health" else body


async def wait_until(predicate, timeout=5):
    async def _wait() -> None:
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_wait(), timeout=timeout)


@pytest.mark.parametrize("existing_replica", [False, True], ids=["recovery", "scale-out"])
@pytest.mark.asyncio
async def test_readiness_follows_head_attachment_and_membership(existing_replica):
    coordinator = OmniCoordinator("tcp://127.0.0.1:0", "tcp://127.0.0.1:0", heartbeat_timeout=30)
    pool = StagePool(0, [None])
    allow_attachment = threading.Event()
    entered_factory = threading.Event()
    responses: list[StageRegistrationResponse] = []

    def attach(stage_id, replica_id):
        entered_factory.set()
        assert allow_attachment.wait(5)
        return TransportClient(responses[0].input_address)

    controller = MembershipController([pool], coordinator.pub_zmq_addr, RoundRobinBalancer, attach)
    controller.start()
    loop = asyncio.get_running_loop()
    master = OmniMasterServer(
        "127.0.0.1",
        get_open_port(),
        [0],
        {0: int(existing_replica)},
        coordinator_router_address=coordinator.router_zmq_addr,
        head_local_replicas={0: [0]} if existing_replica else None,
        on_register=lambda sid, rid, alloc: asyncio.run_coroutine_threadsafe(
            controller.handle_register(sid, rid), loop
        ),
        on_readiness=controller.are_replicas_ready,
    )
    master.start()
    clients = []
    try:
        if existing_replica:
            old_addr = "tcp://old-replica"
            clients.append(OmniCoordClientForStage(coordinator.router_zmq_addr, old_addr, old_addr + "-out", 0))
            pool.add_client(old_addr, TransportClient(old_addr), replica_id=0)
        with probe(master) as server:
            assert await asyncio.to_thread(health, server) == (503, {"ready": False})
            response = await asyncio.to_thread(
                register_stage_with_omni_master,
                omni_master_address=master.address,
                omni_master_port=master.port,
                omni_stage_id=0,
                replica_id=None,
            )
            responses.append(response)
            server.add_replica(response.replica_id, response.deployment_id)
            clients.append(
                OmniCoordClientForStage(coordinator.router_zmq_addr, response.input_address, response.output_address, 0)
            )
            await wait_until(entered_factory.is_set)
            await wait_until(lambda: len(controller._hub.get_replicas_for_stage(0).replicas) == 1 + existing_replica)
            assert pool.serviceable_replica_ids() == ({0} if existing_replica else set())
            assert await asyncio.to_thread(health, server) == (503, {"ready": False})
            allow_attachment.set()
            await wait_until(lambda: response.replica_id in pool.serviceable_replica_ids())
            assert await asyncio.to_thread(health, server) == (200, {"ready": True})
            assert response.replica_id in [await pool.pick(f"req-{i}") for i in range(4)]
            clients[-1].close()
            clients.pop()
            await wait_until(lambda: response.replica_id not in pool.serviceable_replica_ids())
            assert await asyncio.to_thread(health, server) == (503, {"ready": False})
            assert pool.serviceable_replica_ids() == ({0} if existing_replica else set())
    finally:
        allow_attachment.set()
        await controller.drain_tasks()
        controller.shutdown()
        await asyncio.gather(controller._watcher_task, return_exceptions=True)
        for client in clients:
            client.close()
        master.stop()
        coordinator.close()


def test_probe_requires_all_local_registrations_and_current_deployment():
    calls: list[tuple[int, list[int]]] = []

    def report_ready(stage_id: int, replica_ids: list[int]) -> bool:
        calls.append((stage_id, replica_ids))
        return True

    master = OmniMasterServer(
        "127.0.0.1",
        get_open_port(),
        [0],
        {0: 0},
        on_readiness=report_ready,
    )
    master.start()
    try:
        with probe(master, replica_count=2) as server:
            assert health(server) == (503, {"ready": False})
            server.add_replica(3, master.deployment_id)
            assert health(server) == (503, {"ready": False})
            assert calls == []
            server.add_replica(4, master.deployment_id)
            assert health(server) == (200, {"ready": True})
            assert calls == [(0, [3, 4])]
            master.deployment_id = "replacement-head"
            assert health(server) == (503, {"ready": False})
            assert len(calls) == 1
            assert health(server, "/unknown")[0] == 404
    finally:
        master.stop()


def test_probe_fails_closed_when_head_disappears():
    master = OmniMasterServer("127.0.0.1", get_open_port(), [0], {0: 0}, on_readiness=lambda *_: True)
    master.start()
    try:
        with probe(master) as server:
            server.add_replica(0, master.deployment_id)
            assert health(server) == (200, {"ready": True})
            master.stop()
            started = time.monotonic()
            assert health(server) == (503, {"ready": False})
            assert time.monotonic() - started < 2
    finally:
        master.stop()


def test_shutdown_revokes_inflight_probe():
    entered = threading.Event()
    release = threading.Event()

    def delayed_ready(*_):
        entered.set()
        assert release.wait(3)
        return True

    master = OmniMasterServer("127.0.0.1", get_open_port(), [0], {0: 0}, on_readiness=delayed_ready)
    master.start()
    try:
        with probe(master) as server:
            server.add_replica(0, master.deployment_id)
            result = []
            request = threading.Thread(target=lambda: result.append(health(server)))
            request.start()
            try:
                assert entered.wait(2)
                server.mark_stopping()
            finally:
                release.set()
                request.join(3)
            assert not request.is_alive()
            assert result == [(503, {"ready": False})]
    finally:
        master.stop()


@pytest.mark.asyncio
async def test_head_readiness_rejects_stale_state_and_stopped_loop(monkeypatch, mocker):
    now = time.time()
    hub = mocker.Mock(spec=OmniCoordClientForHub)
    hub.get_replica_list.return_value = ReplicaList(replicas=[], timestamp=now)
    monkeypatch.setattr("vllm_omni.engine.membership_controller.OmniCoordClientForHub", lambda _: hub)
    pool = mocker.Mock(spec=StagePool)
    pool.serviceable_replica_ids.return_value = {2}
    controller = MembershipController([pool], "unused", lambda: None, lambda *_: None, heartbeat_timeout=30)
    assert await asyncio.to_thread(controller.are_replicas_ready, 0, [2]) is False
    controller._loop = asyncio.get_running_loop()
    controller._watcher_task = asyncio.create_task(asyncio.sleep(60))
    try:
        assert await asyncio.to_thread(controller.are_replicas_ready, 0, [2]) is True
        assert await asyncio.to_thread(controller.are_replicas_ready, 0, [1, 2]) is False
        assert await asyncio.to_thread(controller.are_replicas_ready, 1, [2]) is False
        assert await asyncio.to_thread(controller.are_replicas_ready, 0, []) is False
        monkeypatch.setattr("vllm_omni.engine.membership_controller.time", lambda: now + 31)
        assert await asyncio.to_thread(controller.are_replicas_ready, 0, [2]) is False
    finally:
        controller.shutdown()
        await asyncio.gather(controller._watcher_task, return_exceptions=True)
    assert await asyncio.to_thread(controller.are_replicas_ready, 0, [2]) is False


@pytest.mark.asyncio
async def test_subsecond_timeout_tracks_coordinator_keepalives(monkeypatch):
    coordinator = OmniCoordinator("tcp://127.0.0.1:0", "tcp://127.0.0.1:0", heartbeat_timeout=0.5)
    pool = StagePool(0, [None])
    monkeypatch.setattr(pool, "serviceable_replica_ids", lambda: {0})
    controller = MembershipController(
        [pool], coordinator.pub_zmq_addr, RoundRobinBalancer, lambda *_: None, heartbeat_timeout=0.5
    )
    controller.start()
    try:
        await wait_until(lambda: controller._hub.get_replica_list().timestamp > 0)
        for _ in range(12):
            assert await asyncio.to_thread(controller.are_replicas_ready, 0, [0]) is True
            await asyncio.sleep(0.1)
    finally:
        await controller.drain_tasks()
        controller.shutdown()
        await asyncio.gather(controller._watcher_task, return_exceptions=True)
        coordinator.close()


def test_head_readiness_timeout_does_not_read_pool_from_registration_thread():
    loop = asyncio.new_event_loop()
    entered = threading.Event()
    release = threading.Event()

    def block_loop():
        entered.set()
        release.wait(3)

    thread = threading.Thread(target=loop.run_forever)
    thread.start()
    try:
        loop.call_soon_threadsafe(block_loop)
        assert entered.wait(1)
        controller = object.__new__(MembershipController)
        controller._loop = loop
        assert controller.are_replicas_ready(0, [0]) is False
    finally:
        release.set()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(3)
        loop.close()


@pytest.mark.parametrize("replica_ids", [[], [-1], [True], ["0"], None])
def test_master_rejects_invalid_readiness_query(replica_ids):
    import msgspec
    import zmq

    def unexpected(*_):
        pytest.fail("invalid query reached membership")

    master = OmniMasterServer("127.0.0.1", get_open_port(), [0], {0: 0}, on_readiness=unexpected)
    master.start()
    try:
        with zmq.Context() as ctx, ctx.socket(zmq.DEALER) as sock:
            sock.linger = 0
            sock.connect(f"tcp://{master.address}:{master.port}")
            sock.send(
                msgspec.msgpack.encode(
                    {
                        "query": "replica_readiness",
                        "stage_id": 0,
                        "replica_ids": replica_ids,
                        "deployment_id": master.deployment_id,
                    }
                )
            )
            assert sock.poll(1000)
            assert msgspec.msgpack.decode(sock.recv()) == {"ready": False}
    finally:
        master.stop()


def test_probe_rejects_registrations_from_different_heads():
    @dataclass
    class MasterEndpoint:
        address: str
        port: int

    master = MasterEndpoint(address="127.0.0.1", port=get_open_port())
    with probe(master, replica_count=2) as server:
        server.add_replica(0, "head-one")
        with pytest.raises(RuntimeError, match="same head deployment"):
            server.add_replica(1, "head-two")
        assert health(server) == (503, {"ready": False})
