# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for OmniCoordinator replica re-registration and live updates."""

from __future__ import annotations

import pytest

from vllm_omni.distributed.omni_coordinator import OmniCoordinator, ReplicaEvent, ReplicaStatus
from vllm_omni.distributed.omni_coordinator import omni_coordinator as coord_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_static_coordinator(monkeypatch, now_box: list[float], *, heartbeat_timeout: float = 30.0) -> OmniCoordinator:
    monkeypatch.setattr(coord_module, "time", lambda: now_box[0])
    coord = OmniCoordinator(
        router_zmq_addr="tcp://127.0.0.1:*",
        pub_zmq_addr="tcp://127.0.0.1:*",
        heartbeat_timeout=heartbeat_timeout,
    )
    # Stop background threads so tests drive timeout checks deterministically.
    coord._running = False
    coord._stop_event.set()
    coord._recv_thread.join(timeout=2.0)
    coord._periodic_thread.join(timeout=2.0)
    return coord


def test_restarted_replica_does_not_immediately_time_out_and_updates_endpoint(monkeypatch):
    """A replica restarting at the same input_addr must refresh last_heartbeat and output_addr."""
    now = [100.0]
    coord = _make_static_coordinator(monkeypatch, now, heartbeat_timeout=30.0)
    try:
        # 1. Initial registration at t=100.
        coord._handle_event(
            ReplicaEvent(
                input_addr="tcp://127.0.0.1:20001",
                output_addr="tcp://127.0.0.1:20002",
                stage_id=0,
                event_type="update",
                status=ReplicaStatus.UP,
                queue_length=0,
            )
        )
        assert len(coord.get_active_replicas().replicas) == 1

        # 2. Replica shuts down (or times out) and stays in registry during gc_ttl.
        now[0] = 110.0
        coord._handle_event(
            ReplicaEvent(
                input_addr="tcp://127.0.0.1:20001",
                output_addr="tcp://127.0.0.1:20002",
                stage_id=0,
                event_type="update",
                status=ReplicaStatus.DOWN,
                queue_length=0,
            )
        )
        assert coord.get_active_replicas().replicas == []

        # 3. Replica restarts 60s later (past heartbeat_timeout=30s) with a new output_addr.
        now[0] = 170.0
        coord._handle_event(
            ReplicaEvent(
                input_addr="tcp://127.0.0.1:20001",
                output_addr="tcp://127.0.0.1:29999",
                stage_id=1,
                event_type="update",
                status=ReplicaStatus.UP,
                queue_length=0,
            )
        )

        # 4. Immediate heartbeat timeout sweep must NOT evict the freshly restarted replica.
        now[0] = 171.0
        coord._check_heartbeat_timeouts()

        active = coord.get_active_replicas().replicas
        assert len(active) == 1
        assert active[0].input_addr == "tcp://127.0.0.1:20001"
        assert active[0].output_addr == "tcp://127.0.0.1:29999"
        assert active[0].stage_id == 1
        assert active[0].last_heartbeat == pytest.approx(170.0)
    finally:
        coord.close()


def test_error_replica_reregistration_refreshes_heartbeat(monkeypatch):
    """A replica timed out to ERROR that re-registers as UP must stay UP across timeout checks."""
    now = [100.0]
    coord = _make_static_coordinator(monkeypatch, now, heartbeat_timeout=30.0)
    try:
        coord._handle_event(
            ReplicaEvent(
                input_addr="tcp://127.0.0.1:21001",
                output_addr="tcp://127.0.0.1:21002",
                stage_id=0,
                event_type="update",
                status=ReplicaStatus.UP,
                queue_length=0,
            )
        )

        # Timeout transitions the replica to ERROR.
        now[0] = 140.0
        coord._check_heartbeat_timeouts()
        assert coord.get_active_replicas().replicas == []
        assert coord._replicas["tcp://127.0.0.1:21001"].status == ReplicaStatus.ERROR

        # Replica restarts and sends a fresh UP update.
        now[0] = 200.0
        coord._handle_event(
            ReplicaEvent(
                input_addr="tcp://127.0.0.1:21001",
                output_addr="tcp://127.0.0.1:21002",
                stage_id=0,
                event_type="update",
                status=ReplicaStatus.UP,
                queue_length=0,
            )
        )

        # Next timeout check 1s later must keep it UP.
        now[0] = 201.0
        coord._check_heartbeat_timeouts()
        active = coord.get_active_replicas().replicas
        assert len(active) == 1
        assert active[0].status == ReplicaStatus.UP
    finally:
        coord.close()
