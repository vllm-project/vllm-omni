# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import multiprocessing
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq

from vllm_omni.distributed.omni_coordinator import runtime as runtime_mod
from vllm_omni.distributed.omni_coordinator.runtime import (
    OmniCoordinatorRuntime,
    _get_coordinator_mp_context,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("mode", ["env_spawn", "ray_actor"])
def test_coordinator_context_follows_vllm_spawn(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Coordinator mp context must honor VLLM_WORKER_MULTIPROC_METHOD and Ray spawn enforcement."""
    if mode == "env_spawn":
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    else:
        # Register env keys with monkeypatch before _maybe_force_spawn mutates os.environ.
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
        monkeypatch.setenv("RAY_ADDRESS", "")
        monkeypatch.delenv("RAY_ADDRESS")
        fake_ray = SimpleNamespace(
            get_runtime_context=lambda: SimpleNamespace(gcs_address="127.0.0.1:6379"),
        )
        monkeypatch.setitem(sys.modules, "ray", fake_ray)
        monkeypatch.setattr("vllm.utils.system_utils.is_in_ray_actor", lambda: True)

    ctx = _get_coordinator_mp_context()
    assert ctx.get_start_method() == "spawn"


@pytest.mark.parametrize(
    ("start_method", "expected_timeout", "expected_label"),
    [
        ("fork", 30.0, "30s"),
        ("spawn", 180.0, "180s"),
    ],
)
def test_coordinator_ready_timeout_widens_for_spawn(
    monkeypatch: pytest.MonkeyPatch,
    start_method: str,
    expected_timeout: float,
    expected_label: str,
) -> None:
    """Spawned coordinators get a wider startup ready timeout than forked ones."""
    parent_conn = Mock()
    child_conn = Mock()
    proc = Mock()
    proc.sentinel = object()

    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = start_method
    fake_ctx.Pipe.return_value = (parent_conn, child_conn)
    fake_ctx.Process.return_value = proc

    wait_mock = Mock(return_value=[])
    monkeypatch.setattr(runtime_mod, "_get_coordinator_mp_context", lambda: fake_ctx)
    monkeypatch.setattr(runtime_mod, "get_open_ports_list", lambda count=2: [19001, 19002])
    monkeypatch.setattr(runtime_mod.multiprocessing.connection, "wait", wait_mock)

    with pytest.raises(RuntimeError, match=rf"OmniCoordinator process failed to start within {expected_label}"):
        OmniCoordinatorRuntime(host="127.0.0.1", heartbeat_timeout=10.0)

    wait_mock.assert_called_once_with([parent_conn, proc.sentinel], timeout=expected_timeout)
    proc.terminate.assert_called_once_with()
    proc.join.assert_called_once_with(timeout=5)
    child_conn.close.assert_called_once_with()


def test_coordinator_runtime_spawn_preserves_zmq_ipc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real spawn startup keeps parent ZMQ IPC sockets healthy and shuts down cleanly."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    zmq_ctx = zmq.Context()
    sockets: list[zmq.Socket] = []
    runtime: OmniCoordinatorRuntime | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="omni_zmq_") as sock_dir:
            sock1 = zmq_ctx.socket(zmq.REQ)
            sock1.setsockopt(zmq.LINGER, 0)
            sock1.bind(f"ipc://{Path(sock_dir) / 'sync1.ipc'}")
            sockets.append(sock1)

            runtime = OmniCoordinatorRuntime(host="127.0.0.1", heartbeat_timeout=10.0)
            assert isinstance(runtime._proc, multiprocessing.get_context("spawn").Process)
            assert runtime._proc.is_alive()
            assert runtime.router_address.startswith("tcp://127.0.0.1:")
            assert runtime.pub_address.startswith("tcp://127.0.0.1:")

            sock2 = zmq_ctx.socket(zmq.REQ)
            sock2.setsockopt(zmq.LINGER, 0)
            sock2.bind(f"ipc://{Path(sock_dir) / 'sync2.ipc'}")
            sockets.append(sock2)

            runtime.close()
            assert not runtime._proc.is_alive()
            runtime.close()
            runtime = None
    finally:
        if runtime is not None:
            runtime.close()
        for sock in sockets:
            if not sock.closed:
                sock.close(0)
        if not zmq_ctx.closed:
            zmq_ctx.term()
