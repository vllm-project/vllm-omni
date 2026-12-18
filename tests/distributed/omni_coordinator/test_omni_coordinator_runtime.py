# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import multiprocessing
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import zmq

from vllm_omni.distributed.omni_coordinator import runtime as runtime_mod
from vllm_omni.distributed.omni_coordinator.runtime import OmniCoordinatorRuntime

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

    runtime = OmniCoordinatorRuntime(host="127.0.0.1", heartbeat_timeout=10.0)
    try:
        assert isinstance(runtime._proc, multiprocessing.get_context("spawn").Process)
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("start_method", "expected_timeout", "expected_label"),
    [
        ("fork", 30.0, "30s"),
        ("spawn", 180.0, "180s"),
        ("forkserver", 180.0, "180s"),
    ],
)
def test_coordinator_ready_timeout_by_start_method(
    monkeypatch: pytest.MonkeyPatch,
    start_method: str,
    expected_timeout: float,
    expected_label: str,
) -> None:
    """Only fork inherits the preloaded interpreter and gets the short timeout."""
    parent_conn = Mock()
    child_conn = Mock()
    proc = Mock()
    proc.sentinel = object()
    proc.is_alive.side_effect = [True, True]

    fake_ctx = Mock()
    fake_ctx.get_start_method.return_value = start_method
    fake_ctx.Pipe.return_value = (parent_conn, child_conn)
    fake_ctx.Process.return_value = proc

    wait_mock = Mock(return_value=[])
    monkeypatch.setattr(runtime_mod, "get_mp_context", Mock(return_value=fake_ctx))
    monkeypatch.setattr(runtime_mod, "get_open_ports_list", lambda count=2: [19001, 19002])
    monkeypatch.setattr(runtime_mod.multiprocessing.connection, "wait", wait_mock)

    with pytest.raises(RuntimeError, match=rf"OmniCoordinator process failed to start within {expected_label}"):
        OmniCoordinatorRuntime(host="127.0.0.1", heartbeat_timeout=10.0)

    wait_mock.assert_called_once_with([parent_conn, proc.sentinel], timeout=expected_timeout)
    proc.terminate.assert_called_once_with()
    proc.kill.assert_called_once_with()
    assert proc.join.call_args_list == [call(timeout=5), call(timeout=2)]
    child_conn.close.assert_called_once_with()
    parent_conn.close.assert_called_once_with()


def test_coordinator_runtime_spawn_preserves_zmq_ipc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse a live parent context and the same IPC endpoint across two sync rounds."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    with tempfile.TemporaryDirectory(prefix="omni_zmq_") as sock_dir, zmq.Context() as ctx:
        address = f"ipc://{Path(sock_dir) / 'sync.ipc'}"
        runtime = None
        try:
            for payload in (b"weights-1", b"weights-2"):
                with ctx.socket(zmq.PUSH) as sender, ctx.socket(zmq.PULL) as receiver:
                    sender.linger = receiver.linger = 0
                    sender.sndtimeo = receiver.rcvtimeo = 5000
                    sender.bind(address)
                    if runtime is None:
                        # The first binding must still be live when the coordinator starts.
                        runtime = OmniCoordinatorRuntime(host="127.0.0.1", heartbeat_timeout=10.0)
                        assert isinstance(runtime._proc, multiprocessing.get_context("spawn").Process)
                        assert runtime.router_address.startswith("tcp://127.0.0.1:")
                        assert runtime.pub_address.startswith("tcp://127.0.0.1:")
                    assert runtime._proc.is_alive()
                    receiver.connect(address)
                    sender.send(payload)
                    assert receiver.recv() == payload
        finally:
            if runtime is not None:
                runtime.close()
        assert runtime is not None and not runtime._proc.is_alive()
        runtime.close()
