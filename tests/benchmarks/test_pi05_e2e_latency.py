# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""benchmarks/pi05/e2e_latency_pi05.py must not report the client's GPU memory for a remote server."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "benchmarks" / "pi05"))
import e2e_latency_pi05  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _module(name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _run(monkeypatch, tmp_path, argv: list[str]) -> tuple[dict, int, list[str]]:
    """Run the client against a fake OpenPI server, with a local nvidia-smi that always succeeds."""
    smi_calls = 0
    uris: list[str] = []
    sampled = threading.Event()

    def fake_smi(cmd, **kwargs):
        nonlocal smi_calls
        smi_calls += 1
        sampled.set()
        return subprocess.CompletedProcess(cmd, 0, stdout="1234\n", stderr="")

    replies = iter([{"server": "fake"}, np.zeros((50, 32), np.float32)])

    def recv():
        reply = next(replies, None)
        if reply is None:
            # A timed request: give a sampler that should run time to take a sample.
            sampled.wait(timeout=1.0)
            reply = np.zeros((50, 32), np.float32)
        return reply

    conn = types.SimpleNamespace(recv=recv, send=lambda blob: None, close=lambda: None)

    def connect(uri, **kwargs):
        uris.append(uri)
        return conn

    client = _module("websockets.sync.client", connect=connect)
    msgpack_numpy = _module(
        "openpi_client.msgpack_numpy",
        Packer=lambda: types.SimpleNamespace(pack=lambda payload: b""),
        unpackb=lambda raw: raw,
    )
    monkeypatch.setattr(e2e_latency_pi05.subprocess, "run", fake_smi)
    monkeypatch.setitem(sys.modules, "websockets", _module("websockets"))
    monkeypatch.setitem(sys.modules, "websockets.sync", _module("websockets.sync", client=client))
    monkeypatch.setitem(sys.modules, "websockets.sync.client", client)
    monkeypatch.setitem(sys.modules, "openpi_client", _module("openpi_client", msgpack_numpy=msgpack_numpy))
    monkeypatch.setitem(sys.modules, "openpi_client.msgpack_numpy", msgpack_numpy)

    out = tmp_path / "e2e.json"
    assert e2e_latency_pi05.main([*argv, "--warmup", "1", "--iters", "2", "--out", str(out)]) == 0
    return json.loads(out.read_text()), smi_calls, uris


def test_remote_host_does_not_report_the_client_gpu(monkeypatch, tmp_path):
    result, smi_calls, _ = _run(monkeypatch, tmp_path, ["--host", "10.1.2.3"])

    assert smi_calls == 0
    assert result["device_peak_mib"] is None
    assert result["device_memory_host"] is None
    assert result["device_memory_error"].startswith("not sampled: --host 10.1.2.3")


def test_remote_host_samples_the_local_gpu_only_when_asked(monkeypatch, tmp_path):
    result, smi_calls, _ = _run(monkeypatch, tmp_path, ["--host", "10.1.2.3", "--sample-local-gpu", "--gpu-index", "1"])

    assert smi_calls > 0
    assert result["device_peak_mib"] == 1234
    assert result["device_memory_host"] == socket.gethostname()
    assert result["device_memory_gpu_index"] == 1


@pytest.mark.parametrize("host", ["::1", "[::1]"])
def test_ipv6_loopback_connects_and_samples_with_or_without_brackets(monkeypatch, tmp_path, host):
    result, smi_calls, uris = _run(monkeypatch, tmp_path, ["--host", host])

    assert uris == ["ws://[::1]:8000/v1/realtime/robot/openpi"]
    assert smi_calls > 0
    assert result["device_peak_mib"] == 1234
