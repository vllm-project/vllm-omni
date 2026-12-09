# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import websockets

from vllm_omni.benchmarks.duplex import omni_duplex_eval_runner as runner
from vllm_omni.clients.realtime import RealtimeEventCollector

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


def _session(*events):
    client = MagicMock()
    client.__aenter__.return_value = client
    client.events = RealtimeEventCollector()
    for event in events:
        client.events.add(event)
    client.configure = AsyncMock(side_effect=ConnectionError("closed") if events else None)
    return client


@pytest.mark.asyncio
async def test_rejected_open_retries_before_streaming(monkeypatch):
    rejection = {"type": "error", "error": {"code": "resource_exhausted", "retryable": True}}
    refused, admitted = _session(rejection), _session()
    factory = Mock(side_effect=[refused, admitted])
    monkeypatch.setattr("vllm_omni.clients.realtime.RealtimeDuplexClient", factory)
    monkeypatch.setattr(runner.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=Mock(side_effect=[10.0, 11.25])))
    metrics = runner.AdmissionMetrics()
    async with runner._admitted_session("ws://example", "model", None, admission=metrics, ref_audio="voice") as client:
        assert metrics.retry_count == 1
        wait_ms = metrics.wait_ms
        assert wait_ms == 1250.0
        refused.__aexit__.assert_awaited_once()
        assert client is admitted
    assert metrics.wait_ms == wait_ms
    assert factory.call_count == 2
    for client in (refused, admitted):
        client.configure.assert_awaited_once_with("model", ref_audio="voice")
        client.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_capacity_rejection_retries_while_socket_is_still_open(monkeypatch):
    connections = 0

    async def serve(socket):
        nonlocal connections
        assert json.loads(await socket.recv())["type"] == "session.update"
        connections += 1
        if connections == 1:
            await socket.send(json.dumps({"type": "error", "error": {"code": "resource_exhausted", "retryable": True}}))
        else:
            await socket.send(json.dumps({"type": "session.created"}))
        await socket.wait_closed()

    # Shorter than configure's 20 s timeout, longer than the retry backoff.
    monkeypatch.setattr(runner, "_ADMISSION_RETRY_WINDOW_S", 3.0)
    metrics = runner.AdmissionMetrics()
    async with websockets.serve(serve, "127.0.0.1", 0) as server:
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        async with runner._admitted_session(url, "model", None, admission=metrics):
            assert connections == 2
            assert metrics.retry_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code,retryable,created",
    [("resource_exhausted", False, False), ("server_error", True, False), ("resource_exhausted", True, True)],
)
async def test_other_handshake_failures_propagate(monkeypatch, code, retryable, created):
    events: list[dict[str, object]] = [{"type": "session.created"}] if created else []
    events.append({"type": "error", "error": {"code": code, "retryable": retryable}})
    factory = Mock(return_value=_session(*events))
    monkeypatch.setattr("vllm_omni.clients.realtime.RealtimeDuplexClient", factory)
    with pytest.raises(ConnectionError, match="closed"):
        async with runner._admitted_session("ws://example", "model", None):
            pytest.fail("unexpected admission")
    factory.assert_called_once()


@pytest.mark.asyncio
async def test_admission_deadline_during_backoff_does_not_count_a_retry(monkeypatch):
    rejected = _session({"type": "error", "error": {"code": "resource_exhausted", "retryable": True}})
    factory = Mock(return_value=rejected)
    monkeypatch.setattr("vllm_omni.clients.realtime.RealtimeDuplexClient", factory)
    monkeypatch.setattr(runner, "_ADMISSION_RETRY_WINDOW_S", 0.0)
    metrics = runner.AdmissionMetrics()
    with pytest.raises(TimeoutError):
        async with runner._admitted_session("ws://example", "model", None, admission=metrics):
            pytest.fail("unexpected admission")
    factory.assert_called_once()
    rejected.configure.assert_awaited_once()
    assert metrics.retry_count == 0


@pytest.mark.asyncio
async def test_admitted_session_failure_is_not_retried(monkeypatch):
    factory = Mock(return_value=_session())
    monkeypatch.setattr("vllm_omni.clients.realtime.RealtimeDuplexClient", factory)
    with pytest.raises(ConnectionError, match="stream failed"):
        async with runner._admitted_session("ws://example", "model", None):
            raise ConnectionError("stream failed")
    factory.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("block_at", ["connect", "configure"])
async def test_admission_bounds_handshake(monkeypatch, block_at):
    client = _session()
    gate = asyncio.Event()
    operation = client.__aenter__ if block_at == "connect" else client.configure

    async def wait(*args, **kwargs):
        await gate.wait()

    operation.side_effect = wait
    monkeypatch.setattr("vllm_omni.clients.realtime.RealtimeDuplexClient", Mock(return_value=client))
    monkeypatch.setattr(runner, "_ADMISSION_RETRY_WINDOW_S", 0.01)
    with pytest.raises(TimeoutError):
        async with runner._admitted_session("ws://example", "model", None):
            pytest.fail("unexpected admission")
    if block_at == "configure":
        client.__aexit__.assert_awaited_once()


@pytest.mark.asyncio
async def test_admitted_stream_outlives_handshake_timeout(monkeypatch):
    monkeypatch.setattr("vllm_omni.clients.realtime.RealtimeDuplexClient", Mock(return_value=_session()))
    monkeypatch.setattr(runner, "_ADMISSION_RETRY_WINDOW_S", 0.01)
    async with runner._admitted_session("ws://example", "model", None):
        await asyncio.sleep(0.03)
