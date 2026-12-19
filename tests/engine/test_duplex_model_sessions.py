# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator, DuplexOrchestratorRequestState
from vllm_omni.engine.orchestrator import Orchestrator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def model_sessions():
    orchestrator = object.__new__(DuplexOrchestrator)
    parent = DuplexOrchestratorRequestState(request_id="parent", session_id="session", fence=DuplexFence("session"))
    orchestrator.request_states = {parent.request_id: parent}
    orchestrator._model_state_closes = {}
    orchestrator.replica_placement = None
    orchestrator.plugin = SimpleNamespace(
        model_state_stage_ids=lambda: frozenset({0, 1}),
        model_state_session_key=lambda sid, epoch: f"{sid}/{epoch}",
    )
    clients = [SimpleNamespace(collective_rpc_async=AsyncMock(return_value=[True])) for _ in range(2)]
    orchestrator.stage_pools = [
        SimpleNamespace(
            get_bound_client=Mock(return_value=client),
            select_replica_id=Mock(return_value=0),
            bind_request_to_replica=Mock(),
        )
        for client in clients
    ]
    runner = SimpleNamespace(session=SimpleNamespace(epoch=0))
    orchestrator.session_manager = SimpleNamespace(
        runner_for_request_id=lambda request_id: runner,
        unregister_request=Mock(),
    )
    return orchestrator, parent, clients


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [TimeoutError("close timed out"), {"error": True, "reason": "close failed"}])
@pytest.mark.parametrize("abort", [False, True])
async def test_model_close_failure_keeps_cleanup_retryable(model_sessions, monkeypatch, failure, abort):
    orchestrator, parent, clients = model_sessions
    clients[0].collective_rpc_async.side_effect = [failure, [True]]

    async def cleanup(self, request_ids, *, abort=False, **kwargs):
        if abort:
            await self._abort_request_ids(request_ids)
        for request_id in request_ids:
            self.request_states.pop(request_id, None)
        for pool in self.stage_pools:
            pool.get_bound_client.return_value = None
        return []

    monkeypatch.setattr(Orchestrator, "_cleanup_request_ids", cleanup)
    monkeypatch.setattr(Orchestrator, "_abort_request_ids", AsyncMock(return_value=[]))
    operation = orchestrator._abort_request_ids if abort else orchestrator.cleanup
    with pytest.raises((TimeoutError, RuntimeError), match="close"):
        await operation([parent.request_id])

    clients[1].collective_rpc_async.assert_awaited_once_with(
        method="close_ar_diffusion_session", args=("session/0",), timeout=30
    )
    assert len(orchestrator._model_state_closes) == 1

    if abort:
        await cleanup(orchestrator, [parent.request_id])
    assert parent.request_id not in orchestrator.request_states
    await orchestrator.cleanup([parent.request_id], abort=abort)
    assert clients[0].collective_rpc_async.await_count == 2
    assert clients[1].collective_rpc_async.await_count == 1
    assert not orchestrator._model_state_closes


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("reset failed"), {"error": True, "reason": "reset failed"}])
async def test_failed_model_reset_is_not_accepted_or_reused_as_success(model_sessions, failure):
    orchestrator, parent, clients = model_sessions
    clients[0].collective_rpc_async.side_effect = [failure, [True]]
    for _ in range(2):
        with pytest.raises(RuntimeError, match="reset failed"):
            await orchestrator._open_model_session(parent, 0)
    assert clients[0].collective_rpc_async.await_count == 1

    await orchestrator._close_model_sessions(orchestrator._model_session_closes([parent.request_id]))
    clients[0].collective_rpc_async.assert_awaited_with(
        method="close_ar_diffusion_session", args=("session/0",), timeout=30
    )
    assert not orchestrator._model_state_closes


@pytest.mark.asyncio
async def test_pending_model_close_retains_original_client_after_replacement(model_sessions):
    orchestrator, parent, clients = model_sessions
    clients[0].collective_rpc_async.side_effect = [TimeoutError("close timed out"), [True]]
    with pytest.raises(TimeoutError, match="close timed out"):
        await orchestrator._close_model_sessions(orchestrator._model_session_closes([parent.request_id]))

    replacement = SimpleNamespace(collective_rpc_async=AsyncMock(return_value=[True]))
    orchestrator.stage_pools[0].get_bound_client.return_value = replacement
    await orchestrator._close_model_sessions(orchestrator._model_session_closes([parent.request_id]))
    assert clients[0].collective_rpc_async.await_count == 2
    replacement.collective_rpc_async.assert_awaited_once_with(
        method="close_ar_diffusion_session", args=("session/0",), timeout=30
    )
    assert not orchestrator._model_state_closes


@pytest.mark.asyncio
async def test_cancelled_model_close_preserves_pending_admission(model_sessions):
    orchestrator, parent, clients = model_sessions
    started, release = asyncio.Event(), asyncio.Event()

    async def rpc(*, method, **kwargs):
        if method == "reset_ar_diffusion_session":
            started.set()
            await release.wait()
        return [True]

    clients[0].collective_rpc_async.side_effect = rpc
    admission = asyncio.create_task(orchestrator._open_model_session(parent, 0))
    closing = retry = None
    try:
        await started.wait()
        closing = asyncio.create_task(
            orchestrator._close_model_sessions(orchestrator._model_session_closes([parent.request_id]))
        )
        await asyncio.sleep(0)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert not parent.model_state_opens[0].cancelled()
        assert orchestrator._model_state_closes

        orchestrator.request_states.clear()
        retry = asyncio.create_task(
            orchestrator._close_model_sessions(orchestrator._model_session_closes([parent.request_id]))
        )
        await asyncio.sleep(0)
        assert not retry.done()
        assert clients[0].collective_rpc_async.await_count == 1
        release.set()
        await admission
        await retry
        assert not orchestrator._model_state_closes
        clients[0].collective_rpc_async.assert_awaited_with(
            method="close_ar_diffusion_session", args=("session/0",), timeout=30
        )
    finally:
        release.set()
        await asyncio.gather(
            admission, *[task for task in (closing, retry) if task is not None], return_exceptions=True
        )
