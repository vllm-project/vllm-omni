# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replica affinity and cleanup for live video RPCs."""

from unittest.mock import AsyncMock

import pytest

from vllm_omni.engine.messages import CollectiveRPCRequestMessage
from vllm_omni.engine.stage_pool import StagePool

from .test_orchestrator import FakeStageClient
from .test_orchestrator_error_handling import _build_bare_orchestrator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_live_video_rpc_stays_on_its_reserved_replica() -> None:
    replicas = [FakeStageClient(stage_type="diffusion") for _ in range(2)]
    orchestrator, queues = _build_bare_orchestrator([StagePool(0, replicas)])
    pool = orchestrator.stage_pools[0]
    pool.collective_rpc = AsyncMock(return_value=None)

    async def rpc(operation, request_id, *args):
        await orchestrator._handle_collective_rpc(
            CollectiveRPCRequestMessage(
                rpc_id=f"{operation}-{request_id}",
                method="video_live_audio",
                args=(operation, request_id, *args),
                kwargs={},
                stage_ids=[0],
            )
        )
        return queues[2].async_q.get_nowait().results[0]

    try:
        for request_id in ("a", "b"):
            assert await rpc("start", request_id, "image", "prompt", 42, ()) is None
        assert (await rpc("start", "busy", "image", "prompt", 42, ()))["supported"] is False
        await rpc("push", "a", b"", False)
        await rpc("push", "b", b"", False)
        await rpc("close", "a")
        await rpc("start", "c", "image", "prompt", 42, ())
        assert [call.args[0] for call in pool.collective_rpc.await_args_list] == [0, 1, 0, 1, 0, 0]

        pool.collective_rpc.side_effect = TimeoutError("close timed out")
        assert (await rpc("close", "b"))["supported"] is False
        pool.collective_rpc.side_effect = None
        await rpc("start", "d", "image", "prompt", 42, ("b",))
        assert [call.args[0] for call in pool.collective_rpc.await_args_list[-2:]] == [1, 1]
        assert (await rpc("push", "b", b"", False))["supported"] is False
    finally:
        for q in queues:
            q.close()
