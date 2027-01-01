# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import queue
from concurrent.futures import ThreadPoolExecutor

import pytest

from vllm_omni.engine.messages import (
    CollectiveRPCRequestMessage,
    CollectiveRPCResultMessage,
    ErrorMessage,
)
from vllm_omni.engine.rpc_result_router import CorrelatedRpcClient

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _request(rpc_id: str) -> CollectiveRPCRequestMessage:
    return CollectiveRPCRequestMessage(
        rpc_id=rpc_id,
        method="health",
        timeout=1,
        args=(),
        kwargs={},
        stage_ids=None,
    )


def test_correlated_rpc_client_unregisters_timeout_before_late_result() -> None:
    request_queue: queue.Queue = queue.Queue()
    result_queue: queue.Queue = queue.Queue()
    client = CorrelatedRpcClient(request_queue, result_queue)

    try:
        with pytest.raises(TimeoutError, match="first timed out"):
            client.execute(
                ("collective", "first"),
                _request("first"),
                timeout=0.01,
                timeout_message="first timed out",
            )
        assert request_queue.get_nowait().rpc_id == "first"

        result_queue.put(
            CollectiveRPCResultMessage(
                rpc_id="first",
                method="health",
                stage_ids=[0],
                results=["late"],
            )
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(
                client.execute,
                ("collective", "second"),
                _request("second"),
                timeout=1,
                timeout_message="second timed out",
            )
            assert request_queue.get(timeout=1).rpc_id == "second"
            result_queue.put(
                CollectiveRPCResultMessage(rpc_id="second", method="health", stage_ids=[0], results=["current"])
            )
            current = pending.result(timeout=1)

        assert isinstance(current, CollectiveRPCResultMessage)
        assert current.results == ["current"]
    finally:
        client.close()


def test_correlated_rpc_client_rejects_after_fatal_without_enqueuing() -> None:
    request_queue: queue.Queue = queue.Queue()
    result_queue: queue.Queue = queue.Queue()
    client = CorrelatedRpcClient(request_queue, result_queue)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(
                client.execute,
                ("collective", "pending"),
                _request("pending"),
                timeout=1,
                timeout_message="unexpected timeout",
            )
            assert request_queue.get(timeout=1).rpc_id == "pending"
            result_queue.put(ErrorMessage(error="orchestrator failed", fatal=True))
            with pytest.raises(RuntimeError, match="orchestrator failed"):
                pending.result(timeout=1)

        with pytest.raises(RuntimeError, match="orchestrator failed"):
            client.execute(
                ("collective", "after-fatal"),
                _request("after-fatal"),
                timeout=1,
                timeout_message="unexpected timeout",
            )
        assert request_queue.empty()
    finally:
        client.close()


@pytest.mark.asyncio
async def test_correlated_rpc_client_execute_async_resolves_and_handles_timeout_and_fatal() -> None:
    request_queue: queue.Queue = queue.Queue()
    result_queue: queue.Queue = queue.Queue()
    client = CorrelatedRpcClient(request_queue, result_queue)

    try:
        with pytest.raises(TimeoutError, match="async timed out"):
            await client.execute_async(
                ("collective", "first"),
                _request("first"),
                timeout=0.01,
                timeout_message="async timed out",
            )
        assert request_queue.get_nowait().rpc_id == "first"

        result_queue.put(
            CollectiveRPCResultMessage(
                rpc_id="first",
                method="health",
                stage_ids=[0],
                results=["late"],
            )
        )
        second = asyncio.create_task(
            client.execute_async(
                ("collective", "second"),
                _request("second"),
                timeout=1.0,
                timeout_message="second timed out",
            )
        )
        await asyncio.sleep(0)
        assert request_queue.get_nowait().rpc_id == "second"
        result_queue.put(CollectiveRPCResultMessage(rpc_id="second", method="health", stage_ids=[0], results=["ok"]))
        current = await second
        assert isinstance(current, CollectiveRPCResultMessage)
        assert current.results == ["ok"]

        pending = asyncio.create_task(
            client.execute_async(
                ("collective", "fatal"),
                _request("fatal"),
                timeout=1.0,
                timeout_message="fatal timed out",
            )
        )
        await asyncio.sleep(0)
        assert request_queue.get_nowait().rpc_id == "fatal"
        result_queue.put(ErrorMessage(error="async fatal", fatal=True))
        with pytest.raises(RuntimeError, match="async fatal"):
            await pending
    finally:
        client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["cancel", "timeout", "close", "fatal"])
async def test_full_queue_never_submits_abandoned_async_control(end: str) -> None:
    requests: queue.Queue = queue.Queue(maxsize=1)
    results: queue.Queue = queue.Queue()
    requests.put(_request("occupied"))
    client = CorrelatedRpcClient(requests, results)
    task = asyncio.create_task(
        client.execute_async(
            ("collective", "waiting"),
            _request("waiting"),
            timeout=0.02 if end == "timeout" else None,
            timeout_message="submit timeout",
            block_on_submit=True,
        )
    )
    try:
        await asyncio.sleep(0)
        assert not task.done()
        if end == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif end == "timeout":
            with pytest.raises(TimeoutError, match="submit timeout"):
                await asyncio.wait_for(task, timeout=1)
        else:
            if end == "close":
                client.close()
            else:
                results.put(ErrorMessage(error="fatal", fatal=True))
            with pytest.raises(RuntimeError, match="closed|fatal"):
                await asyncio.wait_for(task, timeout=1)
        assert not client._router._pending
    finally:
        requests.get_nowait()
        client.close()
    assert requests.empty()


@pytest.mark.asyncio
async def test_router_survives_closed_loop_and_cancelled_waiter() -> None:
    requests: queue.Queue = queue.Queue()
    results: queue.Queue = queue.Queue()
    client = CorrelatedRpcClient(requests, results)
    loop = asyncio.new_event_loop()
    try:
        client._router.register_future(("collective", "gone"), loop)
        loop.close()
        cancelled = asyncio.create_task(
            client.execute_async(("collective", "cancel"), _request("cancel"), timeout=None, timeout_message="")
        )
        await asyncio.sleep(0)
        assert requests.get_nowait().rpc_id == "cancel"
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        pending = [
            asyncio.create_task(
                client.execute_async(("collective", rid), _request(rid), timeout=1, timeout_message="lost reply")
            )
            for rid in ("one", "two")
        ]
        await asyncio.sleep(0)
        for rid in ("gone", "cancel", "two", "one"):
            results.put(CollectiveRPCResultMessage(rpc_id=rid, method="health", stage_ids=[0], results=[rid]))
        assert [reply.results for reply in await asyncio.gather(*pending)] == [["one"], ["two"]]
        assert not client._router._pending
    finally:
        loop.close()
        client.close()


@pytest.mark.asyncio
async def test_full_queue_recovers_and_rejects_duplicate_async_control() -> None:
    requests: queue.Queue = queue.Queue(maxsize=1)
    results: queue.Queue = queue.Queue()
    requests.put(_request("occupied"))
    client = CorrelatedRpcClient(requests, results)
    key = ("collective", "pending")
    try:
        with pytest.raises(queue.Full):
            await client.execute_async(key, _request("pending"), timeout=1, timeout_message="")
        pending = asyncio.create_task(
            client.execute_async(key, _request("pending"), timeout=1, timeout_message="", block_on_submit=True)
        )
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="duplicate"):
            await client.execute_async(key, _request("pending"), timeout=1, timeout_message="")
        assert requests.get_nowait().rpc_id == "occupied"
        assert (await asyncio.to_thread(requests.get, timeout=1)).rpc_id == "pending"
        results.put(CollectiveRPCResultMessage(rpc_id="pending", method="health", stage_ids=[0], results=["ok"]))
        assert (await pending).results == ["ok"]
        assert requests.empty()
    finally:
        client.close()
