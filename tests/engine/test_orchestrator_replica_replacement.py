# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A reused replica slot must not inherit the previous client's events."""

import asyncio

import pytest
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.stage_pool import StagePool

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_type", ["llm", "diffusion"])
@pytest.mark.parametrize(
    ("when", "event"),
    [("queued", "output"), ("queued", "death"), ("queued", "error"), ("processing", "output"), ("processing", "death")],
)
async def test_reused_slot_drops_old_client_events(stage_type: str, when: str, event: str, mocker) -> None:
    """Swap before dispatch or during processing, without relying on sleep ordering."""
    pool = StagePool(0, [])
    old = mocker.Mock(stage_type=stage_type)
    new = mocker.Mock(stage_type=stage_type)
    pool.add_client("old", old, replica_id=0)
    pool.bind_request_to_replica("old-request", 0)
    orch = Orchestrator.__new__(Orchestrator)
    orch.stage_pools = [pool]
    orch.num_stages = 1
    orch._shutdown_event = asyncio.Event()
    orch._orch_monitor = mocker.Mock()
    orch._record_dispatch_residence = mocker.Mock()
    orch._finish_raw_terminal_requests = mocker.AsyncMock()
    orch._absorb_diffusion_metrics = mocker.Mock(return_value=False)
    orch._handle_dead_replica = mocker.AsyncMock(side_effect=lambda *_: orch._shutdown_event.set())
    stale = EngineCoreOutputs(finished_requests={"old-request"})
    fresh = EngineCoreOutputs(finished_requests={"new-request"})
    routed = []

    def replace():
        assert pool.release_replica_bindings(0) == ["old-request"]
        assert pool.remove_client("old") is old
        pool.add_client("new", new, replica_id=0)
        pool.bind_request_to_replica("new-request", 0)
        if event == "error":
            raise RuntimeError("old reader failed")
        if event == "death":
            raise EngineDeadError("old replica failed")

    def read_old():
        if when == "queued":
            replace()
        return stale

    async def read_once(read):
        batch = read()
        if batch is None:
            await asyncio.Event().wait()
        return batch

    # The first read finishes in the reader task itself. In the error cases
    # that task is already done by the time membership is reconciled.
    for client, read in ((old, read_old), (new, lambda: fresh)):
        batches = iter([read])
        client.get_diffusion_output_nowait.side_effect = lambda it=batches: next(it, lambda: None)()
        client.get_output_async.side_effect = lambda c=client: read_once(c.get_diffusion_output_nowait)

    async def process(batch):
        if batch is stale and when == "processing":
            replace()
        return batch

    async def process_llm(stage, replica, batch, terminal):
        return [await process(batch)]

    async def route(stage, replica, outputs):
        routed.extend(outputs)
        if fresh in outputs:
            orch._shutdown_event.set()

    pool.process_diffusion_output = process
    pool.record_output_timestamps = mocker.Mock()
    orch._process_llm_stage_outputs = process_llm
    orch._handle_processed_outputs = route
    await asyncio.wait_for(orch._orchestration_loop_event_driven(), timeout=3)
    orch._handle_dead_replica.assert_not_awaited()
    assert routed == [fresh]
    assert pool.get_bound_client("new-request") is new
    assert pool.membership_listener is None
    orch._finish_raw_terminal_requests.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_type", ["llm", "diffusion"])
async def test_current_reader_error_still_propagates(stage_type: str, mocker) -> None:
    pool = StagePool(0, [])
    client = mocker.Mock(stage_type=stage_type)
    client.get_output_async = mocker.AsyncMock(side_effect=RuntimeError("current reader failed"))
    client.get_diffusion_output_nowait.side_effect = RuntimeError("current reader failed")
    pool.add_client("current", client, replica_id=0)
    orch = Orchestrator.__new__(Orchestrator)
    orch.stage_pools = [pool]
    orch.num_stages = 1
    orch._shutdown_event = asyncio.Event()
    orch._orch_monitor = mocker.Mock()

    with pytest.raises(RuntimeError, match="current reader failed"):
        await asyncio.wait_for(orch._orchestration_loop_event_driven(), timeout=3)
    assert pool.membership_listener is None


@pytest.mark.asyncio
async def test_replaced_client_cannot_restore_waiting_count(mocker) -> None:
    pool = StagePool(0, [])
    pool.add_client("old", mocker.Mock(stage_type="llm"), replica_id=0)
    orch = Orchestrator.__new__(Orchestrator)
    orch.stage_pools = [pool]
    orch._stat_logger = None
    orch._prom_metrics = mocker.Mock()
    orch._stage_replica_waiting = {}
    orch._engines_waiting_counter = None
    orch._stage_replica_to_engine_idx = {}
    orch._route_upstream_first_audio = mocker.AsyncMock()
    orch._handle_kv_ready_raw_outputs = mocker.AsyncMock()
    orch._stamp_poll_segment_finished = mocker.Mock()

    async def replace_during_processing(*args, **kwargs):
        pool.remove_client("old")
        orch._remove_stage_replica_metrics(0, 0)
        pool.add_client("new", mocker.Mock(stage_type="llm"), replica_id=0)
        return []

    orch._update_stage_replica_waiting(0, 0, 2)
    pool.process_llm_raw_outputs = mocker.AsyncMock(side_effect=replace_during_processing)
    batch = EngineCoreOutputs(scheduler_stats=mocker.Mock(num_waiting_reqs=7))
    await orch._process_llm_stage_outputs(0, 0, batch, set())
    assert orch._stage_replica_waiting == {}
    orch._prom_metrics.set_stage_waiting_requests.assert_called_with(0, 0)

    pool.process_llm_raw_outputs = mocker.AsyncMock(return_value=[])
    fresh = EngineCoreOutputs(scheduler_stats=mocker.Mock(num_waiting_reqs=3))
    await orch._process_llm_stage_outputs(0, 0, fresh, set())
    orch._prom_metrics.set_stage_waiting_requests.assert_called_with(0, 3)
