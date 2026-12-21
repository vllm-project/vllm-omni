# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the actual Python callers with independently chosen implementations."""

import time
from contextlib import ExitStack
from types import SimpleNamespace

import _omni_control as native
import pytest

from tests.engine import test_duplex_orchestrator as duplex
from tests.engine import test_orchestrator as turn
from vllm_omni.distributed.omni_coordinator.omni_coord_client_for_hub import OmniCoordClientForHub
from vllm_omni.distributed.omni_coordinator.omni_coord_client_for_stage import OmniCoordClientForStage
from vllm_omni.distributed.omni_coordinator.omni_coordinator import OmniCoordinator

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("server,clients", [("python", "rust"), ("rust", "python")])
def test_mixed_schema_peers(monkeypatch, server, clients):
    with ExitStack() as stack:
        monkeypatch.setenv("OMNI_WIRE_BACKEND", server)
        endpoint = "tcp://127.0.0.1:*"
        coord = OmniCoordinator(endpoint, endpoint, heartbeat_timeout=10)
        stack.callback(coord.close)
        monkeypatch.setenv("OMNI_WIRE_BACKEND", clients)
        hub = OmniCoordClientForHub(coord.pub_zmq_addr)
        stack.callback(hub.close)
        stage = OmniCoordClientForStage(coord.router_zmq_addr, "input", "output", 4)
        stack.callback(stage.close)
        assert coord._wire is (native if server == "rust" else None)
        assert hub._wire is stage._wire is (native if clients == "rust" else None)
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            stage.update_info(queue_length=7)
            replicas = hub.get_replicas_for_stage(4).replicas
            if len(replicas) == 1 and replicas[0].queue_length == 7:
                assert (replicas[0].input_addr, replicas[0].output_addr, replicas[0].status.value) == (
                    "input",
                    "output",
                    "up",
                )
                return
            time.sleep(0.05)
        pytest.fail("The hub did not receive the stage update")


async def run_turn(monkeypatch, backend):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    stages = [
        turn.FakeStageClient(stage_type="llm", final_output=i == 2, next_inputs=[{"prompt_token_ids": [i, 7]}])
        for i in range(3)
    ]
    processors = [turn.FakeOutputProcessor(request_outputs=turn._finished_outputs("request")) for _ in stages]
    fixture = turn._build_harness(stages, output_processors=processors)
    try:
        assert isinstance(fixture.orchestrator._stage_graph(), native.GraphPolicy) == (backend == "rust")
        await turn._enqueue_add_request(
            fixture,
            request_id="request",
            prompt=SimpleNamespace(request_id="request", prompt_token_ids=[1, 2]),
            original_prompt={"prompt": "hello"},
            sampling_params_list=[turn._sampling_params() for _ in stages],
            final_stage_id=2,
        )
        for i, stage in enumerate(stages):
            await turn._wait_for(lambda stage=stage: bool(stage.add_request_calls))
            stage.push_engine_core_outputs(turn._engine_core_outputs(f"stage{i}", float(i + 1)))
        result = await turn._get_output_message(fixture)
        await turn._wait_for(lambda: not fixture.orchestrator.request_states)
        inputs = [[list(request.prompt_token_ids) for request, *_ in stage.add_request_calls] for stage in stages]
        return inputs, result.request_id, result.stage_id, result.finished
    finally:
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", ["0", "1"])
async def test_three_stage_io(monkeypatch, event_driven):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    expected = await run_turn(monkeypatch, "python")
    assert expected == ([[[1, 2]], [[1, 7]], [[2, 7]]], "request", 2, True)
    assert await run_turn(monkeypatch, "rust") == expected


async def run_duplex(monkeypatch, backend):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, clients, rpc, output = duplex._build(stages=2)
    try:
        assert (orch._native_duplex is not None) == (backend == "rust")
        await duplex._open(orch, rpc)
        await duplex._submit(orch, duplex._append_audio())
        rid = duplex._stage0_request_id()
        state = orch.request_states[rid]
        session = orch.session_manager.get(duplex.SESSION_ID)
        forwarded = SimpleNamespace(request_id=rid, prompt_token_ids=[1, 2], resumable=True)
        replica = await orch.stage_pools[1].submit_initial(rid, state, forwarded)
        orch._on_stage_submitted(1, rid, replica, state)
        await duplex._submit(orch, duplex.commands.CancelInput())
        consumed = await orch._intercept_stage_output(1, 0, duplex._tts_output(rid), state, None, None)
        await duplex._settle(orch)
        return (
            session.epoch,
            [client.abort_calls for client in clients],
            list(orch.request_states),
            consumed,
            output.empty(),
        )
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.asyncio
async def test_cancel_then_late_output(monkeypatch):
    expected = await run_duplex(monkeypatch, "python")
    assert expected == (1, [[[duplex._stage0_request_id()]]] * 2, [], True, True)
    assert await run_duplex(monkeypatch, "rust") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["python", "rust"])
async def test_large_sample_count_rejects_without_leaking_reservation(backend, monkeypatch, tmp_path):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    pool, clients, _ = turn._distributed_routing_pool()
    downstream = turn.FakeStageClient(final_output=True)
    pools = turn._build_stage_pools([clients, [downstream]])
    fixture = turn._build_harness([], stage_pools=[pool, pools[1]])
    artifact_dir = tmp_path / "request-artifacts"
    artifact_dir.mkdir()
    try:
        later = turn._sampling_params()
        later.n = 2**63
        fixture.request_sync_q.put_nowait(
            turn.StageSubmissionMessage(
                type="add_request",
                request_id="overflow",
                prompt=turn.FakePromptRequest(request_id="overflow", prompt_token_ids=[1]),
                original_prompt={},
                output_prompt_text=None,
                sampling_params_list=[turn._sampling_params(), later],
                final_stage_id=1,
                preprocess_ms=0,
                request_timestamp=0,
                enqueue_ts=0,
                request_artifact_dirs=[str(artifact_dir)],
                requested_replica_id=1,
            )
        )
        error = await turn._get_error_message(fixture)
        assert (error.status_code, error.fatal) == (400, False)
        assert error.error == f"n > 1 is supported only on the entry stage 0; stage 1 has n={later.n}"
        assert not artifact_dir.exists()
        assert fixture.thread.is_alive()
        assert all(not client.add_request_calls for client in clients)
        await turn._wait_for(lambda: not pool._requested_replica_ids)
    finally:
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()
