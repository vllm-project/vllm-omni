# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import inspect
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion.data import (
    DIFFUSION_REQUEST_LIFECYCLE_KEY,
    DIFFUSION_REQUEST_STARTED,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient
from vllm_omni.engine.stage_init_utils import StageMetadata
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def mock_engine():
    with patch("vllm_omni.diffusion.inline_stage_diffusion_client.DiffusionEngine") as mock:
        engine_instance = MagicMock(shutdown_complete=True)
        engine_instance.executor = SimpleNamespace(
            shutdown_grace_s=60.0,
            register_failure_callback=MagicMock(),
            check_health=MagicMock(),
        )
        mock.make_engine.return_value = engine_instance
        yield engine_instance


@pytest.fixture
def client(mock_engine):
    metadata = StageMetadata(
        stage_id=0,
        stage_type="diffusion",
        engine_output_type="image",
        is_comprehension=False,
        requires_multimodal_data=False,
        engine_input_source="prompt",
        final_output=True,
        final_output_type="image",
        default_sampling_params={},
        custom_process_input_func=None,
        model_stage=None,
        runtime_cfg=None,
    )
    with patch.object(InlineStageDiffusionClient, "_enrich_config"):
        od_config = MagicMock(spec=OmniDiffusionConfig)
        od_config.streaming_output = False
        c = InlineStageDiffusionClient(model="test_model", od_config=od_config, metadata=metadata)
        yield c
        c.shutdown()


def test_inline_client_implements_shared_prompt_hook_protocol(client):
    assert client.prompt_transform_func is None
    assert client.prompt_expand_func is None


@pytest.mark.asyncio
async def test_inline_dispatch_request_success(client, mock_engine):
    mock_result = OmniRequestOutput.from_diffusion(request_id="req-1", images=[MagicMock()])

    async def _step_streaming(_request):
        yield [mock_result]

    mock_engine.step_streaming = _step_streaming

    sampling_params = OmniDiffusionSamplingParams()
    await client.add_request_async("req-1", "A test prompt", sampling_params)

    # Wait for the task to be processed
    for _ in range(10):
        output = client.get_diffusion_output_nowait()
        if output is not None:
            break
        await asyncio.sleep(0.01)

    assert output is not None
    assert output.request_id == "req-1"


@pytest.mark.parametrize("streaming", [False, True])
def test_inline_dispatch_preserves_payload_sender_info(client, mock_engine, streaming):
    async def _run_test():
        requests = []

        async def _step_streaming(request):
            requests.append(request)
            yield [OmniRequestOutput.from_diffusion(request_id=request.request_id, images=[MagicMock()])]

        mock_engine.step_streaming = _step_streaming
        client.od_config.streaming_output = streaming
        kv_sender_info = {0: {"host": "10.0.0.2", "zmq_port": 50171}}
        payload_sender_info = {"host": "10.0.0.1", "zmq_port": 50071}
        kv_transfer_params = {"remote_engine_id": "mooncake-producer", "remote_block_ids": [1, 2]}
        await client.add_request_async(
            "req-payload",
            "A test prompt",
            OmniDiffusionSamplingParams(),
            kv_sender_info=kv_sender_info,
            kv_transfer_params=kv_transfer_params,
            payload_sender_info=payload_sender_info,
        )

        for _ in range(10):
            if requests:
                break
            await asyncio.sleep(0.01)

        assert requests[0].kv_sender_info == kv_sender_info
        assert requests[0].payload_sender_info == payload_sender_info
        assert requests[0].kv_transfer_params == kv_transfer_params

    asyncio.run(_run_test())


@pytest.mark.asyncio
async def test_inline_non_streaming_dispatches_lifecycle_before_final(client, mock_engine):
    lifecycle = OmniRequestOutput.from_diffusion(
        request_id="req-lifecycle",
        images=[],
        custom_output={DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED},
        finished=False,
    )
    intermediate = OmniRequestOutput.from_diffusion(
        request_id="req-lifecycle",
        images=[],
        custom_output={"chunk": 0},
        finished=False,
    )
    final = OmniRequestOutput.from_diffusion(request_id="req-lifecycle", images=[MagicMock()])

    async def _step_streaming(_request):
        yield [lifecycle]
        yield [intermediate]
        yield [final]

    mock_engine.step_streaming = _step_streaming

    await client.add_request_async("req-lifecycle", "A test prompt", OmniDiffusionSamplingParams())

    outputs = []
    for _ in range(20):
        output = client.get_diffusion_output_nowait()
        if output is not None:
            outputs.append(output)
            if output.finished:
                break
        await asyncio.sleep(0.01)

    assert outputs == [lifecycle, final]


@pytest.mark.asyncio
async def test_inline_requests_clone_shared_sampling_params(client, mock_engine):
    requests = []

    async def _step_streaming(request):
        requests.append(request)
        yield [OmniRequestOutput.from_diffusion(request_id=request.request_id, images=[MagicMock()])]

    mock_engine.step_streaming = _step_streaming

    shared = OmniDiffusionSamplingParams()
    await client.add_request_async("req-1", "First prompt", shared)
    await client.add_request_async("req-2", "Second prompt", shared)

    for _ in range(10):
        if len(requests) == 2:
            break
        await asyncio.sleep(0.01)

    assert len(requests) == 2
    assert requests[0].sampling_params is not requests[1].sampling_params
    assert requests[0].sampling_params.guidance_scale_provided is False
    assert requests[1].sampling_params.guidance_scale_provided is False
    assert shared.guidance_scale is None


@pytest.mark.asyncio
async def test_inline_dispatch_request_streaming_success(client, mock_engine):
    """Inline StageDiffusionClient correctly receives streaming chunk output from Diffusion Engine"""
    chunks = [
        OmniRequestOutput.from_diffusion(request_id="req-stream", images=[], finished=False),
        OmniRequestOutput.from_diffusion(request_id="req-stream", images=[], finished=True),
    ]

    async def _step_streaming(_request):
        for chunk in chunks:
            yield [chunk]

    client.od_config.streaming_output = True
    mock_engine.step_streaming = _step_streaming

    await client.add_request_async("req-stream", "A test prompt", OmniDiffusionSamplingParams())

    outputs = []
    for _ in range(20):
        output = client.get_diffusion_output_nowait()
        if output is not None:
            outputs.append(output)
            if output.finished:
                break
        await asyncio.sleep(0.01)

    assert outputs == chunks


@pytest.mark.asyncio
async def test_inline_dispatch_request_error(client, mock_engine):
    async def _step_streaming(_request):
        raise RuntimeError("Engine failure")
        yield  # pragma: no cover

    mock_engine.step_streaming = _step_streaming

    sampling_params = OmniDiffusionSamplingParams()
    await client.add_request_async("req-err", "A test prompt", sampling_params)

    for _ in range(10):
        output = client.get_diffusion_output_nowait()
        if output is not None:
            break
        await asyncio.sleep(0.01)

    assert output is not None
    assert output.request_id == "req-err"
    assert output.error == "Engine failure"
    assert not output.images


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_withdraw_before_inline_dispatch(client, mock_engine, streaming):
    seen = []

    async def stream(request):
        seen.append(request.prompt)
        yield [OmniRequestOutput.from_diffusion(request_id=request.request_id, images=[])]

    mock_engine.step_streaming = stream
    client.od_config.streaming_output = streaming
    params = OmniDiffusionSamplingParams()
    await client.add_request_async("x", "old", params)
    await client.abort_requests_async(["x", "x"])
    await client.add_request_async("y", "peer", params)
    await client.add_request_async("x", "new", params)
    await asyncio.gather(*client._tasks["y"], *client._tasks["x"], return_exceptions=True)
    await asyncio.sleep(0)

    assert seen == ["peer", "new"]
    assert not client._tasks
    mock_engine.abort.assert_not_called()
    assert [client.get_diffusion_output_nowait().request_id for _ in range(2)] == ["y", "x"]
    assert client.get_diffusion_output_nowait() is None


@pytest.mark.asyncio
async def test_inline_shutdown_before_first_task_step(client, mock_engine):
    await client.add_request_async("x", "old", OmniDiffusionSamplingParams())
    (queued,) = client._tasks["x"]
    client.shutdown()
    with pytest.raises(asyncio.CancelledError):
        await queued
    await asyncio.sleep(0)
    assert not client._tasks
    mock_engine.step_streaming.assert_not_called()


@pytest.mark.asyncio
async def test_inline_dispatch_creation_failure(client, monkeypatch):
    rejected = []

    def reject(coro):
        rejected.append(coro)
        raise RuntimeError("creation failed")

    with monkeypatch.context() as scoped:
        scoped.setattr(asyncio, "create_task", reject)
        with pytest.raises(RuntimeError, match="creation failed"):
            await client.add_request_async("x", "old", OmniDiffusionSamplingParams())
    assert len(rejected) == 1
    assert inspect.getcoroutinestate(rejected[0]) == inspect.CORO_CLOSED
    assert not client._tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
async def test_inline_abort_reaches_all_dispatches_for_one_id(client, mock_engine, started):
    entered, release = asyncio.Event(), asyncio.Event()
    visits = []

    async def stream(request):
        visits.append(request.prompt)
        entered.set()
        await release.wait()
        yield [OmniRequestOutput.from_diffusion(request_id=request.request_id, images=[])]

    mock_engine.step_streaming = stream
    params = OmniDiffusionSamplingParams()
    await client.add_request_async("x", "first", params)
    if started:
        await asyncio.wait_for(entered.wait(), timeout=2)
    await client.add_request_async("x", "update", params)
    await client.add_request_async("x", "last", params)
    group = list(client._tasks["x"])
    try:
        await client.abort_requests_async(["x"])
        if started:
            mock_engine.abort.assert_called_once_with("x")
        else:
            mock_engine.abort.assert_not_called()
    finally:
        release.set()
        await asyncio.gather(*group, return_exceptions=True)
    await asyncio.sleep(0)
    assert visits == (["first"] if started else [])
    if started:
        output = client.get_diffusion_output_nowait()
        assert output is not None and output.request_id == "x"
    else:
        assert client.get_diffusion_output_nowait() is None
    assert not client._tasks


def test_inline_shutdown(client, mock_engine):
    assert client.shutdown_grace_s == 60.0
    assert not client._shutting_down

    # Shutting down should cleanly cancel anything queued and close engine
    client.shutdown()

    assert client._shutting_down
    mock_engine.close.assert_called_once()


def test_inline_shutdown_retries_after_engine_close_failure(client, mock_engine):
    mock_engine.close.side_effect = [RuntimeError("graph retirement"), None]

    with pytest.raises(RuntimeError, match="graph retirement"):
        client.shutdown()

    assert client._shutting_down
    assert not client._shutdown_complete
    mock_engine.close.assert_called_once()

    client.shutdown()
    assert client._shutdown_complete
    assert mock_engine.close.call_count == 2

    client.shutdown()
    assert mock_engine.close.call_count == 2


def test_inline_shutdown_runs_after_orchestrator_premark(client, mock_engine):
    # The orchestrator pre-marks clients to suppress false worker-death errors
    # before StagePool invokes the actual teardown.
    client._shutting_down = True

    client.shutdown()

    mock_engine.close.assert_called_once()
    assert client._shutdown_complete

    client.shutdown()
    mock_engine.close.assert_called_once()


def test_inline_registers_executor_failure_callback(client, mock_engine):
    mock_engine.executor.register_failure_callback.assert_called_once()


def test_inline_executor_failure_marks_engine_dead(client, mock_engine):
    callback = mock_engine.executor.register_failure_callback.call_args.args[0]

    callback()

    assert client._engine_dead is True
    with pytest.raises(EngineDeadError, match="inline diffusion engine is dead"):
        client.get_diffusion_output_nowait()


def test_inline_returns_queued_output_before_engine_dead(client, mock_engine):
    callback = mock_engine.executor.register_failure_callback.call_args.args[0]
    output = OmniRequestOutput.from_diffusion(request_id="req-queued", images=[])
    client._output_queue.put_nowait(output)

    callback()

    assert client.get_diffusion_output_nowait() is output
    with pytest.raises(EngineDeadError, match="inline diffusion engine is dead"):
        client.get_diffusion_output_nowait()


def test_inline_check_health_marks_engine_dead(client, mock_engine):
    mock_engine.executor.check_health.side_effect = EngineDeadError()

    with pytest.raises(EngineDeadError):
        client.check_health()

    assert client._engine_dead is True


def test_inline_client_requires_replica_id(mock_engine):
    metadata = SimpleNamespace(
        stage_id=0,
        final_output=True,
        final_output_type="image",
        default_sampling_params={},
        requires_multimodal_data=False,
        custom_process_input_func=None,
        engine_input_source=[],
    )
    with patch.object(InlineStageDiffusionClient, "_enrich_config"):
        od_config = MagicMock(spec=OmniDiffusionConfig)
        with pytest.raises(AttributeError, match="replica_id"):
            InlineStageDiffusionClient(
                model="test_model",
                od_config=od_config,
                metadata=metadata,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["update_streaming_playback", "track_streaming_interaction", "release_streaming_output"]
)
async def test_playback_feedback_bypasses_a_waiting_worker_rpc(client, mock_engine, method):
    entered = threading.Event()
    release = threading.Event()
    feedback = []

    def rpc(method, timeout, args, kwargs, unique_reply_rank):
        if method == "submit_interaction":
            entered.set()
            assert release.wait(timeout=5)
        elif method == "update_streaming_playback":
            feedback.append(args)

    mock_engine.collective_rpc.side_effect = rpc
    mock_engine.update_streaming_playback.side_effect = lambda *args, **kwargs: feedback.append(args)
    mock_engine.track_streaming_interaction.side_effect = lambda *args, **kwargs: feedback.append(args)
    mock_engine.release_streaming_output.side_effect = lambda *args, **kwargs: feedback.append(args)
    interaction = asyncio.create_task(client.submit_interaction_async("video", {"event": {}}))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        await asyncio.wait_for(client.collective_rpc_async(method, args=("video", 0.5)), 1)
        assert feedback == [("video", 0.5)]
        assert not interaction.done()
    finally:
        release.set()
        await interaction


def test_inline_preserves_integer_stage_keyed_kv_sender_metadata(client, mock_engine):
    async def run():
        captured = []
        sender_info = {7: {"host": "127.0.0.1", "port": 5000}}

        async def step_streaming(request):
            captured.append(request)
            yield [OmniRequestOutput.from_diffusion(request_id=request.request_id, images=[])]

        mock_engine.step_streaming = step_streaming
        await client.add_request_async(
            "kv-metadata", "prompt", OmniDiffusionSamplingParams(), kv_sender_info=sender_info
        )
        await asyncio.gather(*client._tasks["kv-metadata"])
        assert captured[0].kv_sender_info is sender_info

    asyncio.run(run())
