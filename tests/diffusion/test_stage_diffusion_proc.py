# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

import vllm_omni.diffusion.stage_diffusion_proc as stage_diffusion_proc
import vllm_omni.plugins as omni_plugins
from vllm_omni.diffusion.data import (
    DIFFUSION_REQUEST_LIFECYCLE_KEY,
    DIFFUSION_REQUEST_STARTED,
    DiffusionOutput,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import RequestScheduler
from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProc
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass
class MockOmniRequestOutput:
    request_id: str = ""
    status: str = "success"


BASE_HEIGHT = 512
BASE_WIDTH = 512
BASE_INFER_STEPS = 10
DELAY_BASE = 0.01


def _make_cleanup_engine() -> DiffusionEngine:
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine.od_config = SimpleNamespace(distributed_executor_backend=None)
    engine.scheduler = RequestScheduler()
    engine.scheduler.initialize(OmniDiffusionConfig(diffusion_attention_schedule=None))
    engine.execution_mode = DiffusionExecutionMode.REQUEST_BATCH
    engine.executor = SimpleNamespace(
        collective_rpc=Mock(),
        drop_output=Mock(),
        shutdown=Mock(),
        wait_output_ready=Mock(),
        is_dead=False,
        register_failure_callback=Mock(),
    )
    engine._rpc_lock = threading.RLock()
    engine._cv = threading.Condition(engine._rpc_lock)
    engine._out_streams = {}
    engine._unclaimed_async_outputs = {}
    engine._shutdown_output_futures = {}
    engine._closed = False
    engine._shutting_down = False
    engine._shutdown_complete = False
    engine.abort_queue = queue.Queue()
    engine._loop_started = False
    engine.stop_event = None
    engine.worker_thread = None
    engine._check_and_start_background_loop = AsyncMock()
    return engine


def _admit_nonterminal_output(
    engine: DiffusionEngine,
    request: OmniDiffusionRequest,
    output_id: str,
    *,
    request_started: bool = False,
) -> str:
    output_queue: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
    engine._out_streams[request.request_id] = output_queue
    engine._unclaimed_async_outputs[output_queue] = {output_id}
    output_queue.put_nowait(DiffusionOutput(finished=False, request_started=request_started))
    return request.request_id


@pytest.mark.asyncio
@pytest.mark.parametrize("codec", ["OmniMsgpackEncoder", "OmniMsgpackDecoder"])
async def test_run_loop_cleans_up_when_initialization_fails(mocker, codec):
    """Initialization errors must notify the client and release ZMQ resources."""
    import zmq
    import zmq.asyncio

    client_ctx = zmq.asyncio.Context()
    request_socket = client_ctx.socket(zmq.PUSH)
    response_socket = client_ctx.socket(zmq.PULL)
    request_port = request_socket.bind_to_random_port("tcp://127.0.0.1")
    response_port = response_socket.bind_to_random_port("tcp://127.0.0.1")
    proc_ctx = zmq.asyncio.Context()
    mocker.patch.object(stage_diffusion_proc.zmq.asyncio, "Context", return_value=proc_ctx)
    mocker.patch.object(stage_diffusion_proc, codec, side_effect=RuntimeError("initialization failed"))
    stage_proc = StageDiffusionProc.__new__(StageDiffusionProc)
    try:
        with pytest.raises(RuntimeError, match="initialization failed"):
            await asyncio.wait_for(
                stage_proc.run_loop(f"tcp://127.0.0.1:{request_port}", f"tcp://127.0.0.1:{response_port}"),
                timeout=5,
            )
        assert proc_ctx.closed
        assert stage_proc._active_tasks is None
        assert stage_proc._fatal_event is None
        assert await asyncio.wait_for(response_socket.recv(), timeout=5) == StageDiffusionProc.DIFFUSION_PROC_DEAD
    finally:
        # Release leaked sockets even when the regression runs against old code.
        proc_ctx.destroy(linger=0)
        request_socket.close(linger=0)
        response_socket.close(linger=0)
        client_ctx.term()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_side", ["request", "response"])
async def test_run_loop_cleans_up_when_connect_fails(mocker, bad_side):
    """Connect errors must not block on an unconnected PUSH socket."""
    import zmq
    import zmq.asyncio

    client_ctx = zmq.asyncio.Context()
    response_socket = client_ctx.socket(zmq.PULL)
    response_port = response_socket.bind_to_random_port("tcp://127.0.0.1")
    request_address = "not-a-zmq-endpoint" if bad_side == "request" else "tcp://127.0.0.1:1"
    response_address = "not-a-zmq-endpoint" if bad_side == "response" else f"tcp://127.0.0.1:{response_port}"
    proc_ctx = zmq.asyncio.Context()
    mocker.patch.object(stage_diffusion_proc.zmq.asyncio, "Context", return_value=proc_ctx)
    stage_proc = StageDiffusionProc.__new__(StageDiffusionProc)
    try:
        with pytest.raises(zmq.ZMQError):
            await asyncio.wait_for(stage_proc.run_loop(request_address, response_address), timeout=10)
        assert proc_ctx.closed
        if bad_side == "request":
            # The response side is connected first, so the client is still notified.
            assert await asyncio.wait_for(response_socket.recv(), timeout=5) == StageDiffusionProc.DIFFUSION_PROC_DEAD
    finally:
        proc_ctx.destroy(linger=0)
        response_socket.close(linger=0)
        client_ctx.term()


@pytest.mark.asyncio
async def test_run_loop_teardown_is_bounded_when_client_stops_draining(mocker):
    """A client that stops reading must not stretch teardown past the sentinel timeout."""
    import zmq
    import zmq.asyncio

    client_ctx = zmq.asyncio.Context()
    request_socket = client_ctx.socket(zmq.PUSH)
    response_socket = client_ctx.socket(zmq.PULL)
    response_socket.setsockopt(zmq.RCVHWM, 1)
    request_port = request_socket.bind_to_random_port("tcp://127.0.0.1")
    response_port = response_socket.bind_to_random_port("tcp://127.0.0.1")
    proc_ctx = zmq.asyncio.Context()
    mocker.patch.object(stage_diffusion_proc.zmq.asyncio, "Context", return_value=proc_ctx)
    mocker.patch.object(StageDiffusionProc, "_DEAD_SENTINEL_SEND_TIMEOUT_S", 0.5)

    async def fill_responses_then_fail(_self, _request_socket, proc_response_socket, _notify_client_dead):
        # Queue undelivered responses until the PUSH pipe is full, as when the
        # client stops draining, then fail the loop.
        sync_socket = zmq.Socket.shadow(proc_response_socket.underlying)
        payload = b"x" * 65536
        for _ in range(100_000):
            try:
                sync_socket.send(payload, flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            await asyncio.sleep(0)
        else:
            pytest.fail("response pipe never filled")
        raise RuntimeError("loop failed")

    mocker.patch.object(StageDiffusionProc, "_run_loop", side_effect=fill_responses_then_fail, autospec=True)
    stage_proc = StageDiffusionProc.__new__(StageDiffusionProc)
    try:
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="loop failed"):
            await asyncio.wait_for(
                stage_proc.run_loop(f"tcp://127.0.0.1:{request_port}", f"tcp://127.0.0.1:{response_port}"),
                timeout=10,
            )
        # 0.5s send timeout plus close(); the 4s linger must not apply.
        assert time.monotonic() - start < 3.0
        assert proc_ctx.closed
    finally:
        proc_ctx.destroy(linger=0)
        request_socket.close(linger=0)
        response_socket.close(linger=0)
        client_ctx.term()


def test_run_diffusion_proc_sets_lifecycle_before_loading_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class StopProcessError(Exception):
        pass

    class TestStageDiffusionProc(StageDiffusionProc):
        def __init__(self, model, od_config):
            events.append("proc")
            raise StopProcessError

    monkeypatch.setattr(omni_plugins, "load_omni_general_plugins", lambda: events.append("plugins"))
    monkeypatch.setattr(stage_diffusion_proc, "set_death_signal", lambda _: events.append("death_signal"))
    monkeypatch.setattr(stage_diffusion_proc.signal, "signal", lambda *_: events.append("signal_handler"))

    with pytest.raises(StopProcessError):
        TestStageDiffusionProc.run_diffusion_proc(
            model="test-model",
            od_config=None,
            handshake_address="test-address",
            local_client=True,
            headless=False,
        )

    assert events == ["death_signal", "signal_handler", "signal_handler", "plugins", "proc"]


class MockDiffusionEngine:
    async def step_streaming(self, request):
        def simulate_step_delay(height, width, num_inference_steps) -> float:
            return (height / BASE_HEIGHT) * (width / BASE_WIDTH) * (num_inference_steps / BASE_INFER_STEPS)

        DELAY_BASE = 0.01
        delay_scale = simulate_step_delay(
            request.sampling_params.height, request.sampling_params.width, request.sampling_params.num_inference_steps
        )
        delay = DELAY_BASE + delay_scale * DELAY_BASE
        await asyncio.sleep(delay)
        yield [MockOmniRequestOutput(request_id=request.request_id)]


@pytest.mark.asyncio
async def test_proc_streaming_request_yields_each_engine_chunk():
    """Ensure that the streaming output chunks from DiffusionEngine reaches StageDiffusionProc"""
    captured = {}
    chunks = [
        OmniRequestOutput.from_diffusion(request_id="", images=[], finished=False),
        OmniRequestOutput.from_diffusion(request_id="", images=[], finished=True),
    ]

    class _StreamingEngine:
        async def step_streaming(self, request):
            captured["request"] = request
            for chunk in chunks:
                yield [chunk]

    stage_proc = object.__new__(StageDiffusionProc)
    stage_proc._engine = _StreamingEngine()

    outputs = [
        output
        async for output in stage_proc._process_streaming_request(
            request_id="req-stream",
            prompt="prompt",
            sampling_params_dict=asdict(OmniDiffusionSamplingParams()),
            kv_sender_info={0: {"host": "127.0.0.1"}},
        )
    ]

    assert outputs == chunks
    assert [output.request_id for output in outputs] == ["req-stream", "req-stream"]
    assert [output.finished for output in outputs] == [False, True]
    assert captured["request"].kv_sender_info == {0: {"host": "127.0.0.1"}}


@pytest.mark.asyncio
async def test_proc_non_streaming_forwards_lifecycle_before_final_output():
    lifecycle = OmniRequestOutput.from_diffusion(
        request_id="",
        images=[],
        custom_output={DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED},
        finished=False,
    )
    intermediate = OmniRequestOutput.from_diffusion(
        request_id="",
        images=[],
        custom_output={"chunk": 0},
        finished=False,
    )
    final = OmniRequestOutput.from_diffusion(request_id="", images=[], finished=True)

    class _LifecycleEngine:
        async def step_streaming(self, request):
            del request
            yield [lifecycle]
            yield [intermediate]
            yield [final]

    stage_proc = object.__new__(StageDiffusionProc)
    stage_proc._engine = _LifecycleEngine()
    intermediate_outputs = []

    async def _capture(output):
        intermediate_outputs.append(output)

    result = await stage_proc._process_request(
        request_id="req-lifecycle",
        prompt="prompt",
        sampling_params_dict=asdict(OmniDiffusionSamplingParams()),
        on_request_started=_capture,
    )

    assert intermediate_outputs == [lifecycle]
    assert lifecycle.request_id == "req-lifecycle"
    assert result is final
    assert result.request_id == "req-lifecycle"


@pytest.mark.asyncio
@pytest.mark.parametrize("signal", ["error", "cancelled"])
@pytest.mark.parametrize("close_fails", [False, True])
async def test_proc_streaming_send_exit_closes_engine_stream(proc_control_loop, signal, close_fails):
    proc, submit, outgoing, request_socket, response_socket, _context = proc_control_loop
    engine = _make_cleanup_engine()
    proc._engine = engine
    proc._od_config = SimpleNamespace(streaming_output=True)
    request_id = f"stream-send-{signal}"
    engine._add_prepared_request = Mock(
        side_effect=lambda request: _admit_nonterminal_output(engine, request, "aid-stream-send")
    )
    cleanup = asyncio.Event()
    close_error = RuntimeError("drop failed")

    def drop_output(_output_id: str) -> None:
        cleanup.set()
        if close_fails:
            raise close_error

    engine.executor.drop_output.side_effect = drop_output
    send_started = asyncio.Event()
    allow_error = asyncio.Event()
    send_finished = asyncio.Event()
    send_calls = 0
    decoder = stage_diffusion_proc.OmniMsgpackDecoder()

    async def send(payload: bytes) -> None:
        nonlocal send_calls
        send_calls += 1
        send_started.set()
        if signal == "error" and send_calls == 1:
            await allow_error.wait()
            raise RuntimeError("send failed")
        if signal == "cancelled" and send_calls == 1:
            await asyncio.Future()
        await outgoing.put(payload if payload == StageDiffusionProc.DIFFUSION_PROC_DEAD else decoder.decode(payload))
        send_finished.set()

    response_socket.send = AsyncMock(side_effect=send)
    loop_task = asyncio.create_task(proc.run_loop("request", "response"))
    dispatch_task: asyncio.Task[None] | None = None
    try:
        submit(
            {
                "type": "add_request",
                "request_id": request_id,
                "prompt": "prompt",
                "sampling_params": asdict(OmniDiffusionSamplingParams()),
            }
        )
        await asyncio.wait_for(send_started.wait(), 1)
        assert proc._active_tasks is not None
        dispatch_task = proc._active_tasks[request_id]
        assert dispatch_task is not None
        if signal == "cancelled":
            dispatch_task.cancel()
        else:
            allow_error.set()
        await asyncio.wait_for(cleanup.wait(), 1)
        if signal == "error":
            await asyncio.wait_for(send_finished.wait(), 1)
            assert send_calls == 2
            message = await asyncio.wait_for(outgoing.get(), 1)
            assert isinstance(message, dict)
            assert message["type"] == "error"
            assert message["error"] == "send failed"
            assert dispatch_task is not None
            await asyncio.wait_for(dispatch_task, 1)
        else:
            assert dispatch_task is not None
            with pytest.raises(asyncio.CancelledError) as caught:
                await dispatch_task
            assert caught.value.__cause__ is (close_error if close_fails else None)
            assert send_calls == 1
            assert outgoing.empty()

        assert request_id not in engine._out_streams
        assert not engine._unclaimed_async_outputs
        engine.executor.drop_output.assert_called_once_with("aid-stream-send")
        assert engine.abort_queue.get_nowait() == request_id

        submit({"type": "shutdown"})
        await asyncio.wait_for(loop_task, 1)
    finally:
        if not loop_task.done():
            loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("signal", ["error", "cancelled"])
@pytest.mark.parametrize("close_fails", [False, True])
async def test_proc_lifecycle_callback_exit_closes_engine_stream(signal, close_fails):
    engine = _make_cleanup_engine()
    proc = object.__new__(StageDiffusionProc)
    proc._engine = engine
    request_id = f"lifecycle-callback-{signal}"
    engine._add_prepared_request = Mock(
        side_effect=lambda request: _admit_nonterminal_output(
            engine, request, "aid-lifecycle-callback", request_started=True
        )
    )
    close_error = RuntimeError("drop failed")
    if close_fails:
        engine.executor.drop_output.side_effect = close_error
    callback_called = False

    async def on_request_started(_output):
        nonlocal callback_called
        callback_called = True
        if signal == "error":
            raise RuntimeError("callback failed")
        raise asyncio.CancelledError

    if signal == "error":
        with pytest.raises(RuntimeError, match="callback failed") as caught:
            await proc._process_request(
                request_id=request_id,
                prompt="prompt",
                sampling_params_dict=asdict(OmniDiffusionSamplingParams()),
                on_request_started=on_request_started,
            )
        assert caught.value.__cause__ is (close_error if close_fails else None)
    else:
        with pytest.raises(asyncio.CancelledError) as caught:
            await proc._process_request(
                request_id=request_id,
                prompt="prompt",
                sampling_params_dict=asdict(OmniDiffusionSamplingParams()),
                on_request_started=on_request_started,
            )
        assert caught.value.__cause__ is (close_error if close_fails else None)

    assert callback_called
    assert request_id not in engine._out_streams
    assert not engine._unclaimed_async_outputs
    engine.executor.drop_output.assert_called_once_with("aid-lifecycle-callback")
    assert engine.abort_queue.get_nowait() == request_id


@pytest.mark.asyncio
async def test_proc_process_request_with_batching_async_output():
    stage_proc = object.__new__(StageDiffusionProc)
    stage_proc._engine = MockDiffusionEngine()

    test_requests = [
        {
            "request_id": "req_1",
            "prompt": "prompt1",
            "params": {"height": BASE_HEIGHT * 2, "width": BASE_WIDTH * 2, "num_inference_steps": BASE_INFER_STEPS * 1},
        },
        {
            "request_id": "req_2",
            "prompt": "prompt2",
            "params": {"height": BASE_HEIGHT * 2, "width": BASE_WIDTH * 2, "num_inference_steps": BASE_INFER_STEPS * 2},
        },
        {
            "request_id": "req_3",
            "prompt": "prompt3",
            "params": {"height": BASE_HEIGHT * 2, "width": BASE_WIDTH * 2, "num_inference_steps": BASE_INFER_STEPS * 3},
        },
    ]

    async def run_task(req_data):
        start_time = time.time()
        result = await stage_proc._process_request(
            request_id=req_data["request_id"], prompt=req_data["prompt"], sampling_params_dict=req_data["params"]
        )
        end_time = time.time()
        return result, end_time - start_time

    coros = [run_task(req) for req in test_requests]
    results = await asyncio.gather(*coros)

    assert len(results) == len(test_requests)
    base_time = DELAY_BASE
    time_gap_std = DELAY_BASE * 2 * 2 * 1  # height/width/steps infer time scale
    eps = 0.1
    for i, (res, elapsed_time) in enumerate(results):
        assert res.request_id == test_requests[i]["request_id"]
        assert isinstance(res, MockOmniRequestOutput)
        time_gap = elapsed_time - base_time
        assert time_gap > time_gap_std - eps and time_gap < time_gap_std + eps
        base_time = elapsed_time


class _FailingExecutor:
    def __init__(self, is_dead: bool = False) -> None:
        self.is_dead = is_dead
        self.callbacks: list[Callable[[], object]] = []

    def register_failure_callback(self, callback: Callable[[], object]) -> None:
        self.callbacks.append(callback)


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_before_loop", [False, True])
async def test_run_loop_exits_when_executor_fails_between_requests(failed_before_loop):
    """An idle executor failure must reach the client without waiting for a request."""
    import threading

    import zmq
    import zmq.asyncio

    ctx = zmq.asyncio.Context()
    request_socket = ctx.socket(zmq.PUSH)
    response_socket = ctx.socket(zmq.PULL)
    request_port = request_socket.bind_to_random_port("tcp://127.0.0.1")
    response_port = response_socket.bind_to_random_port("tcp://127.0.0.1")
    executor = _FailingExecutor(is_dead=failed_before_loop)
    stage_proc = StageDiffusionProc.__new__(StageDiffusionProc)
    stage_proc._engine = type("_Engine", (), {"executor": executor})()
    stage_proc._active_tasks = None
    stage_proc._fatal_event = None
    try:
        loop_task = asyncio.create_task(
            stage_proc.run_loop(f"tcp://127.0.0.1:{request_port}", f"tcp://127.0.0.1:{response_port}")
        )
        if not failed_before_loop:
            for _ in range(500):
                if executor.callbacks:
                    break
                await asyncio.sleep(0.01)
            assert executor.callbacks, "run_loop did not register an executor failure callback"
            # Executor monitors report failures from their own threads.
            monitor = threading.Thread(target=executor.callbacks[0])
            monitor.start()
            monitor.join()

        with pytest.raises(RuntimeError, match="permanent failure"):
            await asyncio.wait_for(loop_task, timeout=5)
        assert await asyncio.wait_for(response_socket.recv(), timeout=5) == StageDiffusionProc.DIFFUSION_PROC_DEAD
        assert len(executor.callbacks) == 1

        # A late failure after run_loop has exited must not raise.
        closed_loop = asyncio.new_event_loop()
        closed_loop.close()
        stage_proc._watch_executor_failure(closed_loop)
        executor.callbacks[-1]()
    finally:
        request_socket.close(linger=0)
        response_socket.close(linger=0)
        ctx.term()


@pytest.fixture
def proc_control_loop(monkeypatch: pytest.MonkeyPatch):
    incoming: asyncio.Queue[bytes] = asyncio.Queue()
    outgoing: asyncio.Queue[dict | bytes] = asyncio.Queue()
    encoder = stage_diffusion_proc.OmniMsgpackEncoder()
    decoder = stage_diffusion_proc.OmniMsgpackDecoder()
    request_socket = MagicMock()
    response_socket = MagicMock()
    request_socket.recv = lambda: asyncio.ensure_future(incoming.get())

    async def send(payload):
        assert not response_socket.close.called
        await outgoing.put(payload if payload == StageDiffusionProc.DIFFUSION_PROC_DEAD else decoder.decode(payload))

    response_socket.send = AsyncMock(side_effect=send)
    context = MagicMock()
    context.socket.side_effect = [request_socket, response_socket]
    monkeypatch.setattr(stage_diffusion_proc.zmq.asyncio, "Context", lambda: context)
    proc = StageDiffusionProc("test-model", None)
    proc._engine = MagicMock()
    proc._engine.executor.is_dead = False
    proc._engine.update_streaming_playback.return_value = None
    proc._executor = ThreadPoolExecutor(max_workers=1)

    def submit(message):
        incoming.put_nowait(encoder.encode(message))

    yield proc, submit, outgoing, request_socket, response_socket, context
    proc._executor.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_proc_rpc_wait_allows_playback_and_abort_in_order(proc_control_loop):
    proc, submit, outgoing, request_socket, response_socket, context = proc_control_loop
    entered = threading.Event()
    release = threading.Event()
    aborted = asyncio.Event()
    calls = []

    def rpc(method, *_args):
        calls.append(method)
        if method == "submit_interaction":
            entered.set()
            assert release.wait(timeout=5)
        return method

    proc._engine.collective_rpc.side_effect = rpc
    proc._engine.abort.side_effect = lambda _rid: aborted.set()
    task = asyncio.create_task(proc.run_loop("request", "response"))
    try:
        submit({"type": "collective_rpc", "rpc_id": "interaction", "method": "submit_interaction"})
        assert await asyncio.to_thread(entered.wait, 1)
        submit({"type": "collective_rpc", "rpc_id": "second", "method": "list_adapters"})
        submit(
            {
                "type": "collective_rpc",
                "rpc_id": "feedback",
                "method": "update_streaming_playback",
                "args": ["video", 0.5],
            }
        )
        assert await asyncio.wait_for(outgoing.get(), 1) == {
            "type": "rpc_result",
            "rpc_id": "feedback",
            "result": None,
        }
        proc._engine.update_streaming_playback.assert_called_once_with("video", 0.5)
        proc._engine.track_streaming_interaction.return_value = 12.0
        submit(
            {
                "type": "collective_rpc",
                "rpc_id": "reserve",
                "method": "track_streaming_interaction",
                "args": ["video", "key"],
            }
        )
        assert await asyncio.wait_for(outgoing.get(), 1) == {"type": "rpc_result", "rpc_id": "reserve", "result": 12.0}
        proc._engine.track_streaming_interaction.assert_called_once_with("video", "key")
        proc._engine.release_streaming_output.return_value = None
        submit(
            {"type": "collective_rpc", "rpc_id": "release", "method": "release_streaming_output", "args": ["video", 0]}
        )
        assert await asyncio.wait_for(outgoing.get(), 1) == {"type": "rpc_result", "rpc_id": "release", "result": None}
        proc._engine.release_streaming_output.assert_called_once_with("video", 0)
        submit({"type": "abort", "request_ids": ["video"]})
        await asyncio.wait_for(aborted.wait(), 1)
        proc._engine.abort.assert_called_once_with("video")
        assert calls == ["submit_interaction"]

        release.set()
        replies = [await asyncio.wait_for(outgoing.get(), 1) for _ in range(2)]
        assert [reply["rpc_id"] for reply in replies] == ["interaction", "second"]
        assert calls == ["submit_interaction", "list_adapters"]
        submit({"type": "shutdown"})
        await asyncio.wait_for(task, 1)
        request_socket.close.assert_called_once()
        response_socket.close.assert_called_once()
        context.term.assert_called_once()
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_real_executor_rpc_finishes_before_cancellation() -> None:
    """Cancelling the RPC task must not close the executor around its thread."""
    started = threading.Event()
    release = threading.Event()

    def blocking_profile(*_args):
        started.set()
        assert release.wait(timeout=5)

    proc = object.__new__(StageDiffusionProc)
    proc._engine = SimpleNamespace(profile=blocking_profile)
    proc._executor = ThreadPoolExecutor(max_workers=1)
    task = asyncio.create_task(proc._handle_collective_rpc("profile", None, (True, None), {}))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done(), "cancellation must wait for the executor thread"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        proc._executor.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_proc_shutdown_cancels_waiting_rpc_before_closing_sockets(proc_control_loop, monkeypatch):
    proc, submit, outgoing, request_socket, response_socket, _context = proc_control_loop
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def rpc(*_args):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    def close():
        assert cancelled.is_set()

    monkeypatch.setattr(proc, "_handle_collective_rpc", rpc)
    request_socket.close.side_effect = close
    response_socket.close.side_effect = close
    task = asyncio.create_task(proc.run_loop("request", "response"))
    try:
        submit({"type": "collective_rpc", "rpc_id": "interaction", "method": "submit_interaction"})
        await asyncio.wait_for(entered.wait(), 1)
        submit({"type": "shutdown"})
        await asyncio.wait_for(task, 1)
        assert cancelled.is_set()
        assert outgoing.empty()
        assert proc._active_tasks is None
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_proc_full_rpc_queue_rejects_without_blocking_abort(proc_control_loop, monkeypatch):
    proc, submit, outgoing, _request_socket, _response_socket, _context = proc_control_loop
    entered = asyncio.Event()
    aborted = asyncio.Event()
    calls = []

    async def rpc(method, *_args):
        calls.append(method)
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(proc, "_handle_collective_rpc", rpc)
    proc._engine.abort.side_effect = lambda _rid: aborted.set()
    task = asyncio.create_task(proc.run_loop("request", "response"))
    try:
        submit({"type": "collective_rpc", "rpc_id": "interaction", "method": "submit_interaction"})
        await asyncio.wait_for(entered.wait(), 1)
        for index in range(65):
            submit({"type": "collective_rpc", "rpc_id": str(index), "method": "list_adapters"})
        assert await asyncio.wait_for(outgoing.get(), 1) == {
            "type": "error",
            "rpc_id": "64",
            "error": "Too many pending collective RPCs",
        }
        submit({"type": "abort", "request_ids": ["video"]})
        await asyncio.wait_for(aborted.wait(), 1)
        submit({"type": "shutdown"})
        await asyncio.wait_for(task, 1)
        assert calls == ["submit_interaction"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_proc_rpc_engine_death_wakes_recv_without_new_messages(proc_control_loop):
    proc, submit, outgoing, request_socket, response_socket, context = proc_control_loop
    entered = threading.Event()
    release = threading.Event()

    def collective_rpc(*_args):
        # A startup failure bypasses RPC dispatch; simulate death after entry.
        entered.set()
        assert release.wait(timeout=5)
        raise RuntimeError("DiffusionExecutor is closed")

    proc._engine.collective_rpc.side_effect = collective_rpc
    task = asyncio.create_task(proc.run_loop("request", "response"))
    try:
        submit({"type": "collective_rpc", "rpc_id": "interaction", "method": "submit_interaction"})
        assert await asyncio.to_thread(entered.wait, 1)
        proc._engine.executor.is_dead = True
        release.set()
        with pytest.raises(RuntimeError, match="executor reported permanent failure"):
            await asyncio.wait_for(task, 1)
        assert outgoing.get_nowait() == {
            "type": "error",
            "rpc_id": "interaction",
            "error": "DiffusionExecutor is closed",
        }
        assert outgoing.get_nowait() == StageDiffusionProc.DIFFUSION_PROC_DEAD
        request_socket.close.assert_called_once()
        response_socket.close.assert_called_once()
        context.term.assert_called_once()
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_proc_loop_failure_notifies_client_before_draining_blocked_rpc(proc_control_loop):
    proc, submit, outgoing, request_socket, response_socket, context = proc_control_loop
    entered = threading.Event()
    release = threading.Event()

    def collective_rpc(*_args):
        entered.set()
        assert release.wait(timeout=5)

    proc._engine.collective_rpc.side_effect = collective_rpc
    task = asyncio.create_task(proc.run_loop("request", "response"))
    try:
        submit({"type": "collective_rpc", "rpc_id": "interaction", "method": "submit_interaction"})
        assert await asyncio.to_thread(entered.wait, 1)
        # A malformed request fails the recv loop while the RPC thread is blocked.
        submit({"type": "add_request"})
        assert await asyncio.wait_for(outgoing.get(), 1) == StageDiffusionProc.DIFFUSION_PROC_DEAD
        assert not task.done(), "teardown must still wait for the executor thread"
        response_socket.close.assert_not_called()

        release.set()
        with pytest.raises(KeyError, match="request_id"):
            await asyncio.wait_for(task, 1)
        assert outgoing.empty(), "the death sentinel must be sent only once"
        request_socket.close.assert_called_once()
        response_socket.close.assert_called_once()
        context.term.assert_called_once()
        assert proc._active_tasks is None
        assert proc._fatal_event is None
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
