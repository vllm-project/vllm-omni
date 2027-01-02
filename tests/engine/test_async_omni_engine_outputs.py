# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for AsyncOmniEngine.try_get_output.

Focuses on the critical behavior: when the orchestrator thread dies,
subsequent attempts to collect output raise RuntimeError.
"""

import asyncio
import concurrent.futures
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import janus
import pytest
from pytest_mock import MockerFixture

from vllm_omni.engine.async_engine_utils import OutputQueueSink, weak_shutdown_async_omni_engine
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.messages import (
    CollectiveRPCResultMessage,
    ErrorMessage,
    OutputMessage,
)
from vllm_omni.engine.rpc_result_router import CorrelatedRpcClient
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_engine(output_queue, mocker: MockerFixture, *, thread_alive: bool = True) -> AsyncOmniEngine:
    """Create an AsyncOmniEngine bypassing __init__."""
    engine = object.__new__(AsyncOmniEngine)
    engine.output_queue = output_queue
    engine.orchestrator_thread = mocker.MagicMock(
        is_alive=mocker.MagicMock(return_value=thread_alive),
    )
    return engine


def _make_real_engine(output_queue: janus.Queue) -> AsyncOmniEngine:
    """Engine over a real janus queue and sink, with a live orchestrator thread."""
    engine = object.__new__(AsyncOmniEngine)
    engine.output_queue = output_queue
    engine._output_sink = OutputQueueSink(output_queue.sync_q)
    engine.orchestrator_thread = SimpleNamespace(is_alive=lambda: True)
    return engine


def test_weak_shutdown_closes_rpc_router_before_joining_orchestrator(mocker: MockerFixture):
    request_queue = mocker.MagicMock()
    output_queue = mocker.MagicMock()
    rpc_output_queue = mocker.MagicMock()
    router = mocker.MagicMock()
    orchestrator_thread = mocker.MagicMock()
    orchestrator_thread.is_alive.return_value = True

    def assert_router_closed_before_join(*args, **kwargs):
        router.close.assert_called_once_with()

    orchestrator_thread.join.side_effect = assert_router_closed_before_join

    weak_shutdown_async_omni_engine(
        orchestrator_thread,
        request_queue,
        output_queue,
        rpc_output_queue,
        router,
    )

    request_queue.sync_q.put.assert_called_once()
    assert request_queue.sync_q.put.call_args.kwargs["timeout"] > 0
    orchestrator_thread.join.assert_called_once()
    assert orchestrator_thread.join.call_args.kwargs["timeout"] > 0


def test_try_get_output_raises_after_orchestrator_dies(mocker: MockerFixture):
    """Draining remaining results then hitting an empty queue with a dead
    orchestrator must raise RuntimeError so callers know the pipeline is gone."""
    mock_queue = mocker.MagicMock()
    # First call succeeds; second call finds the queue empty.
    mock_queue.sync_q.get.side_effect = [
        OutputMessage(
            request_id="r1",
            stage_id=0,
            engine_outputs=OmniRequestOutput(request_id="r1"),
            finished=False,
        ),
        queue.Empty,
    ]

    engine = _make_engine(mock_queue, mocker, thread_alive=True)

    # Collect the one buffered result.
    assert engine.try_get_output().request_id == "r1"

    # Orchestrator thread crashes between polls.
    engine.orchestrator_thread.is_alive.return_value = False

    with pytest.raises(RuntimeError, match="Orchestrator died unexpectedly"):
        engine.try_get_output()


def test_try_get_output_raises_on_queue_shutdown():
    """A shut-down output queue surfaces as the orchestrator-dead RuntimeError,
    not the raw janus exception, even while ``is_alive()`` still says True."""
    real_queue = janus.Queue()
    engine = _make_real_engine(real_queue)
    try:
        engine._output_sink.shutdown()
        with pytest.raises(RuntimeError, match="Orchestrator died unexpectedly"):
            engine.try_get_output(timeout=0.1)
    finally:
        real_queue.close()


def test_try_get_output_blocked_reader_wakes_on_queue_shutdown():
    """A reader already blocked in ``try_get_output`` when the sink shuts down
    raises the orchestrator-dead error right away instead of waiting out its
    timeout."""
    real_queue = janus.Queue()
    engine = _make_real_engine(real_queue)
    caught: list[BaseException] = []

    def _read() -> None:
        try:
            engine.try_get_output(timeout=30.0)
        except BaseException as exc:
            caught.append(exc)

    reader = threading.Thread(target=_read, daemon=True)
    try:
        reader.start()
        time.sleep(0.2)  # let the reader block in sync_q.get()
        started = time.perf_counter()
        engine._output_sink.shutdown()
        reader.join(timeout=5)
        assert not reader.is_alive()
        assert time.perf_counter() - started < 1.0
        assert len(caught) == 1
        assert isinstance(caught[0], RuntimeError)
        assert "Orchestrator died unexpectedly" in str(caught[0])
    finally:
        real_queue.close()


# --------------- bootstrap: death signaling on ANY thread exit ---------------


def _bootstrap_engine(exc: BaseException, mocker: MockerFixture) -> AsyncOmniEngine:
    """Engine whose stage init raises ``exc``, wired to real queues, so
    ``_bootstrap_orchestrator``'s except/finally death signaling actually runs."""
    engine = object.__new__(AsyncOmniEngine)
    engine.output_queue = janus.Queue()
    engine._output_sink = OutputQueueSink(engine.output_queue.sync_q)
    engine.rpc_output_queue = janus.Queue()
    engine.tracer_provider = None
    engine._initialize_stages = mocker.MagicMock(side_effect=exc)
    return engine


@pytest.mark.parametrize("exc", [SystemExit("boom"), asyncio.CancelledError()])
def test_bootstrap_shuts_output_queue_when_thread_exits_via_base_exception(exc, mocker: MockerFixture):
    """A BaseException (SystemExit / CancelledError) skips ``except Exception``,
    so ``finally`` must still shut the output sink down; otherwise a waiting
    reader only learns of the exit from its liveness timeout. No fatal
    message is enqueued."""
    engine = _bootstrap_engine(exc, mocker)
    startup_future: concurrent.futures.Future = concurrent.futures.Future()
    try:
        with pytest.raises(type(exc)):
            engine._bootstrap_orchestrator(0, startup_future)

        with pytest.raises(RuntimeError, match="Orchestrator died unexpectedly"):
            engine.try_get_output(timeout=0.1)
        # The RPC queue is not shut down (its router thread keeps polling with
        # a timeout and is closed by ``shutdown()``); nothing was enqueued on it.
        with pytest.raises(queue.Empty):
            engine.rpc_output_queue.sync_q.get_nowait()
    finally:
        engine.output_queue.close()
        engine.rpc_output_queue.close()


def test_bootstrap_enqueues_fatal_then_shuts_down_on_exception(mocker: MockerFixture):
    """A regular Exception surfaces the real error as a fatal message on both
    queues (drained first), then the output sink is shut down."""
    engine = _bootstrap_engine(RuntimeError("stage boom"), mocker)
    startup_future: concurrent.futures.Future = concurrent.futures.Future()
    try:
        with pytest.raises(RuntimeError, match="stage boom"):
            engine._bootstrap_orchestrator(0, startup_future)

        msg = engine.try_get_output(timeout=0.1)
        assert isinstance(msg, ErrorMessage) and msg.fatal
        assert "stage boom" in msg.error
        with pytest.raises(RuntimeError, match="Orchestrator died unexpectedly"):
            engine.try_get_output(timeout=0.1)
        rpc_msg = engine.rpc_output_queue.sync_q.get_nowait()
        assert isinstance(rpc_msg, ErrorMessage) and rpc_msg.fatal
        assert "stage boom" in rpc_msg.error
    finally:
        engine.output_queue.close()
        engine.rpc_output_queue.close()


def test_fatal_error_message_surfaces_through_try_get_output(mocker: MockerFixture):
    """When the orchestrator thread crashes, it enqueues a fatal error message.

    ``try_get_output`` must return this message so the caller
    (``OmniBase._handle_output_message``) can detect the fatal flag.
    """
    fatal_msg = ErrorMessage(error="Orchestrator thread crashed", fatal=True)

    mock_queue = mocker.MagicMock()
    mock_queue.sync_q.get.return_value = fatal_msg

    engine = _make_engine(mock_queue, mocker, thread_alive=False)

    msg = engine.try_get_output()
    assert msg is not None
    assert msg.type == "error"
    assert msg.fatal is True
    assert "crashed" in msg.error


def test_output_remains_on_shared_output_path(mocker: MockerFixture):
    raw_queue: queue.Queue[Any] = queue.Queue()
    raw_queue.put_nowait(
        OutputMessage(
            request_id="shared-path-request",
            stage_id=0,
            engine_outputs=OmniRequestOutput(request_id="shared-path-request"),
            finished=False,
        )
    )
    engine = _make_engine(SimpleNamespace(sync_q=raw_queue), mocker)

    output = engine.try_get_output(timeout=0.01)

    assert output.request_id == "shared-path-request"


def test_collective_rpc_preserves_request_queue_backpressure(mocker: MockerFixture):
    class SignallingQueue(queue.Queue):
        def __init__(self) -> None:
            super().__init__(maxsize=1)
            self.put_attempted = threading.Event()

        def put(self, item, block=True, timeout=None):
            self.put_attempted.set()
            return super().put(item, block=block, timeout=timeout)

    request_q = SignallingQueue()
    request_q.put("queue-is-full")
    request_q.put_attempted.clear()
    rpc_q: queue.Queue[Any] = queue.Queue()
    engine = object.__new__(AsyncOmniEngine)
    engine.request_queue = SimpleNamespace(sync_q=request_q)
    engine.rpc_output_queue = SimpleNamespace(sync_q=rpc_q)
    engine._correlated_rpc_client = CorrelatedRpcClient(request_q, rpc_q)
    mocker.patch("vllm_omni.engine.omni_engine_base.uuid.uuid4", return_value=SimpleNamespace(hex="blocked-rpc"))

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(engine.collective_rpc, "health", timeout=1)
        assert request_q.put_attempted.wait(timeout=1)
        assert not pending.done()

        assert request_q.get(timeout=1) == "queue-is-full"
        assert request_q.get(timeout=1).rpc_id == "blocked-rpc"
        rpc_q.put(
            CollectiveRPCResultMessage(
                rpc_id="blocked-rpc",
                method="health",
                stage_ids=[0],
                results=["healthy"],
            )
        )
        assert pending.result(timeout=1) == ["healthy"]

    engine._correlated_rpc_client.close()


def test_shutdown_does_not_race_runtime_cleanup_with_live_orchestrator(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = False
    engine._weak_finalizer = None
    engine.request_queue = mocker.MagicMock()
    engine.request_queue.sync_q.put.side_effect = queue.Full
    engine.output_queue = mocker.MagicMock()
    engine.rpc_output_queue = mocker.MagicMock()
    engine._correlated_rpc_client = mocker.MagicMock()
    engine.orchestrator_thread = mocker.MagicMock()
    engine.orchestrator_thread.is_alive.return_value = True
    engine._runtime = mocker.MagicMock()

    engine.shutdown()

    engine.request_queue.sync_q.put.assert_called_once()
    assert engine.request_queue.sync_q.put.call_args.kwargs["timeout"] > 0
    assert engine.orchestrator_thread.join.call_args_list[0].kwargs["timeout"] > 0
    engine._correlated_rpc_client.close.assert_called_once_with()
    engine.request_queue.close.assert_called_once_with()
    engine.output_queue.close.assert_called_once_with()
    engine.rpc_output_queue.close.assert_called_once_with()
    engine._runtime.shutdown.assert_not_called()


def test_shutdown_releases_runtime_after_orchestrator_stops(mocker: MockerFixture):
    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = False
    engine._weak_finalizer = None
    engine.request_queue = mocker.MagicMock()
    engine.output_queue = mocker.MagicMock()
    engine.rpc_output_queue = mocker.MagicMock()
    engine._correlated_rpc_client = mocker.MagicMock()
    engine.orchestrator_thread = mocker.MagicMock()
    engine.orchestrator_thread.is_alive.side_effect = [True, False]
    engine._runtime = mocker.MagicMock()

    engine.shutdown()

    engine.orchestrator_thread.join.assert_called_once()
    engine._runtime.shutdown.assert_called_once_with()


def test_shutdown_defers_runtime_release_until_live_orchestrator_stops(mocker: MockerFixture):
    orchestrator_stopped = threading.Event()
    runtime_released = threading.Event()

    class ControllableOrchestratorThread:
        def __init__(self) -> None:
            self.join_timeouts: list[float | None] = []

        def is_alive(self) -> bool:
            return not orchestrator_stopped.is_set()

        def join(self, timeout: float | None = None) -> None:
            self.join_timeouts.append(timeout)
            if timeout is None:
                orchestrator_stopped.wait()

    engine = object.__new__(AsyncOmniEngine)
    engine._shutdown_called = False
    engine._weak_finalizer = None
    engine.request_queue = mocker.MagicMock()
    engine.output_queue = mocker.MagicMock()
    engine.rpc_output_queue = mocker.MagicMock()
    engine._correlated_rpc_client = mocker.MagicMock()
    engine.orchestrator_thread = ControllableOrchestratorThread()
    engine._runtime = mocker.MagicMock()
    engine._runtime.shutdown.side_effect = runtime_released.set

    try:
        engine.shutdown()

        engine._runtime.shutdown.assert_not_called()
        orchestrator_stopped.set()
        assert runtime_released.wait(timeout=1)
        engine._runtime.shutdown.assert_called_once_with()
        assert engine.orchestrator_thread.join_timeouts[0] is not None
        assert engine.orchestrator_thread.join_timeouts[-1] is None
    finally:
        orchestrator_stopped.set()


def test_weak_shutdown_is_bounded_when_request_queue_is_full(mocker: MockerFixture):
    request_queue = mocker.MagicMock()
    request_queue.sync_q.put.side_effect = queue.Full
    output_queue = mocker.MagicMock()
    rpc_output_queue = mocker.MagicMock()
    router = mocker.MagicMock()
    orchestrator_thread = mocker.MagicMock()
    orchestrator_thread.is_alive.return_value = True

    weak_shutdown_async_omni_engine(
        orchestrator_thread,
        request_queue,
        output_queue,
        rpc_output_queue,
        router,
    )

    request_queue.sync_q.put.assert_called_once()
    assert request_queue.sync_q.put.call_args.kwargs["timeout"] > 0
    orchestrator_thread.join.assert_called_once()
    assert orchestrator_thread.join.call_args.kwargs["timeout"] > 0
    request_queue.close.assert_called_once_with()
    output_queue.close.assert_called_once_with()
    rpc_output_queue.close.assert_called_once_with()
