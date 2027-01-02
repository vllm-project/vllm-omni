# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

import vllm_omni.diffusion.worker.diffusion_worker as diffusion_worker_module
from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _DelayedMultipartSocket:
    def __init__(
        self,
        socket,
        send_started: threading.Event,
        release_send: threading.Event,
    ):
        self._socket = socket
        self._send_started = send_started
        self._release_send = release_send
        self._delay_next_send = True

    def __getattr__(self, name):
        return getattr(self._socket, name)

    def send_multipart(self, *args, **kwargs):
        if self._delay_next_send:
            self._delay_next_send = False
            self._send_started.set()
            if not self._release_send.wait(timeout=2):
                raise TimeoutError("Timed out waiting to release delayed overflow payload")
        return self._socket.send_multipart(*args, **kwargs)


class _ObservedPollSocket:
    def __init__(self, socket, poll_started: threading.Event):
        self._socket = socket
        self._poll_started = poll_started

    def __getattr__(self, name):
        return getattr(self._socket, name)

    def poll(self, *args, **kwargs):
        self._poll_started.set()
        return self._socket.poll(*args, **kwargs)


class _RecordingWorker:
    def __init__(self):
        self.calls: list[str] = []

    def execute_method(self, method, *args, **kwargs):
        assert method == "record"
        self.calls.append(args[0])


def test_recv_message_waits_indefinitely():
    worker_proc = WorkerProc.__new__(WorkerProc)
    worker_proc.mq = Mock()
    worker_proc.mq.dequeue.return_value = {"type": "rpc"}

    result = worker_proc.recv_message()

    assert result == {"type": "rpc"}
    worker_proc.mq.dequeue.assert_called_once_with(indefinite=True)


def test_busy_loop_releases_failed_rpc_traceback_and_device_cache(monkeypatch):
    original = RuntimeError("model execution failed")
    worker_proc = WorkerProc.__new__(WorkerProc)
    worker_proc.gpu_id = 0
    worker_proc.od_config = SimpleNamespace(step_execution=False)
    worker_proc._wait_chunk_outputs = Mock(return_value=True)
    worker_proc.mq = Mock()
    worker_proc.mq.dequeue.side_effect = [
        {
            "type": "rpc",
            "method": "execute_model",
            "args": (),
            "kwargs": {},
            "output_rank": 0,
            "exec_all_ranks": False,
            "collect_rank_status": False,
        },
        {"type": "shutdown"},
    ]
    worker_proc.worker = Mock()
    worker_proc.worker.execute_method.side_effect = original
    worker_proc.result_mq = object()
    worker_proc._return_result = Mock()
    worker_proc.wake_event = None
    worker_proc._running = True

    gc_collect = Mock()
    mock_platform = Mock()
    monkeypatch.setattr(diffusion_worker_module.gc, "collect", gc_collect)
    monkeypatch.setattr(diffusion_worker_module, "current_omni_platform", mock_platform)

    worker_proc._worker_busy_loop()

    worker_proc._return_result.assert_called_once_with(
        {
            "status": "error",
            "error": "model execution failed",
            "error_status_code": None,
            "error_type": None,
            "wave_id": None,
        }
    )
    assert original.__traceback__ is None
    gc_collect.assert_called_once_with()
    mock_platform.empty_cache.assert_called_once_with()


@pytest.mark.parametrize("dp_multi_reply", [False, True], ids=["single-reply", "dp-multi-reply"])
def test_busy_loop_sync_error_reply_keeps_client_error_metadata(monkeypatch, dp_multi_reply):
    import vllm.distributed.parallel_state as vllm_parallel_state

    import vllm_omni.diffusion.distributed.parallel_state as omni_parallel_state

    worker_proc = WorkerProc.__new__(WorkerProc)
    worker_proc.gpu_id = 0
    worker_proc.od_config = SimpleNamespace(step_execution=False)
    worker_proc._wait_chunk_outputs = Mock(return_value=True)
    worker_proc.mq = Mock()
    worker_proc.mq.dequeue.side_effect = [
        {
            "type": "rpc",
            "method": "execute_model",
            "args": (),
            "kwargs": {},
            "output_rank": None if dp_multi_reply else 0,
            "exec_all_ranks": True,
            "wave_id": 3,
        },
        {"type": "shutdown"},
    ]
    worker_proc.worker = Mock()
    worker_proc.worker.execute_method.side_effect = OmniClientError("bad overlap", status_code=422, error_type="X")
    worker_proc.result_mq = object()
    worker_proc._return_result = Mock()
    worker_proc.wake_event = None
    worker_proc._running = True
    monkeypatch.setattr(diffusion_worker_module, "current_omni_platform", Mock())
    monkeypatch.setattr(vllm_parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    for name in ("get_sequence_parallel_rank", "get_classifier_free_guidance_rank", "get_pipeline_parallel_rank"):
        monkeypatch.setattr(omni_parallel_state, name, lambda: 0)
    monkeypatch.setattr(omni_parallel_state, "get_data_parallel_rank", lambda: 1)

    worker_proc._worker_busy_loop()

    reply = worker_proc._return_result.call_args.args[0]
    assert reply["status"] == "error"
    assert reply["error"] == "bad overlap"
    assert reply["error_status_code"] == 422
    assert reply["error_type"] == "X"
    assert reply["wave_id"] == 3
    if dp_multi_reply:
        assert reply["dp_rank"] == 1


@pytest.mark.parametrize("client_error", [True, False], ids=["client-error-warns", "server-error-logs-traceback"])
def test_busy_loop_logs_client_rpc_errors_without_traceback(monkeypatch, client_error):
    exc = OmniClientError("bad overlap") if client_error else RuntimeError("cuda failed")
    worker_proc = WorkerProc.__new__(WorkerProc)
    worker_proc.gpu_id = 0
    worker_proc.od_config = SimpleNamespace(step_execution=False)
    worker_proc._wait_chunk_outputs = Mock(return_value=True)
    worker_proc.mq = Mock()
    worker_proc.mq.dequeue.side_effect = [
        {"type": "rpc", "method": "execute_model", "args": (), "kwargs": {}, "rpc_id": "7"},
        {"type": "shutdown"},
    ]
    worker_proc.worker = Mock()
    worker_proc.worker.execute_method.side_effect = exc
    worker_proc.result_mq = object()
    worker_proc._enqueue_result = Mock()
    worker_proc.wake_event = None
    worker_proc._running = True
    logger = Mock()
    monkeypatch.setattr(diffusion_worker_module, "logger", logger)
    monkeypatch.setattr(diffusion_worker_module, "current_omni_platform", Mock())

    worker_proc._worker_busy_loop()

    if client_error:
        logger.warning.assert_called_once()
        logger.error.assert_not_called()
    else:
        assert logger.error.call_args_list
        assert all(call.kwargs.get("exc_info") is True for call in logger.error.call_args_list)
    reply = worker_proc._enqueue_result.call_args.args[0]
    assert reply.rpc_id == "7"
    assert reply.error_status_code == (400 if client_error else None)


@pytest.mark.parametrize("client_error", [True, False], ids=["client-error-warns", "server-error-logs-traceback"])
def test_rank_status_rpc_logs_client_errors_without_traceback(monkeypatch, client_error):
    exc = OmniClientError("bad lora") if client_error else RuntimeError("cuda failed")
    worker_proc = WorkerProc.__new__(WorkerProc)
    worker_proc.gpu_id = 0
    worker_proc.result_mq = object()
    worker_proc.worker = Mock(rank_vote_methods=())
    worker_proc.worker.execute_method.side_effect = exc
    worker_proc._gather_rpc_rank_statuses = Mock(side_effect=lambda status: [status])
    logger = Mock()
    monkeypatch.setattr(diffusion_worker_module, "logger", logger)
    monkeypatch.setattr(diffusion_worker_module, "current_omni_platform", Mock())

    envelope, should_reply = worker_proc._execute_rpc(
        {
            "method": "add_lora",
            "output_rank": 0,
            "exec_all_ranks": True,
            "collect_rank_status": True,
        }
    )

    assert should_reply
    (status,) = envelope["rank_statuses"]
    assert status["ok"] is False
    assert status["error_type"] == type(exc).__name__
    if client_error:
        logger.warning.assert_called_once()
        logger.error.assert_not_called()
        assert status["traceback"] is None
    else:
        logger.warning.assert_not_called()
        logger.error.assert_called_once()
        assert logger.error.call_args.kwargs["exc_info"] is True
        assert "cuda failed" in status["traceback"]


def test_busy_loop_preserves_order_when_overflow_payload_is_delayed(monkeypatch):
    """A consumed overflow marker must not be abandoned on a socket timeout."""
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        local_reader_ranks=[0],
        max_chunk_bytes=1024,
        max_chunks=4,
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    writer.wait_until_ready()
    reader.wait_until_ready()

    overflow_send_started = threading.Event()
    release_overflow_send = threading.Event()
    overflow_poll_started = threading.Event()
    writer.local_socket = _DelayedMultipartSocket(
        writer.local_socket,
        overflow_send_started,
        release_overflow_send,
    )
    reader.local_socket = _ObservedPollSocket(reader.local_socket, overflow_poll_started)

    recording_worker = _RecordingWorker()
    worker_proc = WorkerProc.__new__(WorkerProc)
    worker_proc.gpu_id = 0
    worker_proc.od_config = SimpleNamespace(step_execution=False)
    worker_proc._wait_chunk_outputs = Mock(return_value=True)
    worker_proc.mq = reader
    worker_proc.worker = recording_worker
    worker_proc.result_mq = None
    worker_proc.wake_event = None
    worker_proc._running = True

    # Make the pre-fix implementation fail quickly: it read this module-level
    # value directly from _worker_busy_loop. The fixed implementation ignores it
    # and delegates to recv_message(), which waits indefinitely.
    monkeypatch.setattr(
        diffusion_worker_module,
        "_BROADCAST_DEQUEUE_TIMEOUT_S",
        0.02,
        raising=False,
    )

    overflow_message = {
        "type": "rpc",
        "method": "record",
        "args": ("overflow-1",),
        "padding": b"x" * 2048,
    }
    inline_message = {
        "type": "rpc",
        "method": "record",
        "args": ("inline-2",),
    }
    shutdown_message = {"type": "shutdown"}
    thread_errors: list[BaseException] = []

    def send_messages():
        try:
            writer.enqueue(overflow_message)
            writer.enqueue(inline_message)
            writer.enqueue(shutdown_message)
        except BaseException as exc:
            thread_errors.append(exc)

    def run_busy_loop():
        try:
            worker_proc._worker_busy_loop()
        except BaseException as exc:
            thread_errors.append(exc)

    writer_thread = threading.Thread(target=send_messages, daemon=True)
    worker_thread = threading.Thread(target=run_busy_loop, daemon=True)

    try:
        writer_thread.start()
        worker_thread.start()

        assert overflow_send_started.wait(timeout=2)
        assert overflow_poll_started.wait(timeout=2)

        # Keep the multipart unavailable beyond the pre-fix 20 ms timeout.
        time.sleep(0.1)
        release_overflow_send.set()

        writer_thread.join(timeout=2)
        worker_thread.join(timeout=2)

        assert not writer_thread.is_alive()
        assert not worker_thread.is_alive()
        assert thread_errors == []
        assert recording_worker.calls == ["overflow-1", "inline-2"]
    finally:
        release_overflow_send.set()
        worker_proc._running = False
        reader.shutdown()
        writer.shutdown()
        writer_thread.join(timeout=1)
        worker_thread.join(timeout=1)
