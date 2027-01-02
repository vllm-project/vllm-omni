# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import queue
import threading
import time
from types import SimpleNamespace

import pytest
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

from vllm_omni.diffusion.data import DiffusionParallelConfig, RpcReply
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("step_execution", "pp_size", "n_local_reader", "expected_busy_loop_s"),
    [
        pytest.param(True, 2, 1, 0.0, id="step-pp"),
        pytest.param(True, 1, 1, 1.0, id="step-pp1"),
        pytest.param(False, 2, 1, 1.0, id="request-mode"),
        pytest.param(True, 2, 0, None, id="remote-result-reader"),
    ],
)
def test_result_queue_busy_loop(step_execution, pp_size, n_local_reader, expected_busy_loop_s):
    writer = MessageQueue(
        n_reader=1, n_local_reader=n_local_reader, max_chunk_bytes=1024, max_chunks=2, connect_ip="127.0.0.1"
    )
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        step_execution=step_execution, parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size)
    )
    reader = executor._init_result_queue(writer.export_handle())
    condition = reader._spin_condition
    assert (condition.busy_loop_s if condition is not None else None) == expected_busy_loop_s


class _Queue:
    def __init__(self):
        self.queue: queue.Queue[object] = queue.Queue()

    def dequeue(self, timeout):
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError from exc

    def export_handle(self):
        return None


def _init_step_pp_executor(
    monkeypatch,
    *,
    num_gpus: int,
    parallel_config,
    handles,
    enqueue=lambda *args, **kwargs: None,
    init_result_queue=None,
) -> MultiprocDiffusionExecutor:
    broadcast = SimpleNamespace(export_handle=lambda: None, enqueue=enqueue)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_broadcast_queue", lambda *_: broadcast)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_launch_workers", lambda *_: ([], handles))
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_start_worker_monitor", lambda _: None)
    if init_result_queue is not None:
        monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_result_queue", init_result_queue)
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(num_gpus=num_gpus, step_execution=True, parallel_config=parallel_config)
    executor._init_executor()
    return executor


@pytest.mark.parametrize("worker_error", [None, ""])
def test_step_pp_receives_both_roles_then_control_reply(monkeypatch, worker_error):
    writers = [MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=4096, max_chunks=4) for _ in range(4)]
    expected = BatchRunnerOutput.from_list([])
    roles = {}

    def enqueue(message, **kwargs):
        if isinstance(message, dict) and "reply_roles" in message:
            roles.update(message["reply_roles"])
            writers[0].enqueue(RpcReply(rpc_id=roles["entry"], result=None))
        elif isinstance(message, dict) and message.get("method") == "synchronize_device":
            from vllm_omni.diffusion.ipc import DIFFUSION_RPC_RESULT_ENVELOPE

            writers[0].enqueue(
                {
                    "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                    "method": "synchronize_device",
                    "result": True,
                    "wave_id": message["wave_id"],
                    "rank_statuses": [{"rank": r, "ok": True, "bool_result": True} for r in range(4)],
                }
            )

    executor = _init_step_pp_executor(
        monkeypatch,
        num_gpus=4,
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=2),
        handles=[writer.export_handle() for writer in writers],
        enqueue=enqueue,
    )
    pump_threads = executor._result_pump_threads
    try:
        futures = executor.submit_step(SimpleNamespace(scheduled_request_ids=["q0"]))
        assert set(roles) == {"entry", "result"}
        assert futures.pp0_done.result(timeout=2) is None
        assert not futures.step_done.done()
        writers[2].enqueue(
            RpcReply(
                roles["result"],
                result=expected if worker_error is None else None,
                error=worker_error,
            )
        )
        if worker_error is None:
            assert futures.step_done.result(timeout=2) == expected
        else:
            with pytest.raises(RuntimeError):
                futures.step_done.result(timeout=2)
        assert executor.collective_rpc("synchronize_device", timeout=2) == [True]
    finally:
        executor.shutdown()
    assert all(not thread.is_alive() for thread in pump_threads)


def test_result_queue_cleanup_tolerates_closed_process():
    from multiprocessing import Process
    from multiprocessing.shared_memory import SharedMemory

    process = Process()
    process.close()
    segment = SharedMemory(create=True, size=1)
    try:
        result_mq = SimpleNamespace(buffer=SimpleNamespace(shared_memory=segment))
        MultiprocDiffusionExecutor._cleanup_result_mq_shm([process], [result_mq])
    finally:
        segment.close()
        segment.unlink()


def test_step_pp_shutdown_fails_pending_futures(monkeypatch):
    queues = [_Queue(), _Queue()]
    executor = _init_step_pp_executor(
        monkeypatch,
        num_gpus=2,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=2),
        handles=[0, 1],
        init_result_queue=lambda _, index: queues[index],
    )
    try:
        pending = executor.submit_step(SimpleNamespace(scheduled_request_ids=["q1"]))
        executor.shutdown()
        with pytest.raises(RuntimeError, match="Executor shut down"):
            pending.step_done.result(timeout=2)
        with pytest.raises(RuntimeError, match="Executor shut down"):
            pending.pp0_done.result(timeout=2)
    finally:
        if not executor._closed:
            executor.shutdown()


def test_late_unknown_rpc_error_reply_notifies_failure_callbacks_once(monkeypatch):
    queues = [_Queue(), _Queue()]
    executor = _init_step_pp_executor(
        monkeypatch,
        num_gpus=2,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=2),
        handles=[0, 1],
        init_result_queue=lambda _, index: queues[index],
    )
    notified = threading.Event()
    calls: list[int] = []

    def _on_failure() -> None:
        calls.append(1)
        notified.set()

    executor.register_failure_callback(_on_failure)
    try:
        queues[0].queue.put(RpcReply(rpc_id="stale-entry", error="worker boom"))
        queues[1].queue.put(RpcReply(rpc_id="stale-result", error="worker boom"))
        assert notified.wait(timeout=2.0)
        assert executor._is_failed is True
        executor.shutdown()
        assert calls == [1]
    finally:
        if not executor._closed:
            executor.shutdown()


def test_execute_step_waits_for_last_stage_reply_in_step_pp(monkeypatch):
    writers = [MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=4096, max_chunks=4) for _ in range(2)]
    expected = BatchRunnerOutput.from_list([])
    roles: dict[str, str] = {}
    pp0_replied = threading.Event()

    def enqueue(message, **kwargs):
        if isinstance(message, dict) and "reply_roles" in message:
            roles.update(message["reply_roles"])
            writers[0].enqueue(RpcReply(rpc_id=roles["entry"], result=None))
            pp0_replied.set()

    executor = _init_step_pp_executor(
        monkeypatch,
        num_gpus=2,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=2),
        handles=[writer.export_handle() for writer in writers],
        enqueue=enqueue,
    )
    result_box: list[object] = []
    error_box: list[BaseException] = []

    def run_execute_step():
        try:
            result_box.append(executor.execute_step(SimpleNamespace(scheduled_request_ids=["warmup"])))
        except BaseException as exc:  # noqa: BLE001
            error_box.append(exc)

    try:
        worker = threading.Thread(target=run_execute_step, daemon=True)
        worker.start()
        assert pp0_replied.wait(2)
        worker.join(timeout=0.05)
        assert worker.is_alive()

        writers[1].enqueue(RpcReply(rpc_id=roles["result"], result=expected))
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert not error_box
        assert result_box == [expected]

        roles.clear()
        pp0_replied.clear()
        error_worker = threading.Thread(target=run_execute_step, daemon=True)
        error_worker.start()
        assert pp0_replied.wait(2)
        writers[1].enqueue(RpcReply(rpc_id=roles["result"], error="last stage decode OOM"))
        error_worker.join(timeout=2)
        assert not error_worker.is_alive()
        assert len(error_box) == 1 and "last stage decode OOM" in str(error_box[0])
    finally:
        executor.shutdown()


def test_execute_step_pp1_uses_sync_collective_rpc(monkeypatch):
    expected = BatchRunnerOutput.from_list([])
    rpc_calls: list[tuple[str, dict]] = []

    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._closed = False
    executor._result_mq = object()
    executor._broadcast_mq = object()
    executor.od_config = SimpleNamespace(
        step_execution=True,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=1),
    )

    def fake_collective_rpc(method, **kwargs):
        rpc_calls.append((method, kwargs))
        return expected

    monkeypatch.setattr(executor, "collective_rpc", fake_collective_rpc)
    monkeypatch.setattr(
        executor,
        "submit_step",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("PP=1 must not call submit_step")),
    )

    assert executor.execute_step(SimpleNamespace(scheduled_request_ids=["q0"])) is expected
    assert len(rpc_calls) == 1
    assert rpc_calls[0][0] == "execute_stepwise"
    assert rpc_calls[0][1]["unique_reply_rank"] == 0


@pytest.mark.parametrize(
    "tp,sp,cfg,dp,expected", [(0, 0, 0, 0, True), (1, 0, 0, 0, False), (0, 1, 0, 0, False), (0, 0, 1, 0, False)]
)
def test_stage_leader_emits_once_for_dp_rank_zero(monkeypatch, tp, sp, cfg, dp, expected):
    import vllm.distributed.parallel_state as vllm_parallel_state

    import vllm_omni.diffusion.distributed.parallel_state as parallel_state
    from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

    monkeypatch.setattr(vllm_parallel_state, "get_tensor_model_parallel_rank", lambda: tp)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: sp)
    monkeypatch.setattr(parallel_state, "get_classifier_free_guidance_rank", lambda: cfg)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: dp)
    worker = WorkerProc.__new__(WorkerProc)
    assert worker._is_stage_leader() is expected


def test_last_stage_role_reply_retains_local_runner_result(monkeypatch):
    import vllm.distributed.parallel_state as vllm_parallel_state

    import vllm_omni.diffusion.distributed.parallel_state as parallel_state
    from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

    monkeypatch.setattr(vllm_parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_classifier_free_guidance_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_pipeline_parallel_rank", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_pipeline_parallel_world_size", lambda: 2)
    result = BatchRunnerOutput.from_list([])
    worker = WorkerProc.__new__(WorkerProc)
    worker.gpu_id = 1
    worker._async_output_queue = None
    worker.result_mq = object()
    worker.worker = SimpleNamespace(execute_method=lambda *args, **kwargs: result)
    replies: list[RpcReply] = []
    worker._enqueue_result = replies.append

    worker._execute_role_rpc(
        {
            "method": "execute_stepwise",
            "exec_all_ranks": True,
            "reply_roles": {"entry": "e", "result": "r"},
        }
    )

    assert len(replies) == 1
    assert replies[0].rpc_id == "r"
    assert replies[0].result is result


@pytest.mark.parametrize("loss_signal", ["SIGKILL", "SIGTERM"])
def test_executor_shutdown_waits_for_all_workers_before_shutdown_complete(monkeypatch, loss_signal: str):
    import multiprocessing as mp
    import signal
    import weakref
    from collections import OrderedDict
    from multiprocessing import shared_memory
    from unittest.mock import Mock

    from vllm_omni.diffusion.executor import multiproc_executor as executor_module

    ctx = mp.get_context("fork")
    p0_ready, p0_exit, p1_ready = ctx.Event(), ctx.Event(), ctx.Event()

    def run_peer_worker():
        p0_ready.set()
        p0_exit.wait(5)
        os._exit(0)

    def run_doomed_worker():
        if loss_signal == "SIGTERM":
            signal.signal(signal.SIGTERM, lambda signum, _frame: os._exit(128 + signum))
        p1_ready.set()
        while True:
            time.sleep(0.05)

    p0 = ctx.Process(target=run_peer_worker, name="DiffusionWorker-0")
    p1 = ctx.Process(target=run_doomed_worker, name="DiffusionWorker-1")
    p0.start()
    p1.start()
    shm = shared_memory.SharedMemory(create=True, size=64)
    shm_name = shm.name
    finalizer = None
    try:
        assert p0_ready.wait(5) and p1_ready.wait(5)
        monkeypatch.setattr(executor_module, "_WORKER_SHUTDOWN_GRACE_S", 2.0)
        monkeypatch.setattr(executor_module, "_WORKER_TERMINATE_GRACE_S", 1.0)
        monkeypatch.setattr(executor_module, "_WORKER_KILL_GRACE_S", 1.0)

        monitor_in_cleaner = threading.Event()
        allow_p0_exit = threading.Event()

        def _hold_cleaner(*_args, **_kwargs):
            monitor_in_cleaner.set()
            assert allow_p0_exit.wait(5)
            p0_exit.set()

        broadcast_mq = Mock()
        broadcast_mq.enqueue.side_effect = _hold_cleaner
        cleaner = executor_module._ExecutorShutdownCleaner(broadcast_mq=broadcast_mq, num_workers=2, processes=[p0, p1])

        executor = object.__new__(MultiprocDiffusionExecutor)
        executor._closed = False
        executor._is_failed = False
        executor._failure_notified = False
        executor._failure_callbacks = []
        executor._processes = [p0, p1]
        executor._shutdown_cleaner = cleaner
        finalizer = weakref.finalize(executor, cleaner)
        executor._finalizer = finalizer
        executor._pump_stop = threading.Event()
        executor._pump_running = False
        executor._result_pump_threads = []
        executor._broadcast_mq = broadcast_mq
        executor._result_mq = None
        executor._result_mqs = [
            SimpleNamespace(buffer=SimpleNamespace(shared_memory=None)),
            SimpleNamespace(buffer=SimpleNamespace(shared_memory=shm)),
        ]
        executor._futures_lock = threading.RLock()
        executor._rpc_futures = {}
        executor._output_futures = {}
        executor._batch_split_map = {}
        executor._completed_outputs = {}
        executor._dropped_output_ids = OrderedDict()

        failure_notifications: list[int] = []
        executor.register_failure_callback(lambda: failure_notifications.append(1))
        executor._start_worker_monitor()

        p1.kill() if loss_signal == "SIGKILL" else p1.terminate()
        assert monitor_in_cleaner.wait(5)

        concurrent_shutdown_done = threading.Event()

        def _concurrent_shutdown():
            executor.shutdown()
            concurrent_shutdown_done.set()

        shutdown_thread = threading.Thread(target=_concurrent_shutdown)
        shutdown_thread.start()
        assert not concurrent_shutdown_done.wait(0.08)
        assert p0.is_alive()

        allow_p0_exit.set()
        shutdown_thread.join(timeout=5.0)
        assert concurrent_shutdown_done.is_set()
        assert not p0.is_alive() and not p1.is_alive()
        assert p0.exitcode == 0
        assert p1.exitcode == (-signal.SIGKILL if loss_signal == "SIGKILL" else 128 + signal.SIGTERM)
        assert failure_notifications == [1]

        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=shm_name)
    finally:
        if finalizer is not None and finalizer.alive:
            finalizer.detach()
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        for proc in (p0, p1):
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5.0)
            proc.close()


def test_worker_proc_signal_shutdown_skips_process_group_teardown_and_releases_ipc():
    from unittest.mock import Mock

    from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

    worker_proc = object.__new__(WorkerProc)
    worker_proc.gpu_id = 1
    worker_proc._running = True
    worker_proc._async_output_queue = None
    worker_proc._async_output_thread = None
    worker_proc.worker = Mock()
    worker_proc.worker.shutdown.side_effect = AssertionError("signal shutdown must not block in worker.shutdown")
    mq = Mock()
    result_mq = Mock()
    worker_proc.mq = mq
    worker_proc.result_mq = result_mq

    worker_proc.shutdown(from_signal=True)

    worker_proc.worker.shutdown.assert_not_called()
    mq.shutdown.assert_called_once_with()
    result_mq.shutdown.assert_called_once_with()
    assert worker_proc.mq is None
    assert worker_proc.result_mq is None


def _make_real_ring_buffer_executor(max_chunks: int = 2):
    import weakref
    from collections import OrderedDict

    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    mq = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        local_reader_ranks=[0],
        max_chunk_bytes=4096,
        max_chunks=max_chunks,
    )
    executor = MultiprocDiffusionExecutor.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(step_execution=True, parallel_config=SimpleNamespace(pipeline_parallel_size=2))
    executor._closed = False
    executor._is_failed = False
    executor._failure_callbacks = []
    executor._processes = []
    executor._shutdown_cleaner = None
    executor._finalizer = weakref.finalize(executor, lambda: None)
    executor._pump_stop = threading.Event()
    executor._pump_running = False
    executor._result_pump_threads = []
    executor._broadcast_mq = mq
    executor._result_mq = SimpleNamespace()
    executor._result_mqs = []
    executor._futures_lock = threading.RLock()
    executor._rpc_futures = {}
    executor._output_futures = {}
    executor._batch_split_map = {}
    executor._completed_outputs = {}
    executor._dropped_output_ids = OrderedDict()
    executor._rpc_id_lock = threading.Lock()
    executor._rpc_id_counter = 0
    return executor, mq


def test_submit_step_bounded_enqueue_times_out_on_saturated_ring_buffer():
    from vllm.v1.engine.exceptions import EngineDeadError

    executor, mq = _make_real_ring_buffer_executor(max_chunks=2)
    try:
        executor.submit_step(SimpleNamespace(scheduled_request_ids=["q0"]), timeout=1.0)
        executor.submit_step(SimpleNamespace(scheduled_request_ids=["q1"]), timeout=1.0)
        assert len(executor._rpc_futures) == 4

        started = time.monotonic()
        with pytest.raises(TimeoutError, match="broadcast queue"):
            executor.submit_step(SimpleNamespace(scheduled_request_ids=["q2"]), timeout=0.06)
        elapsed = time.monotonic() - started

        assert elapsed < 1.0
        assert executor._is_failed is True
        assert len(executor._rpc_futures) == 4
        with pytest.raises(EngineDeadError):
            executor.submit_step(SimpleNamespace(scheduled_request_ids=["q3"]), timeout=0.05)
    finally:
        if executor._finalizer.alive:
            executor._finalizer.detach()
        del mq


def test_submit_step_bounded_enqueue_wakes_on_stop_event_when_ring_buffer_full():
    executor, mq = _make_real_ring_buffer_executor(max_chunks=2)
    stop_event = threading.Event()
    try:
        executor.submit_step(SimpleNamespace(scheduled_request_ids=["q0"]), timeout=1.0)
        executor.submit_step(SimpleNamespace(scheduled_request_ids=["q1"]), timeout=1.0)
        before_ids = set(executor._rpc_futures)

        timer = threading.Timer(0.05, stop_event.set)
        timer.start()
        try:
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="shutting down"):
                executor.submit_step(
                    SimpleNamespace(scheduled_request_ids=["q2"]),
                    timeout=30.0,
                    stop_event=stop_event,
                )
            elapsed = time.monotonic() - started
        finally:
            timer.cancel()

        assert elapsed < 1.0
        assert set(executor._rpc_futures) == before_ids
    finally:
        if executor._finalizer.alive:
            executor._finalizer.detach()
        del mq


def test_submit_step_pp1_falls_back_to_execute_step(monkeypatch):
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._closed = False
    executor._is_failed = False
    executor._result_mq = object()
    executor._broadcast_mq = object()
    executor.od_config = SimpleNamespace(
        step_execution=True,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    expected = BatchRunnerOutput.from_list([])
    seen: list[tuple[object, float | None, threading.Event | None]] = []

    def fake_execute(sched, *, timeout=None, stop_event=None):
        seen.append((sched, timeout, stop_event))
        return expected

    monkeypatch.setattr(executor, "execute_step", fake_execute)

    sched = SimpleNamespace(scheduled_request_ids=["r0"])
    stop_event = threading.Event()
    stop_event.set()
    with pytest.raises(RuntimeError, match="shutting down"):
        executor.submit_step(sched, timeout=5.0, stop_event=stop_event)
    with pytest.raises(TimeoutError, match="Timed out"):
        executor.submit_step(sched, timeout=0.0)
    assert seen == []

    active_stop = threading.Event()
    futures = executor.submit_step(sched, timeout=7.5, stop_event=active_stop)
    assert seen == [(sched, 7.5, active_stop)]
    assert futures.pp0_done.done() and futures.pp0_done.result(timeout=0) is None
    assert futures.step_done.done() and futures.step_done.result(timeout=0) is expected


def test_submit_step_pp1_bounded_enqueue_timeout_and_stop_event(monkeypatch):
    enqueue_timeouts: list[float | None] = []
    entered = threading.Event()

    def full_enqueue(payload, *, timeout=None):
        enqueue_timeouts.append(timeout)
        entered.set()
        if timeout is None:
            raise AssertionError("PP=1 step enqueue must pass a bounded timeout")
        time.sleep(min(timeout, 0.01))
        raise TimeoutError("queue full")

    def make_pp1_executor():
        executor = object.__new__(MultiprocDiffusionExecutor)
        executor._closed = False
        executor._is_failed = False
        executor._pump_running = False
        executor._rpc_wave_id = 0
        executor._result_mq = object()
        executor._broadcast_mq = SimpleNamespace(enqueue=full_enqueue)
        executor.od_config = SimpleNamespace(
            step_execution=True,
            parallel_config=SimpleNamespace(pipeline_parallel_size=1, data_parallel_size=1),
        )
        executor._fail_closed_on_dp_wave_timeout = lambda exc: setattr(executor, "_is_failed", True)
        return executor

    sched = SimpleNamespace(scheduled_request_ids=["r0"])

    # Positive timeout bounds broadcast enqueue and fails closed.
    executor = make_pp1_executor()
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="Timed out enqueuing"):
        executor.submit_step(sched, timeout=0.05)
    assert time.monotonic() - t0 < 1.0
    assert executor._is_failed is True
    assert enqueue_timeouts and all(t is not None and t > 0 for t in enqueue_timeouts)

    # Setting stop_event while blocked in enqueue aborts promptly.
    executor2 = make_pp1_executor()
    entered.clear()
    stop_event = threading.Event()

    def _trigger_stop() -> None:
        entered.wait(timeout=1.0)
        stop_event.set()

    stopper = threading.Thread(target=_trigger_stop)
    stopper.start()
    try:
        with pytest.raises(RuntimeError, match="shutting down"):
            executor2.submit_step(sched, timeout=5.0, stop_event=stop_event)
    finally:
        stopper.join(timeout=1.0)
    assert entered.is_set()


def test_step_pp_control_rpc_skips_stale_non_dict_reply_and_validates_ranks(monkeypatch):
    from vllm_omni.diffusion.ipc import DIFFUSION_RPC_RESULT_ENVELOPE

    writers = [MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=4096, max_chunks=4) for _ in range(2)]
    sent_waves: list[dict] = []

    def enqueue(message, **kwargs):
        if isinstance(message, dict):
            sent_waves.append(message)
            method = message.get("method")
            wave_id = message["wave_id"]
            if method == "execute_stepwise":
                # Simulate a stale non-dict reply from a previous timed-out RPC arriving first.
                writers[0].enqueue([7])
                writers[0].enqueue(
                    {
                        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                        "method": "execute_stepwise",
                        "result": BatchRunnerOutput.from_list([]),
                        "wave_id": wave_id,
                        "rank_statuses": [
                            {"rank": 0, "ok": True},
                            {"rank": 1, "ok": False, "error": "cleanup failed", "error_type": "RuntimeError"},
                        ],
                    }
                )
            elif method == "missing_rank":
                writers[0].enqueue(
                    {
                        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                        "method": method,
                        "result": None,
                        "wave_id": wave_id,
                        "rank_statuses": [{"rank": 0, "ok": True}],
                    }
                )
            elif method == "out_of_range_rank":
                writers[0].enqueue(
                    {
                        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                        "method": method,
                        "result": None,
                        "wave_id": wave_id,
                        "rank_statuses": [{"rank": 0, "ok": True}, {"rank": 2, "ok": True}],
                    }
                )
            elif method == "negative_rank":
                writers[0].enqueue(
                    {
                        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                        "method": method,
                        "result": None,
                        "wave_id": wave_id,
                        "rank_statuses": [{"rank": -1, "ok": True}, {"rank": 0, "ok": True}],
                    }
                )
            elif method == "duplicate_rank":
                writers[0].enqueue(
                    {
                        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                        "method": method,
                        "result": None,
                        "wave_id": wave_id,
                        "rank_statuses": [{"rank": 0, "ok": True}, {"rank": 0, "ok": True}],
                    }
                )
            elif method == "non_bool_ok":
                writers[0].enqueue(
                    {
                        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                        "method": method,
                        "result": None,
                        "wave_id": wave_id,
                        "rank_statuses": [{"rank": 0, "ok": 1}, {"rank": 1, "ok": True}],
                    }
                )

    executor = _init_step_pp_executor(
        monkeypatch,
        num_gpus=2,
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=1),
        handles=[writer.export_handle() for writer in writers],
        enqueue=enqueue,
    )
    try:
        with pytest.raises(RuntimeError, match="rank 1: RuntimeError: cleanup failed"):
            executor.collective_rpc("execute_stepwise", timeout=2.0)
        for bad_method in ("missing_rank", "out_of_range_rank", "negative_rank", "duplicate_rank"):
            with pytest.raises(RuntimeError, match="incomplete rank statuses"):
                executor.collective_rpc(bad_method, timeout=2.0)
        with pytest.raises(RuntimeError, match="failed on worker rank"):
            executor.collective_rpc("non_bool_ok", timeout=2.0)
    finally:
        executor.shutdown()


def test_step_pp_control_rpc_handles_current_and_stale_wave_error_dicts(monkeypatch):
    from vllm_omni.diffusion.ipc import DIFFUSION_RPC_RESULT_ENVELOPE

    writers = [MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=4096, max_chunks=4) for _ in range(2)]

    def enqueue(message, **kwargs):
        if isinstance(message, dict):
            method = message.get("method")
            wave_id = message["wave_id"]
            if method == "current_wave_error":
                # Outer worker exception replies with an error dict carrying wave_id (no envelope).
                writers[0].enqueue({"status": "error", "error": "gather failed", "wave_id": wave_id})
            elif method == "stale_error_then_ok":
                writers[0].enqueue({"status": "error", "error": "old wave boom", "wave_id": wave_id - 1})
                writers[0].enqueue(
                    {
                        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                        "method": method,
                        "result": "ok-payload",
                        "wave_id": wave_id,
                        "rank_statuses": [{"rank": 0, "ok": True}, {"rank": 1, "ok": True}],
                    }
                )

    executor = _init_step_pp_executor(
        monkeypatch,
        num_gpus=2,
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=1),
        handles=[writer.export_handle() for writer in writers],
        enqueue=enqueue,
    )
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="gather failed"):
            executor.collective_rpc("current_wave_error", timeout=5.0)
        assert time.monotonic() - t0 < 1.0

        assert executor.collective_rpc("stale_error_then_ok", timeout=2.0) == ["ok-payload"]
    finally:
        executor.shutdown()
