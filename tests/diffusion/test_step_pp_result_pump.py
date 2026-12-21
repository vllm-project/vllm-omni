# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import concurrent.futures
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


@pytest.mark.parametrize("worker_error", [None, ""])
def test_step_pp_receives_both_roles_then_control_reply(monkeypatch, worker_error):
    writers = [MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=4096, max_chunks=4) for _ in range(4)]
    handles = [writer.export_handle() for writer in writers]
    expected = BatchRunnerOutput.from_list([])
    roles = {}

    def enqueue(message, **kwargs):
        if isinstance(message, dict) and "reply_roles" in message:
            roles.update(message["reply_roles"])
            writers[0].enqueue(RpcReply(rpc_id=roles["entry"], result=None))
        elif isinstance(message, dict) and message.get("method") == "synchronize_device":
            writers[0].enqueue(True)

    broadcast = SimpleNamespace(export_handle=lambda: None, enqueue=enqueue)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_broadcast_queue", lambda *_: broadcast)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_launch_workers", lambda *_: ([], handles))
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_start_worker_monitor", lambda _: None)
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        num_gpus=4,
        step_execution=True,
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=2),
    )
    executor._init_executor()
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


def test_step_pp_shutdown_fails_pending_futures(monkeypatch):
    queues = [_Queue(), _Queue()]

    broadcast = SimpleNamespace(export_handle=lambda: None, enqueue=lambda *args, **kwargs: None)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_broadcast_queue", lambda *_: broadcast)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_launch_workers", lambda *_: ([], [0, 1]))
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_result_queue", lambda _, index: queues[index])
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_start_worker_monitor", lambda _: None)
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        num_gpus=2,
        step_execution=True,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=2),
    )
    executor._init_executor()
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


def test_execute_step_waits_for_last_stage_reply_in_step_pp(monkeypatch):
    import threading

    writers = [MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=4096, max_chunks=4) for _ in range(2)]
    handles = [writer.export_handle() for writer in writers]
    expected = BatchRunnerOutput.from_list([])
    roles: dict[str, str] = {}
    pp0_replied = threading.Event()

    def enqueue(message, **kwargs):
        if isinstance(message, dict) and "reply_roles" in message:
            roles.update(message["reply_roles"])
            writers[0].enqueue(RpcReply(rpc_id=roles["entry"], result=None))
            pp0_replied.set()

    broadcast = SimpleNamespace(export_handle=lambda: None, enqueue=enqueue)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_broadcast_queue", lambda *_: broadcast)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_launch_workers", lambda *_: ([], handles))
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_start_worker_monitor", lambda _: None)
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        num_gpus=2,
        step_execution=True,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=2),
    )
    executor._init_executor()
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

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
    from vllm_omni.diffusion.executor import multiproc_executor as executor_module
    from vllm_omni.diffusion.executor.abstract import PipelineStepFutures
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.sched import StepScheduler
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    ctx = mp.get_context("fork")
    p0_ready, p0_exit = ctx.Event(), ctx.Event()
    p1_ready = ctx.Event()

    def run_peer_worker():
        p0_ready.set()
        p0_exit.wait(5)
        time.sleep(0.15)
        os._exit(0)

    def run_doomed_worker():
        if loss_signal == "SIGTERM":

            def _handle_sigterm(signum, _frame):
                os._exit(128 + signum)

            signal.signal(signal.SIGTERM, _handle_sigterm)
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
        assert p0_ready.wait(5)
        assert p1_ready.wait(5)

        monkeypatch.setattr(executor_module, "_WORKER_SHUTDOWN_GRACE_S", 2.0)
        monkeypatch.setattr(executor_module, "_WORKER_TERMINATE_GRACE_S", 1.0)
        monkeypatch.setattr(executor_module, "_WORKER_KILL_GRACE_S", 1.0)

        broadcast_mq = Mock()
        broadcast_mq.enqueue.side_effect = lambda *_args, **_kwargs: p0_exit.set()
        cleaner = executor_module._ExecutorShutdownCleaner(broadcast_mq=broadcast_mq, num_workers=2, processes=[p0, p1])

        executor = object.__new__(MultiprocDiffusionExecutor)
        executor.od_config = OmniDiffusionConfig(
            model="test",
            step_execution=True,
            parallel_config={"pipeline_parallel_size": 2},
        )
        executor._closed = False
        executor._is_failed = False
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

        step_fut_box: list[PipelineStepFutures] = []

        def fake_submit(_sched, *, timeout=None, stop_event=None):
            pp0_done: concurrent.futures.Future[None] = concurrent.futures.Future()
            step_done: concurrent.futures.Future = concurrent.futures.Future()
            pp0_done.set_result(None)
            futs = PipelineStepFutures(pp0_done=pp0_done, step_done=step_done)
            step_fut_box.append(futs)
            with executor._futures_lock:
                executor._rpc_futures["step-1"] = step_done
            return futs

        executor.submit_step = fake_submit  # type: ignore[method-assign]
        executor._start_worker_monitor()

        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine.od_config = executor.od_config
        engine.executor = executor
        engine.scheduler = StepScheduler()
        engine.scheduler.initialize(engine.od_config)
        engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        engine._pipeline_async_enabled = True
        engine._init_runtime_state()
        engine._out_streams = {}
        engine._request_chunk_states = {}
        engine._unclaimed_async_outputs = {}
        engine._shutdown_output_futures = {}
        engine._closed = False
        engine._shutting_down = False
        engine._shutdown_complete = False
        engine.abort_queue = queue.Queue()
        engine._rpc_queue = queue.Queue()
        engine._scheduling_paused = False
        engine._streaming_playback = {}
        engine._scheduler_num_waiting_reqs = 0
        engine._request_cancellations = None
        engine.main_loop = None
        engine.stop_event = threading.Event()
        engine._loop_started = True
        engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
        engine.worker_thread.start()

        engine.add_request(
            OmniDiffusionRequest(
                request_id="req-loss",
                prompt="test",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2),
            )
        )
        deadline = time.monotonic() + 2.0
        while not step_fut_box and time.monotonic() < deadline:
            time.sleep(0.01)
        assert step_fut_box

        if loss_signal == "SIGKILL":
            p1.kill()
        else:
            p1.terminate()
        time.sleep(0.03)
        if not step_fut_box[0].step_done.done():
            step_fut_box[0].step_done.set_exception(RuntimeError("Connection closed by peer"))

        engine.worker_thread.join(timeout=5.0)
        assert not engine.worker_thread.is_alive()
        assert engine._shutdown_complete is True
        assert not p0.is_alive()
        assert not p1.is_alive()
        assert p0.exitcode == 0
        assert p1.exitcode == (-signal.SIGKILL if loss_signal == "SIGKILL" else 128 + signal.SIGTERM)

        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=shm_name)

        engine.close()
        assert not p0.is_alive() and not p1.is_alive()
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
