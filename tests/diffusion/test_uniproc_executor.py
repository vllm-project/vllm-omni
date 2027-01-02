# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Single-GPU (uniproc) diffusion executor: selection and RPC behaviour."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
from vllm_omni.diffusion.executor.uniproc_executor import UniProcDiffusionExecutor
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData
from vllm_omni.diffusion.worker.utils import RunnerOutput
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeODConfig:
    def __init__(self, num_gpus: int = 1, backend: str | None = None) -> None:
        self.num_gpus = num_gpus
        self.distributed_executor_backend = backend
        self.worker_extension_cls = None
        self.custom_pipeline_args = None


def _od_config(num_gpus: int = 1, backend: str | None = None) -> _FakeODConfig:
    return _FakeODConfig(num_gpus=num_gpus, backend=backend)


def test_single_gpu_defaults_to_uniproc():
    assert DiffusionExecutor.get_class(_od_config(num_gpus=1)) is UniProcDiffusionExecutor


def test_explicit_mp_is_honored_on_single_gpu():
    assert DiffusionExecutor.get_class(_od_config(num_gpus=1, backend="mp")) is MultiprocDiffusionExecutor


def test_multi_gpu_defaults_to_multiproc():
    assert DiffusionExecutor.get_class(_od_config(num_gpus=2)) is MultiprocDiffusionExecutor


def test_explicit_uni_backend_is_honored():
    assert DiffusionExecutor.get_class(_od_config(num_gpus=1, backend="uni")) is UniProcDiffusionExecutor


@pytest.fixture
def executor(monkeypatch: pytest.MonkeyPatch):
    """A ``UniProcDiffusionExecutor`` with a mocked worker (no model load)."""
    worker = MagicMock()
    monkeypatch.setattr(
        "vllm_omni.diffusion.executor.uniproc_executor.current_omni_platform.get_diffusion_worker_cls",
        MagicMock(return_value="vllm_omni.diffusion.worker.diffusion_worker.DiffusionWorker"),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.executor.uniproc_executor.resolve_obj_by_qualname",
        MagicMock(return_value=object),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.worker.diffusion_worker.WorkerWrapperBase",
        MagicMock(return_value=worker),
    )
    return UniProcDiffusionExecutor(_od_config(num_gpus=1)), worker


def test_rejects_multi_gpu_config(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "vllm_omni.diffusion.executor.uniproc_executor.current_omni_platform.get_diffusion_worker_cls",
        MagicMock(return_value="unused"),
    )
    with pytest.raises(ValueError, match="single GPU only"):
        UniProcDiffusionExecutor(_od_config(num_gpus=4))


def test_shutdown_is_safe_on_partially_constructed_executor(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "vllm_omni.diffusion.executor.uniproc_executor.current_omni_platform.get_diffusion_worker_cls",
        MagicMock(return_value="unused"),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.executor.uniproc_executor.resolve_obj_by_qualname",
        MagicMock(return_value=object),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.worker.diffusion_worker.WorkerWrapperBase",
        MagicMock(side_effect=RuntimeError("model load blew up")),
    )
    constructed = UniProcDiffusionExecutor.__new__(UniProcDiffusionExecutor)
    with pytest.raises(RuntimeError, match="model load blew up"):
        constructed.__init__(_od_config(num_gpus=1))

    constructed.shutdown()


def test_collective_rpc_calls_worker_directly(executor):
    exec_, worker = executor
    worker.execute_method.return_value = "result"

    out = exec_.collective_rpc("some_method", args=(1, 2), kwargs={"k": "v"}, unique_reply_rank=0)

    assert out == "result"
    worker.execute_method.assert_called_once_with("some_method", 1, 2, k="v")


def test_collective_rpc_returns_list_when_no_reply_rank(executor):
    exec_, worker = executor
    worker.execute_method.return_value = "result"

    assert exec_.collective_rpc("some_method") == ["result"]


def test_collective_rpc_propagates_worker_exceptions(executor):
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        exec_.collective_rpc("some_method", unique_reply_rank=0)


def test_recoverable_worker_failure_keeps_the_executor_alive(executor, monkeypatch):
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("CUDA out of memory")
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: True)
    died = MagicMock()
    exec_.register_failure_callback(died)

    with pytest.raises(RuntimeError):
        exec_.collective_rpc("some_method", unique_reply_rank=0)

    assert exec_.is_dead is False
    died.assert_not_called()
    exec_.check_health()


def test_poisoned_cuda_context_marks_the_executor_dead(executor, monkeypatch):
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("an illegal memory access was encountered")
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: False)
    died = MagicMock()
    exec_.register_failure_callback(died)

    with pytest.raises(RuntimeError):
        exec_.collective_rpc("some_method", unique_reply_rank=0)

    assert exec_.is_dead is True
    died.assert_called_once_with()
    with pytest.raises(EngineDeadError):
        exec_.check_health()


def test_failure_is_latched_and_callbacks_fire_once(executor, monkeypatch):
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("boom")
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: False)
    died = MagicMock()
    exec_.register_failure_callback(died)

    with pytest.raises(RuntimeError, match="boom"):
        exec_.collective_rpc("some_method", unique_reply_rank=0)

    exec_._mark_failed()
    worker.execute_method.side_effect = None
    with pytest.raises(EngineDeadError):
        exec_.collective_rpc("synchronize_device")
    with pytest.raises(EngineDeadError):
        exec_.execute_batch(_single_request_wave())
    with pytest.raises(EngineDeadError):
        exec_.execute_step(_single_request_wave())

    worker.execute_method.assert_called_once_with("some_method")
    died.assert_called_once_with()


def _make_engine(executor, monkeypatch, *, step, max_num_seqs=1):
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine.executor = executor
    engine.od_config = OmniDiffusionConfig(max_num_seqs=max_num_seqs, diffusion_attention_schedule=None)
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH if step else DiffusionExecutionMode.REQUEST_BATCH
    engine.step_execution = step
    monkeypatch.setattr("vllm_omni.diffusion.diffusion_engine.supports_request_cancellation", lambda _: False)
    engine._init_scheduler(engine.od_config)
    engine._init_runtime_state()
    engine._init_execute_fn()
    engine.stop_event = threading.Event()
    engine._loop_started = True
    return engine


def test_cancelled_rpc_does_not_interrupt_fatal_shutdown(executor, monkeypatch):
    exec_, worker = executor
    engine = _make_engine(exec_, monkeypatch, step=True)
    first = engine._submit_rpc("synchronize_device", None, (), None, 0).future
    second = engine._submit_rpc("synchronize_device", None, (), None, 0).future
    deliver = first.set_exception

    def cancel_before_delivery(exc):
        assert first.cancel()
        deliver(exc)

    monkeypatch.setattr(first, "set_exception", cancel_before_delivery)
    engine._fail_engine(EngineDeadError())
    assert first.cancelled() and isinstance(second.exception(timeout=0), EngineDeadError)
    assert engine._rpc_queue.empty() and engine._shutdown_complete
    worker.shutdown.assert_called_once_with()


def _fatal_prefetch_engine(executor, monkeypatch):
    from tests.diffusion.diffusion_kv.test_native_prefetch import _completed, _request, _scheduler

    exec_, worker = executor
    engine = _make_engine(exec_, monkeypatch, step=False)
    engine.scheduler, connector = _scheduler(monkeypatch)
    engine.scheduler.od_config.request_batch_max_wait_ms = 0
    engine.od_config.diffusion_kv_mode = engine.scheduler.od_config.diffusion_kv_mode
    stopped = []
    worker.shutdown.side_effect = lambda: stopped.append("worker")
    monkeypatch.setattr(connector, "shutdown", lambda: stopped.append("connector"), raising=False)
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: False)
    for rid in ("A", "B"):
        engine._add_prepared_request(_request(rid))
    pending = []

    def fail_forward(method, *args):
        if method == "prepare_kv_for_forward":
            return [_completed("A/0", "A/1", "B/0")]
        assert method == "execute_model" and args[0].request_id == "A"
        assert engine.scheduler._kv_loading_request_ids == {"B"}
        pending.append(engine._submit_rpc("synchronize_device", None, (), None, 0))
        raise OmniClientError("A failed", status_code=422)

    worker.execute_method.side_effect = fail_forward
    return engine, pending, stopped


def test_fatal_request_preserves_error_before_polling_pending_prefetch(executor, monkeypatch):
    _, worker = executor
    engine, pending, stopped = _fatal_prefetch_engine(executor, monkeypatch)
    engine._busy_loop()
    result = engine._out_streams["A"].get_nowait()
    assert result.error == "A failed" and result.error_status_code == 422
    assert engine._out_streams["B"].get_nowait().error == str(EngineDeadError())
    assert all(stream.empty() for stream in engine._out_streams.values())
    (task,) = pending
    assert isinstance(task.future.exception(timeout=0), EngineDeadError)
    assert [call.args[0] for call in worker.execute_method.call_args_list] == [
        "prepare_kv_for_forward",
        "prepare_kv_for_forward",
        "execute_model",
    ]
    assert stopped == ["worker", "connector"] and engine._shutdown_complete


def test_close_wins_fatal_prefetch_race_settles_pending_rpc_once(executor, monkeypatch):
    exec_, worker = executor
    engine, pending, stopped = _fatal_prefetch_engine(executor, monkeypatch)
    streams = engine._out_streams.copy()
    returned = threading.Event()
    release = threading.Event()
    execute = engine.execute_fn

    def return_at_barrier(wave):
        output = execute(wave)
        returned.set()
        assert release.wait(timeout=5)
        return output

    monkeypatch.setattr(engine, "execute_fn", return_at_barrier)
    thread = threading.Thread(target=engine._busy_loop, daemon=True)
    engine.worker_thread = thread
    join = thread.join

    def hand_off_to_close(timeout):
        release.set()
        join(timeout)

    monkeypatch.setattr(thread, "join", hand_off_to_close)
    close_scheduler = engine.scheduler.close

    def record_close():
        stopped.append("scheduler")
        close_scheduler()

    monkeypatch.setattr(engine.scheduler, "close", record_close)
    thread.start()
    try:
        assert returned.wait(timeout=5)
        engine.close()
    finally:
        release.set()
        join(timeout=5)
    assert not thread.is_alive() and engine._shutdown_complete
    (task,) = pending
    assert isinstance(task.future.exception(timeout=0), RuntimeError)
    assert engine._rpc_queue.empty() and worker.execute_method.call_count == 3
    assert stopped == ["worker", "scheduler", "connector"]
    assert all(stream.qsize() == 1 for stream in streams.values())
    assert streams["A"].get_nowait().error == "DiffusionEngine is closed."


def test_close_failure_clears_shutdown_claim_for_retry(executor, monkeypatch):
    exec_, worker = executor
    engine = _make_engine(exec_, monkeypatch, step=False)
    engine.scheduler._native_prefetch_enabled = True
    engine.scheduler._kv_loading_request_ids = set()
    calls = 0

    def poll(*, drain_request_ids=None, drain_all=False):
        nonlocal calls
        assert drain_all
        calls += 1
        if calls == 1:
            raise RuntimeError("drain failed")
        return None

    monkeypatch.setattr(engine.scheduler, "native_kv_poll_output", poll)
    with pytest.raises(RuntimeError, match="drain failed"):
        engine.close()
    assert not engine._shutdown_complete
    engine.close()
    assert engine._shutdown_complete
    assert calls == 2
    worker.shutdown.assert_called_once_with()


def test_preloop_control_rpc_rejects_closed_engine(executor, monkeypatch):
    exec_, worker = executor
    engine = _make_engine(exec_, monkeypatch, step=False)
    engine._loop_started = False
    engine._closed = True
    with pytest.raises(RuntimeError, match="DiffusionEngine is closed."):
        engine.collective_rpc("resume_scheduler")
    with pytest.raises(RuntimeError, match="DiffusionEngine is closed."):
        engine.collective_rpc("pause_scheduler", kwargs={"mode": "keep"})
    assert not engine._scheduling_paused
    worker.execute_method.assert_not_called()


def test_fatal_queued_rpc_while_paused_stops_busy_loop(executor, monkeypatch):
    exec_, worker = executor
    engine = _make_engine(exec_, monkeypatch, step=False)
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: False)
    engine._scheduling_paused = True
    task = engine._submit_rpc("synchronize_device", None, (), None, 0)

    def fail_rpc(method, *args, **kwargs):
        if method == "synchronize_device":
            raise RuntimeError("fatal worker rpc")
        return None

    worker.execute_method.side_effect = fail_rpc
    thread = threading.Thread(target=engine._busy_loop, daemon=True)
    engine.worker_thread = thread
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert engine._shutdown_complete
    assert isinstance(task.future.exception(timeout=0), RuntimeError)
    with pytest.raises(EngineDeadError):
        engine.collective_rpc("synchronize_device", timeout=0)
    worker.shutdown.assert_called_once_with()


def test_concurrent_close_after_fatal_shutdown_does_not_repeat_teardown(executor, monkeypatch):
    exec_, worker = executor
    engine, pending, stopped = _fatal_prefetch_engine(executor, monkeypatch)
    running = threading.Event()
    release = threading.Event()
    shutdown = exec_.shutdown

    def hold_shutdown():
        running.set()
        assert release.wait(timeout=5)
        return shutdown()

    monkeypatch.setattr(exec_, "shutdown", hold_shutdown)
    thread = threading.Thread(target=engine._busy_loop, daemon=True)
    engine.worker_thread = thread
    join = thread.join

    def release_at_join(timeout):
        release.set()
        join(timeout)

    monkeypatch.setattr(thread, "join", release_at_join)
    close_scheduler = engine.scheduler.close

    def record_close():
        stopped.append("scheduler")
        close_scheduler()

    monkeypatch.setattr(engine.scheduler, "close", record_close)
    thread.start()
    try:
        assert running.wait(timeout=5)
        engine.close()
    finally:
        release.set()
        join(timeout=5)
    assert not thread.is_alive() and engine._shutdown_complete
    (task,) = pending
    assert isinstance(task.future.exception(timeout=0), EngineDeadError)
    assert engine._rpc_queue.empty() and worker.execute_method.call_count == 3
    assert stopped == ["worker", "scheduler", "connector"]
    assert engine._out_streams["A"].get_nowait().error == "A failed"


@pytest.mark.parametrize("fatal", [False, True])
def test_strategy_cleanup_preserves_worker_failure(executor, monkeypatch, fatal):
    exec_, worker = executor
    engine = _make_engine(exec_, monkeypatch, step=False)
    engine._loop_started = False
    monkeypatch.setattr(engine, "_prepare_request_for_admission", lambda request: request)
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: not fatal)
    worker.execute_method.side_effect = [None, RuntimeError("forward failed"), None]
    request = OmniDiffusionRequest(prompt="test", request_id="A", sampling_params=OmniDiffusionSamplingParams())
    with pytest.raises(RuntimeError, match="forward failed"):
        engine.warmup_attention_strategy([request])
    assert exec_.is_dead is fatal
    assert worker.execute_method.call_count == (2 if fatal else 3)
    if not fatal:
        worker.execute_method.assert_called_with("attention_strategy_warmup", False)


@pytest.mark.parametrize("cached", [False, True])
def test_fatal_step_preserves_error_only_for_running_request(executor, monkeypatch, cached):
    exec_, worker = executor
    engine = _make_engine(exec_, monkeypatch, step=True)
    engine.od_config.streaming_output = True
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: False)
    for rid in ("running", "waiting"):
        engine._add_prepared_request(
            OmniDiffusionRequest(
                prompt=rid,
                request_id=rid,
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2, streaming_buffer_seconds=1.0),
            )
        )
    pending = []

    def fail_step(method, wave=None):
        if method == "synchronize_device" or not wave.scheduled_request_ids:
            return None
        assert method == "execute_stepwise" and wave.scheduled_request_ids == ["running"]
        if cached and wave.scheduled_new_reqs:
            return RunnerOutput(request_id="running", step_index=1, finished=False)
        pending.append(engine._submit_rpc("synchronize_device", None, (), None, 0))
        raise RuntimeError("failed denoise step")

    worker.execute_method.side_effect = fail_step
    engine._busy_loop()
    assert worker.execute_method.call_count == 1 + int(cached)
    assert engine._out_streams["running"].get_nowait().error == "failed denoise step"
    assert engine._out_streams["waiting"].get_nowait().error == str(EngineDeadError())
    assert all(stream.empty() for stream in engine._out_streams.values())
    (task,) = pending
    assert isinstance(task.future.exception(timeout=0), EngineDeadError)
    with pytest.raises(EngineDeadError):
        engine.collective_rpc("synchronize_device", timeout=0)
    assert engine._rpc_queue.empty()
    worker.shutdown.assert_called_once_with()
    assert engine._shutdown_complete and not engine.scheduler.has_requests()
    assert engine.track_streaming_interaction("running", "late") is None
    assert not engine._streaming_playback


def test_fatal_step_preserves_errors_for_scheduled_wave(executor, monkeypatch):
    exec_, worker = executor
    engine = _make_engine(exec_, monkeypatch, step=True, max_num_seqs=2)
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: False)
    for rid in ("a", "b", "waiting"):
        engine._add_prepared_request(
            OmniDiffusionRequest(
                prompt=rid,
                request_id=rid,
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2),
            )
        )
    pending = []

    def fail_wave(method, wave=None):
        if method == "synchronize_device" or not wave.scheduled_request_ids:
            return None
        assert method == "execute_stepwise" and wave.scheduled_request_ids == ["a", "b"]
        pending.append(engine._submit_rpc("synchronize_device", None, (), None, 0))
        raise RuntimeError("failed denoise step")

    worker.execute_method.side_effect = fail_wave
    engine._busy_loop()
    assert engine._out_streams["a"].get_nowait().error == "failed denoise step"
    assert engine._out_streams["b"].get_nowait().error == "failed denoise step"
    assert engine._out_streams["waiting"].get_nowait().error == str(EngineDeadError())
    (task,) = pending
    assert isinstance(task.future.exception(timeout=0), EngineDeadError)
    assert worker.execute_method.call_count == 1
    worker.shutdown.assert_called_once_with()
    assert engine._shutdown_complete


def test_device_probe_is_skipped_when_cuda_was_never_initialized(executor):
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("boom")

    with pytest.raises(RuntimeError):
        exec_.collective_rpc("some_method", unique_reply_rank=0)

    if not torch.cuda.is_initialized():
        assert exec_.is_dead is False


def test_device_probe_skipped_when_accelerator_unavailable(executor, monkeypatch):
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("boom")
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    sync = MagicMock()
    monkeypatch.setattr(torch.accelerator, "synchronize", sync)

    with pytest.raises(RuntimeError, match="boom"):
        exec_.collective_rpc("some_method", unique_reply_rank=0)

    sync.assert_not_called()
    assert exec_.is_dead is False


def test_device_probe_skipped_when_device_not_initialized(executor, monkeypatch):
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("boom")
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_initialized=lambda: False), raising=False)
    sync = MagicMock()
    monkeypatch.setattr(torch.accelerator, "synchronize", sync)

    with pytest.raises(RuntimeError, match="boom"):
        exec_.collective_rpc("some_method", unique_reply_rank=0)

    sync.assert_not_called()
    assert exec_.is_dead is False


def test_device_probe_latches_sticky_fault_on_npu(executor, monkeypatch):
    """NPU must not short-circuit the probe the way a CUDA-only guard did."""
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("boom")
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: SimpleNamespace(type="npu"))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_initialized=lambda: True), raising=False)
    monkeypatch.setattr(
        torch.accelerator,
        "synchronize",
        MagicMock(side_effect=RuntimeError("NPU context poisoned")),
    )
    died = MagicMock()
    exec_.register_failure_callback(died)

    with pytest.raises(RuntimeError, match="boom"):
        exec_.collective_rpc("some_method", unique_reply_rank=0)

    assert exec_.is_dead is True
    died.assert_called_once_with()


def test_check_health_ok_then_dead(executor):
    exec_, _ = executor
    exec_.check_health()

    exec_._is_failed = True
    with pytest.raises(EngineDeadError):
        exec_.check_health()


def test_shutdown_is_idempotent_and_closes_executor(executor, monkeypatch):
    exec_, worker = executor
    collect = MagicMock()
    empty_cache = MagicMock()
    monkeypatch.setattr("vllm_omni.diffusion.executor.uniproc_executor.gc.collect", collect)
    monkeypatch.setattr(
        "vllm_omni.diffusion.executor.uniproc_executor.current_omni_platform.is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.executor.uniproc_executor.current_omni_platform.empty_cache",
        empty_cache,
    )
    # CPU-offloaded weights live in pinned host memory; shutdown returns it.
    empty_host_cache = MagicMock()
    monkeypatch.setattr(
        "vllm_omni.diffusion.executor.uniproc_executor.torch.accelerator.empty_host_cache",
        empty_host_cache,
        raising=False,
    )
    exec_.register_failure_callback(MagicMock())

    exec_.shutdown()
    exec_.shutdown()

    worker.shutdown.assert_called_once()
    assert exec_.driver_worker is None
    assert exec_._failure_callbacks == []
    collect.assert_called_once_with()
    empty_cache.assert_called_once_with()
    empty_host_cache.assert_called_once_with()
    with pytest.raises(RuntimeError, match="closed"):
        exec_.collective_rpc("some_method", unique_reply_rank=0)


def _single_request_wave(request_id: str = "req-1"):
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                request_id=request_id,
                req=SimpleNamespace(request_id=request_id),
                diffusion_kv_metadata=None,
            )
        ],
        kv_prefetch_job=None,
    )


def test_execute_request_keeps_client_error_status(executor, monkeypatch):
    """A pipeline's OmniClientError must keep its 4xx status on a single GPU.

    The worker runs inline, so the exception reaches execute_request directly.
    Flattening it to DiffusionOutput(error=str(exc)) made the engine rebuild a
    RuntimeError and the API answer HTTP 500 for a request validation error.
    """
    from vllm_omni.errors import OmniClientError

    exec_, worker = executor
    worker.execute_method.side_effect = OmniClientError("clip exceeds the frame budget", status_code=422)
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: True)

    batch = exec_.execute_request(_single_request_wave())

    (runner_output,) = batch.runner_outputs
    assert runner_output.finished is True
    assert runner_output.result.error == "clip exceeds the frame budget"
    assert runner_output.result.error_status_code == 422
    assert runner_output.result.error_type == "BadRequestError"
    assert exec_.is_dead is False


def test_execute_request_server_error_has_no_client_status(executor, monkeypatch):
    exec_, worker = executor
    worker.execute_method.side_effect = RuntimeError("CUDA out of memory")
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: True)

    batch = exec_.execute_request(_single_request_wave())

    (runner_output,) = batch.runner_outputs
    assert runner_output.result.error == "CUDA out of memory"
    assert runner_output.result.error_status_code is None
    assert runner_output.result.error_type is None


@pytest.mark.parametrize(
    "error,expected_status,expected_type",
    [
        (OmniClientError("invalid schedule"), 400, "BadRequestError"),
        (OmniClientError("rejected", status_code=422, error_type="ScheduleError"), 422, "ScheduleError"),
        (RuntimeError("worker failed"), None, None),
        (ValueError("ordinary value error"), None, None),
    ],
)
def test_execute_request_keeps_error_metadata_and_next_request(
    executor, monkeypatch, error, expected_status, expected_type
):
    exec_, worker = executor
    monkeypatch.setattr(exec_, "_device_is_usable", lambda: True)
    good = DiffusionOutput(output="ok")
    worker.execute_method.side_effect = [error, good]
    scheduler_output = DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[
            NewRequestData(
                request_id=name,
                req=OmniDiffusionRequest(
                    request_id=name,
                    prompt={"prompt": "a test"},
                    sampling_params=OmniDiffusionSamplingParams(num_inference_steps=4),
                ),
            )
            for name in ("bad", "good")
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        finished_req_ids=set(),
        num_running_reqs=2,
        num_waiting_reqs=0,
    )

    result = exec_.execute_request(scheduler_output)

    bad, healthy = result.runner_outputs
    assert bad.request_id == "bad"
    assert bad.finished is True
    assert bad.result.error == str(error)
    assert bad.result.error_status_code == expected_status
    assert bad.result.error_type == expected_type
    assert healthy.request_id == "good"
    assert healthy.result is good
    assert exec_.is_dead is False
