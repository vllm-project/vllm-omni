# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import threading
import time
from typing import Any

import pytest

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode, _RpcTask
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.executor.abstract import PipelineStepFutures
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import StepScheduler
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


class _PipelineExecutor:
    supports_async_step_pp: bool = True

    def __init__(self) -> None:
        self.batches: list[tuple[Any, concurrent.futures.Future, concurrent.futures.Future]] = []
        self.rpc_calls: list[str] = []
        self.shutdown_calls: int = 0

    def submit_step(
        self,
        sched_output,
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> PipelineStepFutures:
        pp0_done: concurrent.futures.Future[None] = concurrent.futures.Future()
        step_done: concurrent.futures.Future = concurrent.futures.Future()
        self.batches.append((sched_output, pp0_done, step_done))
        return PipelineStepFutures(pp0_done=pp0_done, step_done=step_done)

    def collective_rpc(self, method: str, **kwargs):
        self.rpc_calls.append(method)
        return [None]

    def mark_failed(self) -> None:
        pass

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        return None


@contextlib.contextmanager
def _running_engine(
    *,
    max_concurrent_batches: int = 2,
    max_num_seqs: int = 1,
    scheduler: StepScheduler | None = None,
    executor=None,
):
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig(
        model="test",
        max_num_seqs=max_num_seqs,
        max_concurrent_batches=max_concurrent_batches,
        streaming_output=False,
        parallel_config={"pipeline_parallel_size": 2},
        diffusion_kv_mode=scheduler.od_config.diffusion_kv_mode if scheduler else DiffusionKVCacheMode.DENSE_LEGACY,
        diffusion_kv_max_rows_per_request=2 if scheduler else None,
    )
    engine.executor = executor if executor is not None else _PipelineExecutor()
    if scheduler is None:
        scheduler = StepScheduler()
        scheduler.initialize(engine.od_config)
    engine.scheduler = scheduler
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
    engine._pipeline_async_enabled = True
    engine._init_runtime_state()
    engine.main_loop = asyncio.get_running_loop()
    engine.stop_event = threading.Event()
    engine._loop_started = True
    engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
    engine.worker_thread.start()
    try:
        yield engine
    finally:
        for batch, entry, result in list(getattr(engine.executor, "batches", ())):
            if not entry.done():
                entry.set_result(None)
            if not result.done():
                result.set_result(_step_output(batch.scheduled_request_ids[0]))
        with engine._cv:
            engine.stop_event.set()
            engine._cv.notify_all()
        engine.worker_thread.join(timeout=3)
        assert not engine.worker_thread.is_alive()
        if not engine._shutdown_complete:
            engine.executor.shutdown()
            engine.scheduler.close()
        if engine._request_cancellations is not None:
            engine._request_cancellations.close()


@pytest.mark.parametrize(("configured", "expected"), [(None, 2), (1, 1), (3, 3)])
def test_diffusion_config_resolves_max_concurrent_batches(configured, expected):
    config = OmniDiffusionConfig(
        model="test",
        parallel_config={"pipeline_parallel_size": 2},
        max_concurrent_batches=configured,
    )
    assert config.max_concurrent_batches == expected


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_diffusion_config_rejects_invalid_max_concurrent_batches(invalid):
    with pytest.raises(ValueError, match="max_concurrent_batches"):
        OmniDiffusionConfig(model="test", max_concurrent_batches=invalid)


def _add_request(
    engine: DiffusionEngine,
    request_id: str,
    *,
    steps: int = 1,
    size: int | None = None,
    emit_lifecycle: bool = False,
) -> asyncio.Queue:
    params_kwargs: dict = {"num_inference_steps": steps, "emit_request_lifecycle": emit_lifecycle}
    if size is not None:
        params_kwargs.update(height=size, width=size)
    engine.add_request(
        OmniDiffusionRequest(
            request_id=request_id,
            prompt="test",
            sampling_params=OmniDiffusionSamplingParams(**params_kwargs),
        )
    )
    return engine._out_streams[request_id]


def _step_output(*request_ids: str, finished: bool = True) -> BatchRunnerOutput:
    return BatchRunnerOutput.from_list(
        [
            RunnerOutput(
                request_id=rid,
                step_index=1,
                finished=finished,
                result=DiffusionOutput(finished=True) if finished else None,
            )
            for rid in request_ids
        ]
    )


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("Timed out waiting for pipeline Engine state")


@pytest.mark.asyncio
async def test_pp0_readiness_submits_next_request_before_fifo_result_retirement():
    with _running_engine() as engine:
        output_a = _add_request(engine, "a")
        output_b = _add_request(engine, "b")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_a, step_a = engine.executor.batches[0]
        pp0_a.set_result(None)
        await _wait_until(lambda: len(engine.executor.batches) == 2)

        sched_b, pp0_b, step_b = engine.executor.batches[1]
        assert sched_b.scheduled_request_ids == ["b"]
        pp0_b.set_result(None)
        step_b.set_result(_step_output("b"))
        await asyncio.sleep(0.03)
        assert output_b.empty()

        step_a.set_result(_step_output("a"))
        await asyncio.sleep(0.03)
        assert not output_a.empty() and not output_b.empty()
        assert output_a.get_nowait().finished and output_b.get_nowait().finished
        assert engine.scheduler.has_requests() is False


@pytest.mark.asyncio
async def test_c8_dispatches_waiting_request_until_continuation_latent_is_ready():
    with _running_engine(max_concurrent_batches=8) as engine:
        batches = engine.executor.batches
        for request_id, size, steps in (("q0", 1024, 2), ("q1", 512, 1), ("q2", 768, 1)):
            _add_request(engine, request_id, size=size, steps=steps)
        await _wait_until(lambda: len(batches) == 1)
        assert batches[0][0].scheduled_request_ids == ["q0"]
        batches[0][1].set_result(None)
        await _wait_until(lambda: len(batches) == 2)
        assert batches[1][0].scheduled_request_ids == ["q1"]
        batches[1][1].set_result(None)
        await _wait_until(lambda: len(batches) == 3)
        assert batches[2][0].scheduled_request_ids == ["q2"]

        batches[0][2].set_result(_step_output("q0", finished=False))
        batches[2][1].set_result(None)
        await _wait_until(lambda: len(batches) == 4)
        assert batches[3][0].scheduled_cached_reqs.request_ids == ["q0"]


@pytest.mark.asyncio
async def test_worker_control_rpc_drains_submitted_pipeline_batches():
    with _running_engine() as engine:
        output = _add_request(engine, "a")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_done, step_done = engine.executor.batches[0]
        pp0_done.set_result(None)
        task = _RpcTask(method="update_weights", args=(), kwargs=None, deadline=None, unique_reply_rank=None)
        with engine._cv:
            engine._rpc_queue.put(task)
            engine._cv.notify_all()

        await asyncio.sleep(0.03)
        assert not task.future.done()
        assert engine.executor.rpc_calls == []

        step_done.set_result(_step_output("a"))
        await asyncio.sleep(0.03)
        assert task.future.result(timeout=0) == [None]
        assert engine.executor.rpc_calls == ["update_weights"]
        assert output.get_nowait().finished


@pytest.mark.asyncio
@pytest.mark.parametrize("fails_at_entry", [True, False])
async def test_pipeline_failure_during_control_drain_propagates_to_rpc_and_request(fails_at_entry):
    with _running_engine() as engine:
        output = _add_request(engine, "a")
        error = ValueError("pipeline worker failed")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_done, step_done = engine.executor.batches[0]
        if not fails_at_entry:
            pp0_done.set_result(None)
        task = _RpcTask(method="update_weights", args=(), kwargs=None, deadline=None, unique_reply_rank=None)
        with engine._cv:
            engine._rpc_queue.put(task)
            engine._cv.notify_all()
        await _wait_until(lambda: engine._rpc_queue.empty())

        (pp0_done if fails_at_entry else step_done).set_exception(error)

        await _wait_until(lambda: not engine.worker_thread.is_alive())
        assert task.future.exception(timeout=0) is error
        assert engine.executor.rpc_calls == []
        assert engine._shutdown_complete
        assert (await asyncio.wait_for(output.get(), timeout=1)).error == str(error)


@pytest.mark.asyncio
async def test_late_rpc_enqueued_during_pipeline_failure_shutdown_is_failed_not_executed():
    with _running_engine() as engine:
        _add_request(engine, "a")
        error = ValueError("pipeline worker failed")
        late_task = _RpcTask(method="late_rpc", args=(), kwargs=None, deadline=None, unique_reply_rank=None)
        late_enqueued = False

        def _shutdown_and_enqueue_late_rpc() -> None:
            nonlocal late_enqueued
            if not late_enqueued:
                late_enqueued = True
                engine._rpc_queue.put(late_task)

        engine.executor.shutdown = _shutdown_and_enqueue_late_rpc
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_done, step_done = engine.executor.batches[0]
        pp0_done.set_result(None)
        task = _RpcTask(method="update_weights", args=(), kwargs=None, deadline=None, unique_reply_rank=None)
        with engine._cv:
            engine._rpc_queue.put(task)
            engine._cv.notify_all()
        await _wait_until(lambda: engine._rpc_queue.empty())

        step_done.set_exception(error)

        await _wait_until(lambda: not engine.worker_thread.is_alive())
        assert task.future.exception(timeout=0) is error
        assert isinstance(late_task.future.exception(timeout=0), RuntimeError)
        assert engine.executor.rpc_calls == []


@pytest.mark.asyncio
async def test_engine_shutdown_drains_submitted_pipeline_batches():
    with _running_engine() as engine:
        _add_request(engine, "a")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, _, step_done = engine.executor.batches[0]
        with engine._cv:
            engine.stop_event.set()
            engine._cv.notify_all()
        await asyncio.sleep(0.03)
        assert engine.worker_thread.is_alive()

        step_done.set_result(_step_output("a"))
        await _wait_until(lambda: not engine.worker_thread.is_alive())
        assert engine.scheduler.has_requests() is False


@pytest.mark.asyncio
async def test_step_pp_emits_request_started_once():
    with _running_engine() as engine:
        stream = _add_request(engine, "req-lifecycle", emit_lifecycle=True)
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_done, step_done = engine.executor.batches[0]
        pp0_done.set_result(None)
        step_done.set_result(_step_output("req-lifecycle"))
        await _wait_until(lambda: not engine.scheduler.has_requests())

        items = []
        while not stream.empty():
            items.append(stream.get_nowait())
        assert [item.request_started for item in items] == [True, False]
        assert [item.finished for item in items] == [False, True]


@pytest.mark.asyncio
async def test_deferred_abort_in_flight_batch_retires_as_aborted():
    with _running_engine(max_num_seqs=2) as engine:
        stream_a = _add_request(engine, "a", steps=2)
        stream_b = _add_request(engine, "b", steps=2)
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        sched_0, pp0_0, step_0 = engine.executor.batches[0]
        assert sched_0.scheduled_request_ids == ["a", "b"]

        engine.abort("a")
        await asyncio.sleep(0.03)
        assert stream_a.empty()
        assert "a" in engine._deferred_pipeline_aborts

        pp0_0.set_result(None)
        step_0.set_result(_step_output("a", "b", finished=False))
        await _wait_until(lambda: len(engine.executor.batches) == 2)
        out_a = stream_a.get_nowait()
        assert out_a.aborted is True and out_a.finished is True
        assert "a" not in engine._deferred_pipeline_aborts

        sched_1, pp0_1, step_1 = engine.executor.batches[1]
        assert sched_1.scheduled_request_ids == ["b"]
        pp0_1.set_result(None)
        step_1.set_result(_step_output("b"))
        await _wait_until(lambda: not engine.scheduler.has_requests())
        out_b = stream_b.get_nowait()
        assert out_b.aborted is False and out_b.finished is True


@pytest.mark.asyncio
@pytest.mark.parametrize("later_outcome", ["completed", "timeout", "close"])
async def test_retired_abort_precedes_later_batch_cleanup(later_outcome):
    with _running_engine(max_num_seqs=2) as engine:
        with engine._cv:
            cancelled = _add_request(engine, "cancel", steps=2)
            peer = _add_request(engine, "peer", steps=2)
            later = _add_request(engine, "later")
        batches = engine.executor.batches
        await _wait_until(lambda: len(batches) == 1)
        batch_a, entry_a, step_a = batches[0]
        assert batch_a.scheduled_request_ids == ["cancel", "peer"]
        entry_a.set_result(None)
        await _wait_until(lambda: len(batches) == 2)
        batch_b, entry_b, step_b = batches[1]
        assert batch_b.scheduled_request_ids == ["later"]

        engine.abort("cancel")
        step_a.set_result(_step_output("cancel", "peer", finished=False))
        terminal = await asyncio.wait_for(cancelled.get(), timeout=2)
        assert terminal.finished and terminal.aborted and not terminal.error
        assert not step_b.done() and later.empty() and peer.empty()
        assert engine.executor.rpc_calls == []
        with pytest.raises(ValueError, match="already active"):
            _add_request(engine, "cancel")

        if later_outcome == "timeout":
            with engine._cv:
                engine._pending_batches[0].deadline = time.monotonic() - 1
                engine._cv.notify_all()
            await _wait_until(lambda: not engine.worker_thread.is_alive())
            assert "Pipeline step timed out" in (later.get_nowait().error or "")
            assert engine.executor.shutdown_calls == 1
        elif later_outcome == "close":
            engine._pipeline_close_drain_timeout_s = 0.05
            await asyncio.wait_for(asyncio.to_thread(engine.close), timeout=2)
            assert (await asyncio.wait_for(later.get(), timeout=2)).error == "DiffusionEngine is closed."
            assert engine.executor.shutdown_calls == 1
        else:
            entry_b.set_result(None)
            step_b.set_result(_step_output("later"))
            assert (await asyncio.wait_for(later.get(), timeout=2)).finished
            await _wait_until(lambda: engine.scheduler.get_request_state("cancel") is None)
            assert engine.executor.rpc_calls == ["execute_stepwise"]
            assert _add_request(engine, "cancel") is not cancelled
        assert cancelled.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["cleanup_rpc", "kv_poll"])
async def test_final_abort_survives_retirement_failure(mocker, failure):
    with _running_engine() as engine:
        stream = _add_request(engine, "cancel", steps=2)
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, entry, done = engine.executor.batches[0]
        entry.set_result(None)
        engine.abort("cancel")
        await _wait_until(lambda: "cancel" in engine._deferred_pipeline_aborts)
        if failure == "cleanup_rpc":
            failing_call = mocker.patch.object(engine.executor, "collective_rpc", side_effect=RuntimeError(failure))
        else:
            failing_call = mocker.patch.object(
                engine.scheduler, "native_kv_poll_output", side_effect=RuntimeError(failure)
            )
        done.set_result(_step_output("cancel", finished=False))

        terminal = await asyncio.wait_for(stream.get(), timeout=2)
        await _wait_until(lambda: not engine.worker_thread.is_alive())
        failing_call.assert_called_once()
        assert terminal.aborted and terminal.finished and terminal.error is None
        assert stream.empty() and engine.executor.shutdown_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("close_first", [True, False], ids=["close-wins", "abort-wins"])
async def test_concurrent_close_and_terminal_delivery_emit_single_terminal(monkeypatch, close_first):
    with _running_engine() as engine:
        stream = _add_request(engine, "a", steps=2)
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, entry, done = engine.executor.batches[0]
        entry.set_result(None)
        later = _add_request(engine, "b")
        await _wait_until(lambda: len(engine.executor.batches) == 2)
        _, entry_b, done_b = engine.executor.batches[1]
        entry_b.set_result(None)

        entered, release = threading.Event(), threading.Event()
        finish = engine._finish_request_stream

        def block_delivery(state, output):
            entered.set()
            assert release.wait(timeout=3)
            return finish(state, output)

        if close_first:
            monkeypatch.setattr(engine, "_finish_request_stream", block_delivery)
        engine.abort("a")
        done.set_result(_step_output("a", finished=False))
        if close_first:
            await _wait_until(entered.is_set)
        else:
            await _wait_until(lambda: not stream.empty())

        closing = asyncio.create_task(asyncio.to_thread(engine.close))
        try:
            await _wait_until(lambda: engine._closed)
        finally:
            release.set()
            done_b.set_result(_step_output("b"))
        await asyncio.wait_for(closing, timeout=3)
        terminal = stream.get_nowait()
        assert terminal.finished
        if close_first:
            assert terminal.error == "DiffusionEngine is closed."
        else:
            assert terminal.aborted and terminal.error is None
        assert later.get_nowait().error == "DiffusionEngine is closed."
        assert stream.empty() and later.empty()


@pytest.mark.parametrize(
    ("pipeline_cls", "executor_supports_async_pp", "vae_patch_parallel_size", "data_parallel_size", "error_match"),
    [
        (type("_SupportedPipeline", (), {"supports_step_pipeline_parallel": True}), True, 1, 1, None),
        (
            type("_SupportedPipeline", (), {"supports_step_pipeline_parallel": True}),
            False,
            1,
            1,
            "asynchronous Step-PP support",
        ),
        (
            type("_UnsupportedPipeline", (), {"supports_step_pipeline_parallel": False}),
            True,
            1,
            1,
            "asynchronous Step-PP support",
        ),
        (type("_PlainPipeline", (), {}), True, 1, 1, "asynchronous Step-PP support"),
        (None, True, 1, 1, "asynchronous Step-PP support"),
        (
            type("_SupportedPipeline", (), {"supports_step_pipeline_parallel": True}),
            True,
            2,
            1,
            "vae_patch_parallel_size=1",
        ),
        (
            type("_SupportedPipeline", (), {"supports_step_pipeline_parallel": True}),
            True,
            1,
            2,
            "data_parallel_size=1",
        ),
    ],
)
def test_step_pp_startup_capability_validation(
    monkeypatch,
    pipeline_cls,
    executor_supports_async_pp,
    vae_patch_parallel_size,
    data_parallel_size,
    error_match,
):
    import vllm_omni.diffusion.diffusion_engine as engine_module
    from vllm_omni.diffusion.executor.abstract import DiffusionExecutor

    constructed = False

    class _FakeExecutor:
        supports_async_step_pp = executor_supports_async_pp

        def __init__(self, _od_config) -> None:
            nonlocal constructed
            constructed = True

    monkeypatch.setattr(engine_module, "resolve_pipeline_cls", lambda _od_config: pipeline_cls)
    monkeypatch.setattr(DiffusionExecutor, "get_class", staticmethod(lambda _od_config: _FakeExecutor))

    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig(
        model="test",
        step_execution=True,
        parallel_config={
            "pipeline_parallel_size": 2,
            "vae_patch_parallel_size": vae_patch_parallel_size,
            "data_parallel_size": data_parallel_size,
        },
    )
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
    engine.step_execution = True

    if error_match is not None:
        with pytest.raises(ValueError, match=error_match):
            engine._init_executor(engine.od_config)
        assert not constructed
        return

    engine._init_executor(engine.od_config)
    assert constructed
    assert engine._pipeline_async_enabled is True
    engine.scheduler = StepScheduler()
    engine.scheduler.initialize(engine.od_config)
    engine._init_runtime_state()
    assert engine.scheduler.step_pp_enabled is True


@pytest.mark.parametrize(
    ("execution_mode", "pp_size", "expected_execute_method"),
    [
        (DiffusionExecutionMode.STEP_BATCH, 1, "execute_step"),
        (DiffusionExecutionMode.REQUEST_BATCH, 2, "execute_batch"),
    ],
)
def test_non_step_pp_modes_keep_sync_executor_path(monkeypatch, execution_mode, pp_size, expected_execute_method):
    import vllm_omni.diffusion.diffusion_engine as engine_module
    from vllm_omni.diffusion.executor.abstract import DiffusionExecutor

    class _SyncOnlyExecutor:
        supports_async_step_pp = False

        def __init__(self, _od_config) -> None:
            pass

        def execute_step(self, _sched_output):
            return None

        def execute_batch(self, _sched_output):
            return None

    monkeypatch.setattr(engine_module, "resolve_pipeline_cls", lambda _od_config: None)
    monkeypatch.setattr(DiffusionExecutor, "get_class", staticmethod(lambda _od_config: _SyncOnlyExecutor))

    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig(
        model="test",
        step_execution=execution_mode == DiffusionExecutionMode.STEP_BATCH,
        parallel_config={"pipeline_parallel_size": pp_size},
    )
    engine.execution_mode = execution_mode
    engine.step_execution = execution_mode == DiffusionExecutionMode.STEP_BATCH
    engine._init_executor(engine.od_config)
    engine.scheduler = StepScheduler()
    engine.scheduler.initialize(engine.od_config)
    engine._init_runtime_state()
    engine._init_execute_fn()

    assert engine._pipeline_async_enabled is False
    assert engine.scheduler.step_pp_enabled is False
    assert engine.execute_fn.__name__ == expected_execute_method


@pytest.mark.asyncio
async def test_submit_step_failure_fails_engine_and_propagates_to_request_and_rpc():
    before_submit = threading.Event()
    allow_submit = threading.Event()
    submit_error = RuntimeError("broadcast enqueue failed")
    with _running_engine() as engine:

        def gated_prepare(_sched_output):
            before_submit.set()
            assert allow_submit.wait(2)

        def failing_submit(_sched_output, *, timeout=None, stop_event=None):
            raise submit_error

        engine._prepare_kv_for_forward = gated_prepare  # type: ignore[method-assign]
        engine.executor.submit_step = failing_submit  # type: ignore[method-assign]
        output = _add_request(engine, "a")
        try:
            assert await asyncio.to_thread(before_submit.wait, 2)
            rpc_task = asyncio.create_task(engine.async_collective_rpc("update_weights"))
            await _wait_until(lambda: not engine._rpc_queue.empty())
            allow_submit.set()

            await _wait_until(lambda: not engine.worker_thread.is_alive())
            assert (await asyncio.wait_for(output.get(), timeout=1)).error == str(submit_error)
            with pytest.raises(RuntimeError, match="broadcast enqueue failed"):
                await asyncio.wait_for(rpc_task, timeout=1)
            assert engine.executor.shutdown_calls == 1
        finally:
            allow_submit.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_pp0", [False, True])
async def test_completion_between_retire_scan_and_wait_does_not_hang(fail_pp0):
    scan_saw_pending = threading.Event()
    allow_wait_phase = threading.Event()
    with _running_engine(max_concurrent_batches=1) as engine:
        orig_retire = engine._retire_ready_results
        armed = False

        def gated_retire():
            nonlocal armed
            orig_retire()
            if not armed and engine._pending_batches:
                armed = True
                scan_saw_pending.set()
                assert allow_wait_phase.wait(2)

        engine._retire_ready_results = gated_retire  # type: ignore[method-assign]
        output = _add_request(engine, "a")
        try:
            assert await asyncio.to_thread(scan_saw_pending.wait, 2)
            _, pp0_done, step_done = engine.executor.batches[0]
            if fail_pp0:
                pp0_done.set_exception(RuntimeError("pp0 crashed before wait"))
            else:
                pp0_done.set_result(None)
                step_done.set_result(_step_output("a"))
            allow_wait_phase.set()

            result = await asyncio.wait_for(output.get(), timeout=1)
            if fail_pp0:
                assert result.error == "pp0 crashed before wait"
                await _wait_until(lambda: not engine.worker_thread.is_alive())
            else:
                assert result.finished is True and result.error is None
        finally:
            allow_wait_phase.set()


@pytest.mark.asyncio
async def test_queued_abort_before_final_retirement_wins_over_completion():
    with _running_engine(max_num_seqs=2) as engine:
        stream_a = _add_request(engine, "a")
        stream_b = _add_request(engine, "b")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        sched_0, pp0_0, step_0 = engine.executor.batches[0]
        assert sched_0.scheduled_request_ids == ["a", "b"]

        with engine._cv:
            engine.abort("a")
            pp0_0.set_result(None)
            step_0.set_result(_step_output("a", "b"))

        out_a = await asyncio.wait_for(stream_a.get(), timeout=1)
        out_b = await asyncio.wait_for(stream_b.get(), timeout=1)
        assert out_a.aborted is True and out_a.finished is True
        assert out_b.aborted is False and out_b.finished is True

        engine.abort("b")
        await asyncio.sleep(0.03)
        assert stream_a.empty() and stream_b.empty()


@pytest.mark.asyncio
async def test_abort_defers_inflight_before_kv_drain_reentry():
    reentered = False
    with _running_engine(max_concurrent_batches=1) as engine:
        output_a = _add_request(engine, "a")
        output_c = _add_request(engine, "c")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_a, step_a = engine.executor.batches[0]
        pp0_a.set_result(None)
        step_a.set_result(_step_output("a"))

        orig_poll = engine._poll_native_kv

        def reentrant_poll(*, drain_request_ids=None):
            nonlocal reentered
            if drain_request_ids and not reentered:
                reentered = True
                engine._retire_ready_results()
            return orig_poll(drain_request_ids=drain_request_ids)

        engine._poll_native_kv = reentrant_poll  # type: ignore[method-assign]
        with engine._cv:
            engine._abort_requests(["a", "c"])

        assert reentered
        assert (await asyncio.wait_for(output_a.get(), timeout=1)).aborted is True
        assert (await asyncio.wait_for(output_c.get(), timeout=1)).aborted is True


@pytest.mark.asyncio
async def test_public_pause_and_resume_scheduler_for_step_pp():
    with _running_engine() as engine:
        output_a = _add_request(engine, "a")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_a, step_a = engine.executor.batches[0]
        pp0_a.set_result(None)

        pause_task = asyncio.create_task(engine.async_collective_rpc("pause_scheduler", kwargs={"mode": "keep"}))
        await asyncio.sleep(0.03)
        assert not pause_task.done()
        assert engine.executor.rpc_calls == []

        output_b = _add_request(engine, "b")
        await asyncio.sleep(0.03)
        assert len(engine.executor.batches) == 1

        step_a.set_result(_step_output("a"))
        assert await asyncio.wait_for(pause_task, timeout=1) is None
        assert engine.executor.rpc_calls == ["synchronize_device"]
        assert (await asyncio.wait_for(output_a.get(), timeout=1)).finished is True
        assert len(engine.executor.batches) == 1

        assert await asyncio.wait_for(engine.async_collective_rpc("resume_scheduler"), timeout=1) is None
        await _wait_until(lambda: len(engine.executor.batches) == 2)
        _, pp0_b, step_b = engine.executor.batches[1]
        pp0_b.set_result(None)
        step_b.set_result(_step_output("b"))
        assert (await asyncio.wait_for(output_b.get(), timeout=1)).finished is True


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["paused", "rpc", "head_done"])
async def test_async_pp_rechecks_gates_after_pre_schedule_abort_drain(reason: str):
    events: list[str] = []
    hook_fired = threading.Event()
    rpc_fut: concurrent.futures.Future[Any] = concurrent.futures.Future()

    with _running_engine(max_concurrent_batches=2) as engine:
        orig_submit = engine.executor.submit_step
        orig_rpc = engine.executor.collective_rpc
        orig_update = engine.scheduler.update_from_output
        orig_drain = engine._drain_abort_queue

        def tracked_submit(sched_output, *, timeout=None, stop_event=None):
            events.extend(f"submit:{rid}" for rid in sched_output.scheduled_request_ids)
            return orig_submit(sched_output, timeout=timeout, stop_event=stop_event)

        def tracked_rpc(method: str, **kwargs):
            events.append(f"rpc:{method}")
            return orig_rpc(method, **kwargs)

        def tracked_update(sched_output, runner_output):
            finished = orig_update(sched_output, runner_output)
            events.extend(f"retired:{rid}" for rid in sorted(finished))
            return finished

        engine.executor.submit_step = tracked_submit  # type: ignore[method-assign]
        engine.executor.collective_rpc = tracked_rpc  # type: ignore[method-assign]
        engine.scheduler.update_from_output = tracked_update  # type: ignore[method-assign]

        output_a = _add_request(engine, "a")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_a, step_a = engine.executor.batches[0]

        def hook_drain() -> None:
            orig_drain()
            if not hook_fired.is_set():
                events.append("drain_hook")
                if reason == "paused":
                    engine._scheduling_paused = True
                elif reason == "rpc":
                    engine._rpc_queue.put(
                        _RpcTask(
                            method="ping",
                            args=(),
                            kwargs={},
                            future=rpc_fut,
                            unique_reply_rank=None,
                            deadline=None,
                        )
                    )
                elif reason == "head_done":
                    step_a.set_result(_step_output("a"))
                hook_fired.set()

        engine._drain_abort_queue = hook_drain  # type: ignore[method-assign]
        with engine._cv:
            pp0_a.set_result(None)
            output_b = _add_request(engine, "b")

        await _wait_until(hook_fired.is_set)

        if reason == "paused":
            step_a.set_result(_step_output("a"))
            assert (await asyncio.wait_for(output_a.get(), timeout=1)).finished is True
            assert len(engine.executor.batches) == 1
            assert await asyncio.wait_for(engine.async_collective_rpc("resume_scheduler"), timeout=1) is None
        elif reason == "rpc":
            assert len(engine.executor.batches) == 1
            step_a.set_result(_step_output("a"))
            assert await asyncio.wait_for(asyncio.wrap_future(rpc_fut), timeout=1) == [None]
            assert (await asyncio.wait_for(output_a.get(), timeout=1)).finished is True
        else:
            assert (await asyncio.wait_for(output_a.get(), timeout=1)).finished is True

        await _wait_until(lambda: len(engine.executor.batches) == 2)
        _, pp0_b, step_b = engine.executor.batches[1]
        pp0_b.set_result(None)
        step_b.set_result(_step_output("b"))
        assert (await asyncio.wait_for(output_b.get(), timeout=1)).finished is True

        if reason == "rpc":
            assert events.index("rpc:ping") < events.index("submit:b")
        elif reason == "head_done":
            assert events.index("retired:a") < events.index("submit:b")


@pytest.mark.asyncio
async def test_unresponsive_worker_pending_batch_times_out_and_cleans_up():
    with _running_engine(max_concurrent_batches=1) as engine:
        engine._pipeline_step_timeout_s = 0.05
        output = _add_request(engine, "stalled")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_done, step_done = engine.executor.batches[0]

        terminal = await asyncio.wait_for(output.get(), timeout=2.0)
        assert terminal.finished is True
        assert terminal.error is not None and "timed out" in terminal.error
        await _wait_until(lambda: not engine.worker_thread.is_alive())
        assert engine._shutdown_complete is True
        assert engine.executor.shutdown_calls >= 1
        assert not engine._pending_batches
        assert isinstance(pp0_done.exception(timeout=0), TimeoutError)
        assert isinstance(step_done.exception(timeout=0), TimeoutError)


@pytest.mark.asyncio
async def test_unbounded_control_drain_times_out_on_stalled_batch():
    with _running_engine(max_concurrent_batches=1) as engine:
        engine._pipeline_step_timeout_s = 0.05
        output = _add_request(engine, "stalled-rpc")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        rpc_task = asyncio.create_task(engine.async_collective_rpc("update_weights"))

        with pytest.raises(TimeoutError, match="timed out"):
            await asyncio.wait_for(rpc_task, timeout=2.0)
        terminal = await asyncio.wait_for(output.get(), timeout=2.0)
        assert terminal.error is not None and "timed out" in terminal.error
        await _wait_until(lambda: not engine.worker_thread.is_alive())
        assert engine._shutdown_complete is True
        assert engine.executor.rpc_calls == []


@pytest.mark.asyncio
async def test_close_with_stalled_pipeline_batch_exits_bounded_and_shuts_down_executor():
    with _running_engine(max_concurrent_batches=1) as engine:
        engine._pipeline_close_drain_timeout_s = 0.05
        output = _add_request(engine, "stuck")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_done, step_done = engine.executor.batches[0]

        started = time.monotonic()
        await asyncio.wait_for(asyncio.to_thread(engine.close), timeout=2.0)
        elapsed = time.monotonic() - started

        assert elapsed < 1.5
        assert not engine.worker_thread.is_alive()
        assert engine._shutdown_complete is True
        assert engine.executor.shutdown_calls == 1
        assert not engine._pending_batches
        assert isinstance(pp0_done.exception(timeout=0), RuntimeError)
        assert isinstance(step_done.exception(timeout=0), RuntimeError)
        terminal = await asyncio.wait_for(output.get(), timeout=1.0)
        assert terminal.error == "DiffusionEngine is closed."


@pytest.mark.parametrize("raw_value", ["abc", "nan", "inf", "-inf", "0", "-1.5", "1e20"])
def test_pipeline_step_timeout_rejects_non_finite_or_non_positive_env(monkeypatch: pytest.MonkeyPatch, raw_value: str):
    from vllm_omni.diffusion.diffusion_engine import _PIPELINE_STEP_TIMEOUT_DEFAULT, _pipeline_step_timeout

    monkeypatch.setenv("VLLM_OMNI_PIPELINE_STEP_TIMEOUT", raw_value)
    monkeypatch.delenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", raising=False)
    assert _pipeline_step_timeout() == _PIPELINE_STEP_TIMEOUT_DEFAULT


def test_pipeline_step_timeout_parses_valid_env_and_fallback(monkeypatch: pytest.MonkeyPatch):
    from vllm_omni.diffusion.diffusion_engine import _pipeline_step_timeout

    monkeypatch.delenv("VLLM_OMNI_PIPELINE_STEP_TIMEOUT", raising=False)
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "42.5")
    assert _pipeline_step_timeout() == 42.5

    monkeypatch.setenv("VLLM_OMNI_PIPELINE_STEP_TIMEOUT", "15.25")
    assert _pipeline_step_timeout() == 15.25


@pytest.mark.asyncio
async def test_submit_step_releases_cv_and_close_interrupts_saturated_enqueue():
    entered = threading.Event()
    observed_timeouts: list[float | None] = []

    with _running_engine(max_concurrent_batches=2) as engine:
        engine._pipeline_step_timeout_s = 30.0
        engine._pipeline_close_drain_timeout_s = 0.05

        def blocking_submit(sched_output, *, timeout=None, stop_event=None):
            observed_timeouts.append(timeout)
            entered.set()
            assert stop_event is not None
            deadline = time.monotonic() + (0.5 if timeout is None else min(timeout, 2.0))
            while not stop_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            if stop_event.is_set():
                raise RuntimeError("DiffusionEngine is shutting down.")
            raise TimeoutError("Timed out enqueuing Step-PP batch to broadcast queue.")

        engine.executor.submit_step = blocking_submit  # type: ignore[method-assign]
        output = _add_request(engine, "saturated")
        await _wait_until(entered.is_set)

        engine.abort("saturated")
        pause_task = asyncio.create_task(engine.async_collective_rpc("pause_scheduler", kwargs={"mode": "keep"}))
        await asyncio.sleep(0.02)

        started = time.monotonic()
        await asyncio.wait_for(asyncio.to_thread(engine.close), timeout=2.0)
        elapsed = time.monotonic() - started

        assert elapsed < 1.5
        assert observed_timeouts and observed_timeouts[0] is not None and 0 < observed_timeouts[0] <= 30.0
        assert not engine.worker_thread.is_alive()
        assert engine._shutdown_complete is True
        assert engine.executor.shutdown_calls == 1
        terminal = await asyncio.wait_for(output.get(), timeout=1.0)
        assert terminal.error == "DiffusionEngine is closed."
        with pytest.raises(RuntimeError, match="shutting down"):
            await asyncio.wait_for(pause_task, timeout=1.0)


@pytest.mark.asyncio
async def test_submit_step_uses_head_deadline_and_fails_closed_on_enqueue_timeout():
    second_submit_timeouts: list[float | None] = []

    with _running_engine(max_concurrent_batches=2) as engine:
        engine._pipeline_step_timeout_s = 0.15
        orig_submit = engine.executor.submit_step
        calls = 0

        def second_blocks_until_timeout(sched_output, *, timeout=None, stop_event=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                return orig_submit(sched_output, timeout=timeout, stop_event=stop_event)
            second_submit_timeouts.append(timeout)
            assert timeout is not None
            time.sleep(min(timeout, 0.25))
            raise TimeoutError("Timed out enqueuing Step-PP batch to broadcast queue.")

        engine.executor.submit_step = second_blocks_until_timeout  # type: ignore[method-assign]
        out_a = _add_request(engine, "a")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0_a, step_a = engine.executor.batches[0]
        engine._pipeline_step_timeout_s = 10.0
        pp0_a.set_result(None)

        out_b = _add_request(engine, "b")
        term_a = await asyncio.wait_for(out_a.get(), timeout=2.0)
        term_b = await asyncio.wait_for(out_b.get(), timeout=2.0)

        assert term_a.error is not None and "Timed out" in term_a.error
        assert term_b.error is not None and "Timed out" in term_b.error
        assert second_submit_timeouts and second_submit_timeouts[0] is not None
        assert second_submit_timeouts[0] <= 0.15
        await _wait_until(lambda: not engine.worker_thread.is_alive())
        assert engine._shutdown_complete is True
        assert engine.executor.shutdown_calls >= 1
        assert isinstance(step_a.exception(timeout=0), TimeoutError)


@pytest.mark.asyncio
async def test_enqueue_timeout_with_concurrent_close_and_slow_shutdown_completes_in_one_close():
    submit_entered = threading.Event()
    release_timeout = threading.Event()
    shutdown_started = threading.Event()
    scheduler_closed = threading.Event()
    shutdown_owner: list[tuple[bool, bool]] = []

    with _running_engine(max_concurrent_batches=2) as engine:
        engine._pipeline_step_timeout_s = 30.0
        orig_scheduler_close = engine.scheduler.close

        def slow_shutdown() -> None:
            shutdown_owner.append((engine._shutting_down, threading.current_thread() is engine.worker_thread))
            assert engine._shutting_down
            assert threading.current_thread() is engine.worker_thread
            shutdown_started.set()
            time.sleep(0.15)
            engine.executor.shutdown_calls += 1

        def tracked_scheduler_close() -> None:
            orig_scheduler_close()
            scheduler_closed.set()

        def timeout_after_close_starts(sched_output, *, timeout=None, stop_event=None):
            submit_entered.set()
            assert release_timeout.wait(2.0)
            raise TimeoutError("Timed out enqueuing Step-PP batch to broadcast queue.")

        engine.executor.shutdown = slow_shutdown  # type: ignore[method-assign]
        engine.scheduler.close = tracked_scheduler_close  # type: ignore[method-assign]
        engine.executor.submit_step = timeout_after_close_starts  # type: ignore[method-assign]

        output = _add_request(engine, "race")
        await _wait_until(submit_entered.is_set)

        close_task = asyncio.create_task(asyncio.to_thread(engine.close))
        await _wait_until(lambda: engine._closed)
        release_timeout.set()

        await asyncio.wait_for(close_task, timeout=3.0)
        assert shutdown_started.is_set()
        assert shutdown_owner == [(True, True)]
        assert scheduler_closed.is_set()
        assert not engine.worker_thread.is_alive()
        assert engine._shutdown_complete is True
        assert engine.executor.shutdown_calls == 1
        terminal = await asyncio.wait_for(output.get(), timeout=1.0)
        assert terminal.error == "DiffusionEngine is closed."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fill_broadcast_queue", "error_match"),
    [(True, "broadcast queue"), (False, "Pipeline step timed out")],
)
async def test_async_failure_notifies_inline_client_once_without_health_check(
    monkeypatch, fill_broadcast_queue, error_match
):
    from vllm.v1.engine.exceptions import EngineDeadError

    from tests.diffusion.test_step_pp_result_pump import _make_real_ring_buffer_executor
    from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient
    from vllm_omni.engine.stage_init_utils import StageMetadata

    executor, mq = _make_real_ring_buffer_executor(max_chunks=2)
    if fill_broadcast_queue:
        mq.enqueue({"type": "noop"})
        mq.enqueue({"type": "noop"})
    callbacks: list[int] = []
    executor.register_failure_callback(lambda: callbacks.append(1))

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
    with _running_engine(max_concurrent_batches=2, executor=executor) as engine:
        engine._pipeline_step_timeout_s = 0.06
        monkeypatch.setattr(DiffusionEngine, "make_engine", classmethod(lambda cls, cfg: engine))
        monkeypatch.setattr(InlineStageDiffusionClient, "_enrich_config", lambda self: None)
        client = InlineStageDiffusionClient(model="test", od_config=engine.od_config, metadata=metadata)
        try:
            await client.add_request_async("req-m7", "prompt", OmniDiffusionSamplingParams(num_inference_steps=2))
            await _wait_until(lambda: not engine.worker_thread.is_alive(), timeout=3.0)
            await _wait_until(lambda: "req-m7" not in client._tasks, timeout=3.0)

            buffered = client.get_diffusion_output_nowait()
            assert buffered is not None and buffered.request_id == "req-m7"
            assert buffered.finished is True and error_match in (buffered.error or "")

            with pytest.raises(EngineDeadError):
                client.get_diffusion_output_nowait()
            assert client._engine_dead is True
            assert callbacks == [1]

            executor.shutdown()
            assert callbacks == [1]
        finally:
            client.shutdown()
            if executor._finalizer.alive:
                executor._finalizer.detach()
            del mq


@pytest.mark.asyncio
@pytest.mark.parametrize("pipeline_async", [False, True], ids=["sync", "step-pp"])
async def test_close_skips_queued_rpc_after_stop_event(pipeline_async):
    with _running_engine(max_concurrent_batches=2) as engine:
        engine._pipeline_async_enabled = pipeline_async
        rpc_calls: list[str] = []
        orig_rpc = engine.executor.collective_rpc

        def track_rpc(method, *args, **kwargs):
            rpc_calls.append(method)
            return orig_rpc(method, *args, **kwargs)

        engine.executor.collective_rpc = track_rpc  # type: ignore[method-assign]
        task = _RpcTask(method="update_weights", args=(), kwargs={}, deadline=None, unique_reply_rank=None)
        with engine._cv:
            engine._rpc_queue.put(task)
            engine._closed = True
            engine.stop_event.set()
            engine._cv.notify_all()

        engine.close()
        assert "update_weights" not in rpc_calls
        assert isinstance(task.future.exception(timeout=1.0), RuntimeError)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["update_weights", "pause_scheduler"])
async def test_close_during_pp_drain_prevents_queued_rpc_dispatch(method):
    with _running_engine(max_concurrent_batches=2) as engine:
        rpc_calls: list[str] = []
        orig_rpc = engine.executor.collective_rpc
        orig_drain = engine._drain_pending_batches
        orig_retire = engine._retire_ready_results
        draining = threading.Event()
        retiring = threading.Event()
        release_retire = threading.Event()

        def track_rpc(rpc_method, *args, **kwargs):
            rpc_calls.append(rpc_method)
            return orig_rpc(rpc_method, *args, **kwargs)

        def hooked_drain(*, deadline=None):
            draining.set()
            return orig_drain(deadline=deadline)

        def hooked_retire():
            had_pending = bool(engine._pending_batches)
            orig_retire()
            if draining.is_set() and had_pending and not engine._pending_batches and not retiring.is_set():
                retiring.set()
                release_retire.wait(timeout=2.0)

        engine.executor.collective_rpc = track_rpc  # type: ignore[method-assign]
        engine._drain_pending_batches = hooked_drain  # type: ignore[method-assign]
        engine._retire_ready_results = hooked_retire  # type: ignore[method-assign]

        _add_request(engine, "r0")
        await _wait_until(lambda: len(engine.executor.batches) == 1)
        _, pp0, step = engine.executor.batches[0]
        kwargs = {"mode": "keep"} if method == "pause_scheduler" else {}
        rpc_task = asyncio.create_task(engine.async_collective_rpc(method, kwargs=kwargs))
        await _wait_until(draining.is_set)

        pp0.set_result(None)
        step.set_result(_step_output("r0"))
        await _wait_until(retiring.is_set)

        close_thread = threading.Thread(target=engine.close)
        close_thread.start()
        await _wait_until(lambda: engine._closed and engine.stop_event.is_set())
        release_retire.set()
        close_thread.join(timeout=3.0)
        assert not close_thread.is_alive()

        with pytest.raises(RuntimeError, match="shutting down|closed"):
            await asyncio.wait_for(rpc_task, timeout=1.0)
        assert "update_weights" not in rpc_calls
        assert "synchronize_device" not in rpc_calls


@pytest.mark.asyncio
async def test_pipeline_cleanup_uses_all_rank_status_and_bounded_timeout():
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig(
        model="test",
        max_num_seqs=1,
        max_concurrent_batches=2,
        streaming_output=False,
        parallel_config={"pipeline_parallel_size": 2},
    )
    engine.executor = _PipelineExecutor()
    engine.scheduler = StepScheduler()
    engine.scheduler.initialize(engine.od_config)
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
    engine._pipeline_async_enabled = True
    engine._init_runtime_state()
    engine._pipeline_step_timeout_s = 12.5
    recorded: list[tuple[str, dict]] = []

    def fake_rpc(method, **kwargs):
        recorded.append((method, kwargs))
        raise RuntimeError("rank 1 cleanup failed")

    engine.executor.collective_rpc = fake_rpc  # type: ignore[method-assign]
    engine._pending_pipeline_cleanup_ids.add("req-c1")
    with pytest.raises(RuntimeError, match="rank 1 cleanup failed"):
        engine._flush_pipeline_cleanup()

    assert len(recorded) == 1
    method, kwargs = recorded[0]
    assert method == "execute_stepwise"
    assert "unique_reply_rank" not in kwargs
    assert kwargs.get("timeout") == 12.5
    assert "req-c1" in engine._pending_pipeline_cleanup_ids
    assert engine._closed is True
