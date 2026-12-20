# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for the busy-loop-based RPC routing in DiffusionEngine.

These tests guard the invariants established when ``collective_rpc`` was
moved off ``_rpc_lock`` mutual exclusion and onto a queue drained by the
engine's busy-loop thread:

* Only the busy-loop thread ever calls ``executor.collective_rpc`` after
  the loop starts.
* Concurrent ``engine.collective_rpc`` and per-request ``execute_fn``
  invocations never overlap on the executor.
* Results are routed back to the correct caller (sync, async, and
  per-request paths).
* Pending RPCs are failed cleanly on shutdown.
* The bootstrap path (busy loop not yet started) calls the executor
  directly so ``_dummy_run`` keeps working.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from dataclasses import fields as _dc_fields
from types import SimpleNamespace
from typing import Any

import pytest

from vllm_omni.diffusion import diffusion_engine as diffusion_engine_module
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode, _RpcTask
from vllm_omni.diffusion.sched import DiffusionRequestStatus, RequestScheduler
from vllm_omni.diffusion.sched.interface import RequestBatchSamplingParamsKey
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

# Default values for every batch-key field, so SimpleNamespace-based
# sampling_params satisfy ``RequestScheduler._build_sampling_params_key``'s attribute lookups.
_SAMPLING_KEY_DEFAULTS = {f.name: f.default for f in _dc_fields(RequestBatchSamplingParamsKey)}

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


# ───────────────────────────────────────── helpers ─────────────────────────


class _ConcurrencyTrackingExecutor:
    """Fake executor that records every ``collective_rpc`` invocation and
    flags any overlap. Used to assert structural serialization.
    """

    def __init__(self, rpc_delay: float = 0.0):
        self._active = 0
        self._lock = threading.Lock()
        self.max_concurrent = 0
        self.calls: list[dict[str, Any]] = []
        self.thread_ids: set[int] = set()
        self.rpc_delay = rpc_delay
        self.is_failed = False
        self._closed = False
        self.od_config = SimpleNamespace()
        # Pause tests: a call whose gate is registered (by request id, or by
        # method name for ``synchronize_device``) blocks inside the executor
        # until the gate is set; ``version`` tags each call so a test can tell
        # which "weights" a request ran on.
        self.gates: dict[str, threading.Event] = {}
        self.version = "v1"

    def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        unique_reply_rank: int | None = None,
        exec_all_ranks: bool = False,
    ) -> Any:
        with self._lock:
            self._active += 1
            self.max_concurrent = max(self.max_concurrent, self._active)
            self.thread_ids.add(threading.get_ident())
            self.calls.append(
                {
                    "method": method,
                    "args": args,
                    "kwargs": kwargs,
                    "unique_reply_rank": unique_reply_rank,
                    "thread": threading.get_ident(),
                    "version": self.version,
                }
            )
        try:
            if self.rpc_delay:
                time.sleep(self.rpc_delay)
            if method == "synchronize_device":
                gate = self.gates.get(method)
                if gate is not None:
                    gate.wait(timeout=5.0)
                return [None]
            # Distinguish per-request execution from raw RPC by method name.
            if method in {"execute_model", "execute_stepwise", "generate"}:
                # args[0] is the request-like object for execute_model.
                req = args[0] if args else None
                tag = req.request_id if req is not None and hasattr(req, "request_id") else "unknown"
                gate = self.gates.get(tag)
                if gate is not None:
                    gate.wait(timeout=5.0)
                return DiffusionOutput(error=f"result_for_{tag}", finished=True)
            tag = args[0] if args else method
            return DiffusionOutput(error=f"rpc_result_for_{tag}")
        finally:
            with self._lock:
                self._active -= 1

    def execute_request(self, scheduler_output) -> RunnerOutput:
        # Mimic the real MultiprocDiffusionExecutor.execute_request: it
        # forwards a single request through collective_rpc.
        new_req = scheduler_output.scheduled_new_reqs[0]
        req = new_req.req
        result = self.collective_rpc(
            "execute_model",
            args=(req, self.od_config),
            unique_reply_rank=0,
            exec_all_ranks=True,
        )
        return RunnerOutput(
            request_id=req.request_id,
            step_index=None,
            finished=True,
            result=result,
        )

    def shutdown(self) -> None:
        self._closed = True


def _make_request(tag: str):
    sampling_params = dict(_SAMPLING_KEY_DEFAULTS)
    sampling_params["num_inference_steps"] = 1
    sampling_params["extra_args"] = {}
    return SimpleNamespace(
        request_id=tag,
        prompt=f"prompt_{tag}",
        sampling_params=SimpleNamespace(**sampling_params),
        diffusion_kv_requests=None,
    )


def _make_engine_with_loop(
    loop: asyncio.AbstractEventLoop | None,
    rpc_delay: float = 0.0,
    *,
    scheduler: RequestScheduler | None = None,
    start_loop: bool = True,
):
    """Construct a ``DiffusionEngine`` skeleton with a real busy loop.

    The engine is wired with a fake executor that asserts no concurrent
    calls and a real ``RequestScheduler``. ``start_loop=False`` leaves the
    engine in its bootstrap state (no busy-loop thread).
    """
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine._closed = False
    engine.od_config = SimpleNamespace(streaming_output=False)
    engine.executor = _ConcurrencyTrackingExecutor(rpc_delay=rpc_delay)

    sched = scheduler
    if sched is None:
        sched = RequestScheduler()
        sched.initialize(
            OmniDiffusionConfig(max_num_seqs=1, request_batch_max_wait_ms=0.0, diffusion_attention_schedule=None)
        )
    engine.scheduler = sched
    engine.step_execution = False
    engine.supports_request_batch = False
    engine.execution_mode = DiffusionExecutionMode.REQUEST_BATCH
    engine.execute_fn = engine.executor.execute_request

    engine._rpc_lock = threading.RLock()
    engine._cv = threading.Condition(engine._rpc_lock)
    engine._out_streams = {}
    engine._unclaimed_async_outputs = {}
    engine._shutdown_output_futures = {}
    engine._closed = False
    engine.abort_queue = queue.Queue()
    engine._rpc_queue = queue.Queue()
    engine._scheduling_paused = False

    engine.main_loop = loop
    engine.stop_event = threading.Event()
    if not start_loop:
        engine._loop_started = False
        engine.worker_thread = None
        return engine
    engine._loop_started = True
    engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
    engine.worker_thread.start()
    return engine


def _stop_engine(engine: DiffusionEngine) -> None:
    if engine.worker_thread is None:
        return
    for gate in engine.executor.gates.values():
        gate.set()
    with engine._cv:
        engine.stop_event.set()
        engine._cv.notify_all()
    # Race-proof shutdown for the test: drain any RPCs still queued and
    # fail them with the documented shutdown error before the busy loop
    # has a chance to pick them up after its current in-flight call
    # returns. The engine's own ``_fail_pending_rpcs`` then has nothing
    # left to do.
    while True:
        try:
            task = engine._rpc_queue.get_nowait()
        except queue.Empty:
            break
        if not task.future.done():
            task.future.set_exception(RuntimeError("DiffusionEngine is shutting down."))
    engine.worker_thread.join(timeout=5)
    assert not engine.worker_thread.is_alive(), "Busy loop thread did not stop"


async def _consume_final_output(generator):
    final_output = None
    async for output in generator:
        final_output = output
    if final_output is None:
        raise RuntimeError("Diffusion execution finished without output.")
    return final_output


def _start_paced_engine(execute_fn) -> DiffusionEngine:
    """Start a stepwise streaming engine whose busy loop runs ``execute_fn``."""
    from vllm_omni.diffusion.sched import StepScheduler

    scheduler = StepScheduler()
    scheduler.initialize(OmniDiffusionConfig(max_num_seqs=1, diffusion_attention_schedule=None))
    engine = _make_engine_with_loop(asyncio.get_running_loop(), scheduler=scheduler, start_loop=False)
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
    engine.od_config.streaming_output = True
    engine.od_config.max_num_seqs = 1
    engine._streaming_playback = {}
    engine.execute_fn = execute_fn
    engine._loop_started = True
    engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
    engine.worker_thread.start()
    return engine


@pytest.mark.asyncio
async def test_playback_backpressure_bounds_generation_keeps_rpcs_live_and_cleans_up():
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    calls = []
    boundaries = []

    def execute(output):
        request_id = output.scheduled_request_ids[0]
        calls.append(request_id)
        if request_id == "paced":
            boundaries.append(output.interaction_boundaries[request_id])
        chunk = calls.count(request_id)
        return RunnerOutput(
            request_id=request_id,
            step_index=chunk,
            finished=chunk == 3,
            result=DiffusionOutput(chunk_index=chunk - 1, finished=chunk == 3),
            streaming_media_duration=1.0,
            streaming_next_media_duration=1.0,
        )

    engine = _start_paced_engine(execute)
    try:
        request = OmniDiffusionRequest(
            request_id="paced",
            prompt="video",
            sampling_params=OmniDiffusionSamplingParams(num_inference_steps=3, streaming_buffer_seconds=1.75),
        )
        engine.add_request(request)
        queue = engine._out_streams["paced"]
        first = await asyncio.wait_for(queue.get(), 2)
        assert first.chunk_index == 0
        await engine.async_collective_rpc("release_streaming_output", args=("paced", 0))
        # A control round-trip must finish even though generation is blocked.
        await asyncio.wait_for(engine.async_collective_rpc("ping"), 1)
        assert calls == ["paced"]
        await engine.async_collective_rpc("update_streaming_playback", args=("paced", 0.1))
        await asyncio.sleep(0.02)
        assert calls == ["paced"]
        stamp = await engine.async_collective_rpc("track_streaming_interaction", args=("paced", "release"))
        await engine.async_collective_rpc("update_streaming_playback", args=("paced", 0.3))
        await asyncio.sleep(0.02)
        assert calls == ["paced"]
        assert stamp < engine._streaming_playback["paced"].next_ready_at
        await engine.async_collective_rpc("submit_interaction", args=("paced", {"event_id": "release", "event": {}}))
        second = await asyncio.wait_for(queue.get(), 2)
        assert second.chunk_index == 1
        assert calls == ["paced", "paced"]
        assert boundaries[0].window_end_at is None
        assert boundaries[1].window_opened_at == boundaries[0].boundary_at
        assert boundaries[1].window_end_at == pytest.approx(boundaries[0].boundary_at + 1.0)
        assert boundaries[1].boundary_at >= boundaries[1].window_end_at
        assert engine._playback_blocked()
        # Delayed/reordered progress cannot move the playhead backwards.
        await engine.async_collective_rpc("update_streaming_playback", args=("paced", 0.2))
        assert engine._streaming_playback["paced"].played_seconds == 0.3
        engine.abort("paced")
        terminal = await asyncio.wait_for(queue.get(), 2)
        assert terminal.aborted
        assert not engine._streaming_playback
        cleanup = [call for call in engine.executor.calls if call["method"] == "execute_stepwise"]
        assert cleanup[-1]["args"][0].finished_req_ids == {"paced"}
        assert cleanup[-1]["args"][0].scheduled_request_ids == []
        assert calls == ["paced", "paced"]
        # An aborted session must not leave the next request paused.
        engine.add_request(
            OmniDiffusionRequest(
                request_id="next",
                prompt="video",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=3),
            )
        )
        next_queue = engine._out_streams["next"]
        for _ in range(3):
            last = await asyncio.wait_for(next_queue.get(), 2)
        assert last.finished
        assert calls.count("next") == 3
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_ack", [False, True])
async def test_streaming_credit_covers_downstream_consumer_and_final_chunk(explicit_ack):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    calls = []

    def execute(output):
        request_id = output.scheduled_request_ids[0]
        calls.append(request_id)
        return RunnerOutput(
            request_id=request_id,
            step_index=1,
            finished=True,
            result=DiffusionOutput(output=b"four", chunk_index=0),
            streaming_media_duration=0.01,
        )

    engine = _start_paced_engine(execute)
    try:
        for request_id in ("one", "two"):
            engine.add_request(
                OmniDiffusionRequest(
                    request_id=request_id,
                    prompt="video",
                    sampling_params=OmniDiffusionSamplingParams(
                        num_inference_steps=1,
                        streaming_buffer_seconds=1.0,
                        streaming_output_ack=explicit_ack,
                    ),
                )
            )
        stream = engine.get_output_stream("one")
        first = await asyncio.wait_for(anext(stream), 2)
        assert first.streaming_metrics["retained_bytes"] == 4
        await asyncio.wait_for(engine.async_collective_rpc("ping"), 1)
        assert calls == ["one"]
        engine.release_streaming_output("one", 99)
        assert engine._playback_blocked()
        if explicit_ack:
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
            assert engine._playback_blocked()
            engine.release_streaming_output("one", 0)
        else:
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
        second = await asyncio.wait_for(engine._out_streams["two"].get(), 2)
        assert second.finished
        assert calls == ["one", "two"]
        engine.release_streaming_output("two", 0)
        assert not engine._streaming_playback
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("over_limit", [False, True])
@pytest.mark.parametrize("interaction_wait", [False, True])
async def test_streaming_idle_and_oversized_output_release_scheduler(over_limit, interaction_wait):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.utils import StepWait
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    calls = []

    def execute(output):
        request_id = output.scheduled_request_ids[0]
        calls.append(request_id)
        finished = request_id == "next"
        return RunnerOutput(
            request_id=request_id,
            step_index=1,
            finished=finished,
            result=DiffusionOutput(output=b"four", finished=finished),
            wait_for_interaction=StepWait() if interaction_wait and not finished else None,
            streaming_media_duration=0.01,
            streaming_next_media_duration=0.01,
        )

    engine = _start_paced_engine(execute)
    try:
        engine.add_request(
            OmniDiffusionRequest(
                request_id="paced",
                prompt="video",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=4,
                    streaming_buffer_seconds=1.0,
                    streaming_max_output_bytes=3 if over_limit else 4,
                    streaming_idle_timeout_s=0.05,
                ),
            )
        )
        output_queue = engine._out_streams["paced"]
        if not over_limit:
            first = await asyncio.wait_for(output_queue.get(), 2)
            assert not first.finished
            # Repeated zero-progress feedback cannot keep an abandoned output alive.
            for _ in range(3):
                engine.update_streaming_playback("paced", 0.0)
                await asyncio.sleep(0.01)
        terminal = await asyncio.wait_for(output_queue.get(), 2)
        assert terminal.finished
        assert ("streaming_max_output_bytes" if over_limit else "idle timeout") in terminal.error
        assert not engine._streaming_playback
        cleanup = [call for call in engine.executor.calls if call["method"] == "execute_stepwise"]
        assert cleanup[-1]["args"][0].finished_req_ids == {"paced"}
        assert cleanup[-1]["args"][0].scheduled_request_ids == []
        engine.add_request(
            OmniDiffusionRequest(
                request_id="next",
                prompt="video",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
            )
        )
        assert (await asyncio.wait_for(engine._out_streams["next"].get(), 2)).finished
        assert calls == ["paced", "next"]
    finally:
        _stop_engine(engine)


def test_pending_streaming_controls_are_bounded_and_keep_original_ingress_time():
    from vllm_omni.diffusion.diffusion_engine import _StreamingPlayback
    from vllm_omni.diffusion.interaction.types import MAX_PENDING_INTERACTION_EVENTS

    engine = _make_engine_with_loop(None, start_loop=False)
    engine._streaming_playback = {"paced": _StreamingPlayback(1.0)}
    first = engine.track_streaming_interaction("paced", "first")
    assert engine.track_streaming_interaction("paced", "first") == first
    for index in range(MAX_PENDING_INTERACTION_EVENTS - 1):
        engine.track_streaming_interaction("paced", str(index))
    with pytest.raises(ValueError, match="Too many pending interactions"):
        engine.track_streaming_interaction("paced", "overflow")
    engine.track_streaming_interaction("paced", "first", pending=False)
    assert engine.track_streaming_interaction("paced", "accepted-after-release") is not None


def test_internal_pacing_deadline_does_not_start_client_idle_timeout():
    from vllm_omni.diffusion.diffusion_engine import _StreamingPlayback

    engine = _make_engine_with_loop(None, start_loop=False)
    state = _StreamingPlayback(buffer_seconds=1.0, idle_timeout_s=0.01)
    state.pending_boundary = True
    state.next_ready_at = time.monotonic() + 1.0
    engine._streaming_playback = {"paced": state}

    assert engine._playback_blocked()
    assert state.idle_since is None


def test_next_chunk_credit_wait_starts_client_idle_timeout():
    from vllm_omni.diffusion.diffusion_engine import _StreamingPlayback

    engine = _make_engine_with_loop(None, start_loop=False)
    state = _StreamingPlayback(buffer_seconds=1.0, idle_timeout_s=0.01)
    state.generated_seconds = 0.6
    state.next_media_duration = 0.6
    state.pending_boundary = True
    state.next_ready_at = time.monotonic() - 1.0
    engine._streaming_playback = {"paced": state}

    assert engine._playback_blocked()
    assert state.idle_since is not None
    state.idle_since -= state.idle_timeout_s
    engine._expire_streaming_idle()
    assert not engine._streaming_playback


@pytest.mark.parametrize("position", [True, -1, float("nan"), float("inf"), "1"])
def test_playback_feedback_rejects_invalid_positions(position):
    engine = _make_engine_with_loop(None, start_loop=False)
    with pytest.raises(ValueError, match="finite and non-negative"):
        engine.collective_rpc("update_streaming_playback", args=("missing", position))


# ─────────────────────── single-thread invariant ───────────────────────────


@pytest.mark.asyncio
async def test_executor_only_called_from_busy_loop_thread():
    """All executor calls — both per-request and raw RPC — must come from
    the busy-loop thread, never from a caller's thread."""
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    busy_tid = engine.worker_thread.ident
    try:
        # Per-request path
        await _consume_final_output(engine.async_add_req_and_stream_response(_make_request("req1")))
        # Raw RPC path (sync from a worker thread)
        result = await asyncio.to_thread(engine.collective_rpc, "ping", args=("a",), unique_reply_rank=0)
        assert result.error == "rpc_result_for_a"
        # Raw RPC path (async)
        result_async = await engine.async_collective_rpc("ping", args=("b",), unique_reply_rank=0)
        assert result_async.error == "rpc_result_for_b"
    finally:
        _stop_engine(engine)

    # Every recorded call ran on the busy-loop thread.
    assert engine.executor.thread_ids == {busy_tid}, (
        f"executor.collective_rpc must run only on the busy-loop thread "
        f"(expected {{{busy_tid}}}, got {engine.executor.thread_ids})"
    )


@pytest.mark.asyncio
async def test_executor_calls_never_overlap_under_load():
    """Stress: many concurrent ``collective_rpc`` callers + a request must
    never produce overlapping executor calls."""
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop, rpc_delay=0.005)
    try:

        async def _rpc(i: int):
            return await engine.async_collective_rpc("ping", args=(f"x{i}",), unique_reply_rank=0)

        async def _request(i: int):
            return await _consume_final_output(engine.async_add_req_and_stream_response(_make_request(f"r{i}")))

        tasks = [_rpc(i) for i in range(20)] + [_request(i) for i in range(5)]
        results = await asyncio.gather(*tasks)
    finally:
        _stop_engine(engine)

    assert engine.executor.max_concurrent == 1, (
        f"Detected concurrent executor calls (max_concurrent={engine.executor.max_concurrent})"
    )
    # All 25 calls should have a result.
    assert len(results) == 25
    assert all(r is not None for r in results)


# ─────────────────────────── result routing ────────────────────────────────


@pytest.mark.asyncio
async def test_collective_rpc_results_routed_to_correct_caller():
    """Under concurrent calls with distinct args, each caller must get its
    own result back — not another caller's."""
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop, rpc_delay=0.01)
    try:

        async def _call(tag: str):
            res = await engine.async_collective_rpc("ping", args=(tag,), unique_reply_rank=0)
            return tag, res

        tags = [f"t{i}" for i in range(15)]
        results = await asyncio.gather(*[_call(t) for t in tags])
    finally:
        _stop_engine(engine)

    for tag, res in results:
        assert res.error == f"rpc_result_for_{tag}", f"caller for {tag!r} received {res.error!r}"


@pytest.mark.asyncio
async def test_sync_collective_rpc_from_worker_thread():
    """Sync ``collective_rpc`` from non-event-loop threads still receives
    the correct result via the busy loop."""
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    try:
        results: list[Any] = [None] * 8

        def _worker(idx: int):
            results[idx] = engine.collective_rpc("ping", args=(f"s{idx}",), unique_reply_rank=0)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
            assert not t.is_alive()
    finally:
        _stop_engine(engine)

    for i, r in enumerate(results):
        assert r is not None
        assert r.error == f"rpc_result_for_s{i}"


# ─────────────────────────── timeout behaviour ─────────────────────────────


@pytest.mark.asyncio
async def test_collective_rpc_times_out_when_busy_loop_busy():
    """If the busy loop is occupied, ``collective_rpc(timeout=...)`` must
    raise ``TimeoutError`` rather than block indefinitely."""
    loop = asyncio.get_running_loop()
    # 2-second per-RPC delay simulates a busy worker.
    engine = _make_engine_with_loop(loop, rpc_delay=2.0)
    try:
        # Kick off one slow RPC to occupy the busy loop.
        slow = asyncio.create_task(engine.async_collective_rpc("slow", args=("s",), unique_reply_rank=0))
        # Yield so the slow task is enqueued.
        await asyncio.sleep(0.05)

        with pytest.raises(TimeoutError):
            await asyncio.to_thread(
                engine.collective_rpc,
                "ping",
                args=("x",),
                unique_reply_rank=0,
                timeout=0.2,
            )

        # The slow call should still complete normally.
        result = await slow
        assert result.error == "rpc_result_for_s"
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
async def test_async_collective_rpc_times_out_when_busy_loop_busy():
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop, rpc_delay=2.0)
    try:
        slow = asyncio.create_task(engine.async_collective_rpc("slow", args=("s",), unique_reply_rank=0))
        await asyncio.sleep(0.05)

        with pytest.raises(TimeoutError):
            await engine.async_collective_rpc("ping", args=("x",), unique_reply_rank=0, timeout=0.2)

        result = await slow
        assert result.error == "rpc_result_for_s"
    finally:
        _stop_engine(engine)


# ─────────────────────────── shutdown handling ─────────────────────────────


@pytest.mark.asyncio
async def test_pending_rpcs_failed_on_shutdown():
    """Shutdown must fail any RPCs still queued so callers don't hang."""
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop, rpc_delay=0.5)
    try:
        # Start a slow RPC that occupies the busy loop, then queue more.
        in_flight = asyncio.create_task(engine.async_collective_rpc("slow", args=("s",), unique_reply_rank=0))
        await asyncio.sleep(0.05)

        pending = [
            asyncio.create_task(engine.async_collective_rpc("ping", args=(f"p{i}",), unique_reply_rank=0))
            for i in range(3)
        ]
        # Give them a moment to enqueue.
        await asyncio.sleep(0.05)
    finally:
        _stop_engine(engine)

    # The in-flight one finishes normally; pending ones should fail.
    assert (await in_flight).error == "rpc_result_for_s"
    for t in pending:
        with pytest.raises(RuntimeError, match="shutting down"):
            await t


# ─────────────────────────── bootstrap path ────────────────────────────────


def test_collective_rpc_before_loop_starts_calls_executor_directly():
    """When ``_loop_started`` is False (e.g. inside ``_dummy_run`` during
    ``__init__``), ``collective_rpc`` must call the executor synchronously
    on the caller's thread without enqueueing.
    """
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine._closed = False
    engine._loop_started = False
    engine._rpc_lock = threading.RLock()
    engine._cv = threading.Condition(engine._rpc_lock)
    engine.executor = _ConcurrencyTrackingExecutor()

    caller_tid = threading.get_ident()
    result = engine.collective_rpc("ping", args=("boot",), unique_reply_rank=0)

    assert result.error == "rpc_result_for_boot"
    # Critically: ran on the caller's thread, not a busy-loop thread.
    assert engine.executor.thread_ids == {caller_tid}


def test_collective_rpc_before_loop_starts_serializes_concurrent_callers():
    """Regression: between ``__init__`` returning and the first async
    request starting the busy loop, multiple threads may call
    ``collective_rpc`` concurrently. The pre-loop fast-path must
    serialize them so they cannot race on the shared executor MQ pair.
    """
    engine = DiffusionEngine.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine._closed = False
    engine._loop_started = False
    engine._rpc_lock = threading.RLock()
    engine._cv = threading.Condition(engine._rpc_lock)
    # Non-trivial delay forces overlap if the lock is missing.
    engine.executor = _ConcurrencyTrackingExecutor(rpc_delay=0.02)

    n = 8
    results: list[Any] = [None] * n

    def _call(i: int) -> None:
        results[i] = engine.collective_rpc("ping", args=(f"x{i}",), unique_reply_rank=0)

    threads = [threading.Thread(target=_call, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert engine.executor.max_concurrent == 1, "Pre-loop collective_rpc must serialize concurrent callers"
    for i, r in enumerate(results):
        assert r is not None and r.error == f"rpc_result_for_x{i}"


@pytest.mark.asyncio
async def test_cancelled_future_does_not_kill_busy_loop():
    """Regression: if a queued RPC future is cancelled while the executor
    call is in flight, ``_process_rpc_queue`` must not raise
    ``InvalidStateError`` when trying to set the result/exception. Doing
    so would crash the busy-loop thread and stall all later requests.
    """
    loop = asyncio.get_running_loop()
    # Slow executor so we can cancel mid-flight.
    engine = _make_engine_with_loop(loop, rpc_delay=0.3)
    try:
        # Submit an RPC and immediately cancel its future to simulate
        # a sync timeout / asyncio cancellation racing the worker.
        with pytest.raises(TimeoutError):
            await asyncio.to_thread(
                engine.collective_rpc,
                "slow",
                args=("cancelme",),
                unique_reply_rank=0,
                timeout=0.05,
            )
        # Give the busy loop time to finish the in-flight slow call and
        # attempt to set state on the cancelled future.
        await asyncio.sleep(0.5)

        # If the busy loop crashed, this follow-up RPC would hang /
        # never complete. Bound it with a timeout to fail fast.
        result = await asyncio.wait_for(
            engine.async_collective_rpc("ping", args=("after",), unique_reply_rank=0),
            timeout=3.0,
        )
        assert result.error == "rpc_result_for_after"
        assert engine.worker_thread.is_alive()
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
async def test_native_kv_reservation_error_wakes_stream_without_killing_busy_loop(error_type):
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)

    def fail_reservation(*args, **kwargs):
        raise error_type("native allocation bug")

    engine.scheduler._diffusion_kv_manager = SimpleNamespace(
        has_request=lambda request_id: False,
        reserve_request=fail_reservation,
        free_request=lambda request_id: None,
    )
    request = _make_request("kv-error")
    request.diffusion_kv_requests = (object(),)
    try:
        response_stream = engine.async_add_req_and_stream_response(request)
        assert request.request_id in engine._out_streams
        output = await asyncio.wait_for(anext(response_stream), timeout=3.0)
        assert output.error == "native allocation bug"
        assert output.finished
        assert engine.worker_thread.is_alive()
    finally:
        _stop_engine(engine)


# ─────────────────────────── _RpcTask basics ───────────────────────────────


def test_rpc_task_default_future_is_unique_per_instance():
    """Regression: ``_RpcTask.future`` must default to a *new* Future per
    instance, not a shared one (would cross-resolve all callers).
    """
    a = _RpcTask(method="m", args=(), kwargs=None, deadline=None, unique_reply_rank=0)
    b = _RpcTask(method="m", args=(), kwargs=None, deadline=None, unique_reply_rank=0)
    assert a.future is not b.future
    a.future.set_result("a")
    assert not b.future.done()


# ──────────────── busy-loop drains RPCs without scheduler work ─────────────


@pytest.mark.asyncio
async def test_busy_loop_handles_rpc_without_pending_requests():
    """The wait predicate must wake on RPC submissions even when the
    scheduler queue is empty (regression: previously the loop only woke
    on ``has_requests()``).
    """
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    try:
        # No request has been added; only RPC.
        result = await asyncio.wait_for(
            engine.async_collective_rpc("ping", args=("alone",), unique_reply_rank=0),
            timeout=3.0,
        )
        assert result.error == "rpc_result_for_alone"
    finally:
        _stop_engine(engine)


# ──────────────── interleaved RPC + request integrity ──────────────────────


@pytest.mark.asyncio
async def test_rpc_and_request_results_do_not_swap():
    """A concurrent RPC and request execution must each receive their own
    result (regression for the original race the refactor fixed).
    """
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop, rpc_delay=0.02)
    try:
        rpc_task = asyncio.create_task(engine.async_collective_rpc("ping", args=("rpc1",), unique_reply_rank=0))
        req_task = asyncio.create_task(
            _consume_final_output(engine.async_add_req_and_stream_response(_make_request("req1")))
        )
        rpc_res, req_res = await asyncio.gather(rpc_task, req_task)
    finally:
        _stop_engine(engine)

    assert rpc_res.error == "rpc_result_for_rpc1"
    assert req_res.error == "result_for_req1"
    # Belt and braces: never overlapped on the executor.
    assert engine.executor.max_concurrent == 1


# ───────────────────────── scheduler pause (keep) ─────────────────────────


class _GatedAdmissionScheduler(RequestScheduler):
    """Batching wait that only ends when the test opens admission."""

    def __init__(self) -> None:
        super().__init__()
        self.admission_open = threading.Event()

    def get_admission_wait_decision(self, *, now: float, dp_concurrent: bool = False):
        decision = super().get_admission_wait_decision(now=now, dp_concurrent=dp_concurrent)
        return decision.__class__(should_wait=True, deadline=None, max_batch=self.max_num_running_reqs)

    def should_end_admission_wait(self, decision, *, now: float, stable_since: float) -> bool:
        return self.admission_open.is_set()


def _pause(engine: DiffusionEngine, timeout: float | None = None):
    return engine.async_collective_rpc("pause_scheduler", timeout=timeout, kwargs={"mode": "keep"})


def _resume(engine: DiffusionEngine):
    return engine.async_collective_rpc("resume_scheduler")


def _methods(engine: DiffusionEngine) -> list[str]:
    return [call["method"] for call in engine.executor.calls]


def _executed(engine: DiffusionEngine) -> list[tuple[str, str]]:
    return [
        (call["args"][0].request_id, call["version"])
        for call in engine.executor.calls
        if call["method"] == "execute_model"
    ]


def _submit(engine: DiffusionEngine, tag: str) -> asyncio.Task:
    return asyncio.create_task(_consume_final_output(engine.async_add_req_and_stream_response(_make_request(tag))))


async def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_keep_pause_retains_waiting_request_and_serves_control_rpcs():
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    try:
        assert await _pause(engine) is None
        queued = _submit(engine, "queued")
        result = await engine.async_collective_rpc("list_loras", unique_reply_rank=0)
        assert result.error == "rpc_result_for_list_loras"
        await asyncio.sleep(0.05)
        assert engine.scheduler.num_waiting_requests() == 1
        assert _executed(engine) == []
        assert not queued.done()

        await _resume(engine)
        assert (await asyncio.wait_for(queued, 3.0)).error == "result_for_queued"
        assert _methods(engine) == ["synchronize_device", "list_loras", "execute_model"]
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
async def test_step_boundary_pause_publishes_step_progress_before_snapshot_rpc():
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    first_step = threading.Event()
    advance = threading.Event()
    steps: list[int] = []

    def execute(output):
        request_id = output.scheduled_request_ids[0]
        steps.append(len(steps) + 1)
        if len(steps) == 1:
            first_step.set()
            assert advance.wait(timeout=5)
        return RunnerOutput(
            request_id=request_id, step_index=len(steps), finished=len(steps) == 2, result=DiffusionOutput()
        )

    engine = _start_paced_engine(execute)
    pause = None
    try:
        request = OmniDiffusionRequest(
            request_id="snapshot", prompt="image", sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2)
        )
        engine.add_request(request)
        await _wait_until(first_step.is_set)
        pause = asyncio.create_task(
            engine.async_collective_rpc("pause_scheduler", timeout=3, kwargs={"mode": "step_boundary"})
        )
        await _wait_until(lambda: engine._scheduling_paused or pause.done())
        assert not pause.done()
        advance.set()
        await pause
        await engine.async_collective_rpc("export_step_requests", timeout=3)
        assert steps == [1]
        assert request.sampling_params.step_index == 1
        assert _methods(engine) == ["synchronize_device", "export_step_requests"]
        assert engine.executor.calls[-1]["kwargs"]["request_ids"] == ["snapshot"]
        rpc = engine.executor.collective_rpc

        def lose_release_ack(method, **kwargs):
            result = rpc(method, **kwargs)
            if method == "release_step_requests":
                raise TimeoutError("Release ACK lost after worker retired state")
            return result

        engine.executor.collective_rpc = lose_release_ack
        with pytest.raises(TimeoutError, match="RPC call to release_step_requests timed out"):
            await engine.async_collective_rpc("release_step_requests", args=(["snapshot"],), timeout=3)
        with pytest.raises(RuntimeError, match="awaiting step restore"):
            await _resume(engine)
        assert steps == [1]

        entered, reply = threading.Event(), threading.Event()

        def late_restore(method, **kwargs):
            if method == "restore_step_requests":
                entered.set()
                assert reply.wait(3)
            return rpc(method, **kwargs)

        bundle = [{"snapshot": b"state"}]
        engine.executor.collective_rpc = late_restore
        task = asyncio.create_task(engine.async_collective_rpc("restore_step_requests", args=(bundle,), timeout=0.2))
        try:
            await _wait_until(entered.is_set)
            with pytest.raises(TimeoutError):
                await task
        finally:
            reply.set()
            await asyncio.gather(task, return_exceptions=True)

        with pytest.raises(RuntimeError, match="awaiting step restore"):
            await _resume(engine)
        assert steps == [1]
        engine.executor.collective_rpc = rpc
        await engine.async_collective_rpc("restore_step_requests", args=(bundle,), timeout=3)
        assert engine.executor.calls[-1]["kwargs"]["expected_steps"] == {"snapshot": 1}
        await _resume(engine)
        await _wait_until(lambda: steps == [1, 2])
    finally:
        advance.set()
        if pause is not None:
            await asyncio.gather(pause, return_exceptions=True)
        _stop_engine(engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["finish", "reject", "cancel", "timeout", "unconsumed", "reuse"])
async def test_restored_step_output_stream_owns_request(outcome):
    from vllm_omni.diffusion.models.sd3.pipeline_sd3 import get_sd3_pre_process_func
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.lora.manager import RUNTIME_LORA_FINGERPRINT_SIZE

    scheduled = []

    def execute(output):
        assert "continued" not in output.finished_req_ids
        scheduled.append(output)
        result = DiffusionOutput(finished=True, custom_output={"restored": True})
        return RunnerOutput("continued", step_index=2, finished=True, result=result)

    engine = _start_paced_engine(execute)
    engine.od_config.streaming_output = False
    engine.od_config.step_execution = True
    engine.pre_process_func = get_sd3_pre_process_func(engine.od_config)

    class SnapshotPipeline:
        @staticmethod
        def step_request_from_snapshot(payload, *, policy_ref, max_bytes):
            assert payload == b"snapshot" and policy_ref == "policy-1"
            assert max_bytes == 100 - RUNTIME_LORA_FINGERPRINT_SIZE
            return OmniDiffusionRequest(
                request_id="continued",
                prompt="original",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=2, step_index=1, seed=17, max_sequence_length=64
                ),
            )

    engine.od_config.custom_pipeline_args = {"pipeline_class": SnapshotPipeline}
    payload = bytes(RUNTIME_LORA_FINGERPRINT_SIZE) + b"snapshot"
    entered = threading.Event()
    release = threading.Event()
    rpc = engine.executor.collective_rpc

    def restore_rpc(method, **kwargs):
        if method == "restore_step_requests":
            if outcome == "reject":
                raise ValueError("Snapshot rejected by a worker")
            if outcome in ("cancel", "timeout"):
                entered.set()
                assert release.wait(timeout=3)
        return rpc(method, **kwargs)

    engine.executor.collective_rpc = restore_rpc
    if outcome == "reject":
        drain_aborts = engine._process_aborts_queue

        def block_abort_ack():
            if not engine.abort_queue.empty():
                entered.set()
                assert release.wait(timeout=3)
            drain_aborts()

        engine._process_aborts_queue = block_abort_ack

    def open_restore(timeout=3):
        return engine.restore_step_streaming(
            [{"continued": payload}], policy_ref="policy-1", max_bytes=100, timeout=timeout
        )

    async def consume(*, finish=False, timeout=3):
        async with open_restore(timeout) as outputs:
            assert not scheduled
            state = engine.scheduler.get_request_state("continued")
            assert state.sampling_params_key.condition_key == (("text", 64), None)
            args = engine.executor.calls[-1]["kwargs"]
            assert args["expected_steps"] == {"continued": 1}
            assert args["expected_requests"] == {"continued": state.req}
            if finish:
                await _resume(engine)
                final = await asyncio.wait_for(_consume_final_output(outputs), 3)
                assert final[0].request_id == "continued" and final[0].finished
                assert final[0].custom_output == {"restored": True}
                assert "postprocess_time_ms" in final[0].metrics

    task = None
    try:
        await engine.async_collective_rpc("pause_scheduler", timeout=3, kwargs={"mode": "step_boundary"})
        if outcome == "finish":
            with pytest.raises(ValueError, match="identity does not match"):
                async with engine.restore_step_streaming(
                    [{"other": payload}], policy_ref="policy-1", max_bytes=100, timeout=3
                ):
                    pytest.fail("Snapshot with the wrong request key was admitted")
            assert not engine._out_streams and "restore_step_requests" not in _methods(engine)
        if outcome == "reject":
            task = asyncio.create_task(consume())
            await _wait_until(entered.is_set)
            assert not task.done(), "Restore failed before the scheduler acknowledged abort"
            release.set()
            with pytest.raises(ValueError, match="Snapshot rejected"):
                await task
            assert engine.scheduler.get_request_state("continued") is None
            assert not engine._out_streams and "release_step_requests" in _methods(engine)
            engine.executor.collective_rpc = rpc
            await consume(finish=True)
        elif outcome == "cancel":
            task = asyncio.create_task(consume())
            await _wait_until(entered.is_set)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert engine.scheduler.get_request_state("continued") is None
            assert not scheduled
            assert _methods(engine).count("release_step_requests") == 1
            await consume(finish=True)
        elif outcome == "timeout":
            task = asyncio.create_task(consume(timeout=0.2))
            await _wait_until(entered.is_set)
            await asyncio.sleep(0.25)
            assert not task.done(), "Restore timed out before its in-flight worker RPC drained"
            release.set()
            with pytest.raises(TimeoutError, match="restore_step_requests timed out"):
                await task
            assert engine.scheduler.get_request_state("continued") is None
            assert not scheduled
            await consume(finish=True)
        elif outcome == "reuse":
            from contextlib import AsyncExitStack

            async with AsyncExitStack() as replacement:
                async with open_restore() as outputs:
                    await _resume(engine)
                    assert (await asyncio.wait_for(_consume_final_output(outputs), 3))[0].finished
                    assert "continued" not in engine._out_streams
                    await engine.async_collective_rpc("pause_scheduler", timeout=3, kwargs={"mode": "step_boundary"})
                    next_outputs = await replacement.enter_async_context(open_restore())
                await _resume(engine)
                assert (await asyncio.wait_for(_consume_final_output(next_outputs), 3))[0].finished
        else:
            await consume(finish=outcome == "finish")
        await _wait_until(lambda: engine.scheduler.get_request_state("continued") is None)
        assert not engine._out_streams
        if outcome in ("finish", "reject", "reuse", "cancel", "timeout"):
            assert len(scheduled) == (2 if outcome == "reuse" else 1)
            assert all(not output.scheduled_new_reqs for output in scheduled)
            assert all(output.scheduled_cached_reqs.request_ids == ["continued"] for output in scheduled)
        else:
            assert not scheduled
            assert "release_step_requests" in _methods(engine)
            await engine.async_collective_rpc("resume_scheduler", timeout=3)
    finally:
        release.set()
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        _stop_engine(engine)


@pytest.mark.asyncio
async def test_keep_pause_acks_after_running_batch_and_freezes_queue():
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    gate = engine.executor.gates["A"] = threading.Event()
    try:
        a = _submit(engine, "A")
        await _wait_until(lambda: _executed(engine) == [("A", "v1")])
        b = _submit(engine, "B")
        await _wait_until(lambda: engine.scheduler.num_waiting_requests() == 1)

        pause = asyncio.create_task(_pause(engine))
        await asyncio.sleep(0.1)
        assert not pause.done()

        gate.set()
        await asyncio.wait_for(pause, 3.0)
        assert _methods(engine) == ["execute_model", "synchronize_device"]
        assert (await asyncio.wait_for(a, 3.0)).error == "result_for_A"
        assert engine.scheduler.num_waiting_requests() == 1
        assert not b.done()

        engine.executor.version = "v2"
        await _resume(engine)
        assert (await asyncio.wait_for(b, 3.0)).error == "result_for_B"
        assert _executed(engine) == [("A", "v1"), ("B", "v2")]
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
async def test_keep_pause_ack_does_not_release_later_rpcs_before_the_batch_is_emitted():
    """A pause ACK must not open the queue to RPCs that touch device memory
    (sleep) before the batch that just ran has been delivered.
    """
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    barrier_gate = engine.executor.gates["synchronize_device"] = threading.Event()
    methods_at_emit: list[list[str]] = []
    emit_outputs = engine._emit_outputs

    def _recording_emit(*args, **kwargs):
        methods_at_emit.append(_methods(engine))
        return emit_outputs(*args, **kwargs)

    engine._emit_outputs = _recording_emit
    try:
        gate = engine.executor.gates["A"] = threading.Event()
        a = _submit(engine, "A")
        await _wait_until(lambda: _executed(engine) == [("A", "v1")])
        pause = asyncio.create_task(_pause(engine))
        await _wait_until(lambda: engine._scheduling_paused)
        gate.set()
        # The barrier holds the busy loop inside the post-execute RPC drain,
        # so the sleep is queued before the pause ACK is published.
        await _wait_until(lambda: "synchronize_device" in _methods(engine))
        sleep_rpc = asyncio.create_task(engine.async_collective_rpc("handle_sleep_task", args=("t",)))
        await _wait_until(lambda: not engine._rpc_queue.empty())
        barrier_gate.set()

        await asyncio.wait_for(pause, 3.0)
        assert (await asyncio.wait_for(a, 3.0)).error == "result_for_A"
        assert (await asyncio.wait_for(sleep_rpc, 3.0)).error == "rpc_result_for_t"
    finally:
        _stop_engine(engine)

    assert _methods(engine) == ["execute_model", "synchronize_device", "handle_sleep_task"]
    assert methods_at_emit and "handle_sleep_task" not in methods_at_emit[0]


@pytest.mark.asyncio
async def test_timed_out_pause_still_ends_the_drain_before_the_batch_is_emitted():
    """A pause whose caller already gave up is still a drain barrier: its
    cancelled task must not let a later RPC run before the batch is emitted.
    """
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    methods_at_emit: list[list[str]] = []
    emit_outputs = engine._emit_outputs

    def _recording_emit(*args, **kwargs):
        methods_at_emit.append(_methods(engine))
        return emit_outputs(*args, **kwargs)

    engine._emit_outputs = _recording_emit
    try:
        gate = engine.executor.gates["A"] = threading.Event()
        a = _submit(engine, "A")
        await _wait_until(lambda: _executed(engine) == [("A", "v1")])

        # The caller times out while A is still executing: the pause future is
        # cancelled, but its task stays queued ahead of the sleep.
        with pytest.raises(TimeoutError):
            await _pause(engine, timeout=0.1)
        sleep_rpc = asyncio.create_task(engine.async_collective_rpc("handle_sleep_task", args=("t",)))
        await _wait_until(lambda: engine._rpc_queue.qsize() == 2)
        gate.set()

        assert (await asyncio.wait_for(a, 3.0)).error == "result_for_A"
        assert (await asyncio.wait_for(sleep_rpc, 3.0)).error == "rpc_result_for_t"
    finally:
        _stop_engine(engine)

    assert _methods(engine) == ["execute_model", "handle_sleep_task"]
    assert methods_at_emit and "handle_sleep_task" not in methods_at_emit[0]


@pytest.mark.asyncio
async def test_pause_rejects_unsupported_modes_without_closing_the_gate():
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    try:
        for kwargs in ({"mode": "abort"}, {"mode": "wait"}, {}):
            with pytest.raises(ValueError):
                await engine.async_collective_rpc("pause_scheduler", kwargs=kwargs)
        engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        with pytest.raises(NotImplementedError):
            await _pause(engine)
        engine.execution_mode = DiffusionExecutionMode.REQUEST_BATCH

        assert (await asyncio.wait_for(_submit(engine, "still-runs"), 3.0)).error == "result_for_still-runs"
        assert _methods(engine) == ["execute_model"]
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
async def test_keep_pause_during_batching_wait_holds_the_batch():
    loop = asyncio.get_running_loop()
    sched = _GatedAdmissionScheduler()
    sched.initialize(
        OmniDiffusionConfig(max_num_seqs=4, request_batch_max_wait_ms=1000.0, diffusion_attention_schedule=None)
    )
    engine = _make_engine_with_loop(loop, scheduler=sched)
    try:
        waiting = _submit(engine, "W")
        await _wait_until(lambda: engine.scheduler.num_waiting_requests() == 1)
        await asyncio.sleep(0.05)

        await asyncio.wait_for(_pause(engine), 3.0)
        assert _methods(engine) == ["synchronize_device"]
        assert engine.scheduler.num_waiting_requests() == 1

        await _resume(engine)
        await asyncio.sleep(0.05)
        assert _executed(engine) == []
        sched.admission_open.set()
        assert (await asyncio.wait_for(waiting, 3.0)).error == "result_for_W"
    finally:
        sched.admission_open.set()
        _stop_engine(engine)


@pytest.mark.parametrize("fill_batch", [False, True], ids=["stable-window", "batch-full"])
def test_abort_during_batching_wait_is_never_dispatched(monkeypatch, fill_batch: bool) -> None:
    scheduler = RequestScheduler()
    scheduler.initialize(
        OmniDiffusionConfig(max_num_seqs=2, request_batch_max_wait_ms=500.0, diffusion_attention_schedule=None)
    )
    engine = _make_engine_with_loop(None, scheduler=scheduler, start_loop=False)
    now = 0.0
    interrupted = False
    waves: list[list[str]] = []

    def submit(request_id: str) -> asyncio.Queue[DiffusionOutput]:
        request = _make_request(request_id)
        request.sampling_params.emit_request_lifecycle = True
        scheduler.add_request(request)
        output: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
        engine._out_streams[request_id] = output
        return output

    cancelled = submit("cancelled")
    peer = None

    def wait(timeout=None):
        nonlocal interrupted, now, peer
        if interrupted:
            assert not scheduler.has_requests()
            engine.stop_event.set()
            return
        interrupted = True
        assert scheduler.get_request_state("cancelled").status == DiffusionRequestStatus.WAITING
        engine.abort("cancelled")
        if fill_batch:
            peer = submit("peer")
        else:
            now = 0.125

    def execute(scheduled):
        request_ids = scheduled.scheduled_request_ids
        waves.append(list(request_ids))
        return BatchRunnerOutput.from_list(
            [RunnerOutput(request_id=rid, finished=True, result=DiffusionOutput(output=rid)) for rid in request_ids]
        )

    monkeypatch.setattr(
        diffusion_engine_module, "time", SimpleNamespace(monotonic=lambda: now, perf_counter=time.perf_counter)
    )
    monkeypatch.setattr(engine._cv, "wait", wait)
    monkeypatch.setattr(engine, "execute_fn", execute)
    engine._busy_loop()

    assert waves == ([["peer"]] if fill_batch else [])
    terminal = cancelled.get_nowait()
    assert terminal.finished and terminal.aborted and not terminal.request_started
    assert cancelled.empty()
    assert scheduler.get_request_state("cancelled") is None
    if fill_batch:
        assert peer is not None
        started = peer.get_nowait()
        assert started.request_started and not started.finished
        completed = peer.get_nowait()
        assert completed.finished and not completed.aborted and completed.output == "peer"
        assert peer.empty()
        assert scheduler.get_request_state("peer") is None


@pytest.mark.asyncio
async def test_pause_timeout_leaves_gate_closed_until_explicit_resume():
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    gate = engine.executor.gates["A"] = threading.Event()
    try:
        a = _submit(engine, "A")
        await _wait_until(lambda: _executed(engine) == [("A", "v1")])
        b = _submit(engine, "B")
        await _wait_until(lambda: engine.scheduler.num_waiting_requests() == 1)

        with pytest.raises(TimeoutError):
            await _pause(engine, timeout=0.1)
        gate.set()
        assert (await asyncio.wait_for(a, 3.0)).error == "result_for_A"
        await asyncio.sleep(0.1)
        assert _executed(engine) == [("A", "v1")]
        assert not b.done()

        await _resume(engine)
        assert (await asyncio.wait_for(b, 3.0)).error == "result_for_B"
        assert "synchronize_device" not in _methods(engine)
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
async def test_repeated_pause_and_resume_are_idempotent():
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    try:
        await _resume(engine)
        await _pause(engine)
        await _pause(engine)
        queued = _submit(engine, "Q")
        await asyncio.sleep(0.05)
        assert _executed(engine) == []
        await _resume(engine)
        await _resume(engine)
        assert (await asyncio.wait_for(queued, 3.0)).error == "result_for_Q"
        assert _methods(engine) == ["synchronize_device", "synchronize_device", "execute_model"]
    finally:
        _stop_engine(engine)


@pytest.mark.asyncio
async def test_abort_of_waiting_request_while_paused_delivers_terminal():
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    try:
        await _pause(engine)
        b = _submit(engine, "B")
        await _wait_until(lambda: engine.scheduler.num_waiting_requests() == 1)
        engine.abort("B")

        result = await asyncio.wait_for(b, 3.0)
        assert result.aborted is True
        assert engine.scheduler.get_request_state("B") is None
        assert _executed(engine) == []

        await _resume(engine)
        assert (await asyncio.wait_for(_submit(engine, "C"), 3.0)).error == "result_for_C"
        assert _executed(engine) == [("C", "v1")]
        assert engine.worker_thread.is_alive()
    finally:
        _stop_engine(engine)


def test_pause_and_resume_before_loop_starts_use_engine_local_path():
    engine = _make_engine_with_loop(None, start_loop=False)

    assert engine.collective_rpc("pause_scheduler", kwargs={"mode": "keep"}) is None
    assert _methods(engine) == ["synchronize_device"]

    assert engine.collective_rpc("resume_scheduler") is None
    assert engine.add_req_and_wait_for_response(_make_request("X")).error == "result_for_X"
    assert _executed(engine) == [("X", "v1")]


@pytest.mark.asyncio
async def test_requests_without_pause_never_trigger_the_barrier():
    loop = asyncio.get_running_loop()
    engine = _make_engine_with_loop(loop)
    try:
        first = await asyncio.wait_for(_submit(engine, "r1"), 3.0)
        await engine.async_collective_rpc("ping", args=("p",), unique_reply_rank=0)
        second = await asyncio.wait_for(_submit(engine, "r2"), 3.0)
    finally:
        _stop_engine(engine)

    assert (first.error, second.error) == ("result_for_r1", "result_for_r2")
    assert _methods(engine) == ["execute_model", "ping", "execute_model"]


@pytest.mark.asyncio
@pytest.mark.parametrize("retain_consumer", [False, True])
async def test_busy_loop_releases_delivered_output_without_mutating_consumers(retain_consumer: bool) -> None:
    import weakref

    class Payload:
        pass

    first_ref: weakref.ReferenceType[Payload] | None = None

    def execute(scheduled):
        nonlocal first_ref
        request_id = scheduled.scheduled_request_ids[0]
        if request_id == "second":
            assert first_ref is not None
            assert (first_ref() is not None) == retain_consumer
        payload = Payload()
        if request_id == "first":
            first_ref = weakref.ref(payload)
        return RunnerOutput(
            request_id=request_id, step_index=None, finished=True, result=DiffusionOutput(output=payload)
        )

    engine = _make_engine_with_loop(asyncio.get_running_loop(), start_loop=False)
    engine.execute_fn = execute
    engine._loop_started = True
    engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
    engine.worker_thread.start()
    try:
        engine.add_request(_make_request("first"))
        first = await asyncio.wait_for(_consume_final_output(engine.get_output_stream("first")), 5)
        assert first_ref is not None
        assert first.output is first_ref()
        if not retain_consumer:
            del first
        engine.add_request(_make_request("second"))
        second = await asyncio.wait_for(_consume_final_output(engine.get_output_stream("second")), 5)
        assert second.error is None
        if retain_consumer:
            assert first.output is first_ref(), "delivery must not clear consumer-owned storage"
            del first
        assert first_ref() is None
    finally:
        _stop_engine(engine)
