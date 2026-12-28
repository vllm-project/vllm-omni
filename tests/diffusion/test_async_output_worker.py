# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for WorkerProc async output logic."""

import contextlib
import errno
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import numpy as np
import pytest
import torch

import vllm_omni.diffusion.ipc as diffusion_ipc
from vllm_omni.diffusion.data import (
    AsyncDiffusionOutput,
    AsyncOutputKind,
    DiffusionOutput,
    OmniACK,
)
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoValueRange,
)
from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _WorkerWithDevice:
    def __init__(self, device: torch.device) -> None:
        self.device = device


def _make_worker_proc(step_execution=False):
    """Create a minimal WorkerProc-like object with async output state."""
    proc = object.__new__(WorkerProc)
    proc.od_config = MagicMock()
    proc.od_config.step_execution = step_execution
    proc.od_config.video_output_transport = SimpleNamespace(enable_registered_shm=False)
    proc.gpu_id = 0
    proc.worker = _WorkerWithDevice(torch.device("cpu", 0))
    proc.result_mq = MagicMock()
    proc._running = True
    proc._async_output_queue = queue.Queue() if not step_execution else None
    proc._async_output_thread = None
    proc._async_output_done = threading.Condition()
    proc._async_output_pending = 0
    proc._chunk_output_pending = 0
    proc._result_mq_lock = threading.Lock()
    return proc


class _OverlapDetectingQueue:
    """Fails if two threads are inside enqueue() at the same time.

    Mirrors vLLM's MessageQueue, whose acquire_write() reads current_idx,
    writes that block, then advances it. Overlapping writers can target the
    same ring block and silently drop a message.
    """

    def __init__(self):
        self._active = 0
        self._guard = threading.Lock()
        self.overlaps = 0
        self.messages = []

    def enqueue(self, msg, timeout=None):
        with self._guard:
            self._active += 1
            if self._active > 1:
                self.overlaps += 1
        time.sleep(0.001)  # widen the window a real ring-buffer write would have
        with self._guard:
            self.messages.append(msg)
            self._active -= 1


class TestResultQueueSingleWriter:
    """Worker must serialize writes to the single-writer result queue."""

    def test_concurrent_enqueues_do_not_overlap(self):
        proc = _make_worker_proc(step_execution=False)
        detector = _OverlapDetectingQueue()
        proc.result_mq = detector

        def writer(tag):
            for i in range(20):
                proc._enqueue_result(f"{tag}-{i}")

        threads = [threading.Thread(target=writer, args=(tag,)) for tag in ("compute", "output")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert detector.overlaps == 0, f"{detector.overlaps} overlapping writes to result_mq"
        assert len(detector.messages) == 40


class TestGenerateAsyncOutputId:
    """Test _generate_async_output_id uniqueness."""

    def test_returns_hex_string(self):
        id1 = WorkerProc._generate_async_output_id()
        assert isinstance(id1, str)
        assert len(id1) == 32  # uuid4 hex is 32 chars

    def test_ids_are_unique(self):
        ids = {WorkerProc._generate_async_output_id() for _ in range(100)}
        assert len(ids) == 100


class TestReturnResultAsyncPath:
    """Test _return_result in request-mode (step_execution=False)."""

    def test_omni_ack_bypasses_async_path(self):
        """OmniACK should always use sync path regardless of step_execution."""
        proc = _make_worker_proc(step_execution=False)
        ack = OmniACK(task_id="task1", status="done")

        proc._return_result(ack)
        proc.result_mq.enqueue.assert_called_once_with(ack)
        assert proc._async_output_queue.empty()  # nothing enqueued for bg thread

    def test_diffusion_output_triggers_async_path(self, mocker):
        """DiffusionOutput in request-mode should enqueue compute_done + bg work."""
        proc = _make_worker_proc(step_execution=False)

        mock_platform = mocker.MagicMock()
        mock_platform.record_device_event.return_value = MagicMock()
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform",
            mock_platform,
        )

        output = DiffusionOutput(output="data")
        proc._return_result(output, rpc_id="1")

        # Should have enqueued COMPUTE_DONE to result_mq
        enqueued_msg = proc.result_mq.enqueue.call_args[0][0]
        assert isinstance(enqueued_msg, AsyncDiffusionOutput)
        assert enqueued_msg.kind == AsyncOutputKind.COMPUTE_DONE
        assert enqueued_msg.rpc_id == "1"
        assert enqueued_msg.async_output_id is not None

        # Should have placed work item in async_output_queue
        assert not proc._async_output_queue.empty()
        item = proc._async_output_queue.get_nowait()
        assert item[0] is output
        assert item[1] == enqueued_msg.async_output_id

    def test_batch_runner_output_triggers_async_path(self, mocker):
        """BatchRunnerOutput in request-mode should also go through async path."""
        proc = _make_worker_proc(step_execution=False)

        mock_platform = mocker.MagicMock()
        mock_platform.record_device_event.return_value = MagicMock()
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform",
            mock_platform,
        )

        batch = BatchRunnerOutput(
            runner_outputs=[RunnerOutput(request_id="r1", finished=True)],
        )
        proc._return_result(batch)

        enqueued_msg = proc.result_mq.enqueue.call_args[0][0]
        assert isinstance(enqueued_msg, AsyncDiffusionOutput)
        assert enqueued_msg.kind == AsyncOutputKind.COMPUTE_DONE

    def test_none_result_mq_skips_all_paths(self):
        """If result_mq is None, _return_result should do nothing."""
        proc = _make_worker_proc(step_execution=False)
        proc.result_mq = None

        proc._return_result(DiffusionOutput())
        # No crash, no enqueue attempted


class TestReturnResultSyncPath:
    """Test _return_result in step-execution mode (sync)."""

    def test_diffusion_output_uses_sync_path_when_step_execution(self, mocker):
        """In step_execution mode, DiffusionOutput goes through sync SHM pack."""
        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = None  # step mode doesn't have async queue

        mock_pack = mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
        )
        output = DiffusionOutput(output="data")
        proc._return_result(output)

        mock_pack.assert_called_once_with(output)
        proc.result_mq.enqueue.assert_called_once_with(output)

    @pytest.mark.parametrize("end", ["shutdown", "terminal", "empty", "failure", "cancel"])
    def test_step_releases_prefetch_without_invalidating_video(self, monkeypatch, end):
        proc = _make_worker_proc(step_execution=True)
        proc.worker = MagicMock()
        proc.mq = None
        monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30))
        monkeypatch.setattr(diffusion_ipc.os, "posix_fallocate", lambda *_: None, raising=False)
        rgb = np.full((3, 384, 384, 3), 42, dtype=np.uint8)
        proc._video_shm = diffusion_ipc.StreamingVideoSHM()
        try:
            proc._return_result(DiffusionOutput(output={"video": rgb}, finished=False))
            packed = proc.result_mq.enqueue.call_args.args[0]
            assert packed.output["video"]["borrow_on_unpack"]
            diffusion_ipc.unpack_diffusion_output_shm(packed)
            prepared = proc._video_shm._pending.result(timeout=5)
            rpc = {"method": "execute_stepwise", "output_rank": 0}
            proc.worker.execute_method.return_value = BatchRunnerOutput([RunnerOutput(request_id="req")])
            proc._execute_rpc(rpc)
            assert proc._video_shm._pending.result() is prepared

            if end == "cancel":
                proc.worker.execute_method.return_value = None
                proc._execute_rpc({"method": "release_step_requests", "args": (["req"],), "output_rank": 0})
            elif end == "failure":
                proc.worker.execute_method.side_effect = RuntimeError("failed step")
                with pytest.raises(RuntimeError, match="failed step"):
                    proc._execute_rpc(rpc)
            elif end in ("terminal", "empty"):
                steps = [RunnerOutput(request_id="req", finished=True)] if end == "terminal" else []
                proc.worker.execute_method.return_value = BatchRunnerOutput(steps)
                proc._execute_rpc(rpc)
            if end != "shutdown":
                assert proc._video_shm._pending is None
        finally:
            proc.shutdown()
        assert proc._video_shm._pending is None and prepared.buf is None
        with pytest.raises(FileNotFoundError):
            diffusion_ipc.shared_memory.SharedMemory(name=prepared.name)
        np.testing.assert_array_equal(packed.output["video"], rgb)

    def test_media_contract_error_is_not_sent_as_an_unpacked_result(self, mocker):
        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = None
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
            side_effect=ValueError("media was not prepared"),
        )

        with pytest.raises(ValueError, match="media was not prepared"):
            proc._return_result(DiffusionOutput())

        proc.result_mq.enqueue.assert_not_called()

    def test_media_packing_memory_failure_is_reraised_for_typed_media(self, mocker):
        """A non-ValueError packing failure on typed media must re-raise, not
        swallow it and enqueue a half-packed payload."""
        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = None
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
            side_effect=RuntimeError("SHM pack out of memory"),
        )

        output = DiffusionOutput(media=MagicMock(spec=DiffusionMediaOutput))
        with pytest.raises(RuntimeError, match="SHM pack out of memory"):
            proc._return_result(output)

        proc.result_mq.enqueue.assert_not_called()

    def test_media_packing_failure_is_reraised_for_dp_container(self, mocker):
        """Container dispatch and typed-media failure detection share a walker."""
        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = None
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
            side_effect=RuntimeError("SHM pack out of memory"),
        )

        output = DiffusionOutput(media=MagicMock(spec=DiffusionMediaOutput))
        tagged_output = {"dp_rank": 0, "output": output}
        with pytest.raises(RuntimeError, match="SHM pack out of memory"):
            proc._return_result(tagged_output)

        proc.result_mq.enqueue.assert_not_called()

    def test_step_rpc_reports_enospc_without_enqueuing_raw_batch(self, mocker):
        proc = _make_worker_proc(step_execution=True)
        proc.worker = MagicMock()
        output = DiffusionOutput(output=np.zeros((3, 384, 384, 3), dtype=np.uint8), finished=False)
        proc.worker.execute_method.return_value = BatchRunnerOutput([RunnerOutput(request_id="req", result=output)])
        proc.mq = MagicMock()
        proc.mq.dequeue.side_effect = [
            {"type": "rpc", "method": "execute_stepwise", "output_rank": 0, "wave_id": 7},
            {"type": "shutdown"},
        ]
        error = OSError(errno.ENOSPC, "full tmpfs")
        reserve = mocker.patch.object(diffusion_ipc.os, "posix_fallocate", side_effect=error, create=True)
        with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as proc._video_shm:
            proc._worker_busy_loop()

        reserve.assert_called_once()
        proc.result_mq.enqueue.assert_called_once_with({"status": "error", "error": str(error), "wave_id": 7})

    def test_legacy_output_other_packing_failures_still_enqueue(self, mocker):
        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = None
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
            side_effect=RuntimeError("SHM pack out of memory"),
        )

        proc._return_result(DiffusionOutput(output="data"))

        # Legacy path: warning logged, output still enqueued once.
        proc.result_mq.enqueue.assert_called_once_with(DiffusionOutput(output="data"))

    def test_non_diffusion_output_skips_async_in_request_mode(self, mocker):
        """Non-DiffusionOutput/BatchRunnerOutput in request mode uses sync path."""
        proc = _make_worker_proc(step_execution=False)

        mock_pack = mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
        )
        # A plain dict is neither DiffusionOutput nor BatchRunnerOutput
        output = {"type": "other"}
        proc._return_result(output)

        mock_pack.assert_called_once_with(output)
        proc.result_mq.enqueue.assert_called_once_with(output)


class TestAsyncOutputLoopLogic:
    """Test _async_output_loop background thread logic (mocked, no device)."""

    def test_bg_thread_enqueues_output_ready_after_pack(self, mocker):
        """The real _async_output_loop packs via SHM with d2h_stream and
        enqueues an OUTPUT_READY message."""
        import threading
        import time

        proc = _make_worker_proc(step_execution=False)

        mock_pack = mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
        )
        # Mock torch to avoid device initialization
        mock_torch = mocker.MagicMock()
        mock_stream = mocker.MagicMock()
        mock_torch.Stream.return_value = mock_stream
        mock_torch.accelerator.current_accelerator.return_value.type = "cpu"
        mock_torch.device.return_value = mocker.MagicMock()
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.torch",
            mock_torch,
        )

        output = DiffusionOutput(output="data")
        gpu_event = mocker.MagicMock()
        proc._async_output_queue.put((output, "abc123", gpu_event))

        # Run the real _async_output_loop in a background thread.
        t = threading.Thread(target=proc._async_output_loop, daemon=True)
        t.start()

        # Give the loop time to process, then send the shutdown sentinel.
        time.sleep(0.5)
        proc._async_output_queue.put(None)
        t.join(timeout=2.0)

        mock_pack.assert_called()
        # Verify an OUTPUT_READY with the correct async_output_id was enqueued.
        output_ready_enqueued = any(
            c[0][0].kind == AsyncOutputKind.OUTPUT_READY and c[0][0].async_output_id == "abc123"
            for c in proc.result_mq.enqueue.call_args_list
        )
        assert output_ready_enqueued, "Expected OUTPUT_READY with async_output_id='abc123' in enqueue calls"

    def test_late_field_failure_sends_error_without_partial_payload_or_shm_leak(
        self,
        mocker,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from multiprocessing import shared_memory

        proc = _make_worker_proc(step_execution=False)
        media = DiffusionMediaOutput(
            video=VideoMediaOutput(
                tensor=torch.zeros(1, 3, 2, 4, 5),
                spec=VideoTensorSpec(
                    layout=VideoTensorLayout.BCTHW,
                    encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                    value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
                ),
            ),
            prepared_for_transport=True,
        )
        output = DiffusionOutput(media=media, trajectory_latents=torch.ones(30))
        original_latents = output.trajectory_latents

        real_array_to_shm = diffusion_ipc._array_to_shm
        created_handles: list[dict[str, object]] = []

        def _fail_on_second(array):
            if created_handles:
                raise RuntimeError("late-field packing failure")
            handle = real_array_to_shm(array)
            created_handles.append(handle)
            return handle

        monkeypatch.setattr(diffusion_ipc, "_SHM_TENSOR_THRESHOLD", 1)
        monkeypatch.setattr(diffusion_ipc, "_array_to_shm", _fail_on_second)

        def _pack_without_stream(value, d2h_stream=None):
            # The worker loop behavior is under test here. CPU tensors avoid
            # introducing a device dependency into this unit test.
            del d2h_stream
            return diffusion_ipc.pack_diffusion_output_shm(value)

        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
            side_effect=_pack_without_stream,
        )
        mock_torch = mocker.MagicMock()
        mock_torch.accelerator.current_accelerator.return_value.type = "cpu"
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.torch", mock_torch)

        proc._async_output_queue.put((output, "late-failure", None))
        proc._async_output_queue.put(None)
        proc._async_output_loop()

        messages = [call.args[0] for call in proc.result_mq.enqueue.call_args_list]
        assert len(messages) == 1
        assert messages[0].kind is AsyncOutputKind.OUTPUT_READY
        assert messages[0].async_output_id == "late-failure"
        assert messages[0].error == "Background D2H/SHM packing failed"
        assert messages[0].output is None
        assert output.media is media
        assert output.trajectory_latents is original_latents
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=str(created_handles[0]["name"]))


class TestAsyncOutputLoopStreamDevice:
    """The D2H stream must live on the device the worker selected."""

    @staticmethod
    def _make_mock_torch(mocker, *, current_device_index: int = 0) -> MagicMock:
        mock_torch = mocker.MagicMock()
        mock_torch.device = torch.device
        mock_torch.accelerator.current_accelerator.return_value.type = "cpu"
        mock_torch.accelerator.current_device_index.return_value = current_device_index
        return mock_torch

    @classmethod
    def _run_loop(cls, mocker, proc: WorkerProc, mock_torch: MagicMock | None = None) -> MagicMock:
        if mock_torch is None:
            mock_torch = cls._make_mock_torch(mocker)
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.torch", mock_torch)

        proc._async_output_queue.put(None)
        proc._async_output_loop()
        return mock_torch.Stream

    def test_uses_worker_device_when_it_differs_from_gpu_id(self, mocker):
        # e.g. a platform whose worker selects device index 0 in every process.
        proc = _make_worker_proc(step_execution=False)
        proc.gpu_id = 1
        proc.worker = _WorkerWithDevice(torch.device("cpu", 0))

        stream_cls = self._run_loop(mocker, proc)

        stream_cls.assert_called_once_with(device=torch.device("cpu", 0))

    def test_uses_indexed_accelerator_device_without_current_device_index(self, mocker):
        proc = _make_worker_proc(step_execution=False)
        proc.gpu_id = 0
        proc.worker = _WorkerWithDevice(torch.device("cuda", 1))
        mock_torch = self._make_mock_torch(mocker)

        stream_cls = self._run_loop(mocker, proc, mock_torch)

        stream_cls.assert_called_once_with(device=torch.device("cuda", 1))
        mock_torch.accelerator.current_device_index.assert_not_called()

    def test_resolves_unindexed_accelerator_device_via_current_device_index(self, mocker):
        proc = _make_worker_proc(step_execution=False)
        proc.gpu_id = 1
        proc.worker = _WorkerWithDevice(torch.device("privateuseone"))
        mock_torch = self._make_mock_torch(mocker, current_device_index=0)

        stream_cls = self._run_loop(mocker, proc, mock_torch)

        stream_cls.assert_called_once_with(device=torch.device("privateuseone", 0))
        mock_torch.accelerator.current_device_index.assert_called_once_with()

    def test_uses_unindexed_cpu_device_without_current_device_index(self, mocker):
        proc = _make_worker_proc(step_execution=False)
        proc.worker = _WorkerWithDevice(torch.device("cpu"))
        mock_torch = self._make_mock_torch(mocker)

        stream_cls = self._run_loop(mocker, proc, mock_torch)

        stream_cls.assert_called_once_with(device=torch.device("cpu"))
        mock_torch.accelerator.current_device_index.assert_not_called()


class TestDrainAsyncOutputs:
    """Async outputs must finish packing before device memory is released."""

    def test_drain_returns_immediately_when_nothing_in_flight(self):
        proc = _make_worker_proc(step_execution=False)

        assert proc.drain_async_outputs(timeout=0.01) is True

    def test_return_result_keeps_output_pending_until_loop_completes(self, mocker):
        """_return_result marks work pending; the bg loop clears it."""
        proc = _make_worker_proc(step_execution=False)

        mock_platform = mocker.MagicMock()
        mock_platform.record_device_event.return_value = MagicMock()
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform",
            mock_platform,
        )
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm")
        mock_torch = mocker.MagicMock()
        mock_torch.accelerator.current_accelerator.return_value.type = "cpu"
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.torch", mock_torch)

        proc._return_result(DiffusionOutput(output="data"), rpc_id="1")

        # Packing has not run yet, so a sleep here would free tensors in flight.
        assert proc._async_output_pending == 1
        assert proc.drain_async_outputs(timeout=0.05) is False

        thread = threading.Thread(target=proc._async_output_loop, daemon=True)
        thread.start()
        try:
            assert proc.drain_async_outputs(timeout=5.0) is True
        finally:
            proc._async_output_queue.put(None)
            thread.join(timeout=2.0)

    def test_sleep_rpc_drains_before_releasing_memory(self, mocker):
        proc = _make_worker_proc(step_execution=False)
        proc.worker = MagicMock()

        call_order: list[str] = []

        def record_drain(*a, **kw):
            call_order.append("drain")
            return True

        mocker.patch.object(proc, "drain_async_outputs", side_effect=record_drain)
        proc.worker.execute_method.side_effect = lambda *a, **kw: call_order.append("sleep")

        proc._execute_rpc(
            {
                "method": "handle_sleep_task",
                "args": (),
                "kwargs": {},
                "output_rank": 0,
                "exec_all_ranks": False,
                "collect_rank_status": False,
            }
        )

        assert call_order == ["drain", "sleep"]

    def test_non_sleep_rpc_does_not_drain(self, mocker):
        proc = _make_worker_proc(step_execution=False)
        proc.worker = MagicMock()
        drain = mocker.patch.object(proc, "drain_async_outputs", return_value=True)

        proc._execute_rpc(
            {
                "method": "execute_model",
                "args": (),
                "kwargs": {},
                "output_rank": 0,
                "exec_all_ranks": False,
                "collect_rank_status": False,
            }
        )

        drain.assert_not_called()


class TestWorkerProcShutdown:
    @pytest.mark.parametrize(
        "layerwise,pinned,cuda,expected",
        [(True, True, True, True), (False, True, True, False), (True, False, True, False), (True, True, False, False)],
    )
    def test_pinned_cache_release_after_worker_shutdown(self, monkeypatch, layerwise, pinned, cuda, expected):
        proc = _make_worker_proc()
        proc.od_config.enable_layerwise_offload = layerwise
        proc.od_config.pin_cpu_memory = pinned
        proc.worker = MagicMock()
        proc.mq = MagicMock()
        events = MagicMock()
        events.attach_mock(proc.worker.shutdown, "stop")
        events.attach_mock(proc.result_mq.shutdown, "release_queue")
        monkeypatch.setattr("vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.is_cuda", lambda: cuda)
        monkeypatch.setattr(torch.accelerator, "empty_host_cache", events.release_cache, raising=False)

        proc.shutdown()

        calls = [call.stop(), call.release_queue()]
        if expected:
            calls.append(call.release_cache())
        assert events.method_calls == calls

    def test_host_cache_failure_does_not_break_shutdown(self, monkeypatch):
        proc = _make_worker_proc()
        proc.od_config.enable_layerwise_offload = True
        proc.od_config.pin_cpu_memory = True
        proc.worker = MagicMock()
        proc.mq = MagicMock()
        release = MagicMock(side_effect=RuntimeError("allocator unavailable"))
        monkeypatch.setattr("vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.is_cuda", lambda: True)
        monkeypatch.setattr(torch.accelerator, "empty_host_cache", release, raising=False)

        proc.shutdown()

        release.assert_called_once_with()
        assert proc.mq is None and proc.result_mq is None

    def test_shutdown_stops_async_thread_and_releases_queues(self):
        import threading

        proc = _make_worker_proc(step_execution=False)
        proc.worker = MagicMock()
        proc.mq = MagicMock()
        broadcast_mq = proc.mq
        result_mq = proc.result_mq

        thread = threading.Thread(target=proc._async_output_queue.get)
        proc._async_output_thread = thread
        thread.start()

        proc.shutdown()

        assert not thread.is_alive()
        proc.worker.shutdown.assert_called_once_with()
        broadcast_mq.shutdown.assert_called_once_with()
        result_mq.shutdown.assert_called_once_with()
        assert proc.mq is None
        assert proc.result_mq is None

    @pytest.mark.parametrize("failure", ["worker", "video_shm"])
    def test_shutdown_releases_queues_on_failure(self, failure):
        proc = _make_worker_proc(step_execution=True)
        proc.worker = MagicMock()
        proc._video_shm = MagicMock()
        proc.mq = MagicMock()
        broadcast_mq = proc.mq
        result_mq = proc.result_mq

        if failure == "video_shm":
            proc._video_shm.close.side_effect = OSError("close failed")
            proc.shutdown()
        else:
            proc.worker.shutdown.side_effect = RuntimeError("shutdown failed")
            with pytest.raises(RuntimeError, match="shutdown failed"):
                proc.shutdown()

        proc._video_shm.close.assert_called_once_with()
        proc.worker.shutdown.assert_called_once_with()
        broadcast_mq.shutdown.assert_called_once_with()
        result_mq.shutdown.assert_called_once_with()
        assert proc.mq is None
        assert proc.result_mq is None


class TestSynchronizeDeviceBarrier:
    """The pause barrier must not report a quiet device while outputs still pack."""

    @staticmethod
    def _rpc(timeout):
        return {
            "method": "synchronize_device",
            "args": (),
            "kwargs": {"timeout": timeout},
            "output_rank": 0,
            "exec_all_ranks": False,
            "collect_rank_status": False,
        }

    def test_rejects_undrained_output(self, mocker):
        proc = _make_worker_proc(step_execution=False)
        proc.worker = MagicMock()
        mocker.patch.object(proc, "drain_async_outputs", return_value=False)

        with pytest.raises(TimeoutError, match="did not drain"):
            proc._execute_rpc(self._rpc(0.01))

        proc.worker.execute_method.assert_not_called()

    @pytest.mark.parametrize("timeout", [0.5, None])
    def test_drains_with_the_call_timeout_then_synchronizes(self, mocker, timeout):
        proc = _make_worker_proc(step_execution=False)
        proc.worker = MagicMock()
        call_order: list = []

        def record_drain(**kw):
            call_order.append(("drain", kw))
            return True

        mocker.patch.object(proc, "drain_async_outputs", side_effect=record_drain)
        proc.worker.execute_method.side_effect = lambda *a, **kw: call_order.append(("sync", a, kw))

        _, should_reply = proc._execute_rpc(self._rpc(timeout))

        assert call_order == [
            ("drain", {"timeout": timeout}),
            ("sync", ("synchronize_device",), {"timeout": timeout}),
        ]
        assert should_reply is True

    def test_completes_only_after_output_ready_is_published(self, mocker):
        proc = _make_worker_proc(step_execution=False)
        proc.worker = MagicMock()

        mock_platform = mocker.MagicMock()
        mock_platform.record_device_event.return_value = MagicMock()
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform",
            mock_platform,
        )
        mock_torch = mocker.MagicMock()
        mock_torch.accelerator.current_accelerator.return_value.type = "cpu"
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.torch", mock_torch)
        release = threading.Event()
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
            side_effect=lambda *a, **kw: release.wait(timeout=5.0),
        )

        proc._return_result(DiffusionOutput(output="data"), rpc_id="1")
        loop_thread = threading.Thread(target=proc._async_output_loop, daemon=True)
        loop_thread.start()

        barrier_done = threading.Event()

        def run_barrier():
            proc._execute_rpc(self._rpc(5.0))
            barrier_done.set()

        barrier_thread = threading.Thread(target=run_barrier, daemon=True)
        barrier_thread.start()
        try:
            assert not barrier_done.wait(timeout=0.2)
            proc.worker.execute_method.assert_not_called()

            release.set()
            assert barrier_done.wait(timeout=5.0)

            kinds = [
                call.args[0].kind
                for call in proc.result_mq.enqueue.call_args_list
                if isinstance(call.args[0], AsyncDiffusionOutput)
            ]
            assert kinds == [AsyncOutputKind.COMPUTE_DONE, AsyncOutputKind.OUTPUT_READY]
            proc.worker.execute_method.assert_called_once_with("synchronize_device", timeout=5.0)
        finally:
            release.set()
            proc._async_output_queue.put(None)
            loop_thread.join(timeout=2.0)
            barrier_thread.join(timeout=2.0)


def test_worker_emit_chunk_does_not_send_compute_done(mocker) -> None:
    proc = _make_worker_proc(step_execution=False)
    mocker.patch(
        "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.record_device_event",
        return_value=None,
    )
    mocker.patch.object(diffusion_ipc.shutil, "disk_usage", return_value=SimpleNamespace(free=2**30))

    emit = proc._make_emit_chunk("req")
    for index in range(3):
        rgb = np.full((3, 384, 384, 3), index, dtype=np.uint8)
        emit(DiffusionOutput(output={"video": rgb, "audio": torch.zeros(2)}, finished=False, chunk_index=index))
    with pytest.raises(ValueError, match="finished=False"):
        emit(DiffusionOutput(finished=True, chunk_index=3))

    proc.result_mq.enqueue.assert_not_called()
    assert proc._async_output_pending == proc._chunk_output_pending == 3

    thread = threading.Thread(target=proc._async_output_loop, daemon=True)
    thread.start()
    try:
        with proc._request_chunk_transport("execute_model", True):
            assert proc.drain_async_outputs(timeout=5)
        assert proc._chunk_video_shm._pending is None
    finally:
        proc._async_output_queue.put(None)
        thread.join(timeout=5)

    messages = [call.args[0] for call in proc.result_mq.enqueue.call_args_list]
    assert [msg.chunk_index for msg in messages] == [0, 1, 2]
    assert proc._chunk_output_pending == 0
    for index, message in enumerate(messages):
        assert message.kind is AsyncOutputKind.CHUNK_READY and message.request_id == "req"
        assert message.rpc_id is None and message.error is None
        assert message.output.output["video"]["borrow_on_unpack"]
        diffusion_ipc.unpack_diffusion_output_shm(message.output)
        assert np.all(message.output.output["video"] == index)


def test_chunk_reaches_result_mq_while_request_chunk_transport_open(mocker) -> None:
    """Production emit path: packer enqueues CHUNK_READY before transport closes."""
    from vllm_omni.diffusion.request_streaming import get_emit_chunk, request_chunk_emitter

    proc = _make_worker_proc(step_execution=False)
    mocker.patch(
        "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.record_device_event",
        return_value=None,
    )
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm")
    mock_torch = mocker.MagicMock()
    mock_torch.accelerator.current_accelerator.return_value.type = "cpu"
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.torch", mock_torch)

    release = threading.Event()
    enqueued = threading.Event()
    transport_open = threading.Event()

    original_enqueue = proc._enqueue_result

    def track_enqueue(msg):
        original_enqueue(msg)
        enqueued.set()

    proc._enqueue_result = track_enqueue  # type: ignore[method-assign]
    packer = threading.Thread(target=proc._async_output_loop, daemon=True)
    packer.start()

    def forward():
        with proc._request_chunk_transport("execute_model", True):
            transport_open.set()
            with request_chunk_emitter([SimpleNamespace(request_id="req")], enabled=True):
                emit = get_emit_chunk()
                assert emit is not None
                emit(DiffusionOutput(finished=False, chunk_index=0, output=torch.zeros(2)))
                assert enqueued.wait(timeout=2), "CHUNK_READY must hit result_mq while transport is open"
                assert release.wait(timeout=5)

    thread = threading.Thread(target=forward, daemon=True)
    thread.start()
    try:
        assert transport_open.wait(timeout=2)
        assert enqueued.wait(timeout=2)
        assert thread.is_alive()
        messages = [call.args[0] for call in proc.result_mq.enqueue.call_args_list]
        assert len(messages) == 1
        assert messages[0].kind is AsyncOutputKind.CHUNK_READY
        assert messages[0].request_id == "req"
    finally:
        release.set()
        thread.join(timeout=2)
        proc._async_output_queue.put(None)
        packer.join(timeout=2)
    assert not thread.is_alive() and not packer.is_alive()


@pytest.mark.parametrize("failed", [False, True])
def test_request_discards_video_shm_only_after_chunk_drain(failed):
    proc = _make_worker_proc()
    order = MagicMock()
    order.drain.return_value = True
    proc._chunk_video_shm = order.video
    proc._wait_chunk_outputs = order.drain
    with pytest.raises(RuntimeError, match="forward failed") if failed else contextlib.nullcontext():
        with proc._request_chunk_transport("execute_model", True):
            if failed:
                raise RuntimeError("forward failed")
    assert order.mock_calls == [call.drain(), call.video.discard()]
