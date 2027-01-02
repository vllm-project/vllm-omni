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

    @pytest.mark.parametrize("raise_in_loop", [False, True])
    def test_async_output_loop_releases_pinned_d2h_buffer_on_exit(
        self,
        mocker,
        raise_in_loop: bool,
    ) -> None:
        proc = _make_worker_proc(step_execution=False)

        def _seed_and_maybe_fail(_video_shm):
            diffusion_ipc._PINNED_HOST_TLS.buffer = torch.empty((16,), dtype=torch.uint8)
            if raise_in_loop:
                raise RuntimeError("async loop failure")

        mocker.patch.object(proc, "_process_async_outputs", side_effect=_seed_and_maybe_fail)

        if raise_in_loop:
            with pytest.raises(RuntimeError, match="async loop failure"):
                proc._async_output_loop()
        else:
            proc._async_output_loop()

        assert not hasattr(diffusion_ipc._PINNED_HOST_TLS, "buffer")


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


class TestStepExecutionAsyncOutputOffload:
    """Step-execution mode offloads finished device tensors to the async output thread."""

    def test_finished_device_tensor_is_offloaded_and_others_stay_inline(self, mocker):
        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = queue.Queue()

        fake_event = object()
        mock_platform = mocker.MagicMock()
        mock_platform.record_device_event.return_value = fake_event
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform",
            mock_platform,
        )
        mock_pack = mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
        )

        # Use a lightweight meta tensor to simulate a non-CPU device tensor on CPU-only test runners.
        dev_out_1 = DiffusionOutput(output=torch.empty((2, 2), device="meta"))
        dev_out_2 = DiffusionOutput(output=torch.empty((2, 2), device="meta"))
        cpu_out = DiffusionOutput(output=torch.zeros((2, 2)))
        in_flight = DiffusionOutput(output=torch.empty((2, 2), device="meta"))
        err_out = DiffusionOutput(output=torch.empty((2, 2), device="meta"), error="boom")
        abort_out = DiffusionOutput(output=torch.empty((2, 2), device="meta"), aborted=True)
        playback_out = DiffusionOutput(output=torch.empty((16,), dtype=torch.float32, device="meta"), chunk_index=0)

        ro_dev_1 = RunnerOutput(request_id="r1", finished=True, result=dev_out_1)
        ro_dev_2 = RunnerOutput(request_id="r2", finished=True, result=dev_out_2)
        ro_cpu = RunnerOutput(request_id="r3", finished=True, result=cpu_out)
        ro_mid = RunnerOutput(request_id="r4", finished=False, result=in_flight)
        ro_err = RunnerOutput(request_id="r5", finished=True, result=err_out)
        ro_abort = RunnerOutput(request_id="r6", finished=True, result=abort_out)
        ro_playback = RunnerOutput(
            request_id="r7",
            finished=True,
            result=playback_out,
            streaming_media_duration=1.0,
        )

        batch = BatchRunnerOutput(runner_outputs=[ro_dev_1, ro_dev_2, ro_cpu, ro_mid, ro_err, ro_abort, ro_playback])
        proc._return_result(batch)

        # One device event shared across all offloaded outputs in the batch.
        mock_platform.record_device_event.assert_called_once_with()
        mock_pack.assert_called_once_with(batch)
        proc.result_mq.enqueue.assert_called_once_with(batch)

        assert ro_dev_1.result is None and ro_dev_1.async_output_id is not None
        assert ro_dev_2.result is None and ro_dev_2.async_output_id is not None
        assert ro_dev_1.async_output_id != ro_dev_2.async_output_id
        assert proc._async_output_pending == 2

        job1 = proc._async_output_queue.get_nowait()
        job2 = proc._async_output_queue.get_nowait()
        assert proc._async_output_queue.empty()
        assert job1.output is dev_out_1 and job1.async_output_id == ro_dev_1.async_output_id
        assert job2.output is dev_out_2 and job2.async_output_id == ro_dev_2.async_output_id
        assert job1.gpu_event is fake_event and job2.gpu_event is fake_event

        # CPU, in-flight, error, aborted, and playback-controlled outputs remain inline.
        assert ro_cpu.result is cpu_out and ro_cpu.async_output_id is None
        assert ro_mid.result is in_flight and ro_mid.async_output_id is None
        assert ro_err.result is err_out and ro_err.async_output_id is None
        assert ro_abort.result is abort_out and ro_abort.async_output_id is None
        assert ro_playback.result is playback_out and ro_playback.async_output_id is None

    def test_finished_container_device_tensors_offloaded_and_media_stays_inline(self, mocker):
        """Nested dict/list/tuple device tensors offload; CPU containers and typed media stay inline."""
        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = queue.Queue()

        fake_event = object()
        mock_platform = mocker.MagicMock()
        mock_platform.record_device_event.return_value = fake_event
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform",
            mock_platform,
        )
        mock_pack = mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
        )

        dict_out = DiffusionOutput(
            output={"payload": {"image": torch.empty((2, 2), device="meta")}, "metadata": {"seed": 1}}
        )
        tuple_out = DiffusionOutput(output=(torch.empty((2, 2), device="meta"), torch.zeros((2,))))
        list_out = DiffusionOutput(output=[torch.zeros((1,)), torch.empty((2, 2), device="meta")])
        cpu_dict_out = DiffusionOutput(output={"payload": {"image": torch.zeros((2, 2))}, "metadata": {}})
        cpu_tuple_out = DiffusionOutput(output=(torch.zeros((2, 2)), "ok"))
        typed_media_out = DiffusionOutput(
            media=DiffusionMediaOutput(
                video=VideoMediaOutput(
                    tensor=torch.empty((1, 3, 2, 4, 4), device="meta"),
                    spec=VideoTensorSpec(
                        layout=VideoTensorLayout.BCTHW,
                        encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                        value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
                    ),
                ),
            ),
        )

        ro_dict = RunnerOutput(request_id="r-dict", finished=True, result=dict_out)
        ro_tuple = RunnerOutput(request_id="r-tuple", finished=True, result=tuple_out)
        ro_list = RunnerOutput(request_id="r-list", finished=True, result=list_out)
        ro_cpu_dict = RunnerOutput(request_id="r-cpu-dict", finished=True, result=cpu_dict_out)
        ro_cpu_tuple = RunnerOutput(request_id="r-cpu-tuple", finished=True, result=cpu_tuple_out)
        ro_media = RunnerOutput(request_id="r-media", finished=True, result=typed_media_out)

        batch = BatchRunnerOutput(runner_outputs=[ro_dict, ro_tuple, ro_list, ro_cpu_dict, ro_cpu_tuple, ro_media])
        proc._return_result(batch)

        mock_platform.record_device_event.assert_called_once_with()
        mock_pack.assert_called_once_with(batch)
        proc.result_mq.enqueue.assert_called_once_with(batch)

        assert proc._async_output_pending == 3
        for ro, expected in ((ro_dict, dict_out), (ro_tuple, tuple_out), (ro_list, list_out)):
            assert ro.result is None and ro.async_output_id is not None
            job = proc._async_output_queue.get_nowait()
            assert job.output is expected and job.async_output_id == ro.async_output_id
            assert job.gpu_event is fake_event
        assert proc._async_output_queue.empty()

        # CPU-only containers and typed media remain inline.
        assert ro_cpu_dict.result is cpu_dict_out and ro_cpu_dict.async_output_id is None
        assert ro_cpu_tuple.result is cpu_tuple_out and ro_cpu_tuple.async_output_id is None
        assert ro_media.result is typed_media_out and ro_media.async_output_id is None

    def test_executor_reads_sync_buffer_when_pump_running_in_step_execution(self):
        from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor

        executor = object.__new__(MultiprocDiffusionExecutor)
        executor.od_config = SimpleNamespace(step_execution=True)
        executor._pump_running = True
        executor._is_failed = False
        executor._closed = False
        executor._sync_result_buffer = queue.Queue()
        executor._result_mq = MagicMock()
        sentinel = BatchRunnerOutput(runner_outputs=[])
        executor._sync_result_buffer.put(sentinel)

        got = executor._dequeue_one_with_failure_polling(deadline=None, method="execute_step")
        assert got is sentinel
        executor._result_mq.dequeue.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("arrival_order", ["batch_first", "output_ready_first"])
    async def test_worker_to_engine_non_playback_async_output_e2e(self, mocker, monkeypatch, arrival_order):
        """Primary step-mode path: a finished, non-playback device-resident
        DiffusionOutput offloads onto the worker async thread, flows through
        MultiprocDiffusionExecutor._result_pump and StepScheduler.update_from_output
        with result=None + async_output_id, and resolves to the unpacked tensor
        at the DiffusionEngine stream consumer under both arrival orders.
        """
        import asyncio
        from collections import OrderedDict

        from vllm_omni.diffusion.data import OmniDiffusionConfig
        from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
        from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
        from vllm_omni.diffusion.request import OmniDiffusionRequest
        from vllm_omni.diffusion.sched import DiffusionRequestStatus, StepScheduler
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams

        class _InMemoryMQ:
            def __init__(self) -> None:
                self._q: queue.Queue = queue.Queue()

            def enqueue(self, msg, timeout=None) -> None:
                self._q.put(msg)

            def dequeue(self, timeout: float = 1.0):
                try:
                    return self._q.get(timeout=min(timeout, 0.05))
                except queue.Empty as exc:
                    raise TimeoutError("queue empty") from exc

        expected_tensor = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        fake_event = object()
        mock_platform = mocker.MagicMock()
        mock_platform.record_device_event.return_value = fake_event
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform",
            mock_platform,
        )
        fake_stream = mocker.MagicMock()
        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.torch.Stream",
            return_value=fake_stream,
        )
        monkeypatch.setattr(diffusion_ipc, "_SHM_TENSOR_THRESHOLD", 1)

        allow_bg_pack = threading.Event()
        if arrival_order == "output_ready_first":
            allow_bg_pack.set()
        output_ready_cached = threading.Event()

        def _pack_with_simulated_d2h(value, d2h_stream=None, **kwargs):
            if d2h_stream is not None and isinstance(value, DiffusionOutput):
                assert allow_bg_pack.wait(timeout=5.0), "timed out waiting to release async packer"
                assert isinstance(value.output, torch.Tensor) and value.output.device.type == "meta"
                # Simulate side-stream D2H materialization before real POSIX SHM packing.
                value.output = expected_tensor.clone()
                return diffusion_ipc.pack_diffusion_output_shm(value)
            return diffusion_ipc.pack_diffusion_output_shm(value)

        mocker.patch(
            "vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm",
            side_effect=_pack_with_simulated_d2h,
        )

        result_mq = _InMemoryMQ()
        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = queue.Queue()
        proc.result_mq = result_mq

        if arrival_order == "output_ready_first":
            original_enqueue = proc._enqueue_result

            def _ordered_enqueue(msg):
                if isinstance(msg, BatchRunnerOutput):
                    assert output_ready_cached.wait(timeout=5.0), "OUTPUT_READY did not arrive first"
                original_enqueue(msg)

            proc._enqueue_result = _ordered_enqueue  # type: ignore[method-assign]

        worker_async_thread = threading.Thread(target=proc._async_output_loop, daemon=True)
        worker_async_thread.start()

        executor = object.__new__(MultiprocDiffusionExecutor)
        executor.od_config = SimpleNamespace(step_execution=True)
        executor._closed = False
        executor._is_failed = False
        executor._result_mq = result_mq
        executor._result_mqs = [result_mq]
        executor._rpc_id_counter = 0
        executor._rpc_id_lock = threading.Lock()
        executor._rpc_futures = {}
        executor._output_futures = {}
        executor._completed_outputs = {}
        executor._batch_split_map = {}
        executor._dropped_output_ids = OrderedDict()
        executor._futures_lock = threading.RLock()
        executor._chunk_ready_handler = None
        executor._pump_running = False
        executor._pump_stop = threading.Event()
        executor._sync_result_buffer = queue.Queue()
        executor._result_pump_threads = []
        executor._result_pump_thread = None
        executor._processes = []
        executor._shutdown_cleaner = None
        executor._finalizer = SimpleNamespace(alive=False)
        executor.collective_rpc = MagicMock(return_value=None)

        if arrival_order == "output_ready_first":
            original_finish_output = executor._finish_output

            def _track_finish_output(async_output_id, output, exc=None):
                original_finish_output(async_output_id, output, exc)
                output_ready_cached.set()

            executor._finish_output = _track_finish_output  # type: ignore[method-assign]

        executor._start_result_pump()

        scheduler = StepScheduler()
        scheduler.initialize(OmniDiffusionConfig(max_num_seqs=1, diffusion_attention_schedule=None))

        observed_update_inputs: list[tuple[str, DiffusionOutput | None, str | None, int | None]] = []
        observed_update_results: list[tuple[set[str], DiffusionRequestStatus | None, str | None]] = []
        real_update_from_output = scheduler.update_from_output

        def _spy_update_from_output(sched_output, runner_output):
            for req_id in sched_output.scheduled_request_ids:
                ro = runner_output.get_request_output(req_id)
                assert ro is not None
                observed_update_inputs.append((req_id, ro.result, ro.async_output_id, ro.step_index))
            finished = real_update_from_output(sched_output, runner_output)
            for req_id in sched_output.scheduled_request_ids:
                st = scheduler.get_request_state(req_id)
                observed_update_results.append((set(finished), st.status if st else None, st.error if st else None))
            return finished

        scheduler.update_from_output = _spy_update_from_output  # type: ignore[method-assign]

        def execute_step(sched_output):
            request_id = sched_output.scheduled_request_ids[0]
            payload = torch.empty((4, 4), dtype=torch.float32, device="meta")
            batch = BatchRunnerOutput(
                runner_outputs=[
                    RunnerOutput(
                        request_id=request_id,
                        step_index=1,
                        finished=True,
                        result=DiffusionOutput(output=payload, finished=True),
                    )
                ]
            )
            proc._return_result(batch)
            return executor._dequeue_one_with_failure_polling(deadline=None, method="execute_stepwise")

        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine._closed = False
        engine.od_config = SimpleNamespace(streaming_output=False, max_num_seqs=1)
        engine.executor = executor
        engine.scheduler = scheduler
        engine.step_execution = True
        engine.supports_request_batch = False
        engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        engine.execute_fn = execute_step
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._out_streams = {}
        engine._unclaimed_async_outputs = {}
        engine._shutdown_output_futures = {}
        engine._streaming_playback = {}
        engine.abort_queue = queue.Queue()
        engine._rpc_queue = queue.Queue()
        engine._scheduling_paused = False
        engine.main_loop = asyncio.get_running_loop()
        engine.stop_event = threading.Event()
        engine._loop_started = True
        engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
        engine.worker_thread.start()

        try:
            engine.add_request(
                OmniDiffusionRequest(
                    request_id="req-img",
                    prompt="a cat",
                    sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
                )
            )
            stream = engine.get_output_stream("req-img")
            if arrival_order == "batch_first":
                # Wait until engine has enqueued the async handle and consumer is waiting.
                consume_task = asyncio.create_task(anext(stream))
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    with executor._futures_lock:
                        if executor._output_futures:
                            break
                    await asyncio.sleep(0.01)
                assert executor._output_futures, "expected consumer to wait on pending async output"
                allow_bg_pack.set()
                delivered = await asyncio.wait_for(consume_task, timeout=5.0)
            else:
                delivered = await asyncio.wait_for(anext(stream), timeout=5.0)

            with pytest.raises(StopAsyncIteration):
                await anext(stream)

            # Worker offloaded the finished non-playback meta tensor onto the side stream.
            mock_platform.record_device_event.assert_called_once_with()
            fake_stream.wait_event.assert_called_once_with(fake_event)
            fake_stream.synchronize.assert_called_once_with()
            assert proc.drain_async_outputs(timeout=5.0)
            assert proc._async_output_pending == 0

            # StepScheduler.update_from_output observed result=None + async_output_id
            # and transitioned the request cleanly to FINISHED_COMPLETED.
            assert len(observed_update_inputs) == 1
            req_id, ro_result, ro_async_id, ro_step_index = observed_update_inputs[0]
            assert req_id == "req-img"
            assert ro_result is None
            assert ro_async_id is not None
            assert ro_step_index == 1
            assert observed_update_results == [({"req-img"}, DiffusionRequestStatus.FINISHED_COMPLETED, None)]

            # Consumer received the unpacked tensor payload (not output=None).
            assert delivered.finished is True
            assert delivered.error is None
            assert isinstance(delivered.output, torch.Tensor)
            assert delivered.output.device.type == "cpu"
            assert torch.equal(delivered.output, expected_tensor)

            # All async bookkeeping is retired after delivery.
            assert not engine._unclaimed_async_outputs
            with executor._futures_lock:
                assert not executor._output_futures
                assert not executor._completed_outputs
        finally:
            allow_bg_pack.set()
            output_ready_cached.set()
            with engine._cv:
                engine.stop_event.set()
                engine._cv.notify_all()
            engine.worker_thread.join(timeout=5.0)
            proc._async_output_queue.put(None)
            worker_async_thread.join(timeout=5.0)
            executor.shutdown()
            assert not engine.worker_thread.is_alive()
            assert not worker_async_thread.is_alive()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("max_output_bytes", [32, 128])
    async def test_worker_to_engine_terminal_playback_validation_and_ack(self, mocker, max_output_bytes):
        """Terminal playback-controlled device outputs keep byte-limit validation,
        retained-byte accounting, and outstanding-chunk ack from worker to engine.
        """
        import asyncio

        from vllm_omni.diffusion.data import OmniDiffusionConfig
        from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
        from vllm_omni.diffusion.request import OmniDiffusionRequest
        from vllm_omni.diffusion.sched import StepScheduler
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams

        proc = _make_worker_proc(step_execution=True)
        proc._async_output_queue = queue.Queue()
        transport_q: queue.Queue = queue.Queue()
        proc.result_mq = SimpleNamespace(enqueue=transport_q.put)
        mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.pack_diffusion_output_shm")

        executed: list[str] = []

        def execute_step(sched_output):
            request_id = sched_output.scheduled_request_ids[0]
            executed.append(request_id)
            # 16 * float32 = 64 bytes on a non-CPU meta device.
            payload = torch.empty((16,), dtype=torch.float32, device="meta")
            batch = BatchRunnerOutput(
                runner_outputs=[
                    RunnerOutput(
                        request_id=request_id,
                        step_index=1,
                        finished=True,
                        result=DiffusionOutput(output=payload, chunk_index=0, finished=True),
                        streaming_media_duration=1.0,
                    )
                ]
            )
            proc._return_result(batch)
            return transport_q.get(timeout=2.0)

        scheduler = StepScheduler()
        scheduler.initialize(OmniDiffusionConfig(max_num_seqs=1, diffusion_attention_schedule=None))
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine._closed = False
        engine.od_config = SimpleNamespace(streaming_output=True, max_num_seqs=1)
        engine.executor = MagicMock()
        engine.executor.collective_rpc.return_value = None
        engine.scheduler = scheduler
        engine.step_execution = True
        engine.supports_request_batch = False
        engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        engine.execute_fn = execute_step
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._out_streams = {}
        engine._unclaimed_async_outputs = {}
        engine._shutdown_output_futures = {}
        engine._streaming_playback = {}
        engine.abort_queue = queue.Queue()
        engine._rpc_queue = queue.Queue()
        engine._scheduling_paused = False
        engine.main_loop = asyncio.get_running_loop()
        engine.stop_event = threading.Event()
        engine._loop_started = True
        engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
        engine.worker_thread.start()

        try:
            for req_id in ("first", "second"):
                engine.add_request(
                    OmniDiffusionRequest(
                        request_id=req_id,
                        prompt="video",
                        sampling_params=OmniDiffusionSamplingParams(
                            num_inference_steps=1,
                            streaming_buffer_seconds=2.0,
                            streaming_max_output_bytes=max_output_bytes,
                            streaming_output_ack=True,
                        ),
                    )
                )

            stream = engine.get_output_stream("first")
            first_out = await asyncio.wait_for(anext(stream), 2.0)
            with pytest.raises(StopAsyncIteration):
                await anext(stream)

            # Worker kept the playback-controlled terminal chunk inline.
            assert proc._async_output_queue.empty()
            assert proc._async_output_pending == 0

            if max_output_bytes == 32:
                assert first_out.finished is True
                assert first_out.output is None
                assert first_out.error == "Decoded streaming output exceeds streaming_max_output_bytes"
                # Next request can run immediately after oversized rejection cleans up playback.
                second_stream = engine.get_output_stream("second")
                second_out = await asyncio.wait_for(anext(second_stream), 2.0)
                assert second_out.error == "Decoded streaming output exceeds streaming_max_output_bytes"
                assert not engine._streaming_playback
            else:
                assert first_out.finished is True
                assert first_out.error is None
                assert first_out.chunk_index == 0
                assert first_out.streaming_metrics["retained_bytes"] == 64
                assert executed == ["first"]
                playback = engine._streaming_playback["first"]
                assert playback.retained_bytes == 64
                assert playback.outstanding_chunk == 0
                assert playback.finished is True
                assert engine._playback_blocked() is True

                # Releasing the terminal chunk unblocks the second request.
                engine.release_streaming_output("first", 0)
                assert "first" not in engine._streaming_playback
                second_stream = engine.get_output_stream("second")
                second_out = await asyncio.wait_for(anext(second_stream), 2.0)
                assert second_out.error is None
                assert second_out.streaming_metrics["retained_bytes"] == 64
                assert executed == ["first", "second"]
                engine.release_streaming_output("second", 0)
                assert not engine._streaming_playback
        finally:
            with engine._cv:
                engine.stop_event.set()
                engine._cv.notify_all()
            engine.worker_thread.join(timeout=5.0)
            assert not engine.worker_thread.is_alive()

    @pytest.mark.parametrize("max_output_bytes", [32, 128])
    def test_emit_outputs_materializes_async_playback_output_for_validation(self, max_output_bytes):
        """Defense in depth: even if a playback-controlled RunnerOutput arrives
        as an async_output_id handle, _emit_outputs materializes it before
        enforcing max_output_bytes, retained_bytes, and outstanding_chunk ack.
        """
        import asyncio
        import concurrent.futures

        from vllm_omni.diffusion.diffusion_engine import (
            DiffusionEngine,
            DiffusionExecutionMode,
            _StreamingPlayback,
        )
        from vllm_omni.diffusion.sched import DiffusionRequestStatus

        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._request_chunk_states = {}
        engine._unclaimed_async_outputs = {}
        engine._shutdown_output_futures = {}
        engine.main_loop = None
        output_queue: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
        engine._out_streams = {"req": output_queue}
        engine._streaming_playback = {
            "req": _StreamingPlayback(
                buffer_seconds=2.0,
                max_output_bytes=max_output_bytes,
                output_ack=True,
            )
        }
        sched_state = SimpleNamespace(status=DiffusionRequestStatus.FINISHED_COMPLETED, error=None)
        engine.scheduler = MagicMock()
        engine.scheduler.get_request_state.return_value = sched_state
        engine.scheduler.pop_request_state.return_value = sched_state
        engine.executor = MagicMock()

        packed = DiffusionOutput(
            output=torch.empty((16,), dtype=torch.float32, device="meta"),
            chunk_index=0,
            finished=True,
            async_output_id="aid-playback",
        )
        fut: concurrent.futures.Future[DiffusionOutput] = concurrent.futures.Future()
        fut.set_result(packed)
        engine.executor.wait_output_ready.return_value = fut

        ro = RunnerOutput(request_id="req", step_index=1, finished=True, result=None, async_output_id="aid-playback")
        engine._emit_outputs({"req"}, ["req"], BatchRunnerOutput(runner_outputs=[ro]))

        engine.executor.wait_output_ready.assert_called_once_with("aid-playback")
        delivered = output_queue.get_nowait()
        assert delivered.async_output_id is None
        if max_output_bytes == 32:
            assert delivered.error == "Decoded streaming output exceeds streaming_max_output_bytes"
            assert "req" not in engine._streaming_playback
        else:
            assert delivered.error is None
            assert delivered.streaming_metrics["retained_bytes"] == 64
            playback = engine._streaming_playback["req"]
            assert playback.retained_bytes == 64
            assert playback.outstanding_chunk == 0
            assert playback.finished is True
