# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import contextlib
import errno
import gc
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
from collections import OrderedDict
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

import vllm_omni.diffusion.ipc as diffusion_ipc
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
from vllm_omni.diffusion.ipc import (
    _SHM_TENSOR_THRESHOLD,
    DIFFUSION_RPC_RESULT_ENVELOPE,
    _pack_value_if_large,
    _tensor_from_shm,
    _tensor_to_shm,
    _unpack_if_shm_handle,
    pack_diffusion_output_shm,
    unpack_diffusion_output_shm,
)
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _large_numel(dtype: torch.dtype) -> int:
    return int(_SHM_TENSOR_THRESHOLD // torch.empty((), dtype=dtype).element_size()) + 1


def _cleanup_shm_handle(value: object) -> None:
    if isinstance(value, dict) and value.get("__tensor_shm__"):
        with contextlib.suppress(FileNotFoundError):
            _unpack_if_shm_handle(value)


def _result_queue_worker(connection: Connection, rank: int) -> None:
    """Send one nested NumPy result through a worker-owned MessageQueue."""
    result_mq = MessageQueue(n_reader=1, n_local_reader=1, local_reader_ranks=[0])
    try:
        connection.send(result_mq.export_handle())
        assert connection.recv() == "reader-ready"

        frames = np.full(300_000, rank, dtype=np.float32)
        audio = np.arange(300_000, dtype=np.float32) + rank
        output = DiffusionOutput(
            output={
                "rank": rank,
                "nested": {"frames": frames},
                "audio": [audio],
            }
        )
        pack_diffusion_output_shm(output)
        connection.send(
            [
                output.output["nested"]["frames"]["name"],
                output.output["audio"][0]["name"],
            ]
        )
        result_mq.enqueue(output)
        assert connection.recv() == "shutdown"
    finally:
        result_mq.shutdown()
        connection.close()


def test_lingbot_ring_rgb_owns_bytes_after_queue_slot_reuse() -> None:
    writer = MessageQueue(n_reader=1, n_local_reader=1, local_reader_ranks=[0], max_chunks=1)
    reader = MessageQueue.create_from_handle(writer.export_handle(), 0)
    held = []
    try:
        for chunk, frames in enumerate((9, 12, 12)):
            rgb = np.full((frames, 480, 832, 3), chunk, dtype=np.uint8).view(diffusion_ipc.LingBotRingRGB)
            result = DiffusionOutput(output={"payload": {"video": rgb}, "metadata": {"chunk_index": chunk}})
            pack_diffusion_output_shm(result)
            assert np.shares_memory(result.output["payload"]["video"], rgb)
            writer.enqueue(result, timeout=5)
            received = reader.dequeue(timeout=5)
            unpack_diffusion_output_shm(received)
            assert received.output["metadata"] == {"chunk_index": chunk}
            pixels = received.output["payload"]["video"]
            assert type(pixels) is np.ndarray and pixels.flags.writeable and pixels.flags.c_contiguous
            assert pixels.shape == rgb.shape and pixels.dtype == rgb.dtype
            held.append(pixels)
        for index, pixels in enumerate(held):
            assert np.all(pixels == index)
    finally:
        reader.shutdown()
        writer.shutdown()


@pytest.mark.parametrize("shape", [(8, 480, 832, 3), (12, 480, 832, 4)])
def test_lingbot_ring_rgb_rejects_unexpected_geometry(shape) -> None:
    invalid = np.empty(shape, dtype=np.uint8).view(diffusion_ipc.LingBotRingRGB)
    with pytest.raises(ValueError, match="Unexpected LingBot ring RGB"):
        _pack_value_if_large(invalid)


def test_per_worker_result_queues_release_nested_numpy_shm_and_processes() -> None:
    """Exercise the production per-worker queue/pump/SHM lifecycle."""
    ctx = mp.get_context("spawn")
    parent_connections = []
    processes = []
    result_mqs = []
    shm_names = []
    executor = None

    try:
        for rank in range(2):
            parent_connection, child_connection = ctx.Pipe()
            process = ctx.Process(
                target=_result_queue_worker,
                args=(child_connection, rank),
                name=f"IPCResultWorker-{rank}",
            )
            process.start()
            child_connection.close()
            parent_connections.append(parent_connection)
            processes.append(process)

        for connection in parent_connections:
            handle = connection.recv()
            result_mqs.append(MessageQueue.create_from_handle(handle, 0))
            connection.send("reader-ready")
            shm_names.extend(connection.recv())

        executor = object.__new__(MultiprocDiffusionExecutor)
        executor._result_mqs = result_mqs
        executor._result_mq = result_mqs[0]
        executor._pump_running = False
        executor._pump_stop = threading.Event()
        executor._sync_result_buffer = queue.Queue()
        executor._is_failed = False
        executor._futures_lock = threading.RLock()
        executor._rpc_futures = {}
        executor._output_futures = {}
        executor._completed_outputs = {}
        executor._dropped_output_ids = OrderedDict()
        executor._batch_split_map = {}
        executor._start_result_pump()

        deadline = time.monotonic() + 10.0
        while executor._sync_result_buffer.qsize() < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert executor._sync_result_buffer.qsize() == 2

        outputs = []
        for _ in range(2):
            output = executor._sync_result_buffer.get_nowait()
            unpack_diffusion_output_shm(output)
            outputs.append(output)

        assert sorted(output.output["rank"] for output in outputs) == [0, 1]
        for output in outputs:
            rank = output.output["rank"]
            assert output.output["nested"]["frames"][0] == rank
            assert output.output["audio"][0][0] == rank

        executor._pump_stop.set()
        for thread in executor._result_pump_threads:
            thread.join(timeout=3.0)
        assert all(not thread.is_alive() for thread in executor._result_pump_threads)
    finally:
        if executor is not None:
            executor._pump_stop.set()
            for thread in getattr(executor, "_result_pump_threads", []):
                thread.join(timeout=3.0)

        for connection in parent_connections:
            with contextlib.suppress(BrokenPipeError, EOFError, OSError):
                connection.send("shutdown")
        for process in processes:
            process.join(timeout=10.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
        for result_mq in result_mqs:
            with contextlib.suppress(Exception):
                result_mq.shutdown()
        for connection in parent_connections:
            connection.close()

    assert all(process.exitcode == 0 for process in processes)
    for name in shm_names:
        try:
            leaked = shared_memory.SharedMemory(name=name)
        except FileNotFoundError:
            continue
        leaked.close()
        pytest.fail(f"shared memory segment {name} still exists after unpack")


def test_diffusion_output_dict_tensors_round_trip_through_shm() -> None:
    image = torch.arange(300_000, dtype=torch.float32)
    video = torch.arange(300_000, dtype=torch.float32) * 2
    output = DiffusionOutput(output={"image": image, "video": video, "metadata": {"keep": "inline"}})

    pack_diffusion_output_shm(output)

    assert output.output["image"]["__tensor_shm__"] is True
    assert output.output["video"]["__tensor_shm__"] is True
    assert output.output["metadata"] == {"keep": "inline"}

    unpack_diffusion_output_shm(output)

    torch.testing.assert_close(output.output["image"], image)
    torch.testing.assert_close(output.output["video"], video)
    assert output.output["metadata"] == {"keep": "inline"}


def test_diffusion_output_tuple_tensors_round_trip_through_shm() -> None:
    # LTX2 returns (video, audio) tuples as DiffusionOutput.output.
    video = torch.arange(300_000, dtype=torch.float32)
    audio = torch.arange(300_000, dtype=torch.float32) * 3
    output = DiffusionOutput(output=(video, audio))

    pack_diffusion_output_shm(output)

    assert isinstance(output.output, tuple)
    assert output.output[0]["__tensor_shm__"] is True
    assert output.output[1]["__tensor_shm__"] is True

    unpack_diffusion_output_shm(output)

    assert isinstance(output.output, tuple)
    torch.testing.assert_close(output.output[0], video)
    torch.testing.assert_close(output.output[1], audio)


def test_diffusion_output_list_tensors_round_trip_through_shm() -> None:
    frames = [torch.arange(300_000, dtype=torch.float32), torch.arange(300_000, dtype=torch.float32) + 1]
    output = DiffusionOutput(output=list(frames))

    pack_diffusion_output_shm(output)

    assert isinstance(output.output, list)
    assert all(isinstance(item, dict) and item["__tensor_shm__"] is True for item in output.output)

    unpack_diffusion_output_shm(output)

    assert isinstance(output.output, list)
    torch.testing.assert_close(output.output[0], frames[0])
    torch.testing.assert_close(output.output[1], frames[1])


def test_diffusion_output_numpy_array_round_trips_through_shm() -> None:
    frames = np.arange(300_000, dtype=np.float32)
    output = DiffusionOutput(output=frames)

    pack_diffusion_output_shm(output)

    assert output.output["__ndarray_shm__"] is True

    unpack_diffusion_output_shm(output)

    assert isinstance(output.output, np.ndarray)
    np.testing.assert_array_equal(output.output, frames)


def test_streaming_video_shm_views_survive_later_chunks_and_shutdown(monkeypatch):
    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30))
    video_shm = diffusion_ipc.StreamingVideoSHM()
    held = []
    try:
        for index, frames in enumerate((4, 3, 5)):
            pixels = np.full((frames, 384, 384, 3), index, dtype=np.uint8)
            pixels[..., 0] = np.arange(384, dtype=np.uint8)
            video = pixels[:, :, ::-1, :]
            video.flags.writeable = False
            output = DiffusionOutput(
                output={"payload": [{"video": video}]}, chunk_index=index, total_chunks=3, finished=index == 2
            )
            pack_diffusion_output_shm(output, video_shm=video_shm)
            handle = output.output["payload"][0]["video"]
            assert handle["borrow_on_unpack"]
            unpack_diffusion_output_shm(output)
            result = output.output["payload"][0]["video"]
            with pytest.raises(FileNotFoundError):
                shared_memory.SharedMemory(name=handle["name"])
            np.testing.assert_array_equal(result, video)
            held.append((np.asarray(result)[1:, :, :, 1], torch.from_numpy(result)[0, :, :, 2]))
            del output, result
        assert video_shm._pending is None
    finally:
        video_shm.close()
    gc.collect()
    for index, (view, tensor) in enumerate(held):
        assert np.all(view == index)
        assert np.all(tensor.numpy() == index)


@pytest.mark.parametrize("low_space", [False, True])
def test_streaming_video_shm_prefetch_and_fallback(monkeypatch, low_space):
    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=0 if low_space else 2**30))
    monkeypatch.setattr(diffusion_ipc.os, "posix_fallocate", lambda *_: None, raising=False)
    rgb = np.zeros((3, 384, 384, 3), dtype=np.uint8)
    audio = np.ones(300_000, dtype=np.float32)
    video_shm = diffusion_ipc.StreamingVideoSHM()
    try:
        output = DiffusionOutput(output=(rgb, audio), finished=False)
        pack_diffusion_output_shm(output, video_shm=video_shm)
        video_handle, audio_handle = output.output
        unpack_diffusion_output_shm(output)
        assert "borrow_on_unpack" not in audio_handle
        if low_space:
            assert "borrow_on_unpack" not in video_handle
            assert output.output[0].flags.owndata
            assert video_shm._pending is None
            return
        prepared = video_shm._pending.result(timeout=5)
        output = DiffusionOutput(output=rgb, chunk_index=1, finished=False)
        pack_diffusion_output_shm(output, video_shm=video_shm)
        handle = output.output
        unpack_diffusion_output_shm(output)
        assert handle["name"] == prepared.name
        assert prepared.buf is None
        unused = video_shm._pending.result(timeout=5)
    finally:
        video_shm.close()
    assert unused.buf is None
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=unused.name)


@pytest.mark.parametrize("enough_space", [False, True])
def test_streaming_video_shm_large_chunk_uses_available_space(monkeypatch, enough_space):
    from unittest.mock import Mock

    rgb = np.empty((12, 1080, 1920, 3), dtype=np.uint8)
    free = 4 * rgb.nbytes if enough_space else 4 * rgb.nbytes - 1
    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))
    monkeypatch.setattr(diffusion_ipc.os, "posix_fallocate", lambda *_: None, raising=False)
    monkeypatch.setattr(diffusion_ipc, "_array_to_shm", lambda array, *, shm: {})
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as video_shm:
        prepare = Mock(return_value=Mock(size=rgb.nbytes))
        monkeypatch.setattr(video_shm, "_prepare", prepare)
        handle = video_shm.pack(rgb, finished=False)
    assert handle.get("borrow_on_unpack", False) is enough_space
    if enough_space:
        prepare.assert_called_once_with(rgb.nbytes)
    else:
        prepare.assert_not_called()


def test_streaming_video_shm_reservation_failure_and_nonstreaming(monkeypatch):
    def no_space(*args):
        if threading.current_thread() is not threading.main_thread():
            raise OSError(errno.ENOSPC, "prefetch reservation failed")

    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30))
    monkeypatch.setattr(diffusion_ipc.os, "posix_fallocate", no_space, raising=False)
    rgb = np.ones((3, 384, 384, 3), dtype=np.uint8)
    video_shm = diffusion_ipc.StreamingVideoSHM()
    try:
        for index in range(2):
            output = DiffusionOutput(output=rgb, finished=index == 1, chunk_index=index)
            pack_diffusion_output_shm(output, video_shm=video_shm)
            unpack_diffusion_output_shm(output)
            np.testing.assert_array_equal(output.output, rgb)
        output = DiffusionOutput(output=rgb)
        pack_diffusion_output_shm(output, video_shm=video_shm)
        handle = output.output
        unpack_diffusion_output_shm(output)
        assert "borrow_on_unpack" not in handle and output.output.flags.owndata
    finally:
        video_shm.close()


def _interrupted_video_worker(conn: Connection, during_submit: bool) -> None:
    """Interrupt either Thread.start or the next chunk's wait for preparation."""
    waiting = threading.Event()
    interrupted = threading.Event()

    def terminate(signum, frame):
        interrupted.set()
        raise SystemExit(0)

    def prepare(size):
        if during_submit:
            waiting.set()
        else:
            assert waiting.wait(10)
            os.kill(os.getpid(), signal.SIGTERM)
        assert interrupted.wait(10)
        shm = diffusion_ipc.StreamingVideoSHM._prepare(size)
        conn.send(shm.name)
        return shm

    signal.signal(signal.SIGTERM, terminate)
    rgb = np.zeros((3, 384, 384, 3), dtype=np.uint8)
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        stage._prepare = prepare
        if during_submit:
            start = threading.Thread.start

            def interrupt_start(thread):
                start(thread)
                assert waiting.wait(10)
                os.kill(os.getpid(), signal.SIGTERM)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(threading.Thread, "start", interrupt_start)
                stage.pack(rgb, finished=False)
            raise AssertionError("expected SIGTERM during submission")
        diffusion_ipc._array_from_shm(stage.pack(rgb, finished=False))
        future = stage._pending
        assert future is not None
        result = future.result

        def wait_for_result():
            waiting.set()
            return result(timeout=10)

        future.result = wait_for_result
        stage.pack(rgb, finished=True)
        raise AssertionError("expected SIGTERM during the wait")


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires POSIX prefetch")
@pytest.mark.parametrize("during_submit", [False, True])
def test_streaming_video_shm_interrupted_wait_unlinks_unpublished_segment(during_submit):
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_interrupted_video_worker, args=(writer, during_submit))
    worker.start()
    writer.close()
    try:
        assert reader.poll(90)
        name = reader.recv()
        worker.join(timeout=15)
        assert worker.exitcode == 0
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)
    finally:
        reader.close()
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)


def test_streaming_video_shm_thread_start_failure_disables_prefetch(monkeypatch, mocker):
    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30))
    monkeypatch.setattr(os, "posix_fallocate", lambda *_: None, raising=False)
    rgb = np.ones((3, 384, 384, 3), dtype=np.uint8)
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        prepare = mocker.spy(stage, "_prepare")
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", mocker.Mock(side_effect=RuntimeError("cannot start thread")))
            first = stage.pack(rgb, finished=False)
        second = stage.pack(rgb, finished=False)
        for handle in (first, second):
            np.testing.assert_array_equal(diffusion_ipc._array_from_shm(handle), rgb)
    prepare.assert_not_called()


@pytest.mark.parametrize("failed_prefetch", [False, True])
def test_streaming_video_shm_enospc_precedes_copy(monkeypatch, mocker, failed_prefetch):
    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30))
    reserve = mocker.Mock(side_effect=OSError(errno.ENOSPC, "full tmpfs"))
    monkeypatch.setattr(os, "posix_fallocate", reserve, raising=False)
    rgb = np.ones((3, 384, 384, 3), dtype=np.uint8)
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        if failed_prefetch:
            stage._prefetch(rgb.nbytes)
        copy = mocker.spy(diffusion_ipc.np, "copyto")
        allocate = mocker.spy(diffusion_ipc.shared_memory, "SharedMemory")
        output = DiffusionOutput(output=rgb, chunk_index=1)
        with pytest.raises(OSError) as exc:
            pack_diffusion_output_shm(output, video_shm=stage)
        assert exc.value.errno == errno.ENOSPC
        assert output.output is rgb
        copy.assert_not_called()
        assert reserve.call_count == 1 + int(failed_prefetch)
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=allocate.spy_return.name)


@pytest.mark.parametrize("tail", ["small", "inline", "audio", "aborted", "error"])
def test_streaming_video_shm_discards_unused_reservation(monkeypatch, tail):
    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30))
    monkeypatch.setattr(os, "posix_fallocate", lambda *_: None, raising=False)
    rgb = np.ones((6, 384, 384, 3), dtype=np.uint8)
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        diffusion_ipc._array_from_shm(stage.pack(rgb, finished=False))
        prepared = stage._pending.result(timeout=5)
        output = {
            "small": DiffusionOutput(output=rgb[:3], chunk_index=1),
            "inline": DiffusionOutput(output=rgb[:1], chunk_index=1),
            "audio": DiffusionOutput(output=np.ones(300_000, dtype=np.float32), chunk_index=1),
            "aborted": DiffusionOutput(aborted=True, finished=False),
            "error": DiffusionOutput(error="failed", finished=False),
        }[tail]
        pack_diffusion_output_shm(output, video_shm=stage)
        if tail == "small":
            if sys.platform == "linux":
                assert output.output["name"] == prepared.name
            with contextlib.closing(shared_memory.SharedMemory(name=output.output["name"])) as mapping:
                assert mapping.size == rgb[:3].nbytes
        unpack_diffusion_output_shm(output)
        assert stage._pending is None
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=prepared.name)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux shrinks a prepared segment")
def test_streaming_video_shm_shrink_failure_does_not_publish(monkeypatch, mocker):
    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30))
    rgb = np.ones((4, 384, 384, 3), dtype=np.uint8)
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        diffusion_ipc._array_from_shm(stage.pack(rgb, finished=False))
        prepared = stage._pending.result(timeout=5)
        tail = rgb[:3]
        output = DiffusionOutput(output=tail, chunk_index=1)
        monkeypatch.setattr(os, "ftruncate", mocker.Mock(side_effect=OSError("shrink failed")))
        with pytest.raises(OSError, match="shrink failed"):
            pack_diffusion_output_shm(output, video_shm=stage)
        assert output.output is tail
        assert prepared.buf is None
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=prepared.name)


def _video_producer(conn: Connection, value: int) -> None:
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        for i in range(3):
            rgb = np.full((3, 384, 384, 3), value + i, dtype=np.uint8)
            conn.send(stage.pack(rgb, finished=i == 2))
            assert conn.poll(90) and conn.recv() == i


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires POSIX prefetch")
def test_streaming_video_shm_concurrent_producers_with_slow_reader():
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(2)]
    workers = [ctx.Process(target=_video_producer, args=(writer, rank * 10)) for rank, (_, writer) in enumerate(pipes)]
    held = []
    for worker, (_, writer) in zip(workers, pipes):
        worker.start()
        writer.close()
    try:
        for i in range(3):
            assert all(reader.poll(90) for reader, _ in pipes)
            for rank, (reader, _) in enumerate(pipes):
                handle = reader.recv()
                array = diffusion_ipc._array_from_shm(handle)
                assert handle.get("borrow_on_unpack")
                held.append((array[:, :, ::2], rank * 10 + i))
                del array
                with pytest.raises(FileNotFoundError):
                    shared_memory.SharedMemory(name=handle["name"])
            for reader, _ in pipes:
                reader.send(i)
        for worker in workers:
            worker.join(timeout=20)
            assert worker.exitcode == 0
        for view, value in held:
            assert np.all(view == value)
    finally:
        for worker, (reader, _) in zip(workers, pipes):
            reader.close()
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)


def test_numpy_object_array_stays_inline() -> None:
    values = np.empty(200_000, dtype=object)
    values[:] = "safe-to-pickle"

    packed = _pack_value_if_large(values)

    assert packed is values


@pytest.mark.parametrize("writeable", [True, False])
def test_nested_non_native_endian_numpy_round_trips_through_shm(writeable: bool) -> None:
    dtype = np.dtype(np.float32).newbyteorder("S")
    values = np.arange(300_000, dtype=dtype).reshape(600, 500)
    values.flags.writeable = writeable
    output = DiffusionOutput(output={"nested": [values]})
    created = []

    try:
        pack_diffusion_output_shm(output)
        handle = output.output["nested"][0]
        created.append(handle)
        assert handle["__ndarray_shm__"] is True
        assert handle["numpy_dtype"] == str(dtype)

        unpack_diffusion_output_shm(output)
        restored = output.output["nested"][0]
        assert restored.dtype == dtype
        assert restored.shape == values.shape
        np.testing.assert_array_equal(restored, values)
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=handle["name"])
    finally:
        diffusion_ipc._unlink_shm_handles(created)


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_numpy_packing_failure_unlinks_all_allocations(
    monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
) -> None:
    first = np.arange(300_000, dtype=np.float32)
    second = first.copy()
    payload = {"nested": [first, second]}
    output = DiffusionOutput(output=payload)
    segments = []
    real_new_shm_array = diffusion_ipc._new_shm_array

    def track_allocation(shape, dtype, shm=None):
        shm, array, handle = real_new_shm_array(shape, dtype, shm)
        segments.append(shm)
        return shm, array, handle

    error = error_type("injected packing failure")

    def fail_second_copy(*args, **kwargs):
        if len(segments) == 2:
            raise error
        return real_copy(*args, **kwargs)

    real_copy = np.copyto
    monkeypatch.setattr(diffusion_ipc, "_new_shm_array", track_allocation)
    monkeypatch.setattr(np, "copyto", fail_second_copy)

    try:
        with pytest.raises(error_type, match="injected packing failure") as raised:
            pack_diffusion_output_shm(output)

        assert raised.value is error
        assert output.output is payload
        assert len(segments) == 2
        for segment in segments:
            assert segment.buf is None
            with pytest.raises(FileNotFoundError):
                shared_memory.SharedMemory(name=segment.name)
    finally:
        for segment in segments:
            segment.close()
            with contextlib.suppress(FileNotFoundError):
                segment.unlink()


def test_rpc_result_envelope_diffusion_output_round_trips_through_shm() -> None:
    tensor = torch.arange(300_000, dtype=torch.float32)
    envelope = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "result": DiffusionOutput(output=tensor),
        "rank_statuses": [{"rank": 0, "ok": True}],
    }

    packed = pack_diffusion_output_shm(envelope)

    assert packed is envelope
    result = packed["result"]
    assert isinstance(result, DiffusionOutput)
    assert result.output["__tensor_shm__"] is True
    assert packed["rank_statuses"] == [{"rank": 0, "ok": True}]

    unpacked = unpack_diffusion_output_shm(packed)

    assert unpacked is envelope
    result = unpacked["result"]
    assert isinstance(result, DiffusionOutput)
    torch.testing.assert_close(result.output, tensor)
    assert unpacked["rank_statuses"] == [{"rank": 0, "ok": True}]


def test_rpc_result_envelope_dp_tagged_output_round_trips_through_shm() -> None:
    frames = np.arange(300_000, dtype=np.float32)
    envelope = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "result": {"dp_rank": 1, "output": DiffusionOutput(output=frames)},
        "rank_statuses": [{"rank": 1, "ok": True}],
    }

    packed = pack_diffusion_output_shm(envelope)
    tagged = packed["result"]
    assert tagged["dp_rank"] == 1
    assert tagged["output"].output["__ndarray_shm__"] is True

    unpacked = unpack_diffusion_output_shm(packed)
    tagged = unpacked["result"]
    assert tagged["dp_rank"] == 1
    np.testing.assert_array_equal(tagged["output"].output, frames)


def test_batch_runner_output_round_trips_nested_results_through_shm() -> None:
    first = torch.arange(_large_numel(torch.float32), dtype=torch.float32)
    second = torch.arange(_large_numel(torch.float32), dtype=torch.float32) + 1
    output = BatchRunnerOutput.from_list(
        [
            RunnerOutput(request_id="req-0", finished=True, result=DiffusionOutput(output=first)),
            RunnerOutput(request_id="req-1", finished=True, result=DiffusionOutput(output={"image": second})),
            RunnerOutput(request_id="req-error", finished=True, result=DiffusionOutput(error="boom")),
        ]
    )

    pack_diffusion_output_shm(output)

    assert output.runner_outputs[0].result.output["__tensor_shm__"] is True
    assert output.runner_outputs[1].result.output["image"]["__tensor_shm__"] is True
    assert output.runner_outputs[2].result.error == "boom"

    unpack_diffusion_output_shm(output)

    torch.testing.assert_close(output["req-0"].result.output, first)
    torch.testing.assert_close(output["req-1"].result.output["image"], second)
    assert output["req-error"].result.error == "boom"


def test_per_request_views_of_a_batch_tensor_do_not_ship_whole_storage() -> None:
    """Regression: per-request slices used to pickle the whole batch storage.

    Each view is under the packing threshold, but pickle writes the entire
    shared storage per view. Packing must key off storage nbytes so those
    views become SHM handles instead of going on the wire.
    """
    num_requests = 16
    # Each row stays under the threshold; the shared storage is well over it.
    row_numel = _SHM_TENSOR_THRESHOLD // (2 * torch.empty((), dtype=torch.float32).element_size())
    batch = torch.arange(num_requests * row_numel, dtype=torch.float32).reshape(num_requests, row_numel)
    per_request = batch[0]
    assert per_request.nelement() * per_request.element_size() <= _SHM_TENSOR_THRESHOLD
    assert per_request.untyped_storage().nbytes() > _SHM_TENSOR_THRESHOLD

    packed_view = _pack_value_if_large(per_request)
    try:
        assert isinstance(packed_view, dict)
        assert packed_view["__tensor_shm__"] is True
    finally:
        _cleanup_shm_handle(packed_view)

    output = BatchRunnerOutput.from_list(
        [
            RunnerOutput(
                request_id=f"req-{i}",
                finished=True,
                result=DiffusionOutput(trajectory_latents=batch[i]),
            )
            for i in range(num_requests)
        ]
    )

    pack_diffusion_output_shm(output)

    assert output.runner_outputs[0].result.trajectory_latents["__tensor_shm__"] is True

    unpack_diffusion_output_shm(output)
    for i in range(num_requests):
        torch.testing.assert_close(output[f"req-{i}"].result.trajectory_latents, batch[i])


def test_pack_value_keeps_tensor_at_threshold_inline() -> None:
    tensor = torch.arange(
        _SHM_TENSOR_THRESHOLD // torch.empty((), dtype=torch.float32).element_size(),
        dtype=torch.float32,
    )

    packed = _pack_value_if_large(tensor)

    assert packed is tensor


def test_pack_value_packs_large_tensor_and_round_trips() -> None:
    tensor = torch.arange(_large_numel(torch.float32), dtype=torch.float32)
    packed = _pack_value_if_large(tensor)

    try:
        assert isinstance(packed, dict)
        assert packed["__tensor_shm__"] is True
        assert packed["shape"] == [tensor.numel()]
        assert packed["torch_dtype"] == "torch.float32"

        unpacked = _unpack_if_shm_handle(packed)
        assert isinstance(unpacked, torch.Tensor)
        torch.testing.assert_close(unpacked, tensor)
    finally:
        _cleanup_shm_handle(packed)


def test_pack_value_recurses_nested_dicts_and_lists_without_mutating_inline_values() -> None:
    large = torch.arange(_large_numel(torch.float32), dtype=torch.float32)
    small = torch.arange(8, dtype=torch.float32)
    list_tensor = torch.arange(_large_numel(torch.float32), dtype=torch.float32)
    original_list = [list_tensor]
    payload = {
        "media": {
            "large": large,
            "small": small,
        },
        "list_value": original_list,
        "metadata": {"prompt": "keep inline"},
    }

    packed = _pack_value_if_large(payload)

    try:
        assert isinstance(packed, dict)
        assert packed is not payload
        media = packed["media"]
        list_value = packed["list_value"]
        assert isinstance(media, dict)
        assert isinstance(list_value, list)
        assert media is not payload["media"]
        assert media["large"]["__tensor_shm__"] is True
        assert media["small"] is small
        # Lists are recursed too: the large tensor inside is packed and a new
        # list is returned, while the input payload is left untouched.
        assert list_value is not original_list
        assert list_value[0]["__tensor_shm__"] is True
        assert original_list[0] is list_tensor
        assert packed["metadata"] == {"prompt": "keep inline"}

        torch.testing.assert_close(_unpack_if_shm_handle(media["large"]), large)
        torch.testing.assert_close(_unpack_if_shm_handle(list_value[0]), list_tensor)
    finally:
        if isinstance(packed, dict):
            _cleanup_shm_handle(packed.get("media", {}).get("large"))
            list_value = packed.get("list_value")
            if isinstance(list_value, list) and list_value:
                _cleanup_shm_handle(list_value[0])


def test_pack_value_preserves_dtype_shape_and_values_for_bfloat16() -> None:
    tensor = torch.arange(_large_numel(torch.bfloat16), dtype=torch.float32).to(torch.bfloat16).reshape(1, -1)
    packed = _pack_value_if_large(tensor)

    try:
        assert isinstance(packed, dict)
        assert packed["__tensor_shm__"] is True
        assert packed["shape"] == list(tensor.shape)
        assert packed["torch_dtype"] == "torch.bfloat16"
        assert packed["numpy_dtype"] == "uint16"

        unpacked = _unpack_if_shm_handle(packed)
        assert isinstance(unpacked, torch.Tensor)
        assert unpacked.dtype == torch.bfloat16
        assert torch.equal(unpacked.view(torch.uint16), tensor.view(torch.uint16))
    finally:
        _cleanup_shm_handle(packed)


@pytest.mark.parametrize("enable_registered_shm", [False, True])
def test_plain_path_host_tensors_never_borrow_shm_on_unpack(enable_registered_shm: bool) -> None:
    # The opt-in only borrows on the CUDA-registered path. A tensor that falls
    # back to the plain path (here: a host tensor) keeps copy-and-unlink, so
    # /dev/shm is not held by live outputs on ROCm / NPU / XPU or host tensors.
    tensor = torch.arange(_large_numel(torch.float32), dtype=torch.float32)
    packed = diffusion_ipc._tensor_to_shm(tensor, enable_registered_shm=enable_registered_shm)

    try:
        assert not packed.get("borrow_on_unpack")
        segment = shared_memory.SharedMemory(name=packed["name"])
        try:
            unpacked = _unpack_if_shm_handle(packed)
            with pytest.raises(FileNotFoundError):
                shared_memory.SharedMemory(name=packed["name"])
            # Write through the unlinked segment: a copied-out tensor must not see it.
            np.ndarray(tensor.shape, dtype=np.float32, buffer=segment.buf)[0] = -1.0
            assert unpacked[0].item() == 0.0
        finally:
            segment.close()
        # A view, like a per-request batch split, keeps the data valid alone.
        tail = unpacked[1:]
        del unpacked
        gc.collect()
        torch.testing.assert_close(tail, tensor[1:])
    finally:
        _cleanup_shm_handle(packed)


class _UnusableStream:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"host tensors must not use the D2H stream (accessed {name!r})")


def test_host_tensor_with_d2h_stream_skips_staging_copy() -> None:
    tensor = torch.arange(_large_numel(torch.float32), dtype=torch.float32)
    output = DiffusionOutput(output=tensor)

    pack_diffusion_output_shm(output, d2h_stream=_UnusableStream())
    packed = output.output
    try:
        assert isinstance(packed, dict) and packed["__tensor_shm__"] is True
        unpack_diffusion_output_shm(output)
        torch.testing.assert_close(output.output, tensor)
    finally:
        _cleanup_shm_handle(packed)


def test_bfloat16_nan_payloads_round_trip_bit_exact() -> None:
    # Quiet and signalling NaNs with payloads and both signs, plus -inf and the
    # smallest subnormal. An fp32 round trip would collapse every NaN to 0x7fc0.
    special = torch.tensor([0x7FC1, 0xFFA5, 0x7F81, 0x7FC0, 0xFF80, 0x0001], dtype=torch.int32).to(torch.uint16)
    bits = special.repeat(_large_numel(torch.bfloat16) // special.numel() + 1)
    tensor = bits.view(torch.bfloat16)
    packed = _pack_value_if_large(tensor)

    try:
        assert isinstance(packed, dict) and packed["numpy_dtype"] == "uint16"
        unpacked = _unpack_if_shm_handle(packed)
        assert unpacked.dtype == torch.bfloat16
        assert torch.equal(unpacked.view(torch.uint16), bits)
    finally:
        _cleanup_shm_handle(packed)


def test_pack_value_packs_non_contiguous_large_tensor_values() -> None:
    tensor = torch.arange(_large_numel(torch.float32) * 2, dtype=torch.float32).reshape(-1, 2)[:, 0]
    assert not tensor.is_contiguous()

    packed = _pack_value_if_large(tensor)

    try:
        assert isinstance(packed, dict)
        assert packed["__tensor_shm__"] is True
        assert packed["shape"] == list(tensor.shape)

        unpacked = _unpack_if_shm_handle(packed)
        assert isinstance(unpacked, torch.Tensor)
        torch.testing.assert_close(unpacked, tensor)
    finally:
        _cleanup_shm_handle(packed)


class _DeviceTensorDouble:
    """Test double for a device tensor inside the cpu-marked suite.

    ``_tensor_to_shm`` stages only non-CPU tensors (#9487), so the d2h tests
    wrap a real host tensor and report a non-CPU device instead; ``detach()``
    still yields host storage the staging ``copy_`` can read.
    """

    def __init__(self, values: torch.Tensor):
        self._values = values
        self.dtype = values.dtype
        self.device = SimpleNamespace(type="npu")

    def detach(self) -> torch.Tensor:
        return self._values


def _drive_d2h(monkeypatch: pytest.MonkeyPatch, *, pin_error: Exception | None = None):
    """Run _tensor_to_shm's non-CPU d2h staging branch with the accelerator
    stream faked out (this suite is cpu-marked; no real device exists).

    Returns (attempts, fake_stream) where attempts records the pin_memory
    flag of every staging allocation the branch made, in call order.
    """

    class FakeStream:
        def __init__(self) -> None:
            self.active = False

        def __enter__(self) -> None:
            self.active = True

        def __exit__(self, *_exc_info: object) -> None:
            self.active = False

        def synchronize(self) -> None:
            assert not self.active

    stream = FakeStream()
    attempts: list[bool] = []
    real_empty = torch.empty

    def fake_empty(shape, dtype=None, pin_memory=False, **kwargs):
        assert stream.active
        attempts.append(pin_memory)
        if pin_memory and pin_error is not None:
            raise pin_error
        return real_empty(shape, dtype=dtype)

    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(diffusion_ipc, "PIN_MEMORY", True)
    return attempts, stream


def test_d2h_pinned_failure_falls_back_to_pageable(monkeypatch):
    """A host-page OOM on the pinned staging buffer degrades to a pageable
    copy with identical bytes and dtype (the #9957 fallback)."""
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    attempts, stream = _drive_d2h(
        monkeypatch,
        pin_error=torch.OutOfMemoryError("aclrtMallocHostWithCfg failed: MallocHost out of memory"),
    )

    handle = _tensor_to_shm(_DeviceTensorDouble(x), stream, created=[])

    assert attempts == [True, False]
    # _tensor_from_shm consumes the segment (opens, reads and unlinks it), so
    # no separate unlink is needed here.
    restored = _tensor_from_shm(handle)
    assert restored.dtype == x.dtype
    assert torch.equal(restored, x)


def test_d2h_re_raises_unrelated_pinned_allocation_errors(monkeypatch):
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    attempts, stream = _drive_d2h(monkeypatch, pin_error=RuntimeError("nvme controller wedged"))

    with pytest.raises(RuntimeError, match="nvme controller wedged"):
        _tensor_to_shm(_DeviceTensorDouble(x), stream, created=[])

    assert attempts == [True]
    assert not stream.active


def test_d2h_uses_pinned_buffer_when_available(monkeypatch):
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    attempts, stream = _drive_d2h(monkeypatch)

    handle = _tensor_to_shm(_DeviceTensorDouble(x), stream, created=[])

    assert attempts == [True]
    restored = _tensor_from_shm(handle)
    assert restored.dtype == x.dtype
    assert torch.equal(restored, x)
