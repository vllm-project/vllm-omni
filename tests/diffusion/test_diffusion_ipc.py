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
from unittest.mock import patch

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


@pytest.fixture
def video_shm(monkeypatch):
    monkeypatch.setattr(diffusion_ipc.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30))
    monkeypatch.setattr(os, "posix_fallocate", getattr(os, "posix_fallocate", lambda *_: None), raising=False)
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        yield stage


def _rgb(value=0, frames=3):
    return np.full((frames, 384, 384, 3), value, dtype=np.uint8)


def _assert_unlinked(name):
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=name)


def test_streaming_video_shm_views_survive_later_chunks_and_shutdown(video_shm):
    held = []
    for index, frames in enumerate((4, 3, 5)):
        pixels = _rgb(index, frames)
        pixels[..., 0] = np.arange(384, dtype=np.uint8)
        video = pixels[:, :, ::-1, :]
        video.flags.writeable = False
        output = DiffusionOutput(output={"payload": [video]}, chunk_index=index, finished=index == 2)
        pack_diffusion_output_shm(output, video_shm=video_shm)
        handle = output.output["payload"][0]
        assert handle["borrow_on_unpack"]
        unpack_diffusion_output_shm(output)
        result = output.output["payload"][0]
        _assert_unlinked(handle["name"])
        np.testing.assert_array_equal(result, video)
        held.append((np.asarray(result)[1:, :, :, 1], torch.from_numpy(result)[0, :, :, 2]))
        del output, result
        assert (video_shm._pending is not None) == (index != 2)
    video_shm.close()
    gc.collect()
    for index, (view, tensor) in enumerate(held):
        assert np.all(view == index)
        assert np.all(tensor.numpy() == index)


@pytest.mark.parametrize("nonstreaming", [False, True])
def test_video_shm_copies_nonstreaming_or_low_space_outputs(video_shm, mocker, nonstreaming):
    if not nonstreaming:
        mocker.patch.object(diffusion_ipc.shutil, "disk_usage", return_value=SimpleNamespace(free=0))
    output = DiffusionOutput(output=_rgb(), finished=nonstreaming)
    pack_diffusion_output_shm(output, video_shm=video_shm)
    assert "borrow_on_unpack" not in output.output and video_shm._pending is None
    unpack_diffusion_output_shm(output)
    assert output.output.flags.owndata


@pytest.mark.parametrize("retry", [False, True])
def test_streaming_video_shm_prefetch_and_fallback(video_shm, mocker, retry):
    if retry:
        mocker.patch.object(video_shm, "_prepare", side_effect=OSError(errno.ENOSPC, "full"))
    rgb = _rgb(1)
    output = DiffusionOutput(output=(rgb, np.ones(300_000, dtype=np.float32)), finished=False)
    pack_diffusion_output_shm(output, video_shm=video_shm)
    assert "borrow_on_unpack" not in output.output[1]
    unpack_diffusion_output_shm(output)
    np.testing.assert_array_equal(output.output[0], rgb)
    pending = video_shm._pending
    assert pending is not None
    second = DiffusionOutput(output=rgb, chunk_index=1, finished=retry)
    pack_diffusion_output_shm(second, video_shm=video_shm)
    handle = second.output
    unpack_diffusion_output_shm(second)
    np.testing.assert_array_equal(second.output, rgb)
    if retry:
        assert isinstance(pending.exception(), OSError) and video_shm._pending is None
    else:
        prepared = pending.result()
        assert handle["name"] == prepared.name and prepared.buf is None
        assert video_shm._pending is not None and video_shm._pending is not pending


@pytest.mark.parametrize("enough_space", [False, True])
def test_streaming_video_shm_large_chunk_uses_available_space(video_shm, mocker, enough_space):
    rgb = np.empty((12, 1080, 1920, 3), dtype=np.uint8)
    free = 4 * rgb.nbytes if enough_space else 4 * rgb.nbytes - 1
    mocker.patch.object(diffusion_ipc.shutil, "disk_usage", return_value=SimpleNamespace(free=free))
    mocker.patch.object(diffusion_ipc, "_array_to_shm", return_value={})
    prepare = mocker.patch.object(video_shm, "_prepare")
    handle = video_shm.pack(rgb, finished=False)
    video_shm.close()
    assert handle.get("borrow_on_unpack", False) is enough_space
    assert prepare.call_args_list == ([mocker.call(rgb.nbytes)] if enough_space else [])


@contextlib.contextmanager
def _video_worker(target, value):
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe()
    worker = ctx.Process(target=target, args=(writer, value))
    worker.start()
    writer.close()
    try:
        yield reader
        worker.join(timeout=20)
        assert worker.exitcode == 0
    finally:
        reader.close()
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)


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
    rgb = _rgb()
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        stage._prepare = prepare
        if during_submit:
            start = threading.Thread.start

            def interrupt_start(thread):
                start(thread)
                assert waiting.wait(10)
                os.kill(os.getpid(), signal.SIGTERM)

            with patch.object(threading.Thread, "start", interrupt_start):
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
    with _video_worker(_interrupted_video_worker, during_submit) as reader:
        assert reader.poll(90)
        name = reader.recv()
    _assert_unlinked(name)


def test_streaming_video_shm_thread_start_failure_disables_prefetch(video_shm, mocker):
    rgb = _rgb(1)
    prepare = mocker.spy(video_shm, "_prepare")
    with patch.object(threading.Thread, "start", side_effect=RuntimeError("cannot start thread")):
        first = video_shm.pack(rgb, finished=False)
    second = video_shm.pack(rgb, finished=False)
    for handle in (first, second):
        np.testing.assert_array_equal(diffusion_ipc._array_from_shm(handle), rgb)
    video_shm.close()
    prepare.assert_not_called()


@pytest.mark.parametrize("failed_prefetch", [False, True])
def test_streaming_video_shm_enospc_precedes_copy(video_shm, mocker, failed_prefetch):
    rgb = _rgb()
    reserve = mocker.patch.object(os, "posix_fallocate", side_effect=OSError(errno.ENOSPC, "full tmpfs"))
    copy = mocker.spy(np, "copyto")
    allocate = mocker.spy(shared_memory, "SharedMemory")
    if failed_prefetch:
        video_shm._prefetch(rgb.nbytes)
    output = DiffusionOutput(output=rgb, chunk_index=1)
    with pytest.raises(OSError) as exc:
        pack_diffusion_output_shm(output, video_shm=video_shm)
    assert exc.value.errno == errno.ENOSPC and output.output is rgb
    copy.assert_not_called()
    assert reserve.call_count == 1 + int(failed_prefetch)
    _assert_unlinked(allocate.spy_return.name)


@pytest.fixture
def prepared_segment(video_shm):
    diffusion_ipc._array_from_shm(video_shm.pack(_rgb(frames=6), finished=False))
    prepared = video_shm._pending.result(timeout=5)
    yield prepared
    assert video_shm._pending is None and prepared.buf is None
    _assert_unlinked(prepared.name)


def test_streaming_video_shm_close_retries_after_unlink(video_shm, prepared_segment):
    prepared_segment.close()
    prepared_segment.unlink()
    video_shm.close()


@pytest.mark.parametrize("tail", ["small", "inline", "audio", "aborted", "error"])
def test_streaming_video_shm_discards_unused_reservation(video_shm, prepared_segment, tail):
    rgb = _rgb(1)
    output = {
        "small": DiffusionOutput(output=rgb, chunk_index=1),
        "inline": DiffusionOutput(output=rgb[:1], chunk_index=1),
        "audio": DiffusionOutput(output=np.ones(300_000, dtype=np.float32), chunk_index=1),
        "aborted": DiffusionOutput(aborted=True, finished=False),
        "error": DiffusionOutput(error="failed", finished=False),
    }[tail]
    pack_diffusion_output_shm(output, video_shm=video_shm)
    if tail == "small":
        if sys.platform == "linux":
            assert output.output["name"] == prepared_segment.name
        with contextlib.closing(shared_memory.SharedMemory(name=output.output["name"])) as mapping:
            assert mapping.size == rgb.nbytes
    unpack_diffusion_output_shm(output)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux shrinks a prepared segment")
def test_streaming_video_shm_shrink_failure_does_not_publish(video_shm, prepared_segment, mocker):
    rgb = _rgb()
    output = DiffusionOutput(output=rgb, chunk_index=1)
    mocker.patch.object(os, "ftruncate", side_effect=OSError("shrink failed"))
    with pytest.raises(OSError, match="shrink failed"):
        pack_diffusion_output_shm(output, video_shm=video_shm)
    assert output.output is rgb


def _video_producer(conn: Connection, value: int) -> None:
    with contextlib.closing(diffusion_ipc.StreamingVideoSHM()) as stage:
        for i in range(3):
            conn.send(stage.pack(_rgb(value + i), finished=i == 2))
            assert conn.poll(90) and conn.recv() == i


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires POSIX prefetch")
def test_streaming_video_shm_concurrent_producers_with_slow_reader():
    held = []
    with _video_worker(_video_producer, 0) as first, _video_worker(_video_producer, 10) as second:
        readers = (first, second)
        for i in range(3):
            assert all(reader.poll(90) for reader in readers)
            for rank, reader in enumerate(readers):
                handle = reader.recv()
                assert handle["borrow_on_unpack"]
                held.append((diffusion_ipc._array_from_shm(handle)[:, :, ::2], rank * 10 + i))
                _assert_unlinked(handle["name"])
            for reader in readers:
                reader.send(i)
    for view, value in held:
        assert np.all(view == value)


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


@pytest.fixture
def clean_shm_ring_state():
    diffusion_ipc.release_shm_ring()
    with diffusion_ipc._CONSUMER_RING_LOCK:
        diffusion_ipc._CONSUMER_RING_IN_USE.clear()
    try:
        yield
    finally:
        diffusion_ipc.release_shm_ring()
        with diffusion_ipc._CONSUMER_RING_LOCK:
            diffusion_ipc._CONSUMER_RING_IN_USE.clear()


def _ring_slot_flag(name: str) -> int:
    with diffusion_ipc._PRODUCER_RING_LOCK:
        for slot in diffusion_ipc._PRODUCER_RING_SLOTS:
            if slot is not None and slot.name == name and slot.shm.buf is not None:
                return int(slot.shm.buf[0])
    raise AssertionError(f"Ring slot {name!r} not found")


def test_shm_ring_env_parsing_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_DIFFUSION_SHM_RING", raising=False)
    assert diffusion_ipc._shm_ring_num_slots() == 0

    for disabled in ("", "0", "-1", "invalid"):
        monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", disabled)
        assert diffusion_ipc._shm_ring_num_slots() == 0

    for enabled_default in ("1", "01", "+1"):
        monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", enabled_default)
        assert diffusion_ipc._shm_ring_num_slots() == diffusion_ipc._SHM_RING_DEFAULT_SLOTS

    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "3")
    assert diffusion_ipc._shm_ring_num_slots() == 3

    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "64")
    assert diffusion_ipc._shm_ring_num_slots() == diffusion_ipc._SHM_RING_MAX_SLOTS


def test_shm_ring_deterministic_release_and_wraparound_reuse(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "2")

    held: list[torch.Tensor] = []
    seen_names: set[str] = set()
    for step in range(6):
        tensor = torch.full((_large_numel(torch.float32),), float(step), dtype=torch.float32)
        handle = _pack_value_if_large(tensor)
        assert isinstance(handle, dict)
        assert handle["ring_slot"] is True
        assert handle["name"].startswith("vomni_ring_")
        assert not handle.get("borrow_on_unpack")
        assert _ring_slot_flag(handle["name"]) == 1
        seen_names.add(handle["name"])

        restored = _unpack_if_shm_handle(handle)
        assert isinstance(restored, torch.Tensor)
        assert _ring_slot_flag(handle["name"]) == 0
        held.append(restored)

    assert len(seen_names) == 2
    for step, restored in enumerate(held):
        assert torch.all(restored == float(step))


def test_shm_ring_resizes_slot_and_closes_superseded_consumer_mapping(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "1")
    monkeypatch.setattr(diffusion_ipc, "_SHM_RING_DEFAULT_SLOTS", 1)

    small = torch.arange(_large_numel(torch.float32), dtype=torch.float32)
    small_handle = _pack_value_if_large(small)
    assert isinstance(small_handle, dict) and small_handle["ring_slot"] is True
    small_name = small_handle["name"]
    torch.testing.assert_close(_unpack_if_shm_handle(small_handle), small)
    assert _ring_slot_flag(small_name) == 0

    cache_key = (small_handle["owner_pid"], small_handle["slot_idx"])
    _, old_consumer_shm = diffusion_ipc._CONSUMER_RING_SHM_CACHE[cache_key]

    large = torch.arange(_large_numel(torch.float32) * 2, dtype=torch.float32)
    large_handle = _pack_value_if_large(large)
    assert isinstance(large_handle, dict) and large_handle["ring_slot"] is True
    assert large_handle["name"] != small_name
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=small_name)

    torch.testing.assert_close(_unpack_if_shm_handle(large_handle), large)
    assert _ring_slot_flag(large_handle["name"]) == 0
    assert old_consumer_shm.buf is None


def test_shm_ring_full_and_oversized_fallback_to_oneshot_shm(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "2")

    t0 = torch.full((_large_numel(torch.float32),), 1.0, dtype=torch.float32)
    t1 = torch.full((_large_numel(torch.float32),), 2.0, dtype=torch.float32)
    t2 = torch.full((_large_numel(torch.float32),), 3.0, dtype=torch.float32)

    h0 = _pack_value_if_large(t0)
    h1 = _pack_value_if_large(t1)
    h2 = _pack_value_if_large(t2)
    try:
        assert isinstance(h0, dict) and h0["ring_slot"] is True
        assert isinstance(h1, dict) and h1["ring_slot"] is True
        assert isinstance(h2, dict) and not h2.get("ring_slot")

        torch.testing.assert_close(_unpack_if_shm_handle(h0), t0)
        torch.testing.assert_close(_unpack_if_shm_handle(h1), t1)
        torch.testing.assert_close(_unpack_if_shm_handle(h2), t2)
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=h2["name"])
        assert _ring_slot_flag(h0["name"]) == 0
        assert _ring_slot_flag(h1["name"]) == 0
    finally:
        _cleanup_shm_handle(h2)

    monkeypatch.setattr(diffusion_ipc, "_SHM_RING_MAX_SLOT_BYTES", 4096)
    oversized = np.arange(2048, dtype=np.float32)
    h_big = diffusion_ipc._array_to_shm(oversized)
    assert not h_big.get("ring_slot")
    np.testing.assert_array_equal(diffusion_ipc._array_from_shm(h_big), oversized)
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=h_big["name"])


def test_shm_ring_cache_eviction_resource_tracker_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "3")
    monkeypatch.setattr(diffusion_ipc, "_SHM_RING_CONSUMER_CACHE_MAX", 2)

    arrays = [np.full(1024, i + 1, dtype=np.float32) for i in range(3)]
    handles = [diffusion_ipc._array_to_shm(arr) for arr in arrays]
    names = [h["name"] for h in handles]
    assert all(h["ring_slot"] for h in handles)

    for handle, expected in zip(handles, arrays):
        restored = diffusion_ipc._array_from_shm(handle)
        np.testing.assert_array_equal(restored, expected)
        assert _ring_slot_flag(handle["name"]) == 0
    assert len(diffusion_ipc._CONSUMER_RING_SHM_CACHE) == 2
    assert not diffusion_ipc._CONSUMER_RING_IN_USE

    if sys.version_info < (3, 13):
        diffusion_ipc.release_consumer_shm_ring()
        unregistered: list[tuple[str, str]] = []
        from multiprocessing import resource_tracker

        monkeypatch.setattr(
            resource_tracker,
            "unregister",
            lambda seg_name, rtype: unregistered.append((seg_name, rtype)),
        )
        monkeypatch.setattr(diffusion_ipc, "_current_resource_tracker_id", lambda: (1, 200))
        key_diff, opened = diffusion_ipc._open_consumer_ring_shm(
            names[0],
            owner_pid=os.getpid() + 99999,
            slot_idx=0,
            owner_tracker_id=(1, 100),
        )
        diffusion_ipc._release_consumer_ring_shm(key_diff, opened)
        assert (opened._name, "shared_memory") in unregistered

        diffusion_ipc.release_consumer_shm_ring()
        unregistered.clear()
        for owner_tracker_id in ((1, 200), None):
            key_keep, opened_keep = diffusion_ipc._open_consumer_ring_shm(
                names[0],
                owner_pid=os.getpid() + 99999,
                slot_idx=0,
                owner_tracker_id=owner_tracker_id,
            )
            diffusion_ipc._release_consumer_ring_shm(key_keep, opened_keep)
            diffusion_ipc.release_consumer_shm_ring()
        assert unregistered == []

    diffusion_ipc.release_shm_ring()
    for name in names:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


def test_shm_ring_release_consumer_by_owner_pid(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "2")
    arr = np.arange(1024, dtype=np.float32)
    h0 = diffusion_ipc._array_to_shm(arr)
    h1 = diffusion_ipc._array_to_shm(arr + 1.0)
    h0["owner_pid"] = 10001
    h1["owner_pid"] = 10002

    np.testing.assert_array_equal(diffusion_ipc._array_from_shm(h0), arr)
    np.testing.assert_array_equal(diffusion_ipc._array_from_shm(h1), arr + 1.0)

    _, shm0 = diffusion_ipc._CONSUMER_RING_SHM_CACHE[(10001, h0["slot_idx"])]
    _, shm1 = diffusion_ipc._CONSUMER_RING_SHM_CACHE[(10002, h1["slot_idx"])]

    diffusion_ipc.release_consumer_shm_ring(owner_pids={10001})
    assert (10001, h0["slot_idx"]) not in diffusion_ipc._CONSUMER_RING_SHM_CACHE
    assert shm0.buf is None
    assert (10002, h1["slot_idx"]) in diffusion_ipc._CONSUMER_RING_SHM_CACHE
    assert shm1.buf is not None


def test_multiproc_executor_shutdown_releases_consumer_shm_ring(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "2")
    arr = np.arange(1024, dtype=np.float32)
    h0 = diffusion_ipc._array_to_shm(arr)
    h1 = diffusion_ipc._array_to_shm(arr + 1.0)
    h0["owner_pid"] = 20001
    h1["owner_pid"] = 20002
    np.testing.assert_array_equal(diffusion_ipc._array_from_shm(h0), arr)
    np.testing.assert_array_equal(diffusion_ipc._array_from_shm(h1), arr + 1.0)
    _, shm0 = diffusion_ipc._CONSUMER_RING_SHM_CACHE[(20001, h0["slot_idx"])]
    _, shm1 = diffusion_ipc._CONSUMER_RING_SHM_CACHE[(20002, h1["slot_idx"])]

    class _StoppedProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid

    class _InactiveFinalizer:
        alive = False

    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._closed = False
    executor._pump_stop = threading.Event()
    executor._processes = [_StoppedProc(20001)]
    executor._shutdown_cleaner = None
    executor._finalizer = _InactiveFinalizer()
    executor._result_pump_threads = []
    executor._futures_lock = threading.RLock()
    executor._rpc_futures = {}
    executor._output_futures = {}
    executor._batch_split_map = {}
    executor._completed_outputs = {}
    executor._dropped_output_ids = OrderedDict()

    executor.shutdown()

    assert (20001, h0["slot_idx"]) not in diffusion_ipc._CONSUMER_RING_SHM_CACHE
    assert shm0.buf is None
    assert (20002, h1["slot_idx"]) in diffusion_ipc._CONSUMER_RING_SHM_CACHE
    assert shm1.buf is not None


def test_shm_ring_enospc_fallocate_reuses_free_slot_without_sigbus(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "2")

    first = np.arange(4096, dtype=np.float32)
    h1 = diffusion_ipc._array_to_shm(first)
    assert h1["ring_slot"] is True
    np.testing.assert_array_equal(diffusion_ipc._array_from_shm(h1), first)

    def _fail_fallocate(_fd: int, _offset: int, _length: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "posix_fallocate", _fail_fallocate, raising=False)
    second = first + 1.0
    h2 = diffusion_ipc._array_to_shm(second)
    assert h2["ring_slot"] is True
    assert h2["name"] == h1["name"]
    np.testing.assert_array_equal(diffusion_ipc._array_from_shm(h2), second)


def test_shm_ring_create_slot_cleans_up_on_base_exception(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    allocated: list[shared_memory.SharedMemory] = []
    real_allocate = diffusion_ipc._allocate_shm

    def _track_allocate(size: int, *, name: str | None = None) -> shared_memory.SharedMemory:
        shm = real_allocate(size, name=name)
        allocated.append(shm)
        return shm

    def _interrupt_frombuffer(*_args, **_kwargs):
        raise KeyboardInterrupt("simulated signal during pre-fault")

    monkeypatch.setattr(diffusion_ipc, "_allocate_shm", _track_allocate)
    monkeypatch.setattr(np, "frombuffer", _interrupt_frombuffer)

    with pytest.raises(KeyboardInterrupt, match="simulated signal during pre-fault"):
        diffusion_ipc._create_producer_ring_slot_locked(0, 4096)

    assert len(allocated) == 1
    assert allocated[0].buf is None
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=allocated[0].name)


def test_shm_ring_pack_failure_releases_slot_without_unlinking(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "1")
    monkeypatch.setattr(diffusion_ipc, "_SHM_RING_DEFAULT_SLOTS", 1)

    first = torch.arange(_large_numel(torch.float32), dtype=torch.float32)
    second = torch.arange(_large_numel(torch.float32), dtype=torch.float32) + 1.0
    output = DiffusionOutput(output=first, trajectory_latents=second)

    real_tensor_to_shm = diffusion_ipc._tensor_to_shm
    calls = 0

    def fail_on_second(tensor, d2h_stream=None, created=None, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated mid-pack failure")
        return real_tensor_to_shm(tensor, d2h_stream=d2h_stream, created=created, **kwargs)

    monkeypatch.setattr(diffusion_ipc, "_tensor_to_shm", fail_on_second)
    with pytest.raises(RuntimeError, match="simulated mid-pack failure"):
        pack_diffusion_output_shm(output)

    assert output.output is first
    assert output.trajectory_latents is second
    slot0 = diffusion_ipc._PRODUCER_RING_SLOTS[0]
    assert slot0 is not None
    assert _ring_slot_flag(slot0.name) == 0

    monkeypatch.setattr(diffusion_ipc, "_tensor_to_shm", real_tensor_to_shm)
    reused = DiffusionOutput(output=first)
    pack_diffusion_output_shm(reused)
    assert isinstance(reused.output, dict)
    assert reused.output["ring_slot"] is True
    assert reused.output["name"] == slot0.name
    unpack_diffusion_output_shm(reused)
    torch.testing.assert_close(reused.output, first)


def test_shm_ring_coexists_with_streaming_video_shm(
    monkeypatch: pytest.MonkeyPatch,
    video_shm,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "2")
    rgb = _rgb(3, frames=3)

    output = DiffusionOutput(output=rgb, chunk_index=0, finished=False)
    pack_diffusion_output_shm(output, video_shm=video_shm)
    assert not output.output.get("ring_slot")
    assert output.output["borrow_on_unpack"] is True
    unpack_diffusion_output_shm(output)
    np.testing.assert_array_equal(output.output, rgb)

    second = DiffusionOutput(output=rgb, chunk_index=1, finished=True)
    pack_diffusion_output_shm(second, video_shm=video_shm)
    assert not second.output.get("ring_slot")
    unpack_diffusion_output_shm(second)
    np.testing.assert_array_equal(second.output, rgb)

    plain = DiffusionOutput(output=rgb, chunk_index=0, finished=True)
    pack_diffusion_output_shm(plain, video_shm=video_shm)
    assert plain.output["ring_slot"] is True
    unpack_diffusion_output_shm(plain)
    np.testing.assert_array_equal(plain.output, rgb)


def _spawn_shm_ring_producer(connection: Connection) -> None:
    """Pack multiple frames (including a slot resize) through the SHM ring in a spawned worker."""
    os.environ["VLLM_OMNI_DIFFUSION_SHM_RING"] = "2"
    try:
        for step in range(4):
            length = 4096 if step < 3 else 16384
            arr = np.full(length, float(step + 1), dtype=np.float32)
            handle = diffusion_ipc._array_to_shm(arr)
            connection.send(handle)
            assert connection.recv() == f"ack-{step}"
        assert connection.recv() == "shutdown"
    finally:
        diffusion_ipc.release_shm_ring()
        connection.close()


def test_shm_ring_spawn_cross_process_roundtrip_resize_and_shutdown(
    clean_shm_ring_state: None,
) -> None:
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    worker = ctx.Process(target=_spawn_shm_ring_producer, args=(child_conn,))
    worker.start()
    child_conn.close()
    seen_names: list[str] = []
    worker_pid = worker.pid
    assert worker_pid is not None
    try:
        for step in range(4):
            assert parent_conn.poll(30)
            handle = parent_conn.recv()
            assert handle["ring_slot"] is True
            assert handle["owner_pid"] == worker_pid
            seen_names.append(handle["name"])
            restored = diffusion_ipc._array_from_shm(handle)
            expected_len = 4096 if step < 3 else 16384
            assert restored.shape == (expected_len,)
            assert np.all(restored == float(step + 1))
            parent_conn.send(f"ack-{step}")
        parent_conn.send("shutdown")
        worker.join(timeout=20)
        assert worker.exitcode == 0
    finally:
        parent_conn.close()
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)
        diffusion_ipc.release_consumer_shm_ring(owner_pids={worker_pid})

    assert seen_names[2] == seen_names[0]
    assert seen_names[3] != seen_names[1]
    assert all(key[0] != worker_pid for key in diffusion_ipc._CONSUMER_RING_SHM_CACHE)
    for name in set(seen_names):
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


def test_discard_diffusion_output_shm_releases_ring_and_unlinks_oneshot(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "2")

    t0 = torch.full((_large_numel(torch.float32),), 10.0, dtype=torch.float32)
    t1 = torch.full((_large_numel(torch.float32),), 20.0, dtype=torch.float32)
    t2 = torch.full((_large_numel(torch.float32),), 30.0, dtype=torch.float32)

    stale_dp = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "wave_id": 1,
        "result": {"dp_rank": 0, "output": DiffusionOutput(output=t0)},
    }
    stale_batch = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "wave_id": 1,
        "result": BatchRunnerOutput.from_list(
            [
                RunnerOutput(request_id="r1", finished=True, result=DiffusionOutput(output=t1)),
                RunnerOutput(request_id="r2", finished=True, result=DiffusionOutput(output=t2)),
            ]
        ),
    }

    pack_diffusion_output_shm(stale_dp)
    pack_diffusion_output_shm(stale_batch)

    ring_handle_0 = stale_dp["result"]["output"].output
    ring_handle_1 = stale_batch["result"].runner_outputs[0].result.output
    oneshot_handle = stale_batch["result"].runner_outputs[1].result.output
    assert ring_handle_0["ring_slot"] is True
    assert ring_handle_1["ring_slot"] is True
    assert not oneshot_handle.get("ring_slot")
    assert _ring_slot_flag(ring_handle_0["name"]) == 1
    assert _ring_slot_flag(ring_handle_1["name"]) == 1

    diffusion_ipc.discard_diffusion_output_shm(stale_dp)
    diffusion_ipc.discard_diffusion_output_shm(stale_batch)

    assert _ring_slot_flag(ring_handle_0["name"]) == 0
    assert _ring_slot_flag(ring_handle_1["name"]) == 0
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=oneshot_handle["name"])

    reused_a = DiffusionOutput(output=t0 + 1.0)
    reused_b = DiffusionOutput(output=t1 + 1.0)
    pack_diffusion_output_shm(reused_a)
    pack_diffusion_output_shm(reused_b)
    assert {reused_a.output["name"], reused_b.output["name"]} == {
        ring_handle_0["name"],
        ring_handle_1["name"],
    }
    unpack_diffusion_output_shm(reused_a)
    unpack_diffusion_output_shm(reused_b)
    torch.testing.assert_close(reused_a.output, t0 + 1.0)
    torch.testing.assert_close(reused_b.output, t1 + 1.0)


def test_validate_wave_id_reclaims_stale_ring_slots_for_reuse(
    monkeypatch: pytest.MonkeyPatch,
    clean_shm_ring_state: None,
) -> None:
    monkeypatch.setenv("VLLM_OMNI_DIFFUSION_SHM_RING", "2")

    stale_tensor_0 = torch.full((_large_numel(torch.float32),), 1.0, dtype=torch.float32)
    stale_tensor_1 = torch.full((_large_numel(torch.float32),), 2.0, dtype=torch.float32)
    active_tensor = torch.full((_large_numel(torch.float32),), 99.0, dtype=torch.float32)

    stale_reply_0 = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "wave_id": 1,
        "result": {"dp_rank": 0, "output": DiffusionOutput(output=stale_tensor_0)},
    }
    stale_reply_1 = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "wave_id": 1,
        "result": DiffusionOutput(output=stale_tensor_1),
    }
    active_reply = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "wave_id": 2,
        "result": {"dp_rank": 0, "output": DiffusionOutput(output=active_tensor)},
    }

    pack_diffusion_output_shm(stale_reply_0)
    pack_diffusion_output_shm(stale_reply_1)
    pack_diffusion_output_shm(active_reply)

    stale_handle_0 = stale_reply_0["result"]["output"].output
    stale_handle_1 = stale_reply_1["result"].output
    active_handle = active_reply["result"]["output"].output
    slot_names = {stale_handle_0["name"], stale_handle_1["name"]}
    assert stale_handle_0["ring_slot"] is True
    assert stale_handle_1["ring_slot"] is True
    assert len(slot_names) == 2
    assert _ring_slot_flag(stale_handle_0["name"]) == 1
    assert _ring_slot_flag(stale_handle_1["name"]) == 1
    assert not active_handle.get("ring_slot")

    queued = iter([stale_reply_1, active_reply])
    executor = object.__new__(MultiprocDiffusionExecutor)
    monkeypatch.setattr(
        executor,
        "_dequeue_one_with_failure_polling",
        lambda _deadline, _method, _mq=None: next(queued),
    )

    accepted = executor._validate_wave_id(stale_reply_0, expected_wave_id=2, deadline=None, method="execute_model")
    assert accepted is active_reply
    assert _ring_slot_flag(stale_handle_0["name"]) == 0
    assert _ring_slot_flag(stale_handle_1["name"]) == 0

    unpack_diffusion_output_shm(accepted)
    torch.testing.assert_close(accepted["result"]["output"].output, active_tensor)

    next_wave_0 = DiffusionOutput(output=active_tensor + 1.0)
    next_wave_1 = DiffusionOutput(output=active_tensor + 2.0)
    pack_diffusion_output_shm(next_wave_0)
    pack_diffusion_output_shm(next_wave_1)
    assert next_wave_0.output["ring_slot"] is True
    assert next_wave_1.output["ring_slot"] is True
    assert {next_wave_0.output["name"], next_wave_1.output["name"]} == slot_names
    unpack_diffusion_output_shm(next_wave_0)
    unpack_diffusion_output_shm(next_wave_1)
    torch.testing.assert_close(next_wave_0.output, active_tensor + 1.0)
    torch.testing.assert_close(next_wave_1.output, active_tensor + 2.0)

    overflow_0 = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "wave_id": 3,
        "result": DiffusionOutput(output=stale_tensor_0),
    }
    overflow_1 = {
        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
        "wave_id": 3,
        "result": DiffusionOutput(output=stale_tensor_1),
    }
    pack_diffusion_output_shm(overflow_0)
    pack_diffusion_output_shm(overflow_1)
    overflow_queue = iter([overflow_1])
    monkeypatch.setattr(executor, "_MAX_STALE_DISCARDS", 1)
    monkeypatch.setattr(
        executor,
        "_dequeue_one_with_failure_polling",
        lambda _deadline, _method, _mq=None: next(overflow_queue),
    )
    with pytest.raises(TimeoutError, match="Discarded 1 stale RPC responses"):
        executor._validate_wave_id(overflow_0, expected_wave_id=4, deadline=None, method="execute_model")
    assert _ring_slot_flag(overflow_0["result"].output["name"]) == 0
    assert _ring_slot_flag(overflow_1["result"].output["name"]) == 0
