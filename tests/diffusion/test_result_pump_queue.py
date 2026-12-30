# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the request-mode result pump with a spawned vLLM queue writer."""

import multiprocessing as mp
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from multiprocessing.connection import Connection

import pytest
from PIL import Image
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

from tests.diffusion.test_result_pump import _make_executor
from vllm_omni.diffusion.data import AsyncDiffusionOutput, AsyncOutputKind, DiffusionOutput
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_SLOT_BYTES = 24 * 1024**2
_OVERFLOW_BYTES = 28 * 1024**2
ResultQueue = tuple[MultiprocDiffusionExecutor, MessageQueue, Callable[[tuple[str, float, int]], None]]


def _result_writer(connection: Connection) -> None:
    writer = MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=_SLOT_BYTES, max_chunks=2)
    try:
        connection.send(writer.export_handle())
        writer.wait_until_ready()
        while connection.poll(60):
            command = connection.recv()
            if command is None:
                return
            key, gap_s, chunks = command
            payload = b"x" * _OVERFLOW_BYTES if chunks else key
            writer.enqueue(
                AsyncDiffusionOutput(kind=AsyncOutputKind.COMPUTE_DONE, rpc_id=key, async_output_id=key),
                timeout=5,
            )
            if gap_s:
                time.sleep(gap_s)
            for index in range(chunks):
                writer.enqueue(
                    AsyncDiffusionOutput(
                        kind=AsyncOutputKind.CHUNK_READY,
                        request_id=key,
                        chunk_index=index,
                        async_output_id=f"{key}-{index}",
                        output=DiffusionOutput(output=payload),
                    ),
                    timeout=5,
                )
            writer.enqueue(
                AsyncDiffusionOutput(
                    kind=AsyncOutputKind.OUTPUT_READY,
                    async_output_id=key,
                    output=DiffusionOutput(output=payload),
                ),
                timeout=5,
            )
        raise TimeoutError("No command from the result queue reader")
    finally:
        writer.shutdown()
        connection.close()


@pytest.fixture
def result_queue() -> Iterator[ResultQueue]:
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_result_writer, args=(child,))
    process.start()
    child.close()
    try:
        assert parent.poll(120), "Timed out waiting for the queue handle"
        executor = _make_executor()
        reader = executor._init_result_queue(parent.recv())
        assert reader.local_socket.poll(timeout=10000), "Queue writer did not acknowledge the subscription"
        reader.wait_until_ready()
        executor._result_mq = reader
        yield executor, reader, parent.send
        parent.send(None)
    finally:
        parent.close()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
    assert process.exitcode == 0


def _encode_images(started: threading.Event, stop: threading.Event) -> None:
    with Image.new("RGB", (512, 512)) as image:
        while not stop.is_set():
            with BytesIO() as buffer:
                image.save(buffer, format="PNG")
            started.set()


def test_result_pump_delivers_pairs_and_overflow_under_load(result_queue: ResultQueue) -> None:
    executor, reader, send = result_queue
    delivered: list[str] = []

    def on_chunk(request_id: str, index: int, output: DiffusionOutput | None, error: str | None) -> None:
        if output is not None and error is None:
            delivered.append(f"{request_id}-{index}")

    executor.register_chunk_ready_handler(on_chunk)
    executor._start_result_pump()
    pump = executor._result_pump_threads[0]
    started = threading.Event()
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        encoder = pool.submit(_encode_images, started, stop)
        try:
            assert started.wait(5), "PNG encoder did not start"
            burst = [(gap, 0) for gap in (0.001, 0.002, 0.005, 0.015, 0.025, 0.040)]
            for i, (gap_s, chunks) in enumerate([*burst, *burst, (0.0, 2)]):
                if i == len(burst):
                    time.sleep(1.15)
                    assert pump.is_alive()
                key = str(i)
                rpc: Future[AsyncDiffusionOutput] = Future()
                rpc.add_done_callback(lambda _: delivered.append("compute"))
                with executor._futures_lock:
                    executor._rpc_futures[key] = rpc
                output = executor.wait_output_ready(key)
                send((key, gap_s, chunks))
                result = output.result(timeout=5 if chunks else 0.9)
                assert rpc.done()
                assert rpc.result().async_output_id == key
                assert delivered == ["compute", *(f"{key}-{n}" for n in range(chunks))]
                delivered.clear()
                expected = b"x" * _OVERFLOW_BYTES if chunks else key
                assert result.output == expected
                for n in range(chunks):
                    assert executor.wait_output_ready(f"{key}-{n}").result(timeout=1).output == expected
            assert reader._spin_condition.busy_loop_s == 0
        finally:
            stop.set()
            executor.shutdown()
            encoder.result(timeout=5)
    assert not pump.is_alive()


def test_shutdown_wakes_idle_result_reader(result_queue: ResultQueue, monkeypatch: pytest.MonkeyPatch) -> None:
    _, reader, _ = result_queue
    spin = reader._spin_condition
    spin.busy_loop_s = 0.0
    waiting = threading.Event()
    poll = spin.poller.poll

    def signal_poll(timeout: int | None = None) -> object:
        waiting.set()
        return poll(timeout=timeout)

    monkeypatch.setattr(spin.poller, "poll", signal_poll)
    with ThreadPoolExecutor(max_workers=1) as pool:
        read = pool.submit(reader.dequeue, timeout=5)
        assert waiting.wait(2)
        reader.shutdown()
        with pytest.raises(RuntimeError, match="cancelled"):
            read.result(timeout=1)
