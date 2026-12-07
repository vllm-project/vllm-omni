# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PP workers must accept the next RPC while a terminal output is packed."""

import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import vllm_omni.diffusion.distributed.parallel_state as parallel_state
import vllm_omni.diffusion.ipc as diffusion_ipc
import vllm_omni.diffusion.worker.diffusion_worker as worker_module
from vllm_omni.diffusion.data import DiffusionOutput, RpcReply
from vllm_omni.diffusion.ipc import pack_diffusion_output_shm, unpack_diffusion_output_shm
from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _worker(monkeypatch, outputs):
    proc = WorkerProc.__new__(WorkerProc)
    proc.gpu_id = 1
    proc.od_config = SimpleNamespace(
        streaming_output=False,
        video_output_transport=SimpleNamespace(enable_registered_shm=False),
    )
    proc.result_mq = queue.Queue()
    proc._enqueue_result = proc.result_mq.put
    proc._async_output_queue = queue.Queue()
    proc._async_output_done = threading.Condition()
    proc._async_output_pending = 0
    proc.worker = SimpleNamespace(
        device=torch.device("cpu"),
        execute_method=lambda *args, **kwargs: next(outputs),
    )
    monkeypatch.setattr(proc, "_is_stage_leader", lambda: True)
    monkeypatch.setattr(parallel_state, "get_pipeline_parallel_rank", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_pipeline_parallel_world_size", lambda: 2)
    fake_torch = MagicMock()
    fake_torch.accelerator.current_accelerator.return_value.type = "cpu"
    monkeypatch.setattr(worker_module, "torch", fake_torch)
    monkeypatch.setattr(worker_module.current_omni_platform, "record_device_event", lambda: object())
    return proc, fake_torch.Stream.return_value


def _rpc(proc, rpc_id):
    proc._execute_role_rpc(
        {"method": "execute_stepwise", "exec_all_ranks": True, "reply_roles": {"entry": "e", "result": rpc_id}}
    )


def _output(request_id, *, finished=True, dtype=torch.float32):
    return BatchRunnerOutput.from_list(
        [
            RunnerOutput(
                request_id=request_id,
                step_index=4,
                finished=finished,
                result=DiffusionOutput(output=torch.arange(4096, dtype=dtype)) if finished else None,
            )
        ]
    )


def test_last_stage_defers_non_terminal_result_until_device_event_without_blocking_next_rpc(monkeypatch):
    step0 = _output("q0", finished=False)
    step1 = _output("q1", finished=False)
    step2 = _output("q2", finished=False)
    proc, stream = _worker(monkeypatch, iter([step0, step1, step2]))
    monkeypatch.setattr(
        worker_module.current_omni_platform,
        "record_device_event",
        MagicMock(side_effect=AssertionError("non-terminal steps must not use blocking D2H record_device_event")),
    )
    pack = MagicMock(side_effect=AssertionError("non-terminal steps have no output tensors to pack"))
    monkeypatch.setattr(worker_module, "pack_diffusion_output_shm", pack)

    event0, event1 = MagicMock(), MagicMock()
    worker_module.torch.Event.side_effect = [event0, event1]
    entered, release = threading.Event(), threading.Event()

    def synchronize_event0():
        entered.set()
        assert release.wait(2)

    event0.synchronize.side_effect = synchronize_event0

    _rpc(proc, "r0")
    event0.record.assert_called_once()
    assert proc.result_mq.empty()

    background = threading.Thread(target=proc._async_output_loop, daemon=True)
    background.start()
    try:
        assert entered.wait(2)
        assert proc.drain_async_outputs(timeout=0) is False
        assert proc.result_mq.empty()

        # Worker RPC loop accepts the next step while r0 waits on its device event.
        _rpc(proc, "r1")
        event1.record.assert_called_once()
        assert proc.result_mq.empty()

        release.set()
        reply0 = proc.result_mq.get(timeout=2)
        reply1 = proc.result_mq.get(timeout=2)
        assert isinstance(reply0, RpcReply) and reply0.rpc_id == "r0" and reply0.result is step0
        assert isinstance(reply1, RpcReply) and reply1.rpc_id == "r1" and reply1.result is step1
        event1.synchronize.assert_called_once()
        stream.wait_event.assert_not_called()
        stream.synchronize.assert_not_called()
        assert proc.drain_async_outputs(timeout=1)

        # Without an accelerator, non-terminal replies fall back to immediate delivery.
        worker_module.torch.accelerator.is_available.return_value = False
        _rpc(proc, "r2")
        reply2 = proc.result_mq.get_nowait()
        assert isinstance(reply2, RpcReply) and reply2.rpc_id == "r2" and reply2.result is step2
        assert proc._async_output_queue.empty()
    finally:
        release.set()
        proc._async_output_queue.put(None)
        background.join(2)


def test_deferred_step_event_failure_completes_result_role_with_error(monkeypatch):
    proc, _ = _worker(monkeypatch, iter([_output("q0", finished=False)]))
    failing_event = MagicMock()
    failing_event.synchronize.side_effect = RuntimeError("device step failed")
    worker_module.torch.Event.return_value = failing_event

    _rpc(proc, "r0")
    assert proc.result_mq.empty()
    proc._async_output_queue.put(None)
    proc._async_output_loop()

    reply = proc.result_mq.get_nowait()
    assert isinstance(reply, RpcReply) and reply.rpc_id == "r0"
    assert reply.error and "device step failed" in reply.error
    assert proc.drain_async_outputs(timeout=0)


def test_non_terminal_step_event_record_failure_sends_error_reply(monkeypatch):
    proc, _ = _worker(monkeypatch, iter([_output("q0", finished=False)]))
    failing_event = MagicMock()
    failing_event.record.side_effect = RuntimeError("event record failed")
    worker_module.torch.Event.return_value = failing_event

    _rpc(proc, "r0")

    replies = [proc.result_mq.get_nowait(), proc.result_mq.get_nowait()]
    assert proc.result_mq.empty()
    assert {reply.rpc_id for reply in replies} == {"e", "r0"}
    for reply in replies:
        assert isinstance(reply, RpcReply)
        assert reply.result is None
        assert reply.error and "event record failed" in reply.error
    assert proc._async_output_queue.empty()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_terminal_pack_does_not_block_next_step_and_preserves_output(monkeypatch, dtype):
    monkeypatch.setattr(diffusion_ipc, "_SHM_TENSOR_THRESHOLD", 1)
    terminal = _output("q0", dtype=dtype)
    expected = terminal.runner_outputs[0].result.output.clone()
    next_step = _output("q1", finished=False)
    proc, stream = _worker(monkeypatch, iter([terminal, next_step]))
    next_event = MagicMock()
    worker_module.torch.Event.return_value = next_event
    entered, release = threading.Event(), threading.Event()

    def pack(output, **kwargs):
        if output is terminal:
            entered.set()
            assert release.wait(2)
        return pack_diffusion_output_shm(output)

    monkeypatch.setattr(worker_module, "pack_diffusion_output_shm", pack)
    monkeypatch.setattr(diffusion_ipc, "pack_diffusion_output_shm", pack)
    producer = threading.Thread(target=_rpc, args=(proc, "r0"), daemon=True)
    producer.start()
    producer.join(0.5)
    try:
        assert not producer.is_alive(), "terminal D2H/SHM packing blocks the worker RPC loop"
        assert proc.result_mq.empty(), "step_done must wait until the output is ready"
        background = threading.Thread(target=proc._async_output_loop, daemon=True)
        background.start()
        assert entered.wait(1)
        assert proc.drain_async_outputs(timeout=0) is False
        next_producer = threading.Thread(target=_rpc, args=(proc, "r1"), daemon=True)
        next_producer.start()
        next_producer.join(0.5)
        assert not next_producer.is_alive(), "next non-terminal RPC must not block behind terminal packing"
        next_event.record.assert_called_once()
        assert proc.result_mq.empty()
        release.set()
        reply = proc.result_mq.get(timeout=2)
        assert isinstance(reply, RpcReply) and reply.rpc_id == "r0" and reply.error is None
        assert reply.result.runner_outputs[0].result.output["__tensor_shm__"] is True
        unpack_diffusion_output_shm(reply.result)
        assert torch.equal(reply.result.runner_outputs[0].result.output, expected)
        assert reply.result.runner_outputs[0].result.output.dtype == dtype
        assert reply.result.runner_outputs[0].request_id == "q0"
        next_reply = proc.result_mq.get(timeout=2)
        assert isinstance(next_reply, RpcReply) and next_reply.rpc_id == "r1" and next_reply.error is None
        assert next_reply.result is next_step
        assert proc.drain_async_outputs(timeout=1)
        stream.wait_event.assert_called_once()
        stream.synchronize.assert_called_once()
        next_event.synchronize.assert_called_once()
    finally:
        release.set()
        producer.join(2)
        if "next_producer" in locals():
            next_producer.join(2)
        proc._async_output_queue.put(None)
        if "background" in locals():
            background.join(2)


def test_terminal_pack_failure_completes_original_rpc_with_error(monkeypatch):
    proc, _ = _worker(monkeypatch, iter([_output("q0")]))

    def fail(*args, **kwargs):
        raise RuntimeError("packing failed")

    monkeypatch.setattr(worker_module, "pack_diffusion_output_shm", fail)
    monkeypatch.setattr(diffusion_ipc, "pack_diffusion_output_shm", fail)
    _rpc(proc, "r0")
    proc._async_output_queue.put(None)
    proc._async_output_loop()
    reply = proc.result_mq.get_nowait()
    assert isinstance(reply, RpcReply) and reply.rpc_id == "r0"
    assert reply.error and reply.result is None
    assert proc.drain_async_outputs(timeout=0)
    assert proc.result_mq.empty()


@pytest.mark.parametrize("streaming,mixed", [(True, False), (False, True)])
def test_mutable_streaming_and_mixed_batches_keep_synchronous_transport(monkeypatch, streaming, mixed):
    result = _output("q0")
    if mixed:
        result.runner_outputs.extend(_output("q1", finished=False).runner_outputs)
    proc, _ = _worker(monkeypatch, iter([result]))
    proc.od_config.streaming_output = streaming
    monkeypatch.setattr(worker_module, "pack_diffusion_output_shm", lambda output: output)
    monkeypatch.setattr(diffusion_ipc, "pack_diffusion_output_shm", lambda output: output)
    _rpc(proc, "r0")
    assert proc.result_mq.get_nowait().result is result
    assert proc._async_output_queue.empty()


def test_side_stream_materializes_small_device_tensors_before_queue_serialization(monkeypatch):
    tensor = MagicMock(spec=torch.Tensor)
    tensor.device = torch.device("cuda:1")
    tensor.nelement.return_value = 1
    tensor.element_size.return_value = 4
    tensor.untyped_storage.return_value.nbytes.return_value = 4
    stream = object()
    handle = {"__tensor_shm__": True, "name": "test-only"}
    copy = MagicMock(return_value=handle)
    monkeypatch.setattr(diffusion_ipc, "_tensor_to_shm", copy)
    output = DiffusionOutput(output=tensor)
    pack_diffusion_output_shm(output, d2h_stream=stream)
    assert output.output is handle, "small device tensors must not fall through to synchronous pickle D2H"
    assert copy.call_args.kwargs["d2h_stream"] is stream


def test_empty_output_shm_round_trip_preserves_shape_and_dtype():
    # Side-stream transport also materializes empty device tensor fields.
    # POSIX SHM still requires a positive allocation size for their encoding.
    array = np.empty((0, 3), dtype=np.float32)
    handle = diffusion_ipc._array_to_shm(array)
    restored = diffusion_ipc._array_from_shm(handle)
    assert restored.shape == array.shape
    assert restored.dtype == array.dtype


@pytest.mark.parametrize("shape", [(), (0, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scalar_and_empty_tensor_shm_round_trip_preserves_shape_and_dtype(shape, dtype):
    tensor = torch.tensor(3.5, dtype=dtype) if shape == () else torch.empty(shape, dtype=dtype)
    handle = diffusion_ipc._tensor_to_shm(tensor)
    restored = diffusion_ipc._tensor_from_shm(handle)
    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert restored.device.type == "cpu"
    assert torch.equal(restored, tensor)


@pytest.mark.parametrize("with_stream", [True, False])
@pytest.mark.parametrize("supports_device_ipc", [True, False])
def test_small_device_tensor_packing_matrix(monkeypatch, with_stream, supports_device_ipc):
    import sys

    host = torch.tensor(2.25, dtype=torch.float32)
    tensor = MagicMock(spec=torch.Tensor)
    tensor.device = torch.device("cuda:1")
    tensor.nelement.return_value = 1
    tensor.element_size.return_value = 4
    tensor.untyped_storage.return_value.nbytes.return_value = 4
    tensor.detach.return_value.cpu.return_value.contiguous.return_value = host

    platform = SimpleNamespace(supports_device_tensor_ipc=lambda: supports_device_ipc)
    platforms_mod = sys.modules["vllm_omni.platforms"]
    monkeypatch.setattr(platforms_mod, "_current_omni_platform", platform)
    monkeypatch.setitem(vars(platforms_mod), "current_omni_platform", platform)

    handle = {"__tensor_shm__": True, "name": "small-device"}
    to_shm = MagicMock(return_value=handle)
    monkeypatch.setattr(diffusion_ipc, "_tensor_to_shm", to_shm)

    stream = object() if with_stream else None
    result = diffusion_ipc._pack_tensor_if_large(tensor, d2h_stream=stream)
    if with_stream:
        assert result is handle
        assert to_shm.call_args.kwargs["d2h_stream"] is stream
    elif supports_device_ipc:
        assert result is tensor
        to_shm.assert_not_called()
    else:
        assert result is host
        to_shm.assert_not_called()


def test_pack_diffusion_output_shm_cleans_up_created_segments_on_later_field_failure(monkeypatch):
    from multiprocessing import shared_memory

    created_names: list[str] = []
    real_tensor_to_shm = diffusion_ipc._tensor_to_shm

    def tracking_tensor_to_shm(tensor, **kwargs):
        handle = real_tensor_to_shm(tensor, **kwargs)
        created_names.append(handle["name"])
        return handle

    monkeypatch.setattr(diffusion_ipc, "_SHM_TENSOR_THRESHOLD", 1)
    monkeypatch.setattr(diffusion_ipc, "_tensor_to_shm", tracking_tensor_to_shm)

    backing = torch.arange(1024, dtype=torch.float32)
    small_view = backing[:2]
    bad_field = MagicMock(spec=torch.Tensor)
    bad_field.device = torch.device("cpu")
    bad_field.nelement.return_value = 1024
    bad_field.element_size.return_value = 4
    bad_field.untyped_storage.return_value.nbytes.return_value = 4096
    bad_field.detach.side_effect = RuntimeError("later field failed")

    output = DiffusionOutput(output=small_view, trajectory_latents=bad_field)
    with pytest.raises(RuntimeError, match="later field failed"):
        pack_diffusion_output_shm(output)

    assert len(created_names) == 1
    assert output.output is small_view
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=created_names[0])


@pytest.mark.parametrize(
    ("worker_device", "expected_device", "expect_bind", "expect_query"),
    [
        (torch.device("cuda", 2), torch.device("cuda", 2), 2, False),
        (torch.device("cuda", 0), torch.device("cuda", 0), 0, False),
        (torch.device("privateuseone"), torch.device("privateuseone", 2), 2, True),
        (torch.device("cpu", 0), torch.device("cpu", 0), None, False),
    ],
)
def test_async_output_thread_binds_resolved_worker_device_before_stream_and_event(
    monkeypatch, worker_device, expected_device, expect_bind, expect_query
):
    thread_state = threading.local()
    thread_state.device_index = 2  # Main worker thread selected logical device 2.
    events: list[tuple[str, object]] = []
    query_calls = 0

    def current_device_index() -> int:
        nonlocal query_calls
        query_calls += 1
        return getattr(thread_state, "device_index", 0)

    def set_device_index(idx: int) -> None:
        thread_state.device_index = idx
        events.append(("bind", idx))

    def make_stream(*, device):
        events.append(("stream", (device, getattr(thread_state, "device_index", 0))))
        return MagicMock()

    proc, _ = _worker(monkeypatch, iter([_output("q0", finished=False)]))
    proc.gpu_id = 7
    proc.worker = SimpleNamespace(device=worker_device, execute_method=proc.worker.execute_method)
    fake_torch = worker_module.torch
    fake_torch.device = torch.device
    fake_torch.accelerator.current_device_index.side_effect = current_device_index
    fake_torch.accelerator.set_device_index.side_effect = set_device_index
    fake_torch.Stream.side_effect = make_stream

    step_event = MagicMock()
    step_event.synchronize.side_effect = lambda: events.append(("sync", getattr(thread_state, "device_index", 0)))
    fake_torch.Event.return_value = step_event

    # Capture device on the main worker thread (as WorkerProc.__init__ does),
    # then run _async_output_loop on a fresh child thread defaulting to index 0.
    proc._async_output_device = proc._resolve_async_output_device()
    _rpc(proc, "r0")
    proc._async_output_queue.put(None)

    bg = threading.Thread(target=proc._async_output_loop, daemon=True)
    bg.start()
    bg.join(2)
    assert not bg.is_alive()

    reply = proc.result_mq.get_nowait()
    assert isinstance(reply, RpcReply) and reply.rpc_id == "r0" and reply.error is None
    assert query_calls == (1 if expect_query else 0)
    if expect_bind is None:
        assert [tag for tag, _ in events] == ["stream", "sync"]
        assert events[0] == ("stream", (expected_device, 0))
    else:
        assert events == [
            ("bind", expect_bind),
            ("stream", (expected_device, expect_bind)),
            ("sync", expect_bind),
        ]


def test_async_output_thread_startup_failure_propagates_error_and_drains(monkeypatch):
    proc, _ = _worker(monkeypatch, iter([_output("q0"), _output("q1"), _output("q2")]))
    proc.worker = SimpleNamespace(device=torch.device("cuda", 1), execute_method=proc.worker.execute_method)
    worker_module.torch.device = torch.device
    worker_module.torch.Stream.side_effect = RuntimeError("stream init failed")
    log_exc = MagicMock()
    monkeypatch.setattr(worker_module.logger, "exception", log_exc)
    proc._async_output_device = proc._resolve_async_output_device()

    _rpc(proc, "r0")
    _rpc(proc, "r1")
    _rpc(proc, "r2")
    proc._async_output_queue.put(None)

    bg = threading.Thread(target=proc._async_output_loop, daemon=True)
    bg.start()
    bg.join(2)
    assert not bg.is_alive()

    replies = [proc.result_mq.get_nowait() for _ in range(3)]
    assert [reply.rpc_id for reply in replies] == ["r0", "r1", "r2"]
    for reply in replies:
        assert isinstance(reply, RpcReply) and reply.result is None
        assert reply.error and "stream init failed" in reply.error
    assert log_exc.call_count == 1
    assert proc.drain_async_outputs(timeout=1)


def test_terminal_handoff_fences_producer_when_device_event_is_none(monkeypatch):
    order: list[str] = []
    proc, _ = _worker(monkeypatch, iter([_output("q0")]))
    monkeypatch.setattr(worker_module.current_omni_platform, "record_device_event", lambda: None)
    monkeypatch.setattr(worker_module.current_omni_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        worker_module.current_omni_platform,
        "synchronize",
        lambda: order.append("synchronize"),
    )
    worker_module.torch.accelerator.is_available.return_value = True

    orig_put = proc._async_output_queue.put

    def tracking_put(item):
        order.append("enqueue")
        return orig_put(item)

    monkeypatch.setattr(proc._async_output_queue, "put", tracking_put)
    _rpc(proc, "r0")

    assert order == ["synchronize", "enqueue"]
