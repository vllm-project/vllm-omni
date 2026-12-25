# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Event, Lock, Timer
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
import torch

from vllm_omni.distributed.ec_transfer.client import EncoderEndpoint, connect_encoder
from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError, EncoderRequestError
from vllm_omni.distributed.ec_transfer.transport import (
    IPC_BUFFER_BYTES,
    EncoderChannel,
    IpcInputs,
    IpcSlot,
    consume_embeddings,
    create_device_executor,
    create_ec_connector,
    cuda_ipc_buffer,
    detach_shared_storage,
    mapped_tensors,
    pack_embeddings,
    receive_message,
    send_message,
    stage_tensors,
    thread_codec,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_ec_round_trip_preserves_frame_and_request_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    producer = create_ec_connector(str(tmp_path), "ec_producer")
    consumer = create_ec_connector(str(tmp_path), "ec_consumer")
    audio = torch.arange(24, dtype=torch.bfloat16).view(3, 8)
    video = torch.ones(64, 8, dtype=torch.bfloat16)
    output = ([video, video + 1], [None, audio, audio[:0]])
    packed, layout, rows = pack_embeddings(output)
    key = uuid4().hex
    producer.save_caches({key: packed}, key)
    assert producer.has_cache_item(key)
    reader, writer = socket.socketpair()
    with reader, writer:
        send_message(writer, (key, layout, rows))
        frames, requests = consume_embeddings(consumer, tmp_path, receive_message(reader))
    assert len(frames) == 2 and len(requests) == 3 and requests[0] is None
    for expected, actual in zip([*output[0], *output[1][1:]], [*frames, *requests[1:]], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert list(tmp_path.iterdir()) == []


def test_ipc_event_unavailable_releases_allocation(monkeypatch):
    from vllm_omni.distributed.ec_transfer import transport as enc

    released = Event()

    @contextmanager
    def allocate(device, *, size_bytes=IPC_BUFFER_BYTES):
        try:
            yield torch.empty(8), b"memory"
        finally:
            released.set()

    monkeypatch.setattr(enc, "cuda_ipc_buffer", allocate)
    monkeypatch.setattr(
        torch, "get_device_module", Mock(return_value=Mock(Event=Mock(side_effect=RuntimeError("no IPC"))))
    )
    exchange = Mock()
    with ExitStack() as resources:
        assert IpcSlot.open(resources, torch.device("cuda"), exchange) is None
        assert released.is_set()
    exchange.assert_not_called()


def test_rejected_reply_keeps_private_details_off_the_client_and_channel_usable():
    peer, sock = socket.socketpair()
    with peer, sock:
        channel = EncoderChannel(sock, ".")
        send_message(peer, (False, "Permission denied: /private/encoder/cache"))
        with pytest.raises(EncoderBatchRejectedError, match="^Encoder request failed$"):
            channel.exchange(("patches", []))
        send_message(peer, (True, "next"))
        assert channel.exchange(("patches", [])) == "next"


def test_connect_mismatch_hides_socket_path(tmp_path):
    tmp_path.chmod(0o700)
    sock_path = tmp_path / "private-encoder.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(sock_path))
    listener.listen(1)

    def serve() -> None:
        conn, _ = listener.accept()
        with conn:
            send_message(conn, ("other-model", "rev", "torch.float32", str(tmp_path), True))

    with listener, ThreadPoolExecutor(1) as pool:
        future = pool.submit(serve)
        mc = SimpleNamespace(model="expected-model", revision="rev", dtype=torch.float32)
        with ExitStack() as resources, pytest.raises(ValueError, match="same model, revision and dtype") as exc_info:
            connect_encoder(str(sock_path), mc, resources)
        future.result(timeout=5)
        assert str(sock_path) not in str(exc_info.value)


def test_closed_channel_never_writes_ipc_slot(monkeypatch):
    stage = Mock(return_value=None)
    monkeypatch.setattr("vllm_omni.distributed.ec_transfer.transport.stage_tensors", stage)
    peer, sock = socket.socketpair()
    with peer, sock:
        channel = EncoderChannel(sock, ".")
        channel.slot = Mock()
        sock.close()
        with pytest.raises(OSError, match="closed"):
            channel.call("patches", [], prepare_ipc=Mock())
    stage.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "error"),
    [("send", TimeoutError), ("partial", TimeoutError)],
)
def test_transport_failure_disconnects_endpoint(failure, error):
    peer, sock = socket.socketpair()
    with peer, sock:
        endpoint = EncoderEndpoint.__new__(EncoderEndpoint)
        endpoint.lock = Lock()
        endpoint.closed = False
        endpoint.channel = EncoderChannel(sock, ".", timeout_s=0.1)
        endpoint.resources = ExitStack()
        endpoint.resources.enter_context(sock)
        payload = b""
        if failure == "send":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            payload = bytes(1024 * 1024)
        else:
            peer.sendall(b"\x00\x00\x00\x08x")
        watchdog = Timer(3, peer.close)
        watchdog.start()
        try:
            with pytest.raises(error):
                endpoint.call("patches", payload)
            assert endpoint.channel is None
        finally:
            watchdog.cancel()


def test_consume_wraps_ipc_and_ec_load_failures(tmp_path, monkeypatch):
    class UncopyableSlot(torch.Tensor):
        def clone(self, *args, **kwargs):
            raise torch.OutOfMemoryError("no memory for window replay")

    packed, layout, rows = pack_embeddings([torch.ones(2, 2)])
    descriptor = ({"dtype": "float32", "shape": tuple(packed.shape)}, layout, rows)
    slot = torch.empty(64, dtype=torch.uint8).as_subclass(UncopyableSlot)
    with pytest.raises(EncoderRequestError, match="Failed to copy"):
        consume_embeddings(None, tmp_path, descriptor, slot)

    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    consumer = create_ec_connector(str(tmp_path), "ec_consumer")
    with pytest.raises(EncoderRequestError, match="Invalid encoder EC key"):
        consume_embeddings(consumer, tmp_path, ("../escape", layout, rows))
    with pytest.raises(EncoderRequestError, match="Failed to read"):
        consume_embeddings(consumer, tmp_path, (uuid4().hex, layout, rows))


def test_thread_local_msgpack_codec_isolates_threads():
    main_codec = thread_codec()
    assert thread_codec() is main_codec
    with ThreadPoolExecutor(max_workers=2) as pool:
        other = pool.submit(thread_codec).result(timeout=5)
    assert other[0] is not main_codec[0] and other[1] is not main_codec[1]


def test_ipc_slot_accept_omits_unused_server_stream(monkeypatch):
    from vllm_omni.distributed.ec_transfer import transport as enc

    @contextmanager
    def map_buffer(device, *, handle=None, size_bytes=IPC_BUFFER_BYTES):
        yield torch.empty(16, dtype=torch.uint8), handle

    event_cls = Mock()
    event_cls.return_value.ipc_handle.return_value = b"server-ev"
    monkeypatch.setattr(enc, "cuda_ipc_buffer", map_buffer)
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=Mock(Event=event_cls)))
    with ExitStack() as resources:
        slot, reply = IpcSlot.accept(resources, torch.device("cpu"), (b"mem", b"client-ev"))
        assert slot is not None and slot.stream is None and slot.host_stage is None
        assert reply == b"server-ev"


@pytest.mark.parametrize("capacity", [4, 64])
def test_channel_stages_opaque_inputs_or_sends_original_payload(capacity):
    data = torch.arange(6, dtype=torch.float32).view(2, 3)
    payload = {"samples": data}
    prepare = Mock(return_value=IpcInputs("features_ipc", [data], ("custom",)))
    with socket.socket() as sock:
        channel = EncoderChannel(sock, ".")
        channel.exchange = Mock(return_value=pack_embeddings([None]))
        channel.slot = IpcSlot(torch.zeros(capacity, dtype=torch.uint8), Mock(), Mock(), MagicMock())
        assert channel.call("features", payload, prepare_ipc=prepare) == [None]
        prepare.assert_called_once_with("features", payload)
        operation, descriptor = channel.exchange.call_args.args[0]
        if capacity < data.nbytes:
            assert operation == "features" and descriptor is payload
        else:
            dtype, shapes, metadata = descriptor
            assert operation == "features_ipc" and metadata == "custom"
            torch.testing.assert_close(mapped_tensors(dtype, shapes, channel.slot.buffer)[0], data)
        channel.slot.sent.record.assert_called_once_with()


def test_pack_single_tensor_fast_path_and_stage_tensors_rejects_ineligible_inputs():
    single = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
    packed, _, rows = pack_embeddings([single])
    assert packed is single and rows == [2]

    slot = torch.full((32,), 17, dtype=torch.uint8)
    for tensors in ([torch.ones(9)], [torch.ones(1), torch.ones(1, dtype=torch.bfloat16)], []):
        assert stage_tensors(tensors, slot) is None
        assert (slot == 17).all()


def test_pack_and_consume_heterogeneous_embeddings_via_ipc_and_ec(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    vision = torch.arange(32, dtype=torch.bfloat16).view(2, 16)
    audio = torch.arange(12, dtype=torch.bfloat16).view(3, 4)
    odd_bytes = torch.tensor([[1, 2, 3]], dtype=torch.uint8)
    wide_f32 = torch.arange(10, dtype=torch.float32).view(2, 5)
    empty = torch.empty((0, 16), dtype=torch.bfloat16)
    output = (vision, None, odd_bytes, wide_f32, empty, audio)

    packed, layout, meta = pack_embeddings(output)
    assert packed is not None and packed.ndim == 2 and packed.dtype == torch.uint8

    _, _, offset, size = meta[2]
    padding = packed[0, offset + size : meta[3][2]]
    assert padding.numel() > 0 and not padding.any()

    # IPC buffer round-trip.
    slot_buf = torch.zeros(packed.nbytes + 64, dtype=torch.uint8)
    slot_buf[: packed.nbytes].view_as(packed).copy_(packed)
    ipc_desc = ({"dtype": "uint8", "shape": list(packed.shape)}, layout, meta)
    ipc_restored = consume_embeddings(None, tmp_path, ipc_desc, slot_buf)
    torch.testing.assert_close(ipc_restored, output, atol=0, rtol=0)

    # Host EC + MsgPack round-trip.
    producer = create_ec_connector(str(tmp_path), "ec_producer")
    consumer = create_ec_connector(str(tmp_path), "ec_consumer")
    key = uuid4().hex
    producer.save_caches({key: packed}, key)
    reader, writer = socket.socketpair()
    with reader, writer:
        send_message(writer, (key, layout, meta))
        ec_restored = consume_embeddings(consumer, tmp_path, receive_message(reader))
    torch.testing.assert_close(ec_restored, output, atol=0, rtol=0)

    # Single 0-D scalar bypasses the 1-tensor fast path and stays 2D uint8 packed.
    scalar = torch.tensor(3.5, dtype=torch.float32)
    s_packed, s_layout, s_meta = pack_embeddings([scalar])
    assert s_packed is not None and s_packed.ndim == 2 and s_packed.dtype == torch.uint8
    s_buf = torch.zeros(s_packed.nbytes + 16, dtype=torch.uint8)
    s_buf[: s_packed.nbytes].view_as(s_packed).copy_(s_packed)
    s_restored = consume_embeddings(
        None, tmp_path, ({"dtype": "uint8", "shape": list(s_packed.shape)}, s_layout, s_meta), s_buf
    )
    assert len(s_restored) == 1 and s_restored[0].shape == ()
    torch.testing.assert_close(s_restored[0], scalar, atol=0, rtol=0)


def test_cuda_ipc_buffer_switches_active_device_for_alloc_open_and_release(monkeypatch):
    from vllm.distributed.device_communicators.cuda_wrapper import cudaIpcMemHandle_t

    active: list[int] = []
    seen: list[tuple[str, int | None]] = []

    @contextmanager
    def fake_device_index(idx):
        active.append(idx)
        try:
            yield
        finally:
            active.pop()

    def record(name, ret=None):
        def _fn(*args, **kwargs):
            seen.append((name, active[-1] if active else None))
            return ret

        return _fn

    ptr = SimpleNamespace(value=1234)
    raw_handle = bytes(range(len(bytes(cudaIpcMemHandle_t()))))
    lib = SimpleNamespace(
        cudaMalloc=record("cudaMalloc", ptr),
        cudaIpcGetMemHandle=record("cudaIpcGetMemHandle", raw_handle),
        cudaFree=record("cudaFree"),
        cudaIpcOpenMemHandle=record("cudaIpcOpenMemHandle", ptr),
        cudaIpcCloseMemHandle=record("cudaIpcCloseMemHandle"),
        cudaGetLastError=record("cudaGetLastError"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "device_index", fake_device_index)
    monkeypatch.setattr(torch, "as_tensor", record("as_tensor", torch.empty(16, dtype=torch.uint8)))
    monkeypatch.setattr("vllm.distributed.device_communicators.cuda_wrapper.CudaRTLibrary", lambda: lib)

    with cuda_ipc_buffer("cuda:1", size_bytes=16) as (buf, handle):
        assert buf is not None and handle == raw_handle
    with cuda_ipc_buffer("cuda:1", handle=raw_handle, size_bytes=16) as (buf, handle):
        assert buf is not None and handle == raw_handle
    assert seen == [
        ("cudaMalloc", 1),
        ("cudaIpcGetMemHandle", 1),
        ("as_tensor", 1),
        ("cudaFree", 1),
        ("cudaIpcOpenMemHandle", 1),
        ("as_tensor", 1),
        ("cudaIpcCloseMemHandle", 1),
    ]

    seen.clear()
    lib.cudaIpcGetMemHandle = Mock(side_effect=RuntimeError("boom"))
    with cuda_ipc_buffer("cuda:1", size_bytes=16) as (buf, handle):
        assert buf is None and handle is None
        assert seen == [("cudaMalloc", 1), ("cudaGetLastError", 1), ("cudaFree", 1)]
    assert seen == [("cudaMalloc", 1), ("cudaGetLastError", 1), ("cudaFree", 1)]


def test_ipc_slot_open_and_accept_switch_active_device_for_events(monkeypatch):
    from vllm_omni.distributed.ec_transfer import transport as enc

    active: list[int] = []
    seen: list[tuple[str, int | None]] = []

    @contextmanager
    def fake_device_index(idx):
        active.append(idx)
        try:
            yield
        finally:
            active.pop()

    @contextmanager
    def fake_buffer(device, *, handle=None, size_bytes=IPC_BUFFER_BYTES):
        yield torch.empty(size_bytes, dtype=torch.uint8), handle or b"mem-handle"

    class FakeEvent:
        def __init__(self, *, interprocess=False):
            seen.append(("Event", active[-1] if active else None))

        def ipc_handle(self):
            seen.append(("ipc_handle", active[-1] if active else None))
            return b"ev-handle"

        @classmethod
        def from_ipc_handle(cls, device, handle):
            seen.append(("from_ipc_handle", active[-1] if active else None))
            return cls.__new__(cls)

    def fake_stream(*, device):
        seen.append(("Stream", active[-1] if active else None))
        return MagicMock()

    def exchange(message):
        seen.append(("exchange", active[-1] if active else None))
        return b"peer-ev"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "device_index", fake_device_index)
    monkeypatch.setattr(enc, "cuda_ipc_buffer", fake_buffer)
    monkeypatch.setattr(torch, "get_device_module", lambda _dev: SimpleNamespace(Event=FakeEvent))
    monkeypatch.setattr(torch, "Stream", fake_stream)
    orig_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: orig_empty(*a, dtype=kw.get("dtype")))

    with ExitStack() as resources:
        slot = IpcSlot.open(resources, torch.device("cuda:1"), exchange, buffer_bytes=16)
        assert slot is not None
    assert seen == [
        ("Event", 1),
        ("ipc_handle", 1),
        ("exchange", None),
        ("from_ipc_handle", 1),
        ("Stream", 1),
    ]

    seen.clear()
    with ExitStack() as resources:
        accepted, reply = IpcSlot.accept(resources, torch.device("cuda:1"), (b"mem", b"cli-ev", 16))
        assert accepted is not None and reply == b"ev-handle"
    assert seen == [
        ("from_ipc_handle", 1),
        ("Event", 1),
        ("ipc_handle", 1),
    ]


def test_create_device_executor_binds_cuda_device_index(monkeypatch):
    bound: list[int] = []
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "set_device_index", bound.append)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 2)

    with create_device_executor("cuda:1", max_workers=1, thread_name_prefix="test-cuda") as pool:
        assert pool.submit(lambda: 42).result(timeout=5) == 42
    with create_device_executor("cuda", max_workers=1, thread_name_prefix="test-default") as pool:
        assert pool.submit(lambda: 7).result(timeout=5) == 7
    with create_device_executor("cpu", max_workers=1, thread_name_prefix="test-cpu") as pool:
        assert pool.submit(lambda: 9).result(timeout=5) == 9
    assert bound == [1, 2]


def test_detach_shared_storage_clones_only_larger_backing_views():
    solo = torch.arange(8, dtype=torch.float32).view(2, 4)
    assert detach_shared_storage(solo) is solo
    assert detach_shared_storage(solo.split([2])[0]).untyped_storage().data_ptr() == solo.untyped_storage().data_ptr()

    packed = torch.arange(32, dtype=torch.float32).view(8, 4)
    small, large, empty = packed.split([1, 7, 0])
    for view in (small, large, empty):
        detached = detach_shared_storage(view)
        assert detached is not view
        assert detached.untyped_storage().nbytes() == view.nbytes
        torch.testing.assert_close(detached, view, atol=0, rtol=0)
