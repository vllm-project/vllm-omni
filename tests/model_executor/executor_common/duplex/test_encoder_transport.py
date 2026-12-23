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

from vllm_omni.model_executor.common.duplex.encoder.client import EncoderEndpoint
from vllm_omni.model_executor.common.duplex.encoder.errors import EncoderBatchRejectedError, EncoderRequestError
from vllm_omni.model_executor.common.duplex.encoder.transport import (
    _Channel,
    _connector,
    _consume,
    _cuda_ipc_buffer,
    _IpcSlot,
    _pack_embeddings,
    _receive,
    _send,
    _thread_codec,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_ec_round_trip_preserves_frame_and_request_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    producer = _connector(str(tmp_path), "ec_producer")
    consumer = _connector(str(tmp_path), "ec_consumer")
    audio = torch.arange(24, dtype=torch.bfloat16).view(3, 8)
    video = torch.ones(64, 8, dtype=torch.bfloat16)
    output = ([video, video + 1], [None, audio, audio[:0]])
    packed, layout, rows = _pack_embeddings(output)
    key = uuid4().hex
    producer.save_caches({key: packed}, key)
    assert producer.has_cache_item(key)
    reader, writer = socket.socketpair()
    with reader, writer:
        _send(writer, (key, layout, rows))
        frames, requests = _consume(consumer, tmp_path, _receive(reader))
    assert len(frames) == 2 and len(requests) == 3 and requests[0] is None
    for expected, actual in zip([*output[0], *output[1][1:]], [*frames, *requests[1:]], strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert list(tmp_path.iterdir()) == []


def test_failed_cuda_ipc_export_releases_slot_and_clears_error(monkeypatch):
    lib = Mock()
    lib.cudaIpcGetMemHandle.side_effect = RuntimeError("IPC unsupported")
    monkeypatch.setattr("vllm.distributed.device_communicators.cuda_wrapper.CudaRTLibrary", lambda: lib)
    with _cuda_ipc_buffer("cuda:0") as (buffer, handle):
        assert buffer is None and handle is None
        lib.cudaGetLastError.assert_called_once_with()
        lib.cudaFree.assert_called_once_with(lib.cudaMalloc.return_value)
    lib.cudaFree.assert_called_once()


def test_ipc_event_unavailable_releases_allocation(monkeypatch):
    from vllm_omni.model_executor.common.duplex.encoder import transport as enc

    released = Event()

    @contextmanager
    def allocate(device):
        try:
            yield torch.empty(8), b"memory"
        finally:
            released.set()

    monkeypatch.setattr(enc, "_cuda_ipc_buffer", allocate)
    monkeypatch.setattr(
        torch, "get_device_module", Mock(return_value=Mock(Event=Mock(side_effect=RuntimeError("no IPC"))))
    )
    exchange = Mock()
    with ExitStack() as resources:
        assert _IpcSlot.open(resources, torch.device("cuda"), exchange) is None
        assert released.is_set()
    exchange.assert_not_called()


def test_rejected_reply_keeps_private_details_off_the_client_and_channel_usable():
    peer, sock = socket.socketpair()
    with peer, sock:
        channel = _Channel(sock, ".")
        _send(peer, (False, "Permission denied: /private/encoder/cache"))
        with pytest.raises(EncoderBatchRejectedError, match="^Encoder request failed$"):
            channel.exchange(("patches", []))
        _send(peer, (True, "next"))
        assert channel.exchange(("patches", [])) == "next"


def test_closed_channel_never_writes_ipc_slot(monkeypatch):
    stage = Mock(return_value=None)
    monkeypatch.setattr("vllm_omni.model_executor.common.duplex.encoder.transport.stage_tensors", stage)
    peer, sock = socket.socketpair()
    with peer, sock:
        channel = _Channel(sock, ".")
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
        endpoint.channel = _Channel(sock, ".", timeout_s=0.1)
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

    packed, layout, rows = _pack_embeddings([torch.ones(2, 2)])
    descriptor = ({"dtype": "float32", "shape": tuple(packed.shape)}, layout, rows)
    slot = torch.empty(64, dtype=torch.uint8).as_subclass(UncopyableSlot)
    with pytest.raises(EncoderRequestError, match="Failed to copy"):
        _consume(None, tmp_path, descriptor, slot)

    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(device_type="cpu", is_cuda_alike=lambda: False)
    )
    consumer = _connector(str(tmp_path), "ec_consumer")
    with pytest.raises(EncoderRequestError, match="Invalid encoder EC key"):
        _consume(consumer, tmp_path, ("../escape", layout, rows))
    with pytest.raises(EncoderRequestError, match="Failed to read"):
        _consume(consumer, tmp_path, (uuid4().hex, layout, rows))


def test_thread_local_msgpack_codec_isolates_threads():
    main_codec = _thread_codec()
    assert _thread_codec() is main_codec
    with ThreadPoolExecutor(max_workers=2) as pool:
        other = pool.submit(_thread_codec).result(timeout=5)
    assert other[0] is not main_codec[0] and other[1] is not main_codec[1]


def test_ipc_slot_accept_omits_unused_server_stream(monkeypatch):
    from vllm_omni.model_executor.common.duplex.encoder import transport as enc

    @contextmanager
    def map_buffer(device, *, handle=None):
        yield torch.empty(16, dtype=torch.uint8), handle

    event_cls = Mock()
    event_cls.return_value.ipc_handle.return_value = b"server-ev"
    monkeypatch.setattr(enc, "_cuda_ipc_buffer", map_buffer)
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=Mock(Event=event_cls)))
    with ExitStack() as resources:
        slot, reply = _IpcSlot.accept(resources, torch.device("cpu"), (b"mem", b"client-ev"))
        assert slot is not None and slot.stream is None and slot.host_stage is None
        assert reply == b"server-ev"


@pytest.mark.parametrize("capacity", [4, 64])
def test_channel_stages_opaque_inputs_or_sends_original_payload(capacity):
    from vllm_omni.model_executor.common.duplex.encoder.transport import IpcInputs, mapped_tensors

    data = torch.arange(6, dtype=torch.float32).view(2, 3)
    payload = {"samples": data}
    prepare = Mock(return_value=IpcInputs("features_ipc", [data], ("custom",)))
    with socket.socket() as sock:
        channel = _Channel(sock, ".")
        channel.exchange = Mock(return_value=_pack_embeddings([None]))
        channel.slot = _IpcSlot(torch.zeros(capacity, dtype=torch.uint8), Mock(), Mock(), MagicMock())
        assert channel.call("features", payload, prepare_ipc=prepare) == [None]
        operation, descriptor = channel.exchange.call_args.args[0]
        if capacity < data.nbytes:
            assert operation == "features" and descriptor is payload
        else:
            dtype, shapes, metadata = descriptor
            assert operation == "features_ipc" and metadata == "custom"
            torch.testing.assert_close(mapped_tensors(dtype, shapes, channel.slot.buffer)[0], data)
        channel.slot.sent.record.assert_called_once_with()
