# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import threading

import msgspec
import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors import mori_transfer_engine_connector as mori
from vllm_omni.distributed.omni_connectors.utils.memory_pool import BufferAllocator, ManagedBuffer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_KEY = "kv@prefill_decode"
_ENDPOINT = {"source_host": "192.0.2.2", "source_port": 50051}


@pytest.fixture
def receiver(mocker):
    connector = object.__new__(mori.MoriTransferEngineConnector)
    connector.sender_host = "192.0.2.1"
    connector.sender_zmq_port = 50052
    connector._req_local = threading.local()
    connector.zmq_ctx = mocker.Mock()
    connector.allocator = BufferAllocator(4096)
    connector.pool = torch.empty(4096, dtype=torch.uint8)
    connector.engine_desc_packed = b"engine"
    connector.pool_mem_desc_packed = b"pool"
    connector._metrics = {"gets": 0, "bytes_transferred": 0}
    connector._closed = False
    yield connector, connector.zmq_ctx.socket.return_value
    connector._closed = True


@pytest.mark.parametrize("has_default", [True, False])
def test_mori_queries_and_pulls_from_request_endpoint(receiver, has_default):
    connector, sock = receiver
    if not has_default:
        connector.sender_host = connector.sender_zmq_port = None
    default = connector.sender_host, connector.sender_zmq_port
    sock.recv.side_effect = [msgspec.msgpack.encode(mori.QueryResponse(_KEY, 128, True)), mori.TRANS_DONE]

    buffer, size = connector.get("prefill", "decode", "kv", metadata=_ENDPOINT.copy())

    sock.connect.assert_called_once_with("tcp://192.0.2.2:50051")
    query, pull = sock.send.call_args_list
    assert query.args[0] == mori.QUERY_INFO + msgspec.msgpack.encode(mori.QueryRequest(_KEY))
    request: mori.MoriPullRequest = msgspec.msgpack.decode(pull.args[0], type=mori.MoriPullRequest)
    assert request.request_id == _KEY
    assert request.length == size == 128
    assert isinstance(buffer, ManagedBuffer)
    buffer.release()
    assert (connector.sender_host, connector.sender_zmq_port) == default


@pytest.mark.parametrize("metadata", [None, {}])
def test_mori_empty_metadata_queries_default(receiver, metadata):
    connector, sock = receiver
    sock.recv.return_value = mori.INFO_NOT_FOUND
    assert connector.get("prefill", "decode", "kv", metadata=metadata) is None
    sock.connect.assert_called_once_with("tcp://192.0.2.1:50052")
    sock.send.assert_called_once_with(mori.QUERY_INFO + msgspec.msgpack.encode(mori.QueryRequest(_KEY)))


def test_mori_complete_metadata_skips_query(receiver):
    connector, sock = receiver
    sock.recv.return_value = mori.TRANS_DONE
    metadata = {**_ENDPOINT, "data_size": 128, "is_fast_path": True}
    buffer, size = connector.get("prefill", "decode", "kv", metadata=metadata)
    sock.connect.assert_called_once_with("tcp://192.0.2.2:50051")
    sock.send.assert_called_once()
    request: mori.MoriPullRequest = msgspec.msgpack.decode(sock.send.call_args.args[0], type=mori.MoriPullRequest)
    assert request.length == size == 128
    buffer.release()


@pytest.mark.parametrize(
    "metadata",
    [
        {"source_host": "192.0.2.2"},
        {"source_port": 50051},
        {**_ENDPOINT, "source_host": "auto"},
        {**_ENDPOINT, "source_port": 0},
        {**_ENDPOINT, "data_size": 0},
    ],
)
def test_mori_invalid_or_empty_transfer_does_not_query(receiver, metadata):
    connector, _ = receiver
    assert connector.get("prefill", "decode", "kv", metadata=metadata) is None
    connector.zmq_ctx.socket.assert_not_called()


@pytest.mark.parametrize("reply", [mori.INFO_NOT_FOUND, b"invalid"])
def test_mori_failed_query_does_not_pull_or_fall_back(receiver, reply):
    connector, sock = receiver
    sock.recv.return_value = reply
    assert connector.get("prefill", "decode", "kv", metadata=_ENDPOINT.copy()) is None
    sock.connect.assert_called_once_with("tcp://192.0.2.2:50051")
    sock.send.assert_called_once_with(mori.QUERY_INFO + msgspec.msgpack.encode(mori.QueryRequest(_KEY)))
