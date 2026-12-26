# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
from pytest_mock import MockerFixture

from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory
from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_basic_serialization():
    """Test basic msgpack serialization."""
    data = {"key": "value", "list": [1, 2, 3]}
    serialized = OmniSerializer.serialize(data)
    assert isinstance(serialized, bytes)

    deserialized = OmniSerializer.deserialize(serialized)
    assert data == deserialized


def test_tensor_serialization():
    """Test torch.Tensor serialization."""
    import torch

    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    serialized = OmniSerializer.serialize(tensor)
    deserialized = OmniSerializer.deserialize(serialized)

    assert torch.equal(tensor, deserialized)


def test_serialize_into_matches_serialize():
    """The caller-owned buffer path produces the same wire bytes."""
    data = {"key": "value", "nested": [1, 2, {"x": True}]}
    expected = OmniSerializer.serialize(data)

    buffer = bytearray(b"stale" * 8)
    size = OmniSerializer.serialize_into(data, buffer)

    assert size == len(expected)
    assert bytes(buffer) == expected
    assert OmniSerializer.deserialize(buffer) == data


def test_tensor_serialize_into_round_trip():
    """The tensor fast path preserves dtype, shape, and values."""
    import torch

    tensor = torch.tensor([[1.0, -2.5], [3.25, 4.5]], dtype=torch.bfloat16)
    expected = OmniSerializer.serialize({"embeds": tensor})
    buffer = bytearray()

    size = OmniSerializer.serialize_into({"embeds": tensor}, buffer)
    deserialized = OmniSerializer.deserialize(buffer[:size])

    assert bytes(buffer) == expected
    assert deserialized["embeds"].dtype == torch.bfloat16
    assert torch.equal(deserialized["embeds"], tensor)


def test_shared_memory_connector_owns_serde():
    """The connector must not share the module-level encoder/decoder state."""
    connector = SharedMemoryConnector({})
    try:
        assert connector._serde is not OmniSerializer
    finally:
        connector.close()


def test_bfloat16_tensor_serialization():
    """The raw tensor serializer preserves the Mammoth BF16 wire dtype."""
    import torch

    tensor = torch.tensor([[1.0, -2.5], [3.25, 4.5]], dtype=torch.bfloat16)
    serialized = OmniSerializer.serialize({"text_prompt_embeds": tensor})
    deserialized = OmniSerializer.deserialize(serialized)

    assert deserialized["text_prompt_embeds"].dtype == torch.bfloat16
    assert torch.equal(deserialized["text_prompt_embeds"], tensor)


def test_noncontiguous_tensor_serialization():
    """Test torch.Tensor serialization for strided views."""
    import torch

    tensor = torch.arange(40, dtype=torch.long).reshape(4, 10).transpose(0, 1)
    assert not tensor.is_contiguous()
    assert tensor.stride(-1) != 1

    serialized = OmniSerializer.serialize({"codes": tensor})
    deserialized = OmniSerializer.deserialize(serialized)

    assert torch.equal(tensor, deserialized["codes"])


def test_contiguous_tensor_with_unit_dim_stride_serialization():
    """A single-frame [codebooks, frames] transpose is contiguous yet has a non-unit last stride."""
    import torch

    tensor = torch.arange(12, dtype=torch.long).reshape(1, 12).transpose(0, 1).contiguous()
    assert tensor.is_contiguous() and tensor.stride(-1) != 1

    deserialized = OmniSerializer.deserialize(OmniSerializer.serialize({"codes": tensor}))

    assert torch.equal(tensor, deserialized["codes"])


def test_ndarray_serialization():
    """Test numpy.ndarray serialization."""
    import numpy as np

    arr = np.array([[1, 2, 3], [4, 5, 6]])
    serialized = OmniSerializer.serialize(arr)
    deserialized = OmniSerializer.deserialize(serialized)

    assert np.array_equal(arr, deserialized)


def test_create_shm_connector():
    """Test creating SharedMemoryConnector via Factory."""
    spec = ConnectorSpec(name="SharedMemoryConnector")
    connector = OmniConnectorFactory.create_connector(spec)
    assert isinstance(connector, SharedMemoryConnector)


def test_create_unknown_connector():
    """Test error when creating unknown connector."""
    spec = ConnectorSpec(name="UnknownConnector")
    with pytest.raises(ValueError):
        OmniConnectorFactory.create_connector(spec)


@pytest.fixture
def shm_connector():
    connector = SharedMemoryConnector({})
    yield connector
    connector.close()


def test_put_get_small_payload_uses_shm(shm_connector):
    """Small payloads use key-addressed SHM; inline metadata is retired."""
    data = {"small": "data"}

    success, size, metadata = shm_connector.put("stage_0", "stage_1", "req_1", data)
    assert success is True
    assert "shm" in metadata
    assert "inline_bytes" not in metadata
    assert "size" in metadata

    # Retrieve
    retrieved_data, ret_size = shm_connector.get("stage_0", "stage_1", "req_1", metadata)
    assert data == retrieved_data
    assert size == ret_size


def test_put_get_shm(mocker: MockerFixture, shm_connector, monkeypatch: pytest.MonkeyPatch):
    """Test SHM transfer logic for large data (Mocked)."""
    # Create data larger than 100 bytes
    data = {"large": "x" * 200}

    # Mock SHM return values
    mock_handle = {"name": "req_2", "size": 200}
    mock_write = mocker.MagicMock(return_value=mock_handle)
    monkeypatch.setattr("vllm_omni.distributed.omni_connectors.connectors.shm_connector.shm_write_bytes", mock_write)

    # When reading, return the serialized bytes of the data
    serialized_data = shm_connector.serialize_obj(data)
    mock_read = mocker.MagicMock(return_value=serialized_data)
    monkeypatch.setattr("vllm_omni.distributed.omni_connectors.connectors.shm_connector.shm_read_bytes", mock_read)

    # Put
    success, size, metadata = shm_connector.put("stage_0", "stage_1", "req_2", data)

    assert success is True
    # Should use SHM because data > threshold
    assert "shm" in metadata
    assert metadata["shm"] == mock_handle
    assert "inline_bytes" not in metadata

    mock_write.assert_called_once()

    # Get
    retrieved_data, ret_size = shm_connector.get("stage_0", "stage_1", "req_2", metadata)

    assert data == retrieved_data
    mock_read.assert_called_once_with(mock_handle)


def test_get_invalid_metadata(shm_connector):
    """Test get with invalid metadata."""
    result = shm_connector.get("stage_0", "stage_1", "req_3", {})
    assert result is None

    result = shm_connector.get("stage_0", "stage_1", "req_3", {"unknown": "format"})
    assert result is None


def test_mooncake_connector_defaults_missing_host_to_detected_ip(monkeypatch: pytest.MonkeyPatch):
    import vllm_omni.distributed.omni_connectors.connectors.mooncake_transfer_engine_connector as mooncake_module

    class _FakePool:
        is_cuda = False

        def pin_memory(self):
            return self

        def data_ptr(self):
            return 1234

    class _FakeTransferEngine:
        def initialize(self, host, mode, protocol, device_name):
            self.host = host
            self.mode = mode
            self.protocol = protocol
            self.device_name = device_name
            return 0

        def get_rpc_port(self):
            return 23456

        def register_memory(self, base_ptr, pool_size):
            del base_ptr, pool_size
            return 0

        def unregister_memory(self, base_ptr):
            del base_ptr
            return 0

    monkeypatch.setattr(mooncake_module, "TransferEngine", _FakeTransferEngine)
    monkeypatch.setattr(mooncake_module.torch, "empty", lambda *args, **kwargs: _FakePool())
    monkeypatch.setattr(
        mooncake_module.MooncakeTransferEngineConnector,
        "_get_local_ip",
        lambda self: "10.20.30.40",
    )
    monkeypatch.setattr(
        mooncake_module.MooncakeTransferEngineConnector,
        "_zmq_listener_loop",
        lambda self: self._listener_ready.set(),
    )

    connector = mooncake_module.MooncakeTransferEngineConnector(
        {
            "zmq_port": 50051,
            "memory_pool_size": 4096,
        }
    )
    try:
        assert connector.host == "10.20.30.40"
        assert connector.engine.host == "10.20.30.40"
        assert connector.get_connection_info()["host"] == "10.20.30.40"
    finally:
        connector.close()


@pytest.mark.parametrize(("is_xpu", "expect_pinned"), [(False, True), (True, False)])
def test_mooncake_cpu_pool_is_not_pinned_on_xpu(monkeypatch: pytest.MonkeyPatch, is_xpu: bool, expect_pinned: bool):
    import vllm_omni.distributed.omni_connectors.connectors.mooncake_transfer_engine_connector as mooncake_module
    from vllm_omni import platforms

    class _FakePool:
        pinned = False

        def pin_memory(self):
            pinned_pool = _FakePool()
            pinned_pool.pinned = True
            return pinned_pool

        def data_ptr(self):
            return 5678 if self.pinned else 1234

    class _FakeTransferEngine:
        def register_memory(self, base_ptr, pool_size):
            del pool_size
            self.registered_ptr = base_ptr
            return 0

    alloc_kwargs: list[dict[str, object]] = []

    def _fake_empty(*args, **kwargs):
        del args
        alloc_kwargs.append(kwargs)
        return _FakePool()

    monkeypatch.setattr(mooncake_module.torch, "empty", _fake_empty)
    monkeypatch.setattr(platforms.current_omni_platform, "is_xpu", lambda: is_xpu)

    connector = object.__new__(mooncake_module.MooncakeTransferEngineConnector)
    connector._closed = True
    connector.pool_size = 4096
    connector.pool_device = "cpu"
    connector.engine = _FakeTransferEngine()

    connector._init_pool()

    assert alloc_kwargs == [{"dtype": mooncake_module.torch.uint8, "device": "cpu"}]
    assert connector.pool.pinned is expect_pinned
    assert connector.engine.registered_ptr == connector.pool.data_ptr()


def test_mooncake_put_blocks_xpu_to_cpu_copy_before_publishing_slot(monkeypatch: pytest.MonkeyPatch):
    import threading

    import torch

    import vllm_omni.distributed.omni_connectors.connectors.mooncake_transfer_engine_connector as mooncake_module

    copy_entered = threading.Event()
    release_copy = threading.Event()
    hold_copy = True
    recorded_non_blocking: list[bool] = []

    class _FakeDstTensor:
        device = torch.device("cpu")
        is_cuda = False

        def copy_(self, src, non_blocking: bool = False):
            del src
            recorded_non_blocking.append(non_blocking)
            copy_entered.set()
            if hold_copy and not non_blocking:
                assert release_copy.wait(timeout=5.0)
            return self

    class _FakeHolder(mooncake_module.ManagedBuffer):
        def __init__(self, allocator, offset, size, pool):
            super().__init__(allocator, offset, size, pool)
            self._fake_tensor = _FakeDstTensor()

        @property
        def tensor(self):
            return self._fake_tensor

    class _FakeSrcView:
        is_cuda = False

        def __init__(self, device: torch.device):
            self.device = device

        def flatten(self):
            return self

    class _FakeDeviceTensor(torch.Tensor):
        _fake_device = torch.device("xpu", 0)

        @property
        def nbytes(self):
            return 16

        def is_contiguous(self):
            return True

        def view(self, dtype):
            del dtype
            return _FakeSrcView(self._fake_device)

    class _FakeOtherDeviceTensor(_FakeDeviceTensor):
        _fake_device = torch.device("privateuseone", 0)

    monkeypatch.setattr(mooncake_module, "ManagedBuffer", _FakeHolder)

    connector = object.__new__(mooncake_module.MooncakeTransferEngineConnector)
    connector._closed = False
    connector.can_put = True
    connector.host = "127.0.0.1"
    connector.zmq_port = 50051
    connector.base_ptr = 1000
    connector.pool = torch.empty(8192, dtype=torch.uint8, device="cpu")
    connector.allocator = mooncake_module.BufferAllocator(8192, alignment=4096)
    connector._put_lock = threading.Lock()
    connector._local_buffers_lock = threading.Lock()
    connector._local_buffers = {}
    connector._metrics = {"puts": 0, "bytes_transferred": 0, "errors": 0}
    try:
        src = torch.Tensor._make_subclass(_FakeDeviceTensor, torch.empty(4, dtype=torch.float32))
        put_result: list[tuple] = []
        worker = threading.Thread(target=lambda: put_result.append(connector.put("s0", "s1", "req", src)))
        worker.start()

        assert copy_entered.wait(timeout=5.0)
        with connector._local_buffers_lock:
            assert connector._local_buffers == {}

        release_copy.set()
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert recorded_non_blocking == [False]
        assert len(put_result) == 1 and put_result[0][0] is True
        with connector._local_buffers_lock:
            assert "req@s0_s1" in connector._local_buffers

        hold_copy = False
        other_src = torch.Tensor._make_subclass(_FakeOtherDeviceTensor, torch.empty(4, dtype=torch.float32))
        ok, _, _ = connector.put("s0", "s1", "req_other", other_src)
        assert ok is True
        assert recorded_non_blocking == [False, True]
    finally:
        connector._closed = True


def test_mooncake_get_counts_zmq_timeout_separately(mocker: MockerFixture):
    import vllm_omni.distributed.omni_connectors.connectors.mooncake_transfer_engine_connector as mooncake_module

    connector = object.__new__(mooncake_module.MooncakeTransferEngineConnector)
    connector._closed = False
    connector._metrics = {"errors": 0, "timeouts": 0}
    connector._resolve_metadata = mocker.Mock(
        return_value={"source_host": "127.0.0.1", "source_port": 1234, "data_size": 8}
    )
    recv_buffer = mocker.Mock()
    connector._alloc_recv_buffer = mocker.Mock(return_value=(recv_buffer, 1000))
    connector._request_transfer = mocker.Mock(side_effect=mooncake_module.zmq.Again())

    assert connector.get("s0", "s1", "req") is None
    assert connector._metrics == {"errors": 0, "timeouts": 1}
    recv_buffer.release.assert_called_once()
    connector._closed = True


def test_mooncake_get_counts_cuda_sync_failure_as_error(mocker: MockerFixture):
    import vllm_omni.distributed.omni_connectors.connectors.mooncake_transfer_engine_connector as mooncake_module

    connector = object.__new__(mooncake_module.MooncakeTransferEngineConnector)
    connector._closed = False
    connector._metrics = {"errors": 0, "timeouts": 0}
    connector._resolve_metadata = mocker.Mock(
        return_value={"source_host": "127.0.0.1", "source_port": 1234, "data_size": 8}
    )
    recv_buffer = mocker.Mock()
    connector._alloc_recv_buffer = mocker.Mock(return_value=(recv_buffer, 1000))
    connector._request_transfer = mocker.Mock(return_value=mooncake_module.TRANS_DONE)
    connector._sync_receive_buffer_if_needed = mocker.Mock(side_effect=RuntimeError("CUDA sync failed"))

    assert connector.get("s0", "s1", "req") is None
    assert connector._metrics == {"errors": 1, "timeouts": 0}
    recv_buffer.release.assert_called_once()
    connector._closed = True


def test_tensor_serialize_into_edge_shapes():
    """0-dim, empty, and non-contiguous tensors keep their wire bytes and shape."""
    import torch

    cases = [
        torch.tensor(1.5, dtype=torch.bfloat16),
        torch.empty((0, 3), dtype=torch.bfloat16),
        torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).t(),
    ]
    for tensor in cases:
        expected = OmniSerializer.serialize(tensor)
        buffer = bytearray()
        size = OmniSerializer.serialize_into(tensor, buffer)
        assert bytes(buffer) == expected
        decoded = OmniSerializer.deserialize(buffer[:size])
        assert decoded.dtype == tensor.dtype
        assert decoded.shape == tensor.shape
        assert torch.equal(decoded, tensor)


def test_wire_round_trip_struct_to_dict_contract():
    """Pin the wire contract: encoding ``OmniPayloadStruct`` and decoding it
    yields a dict equivalent to ``to_dict(struct)``.

    The chunk sender uses struct attribute access while the receiver
    uses dict-key access. This works only because ``OmniMsgpackDecoder`` has
    no target type and decodes structs back to plain dicts. If this test
    breaks, the receiver's dict access will silently drop fields or KeyError.
    """
    import torch

    from vllm_omni.data_entry_keys import CodesStruct, MetaStruct, OmniPayloadStruct, to_dict
    from vllm_omni.distributed.omni_connectors.utils.serialization import (
        OmniMsgpackDecoder,
        OmniMsgpackEncoder,
    )

    struct = OmniPayloadStruct(
        meta=MetaStruct(
            finished=torch.tensor(True, dtype=torch.bool),
            left_context_size=12,
        ),
        codes=CodesStruct(audio=torch.tensor([1, 2, 3], dtype=torch.int64)),
    )

    encoded = OmniMsgpackEncoder().encode(struct)
    decoded = OmniMsgpackDecoder().decode(encoded)

    assert isinstance(decoded, dict)
    assert isinstance(decoded["meta"], dict)
    assert isinstance(decoded["meta"]["finished"], torch.Tensor)
    assert bool(decoded["meta"]["finished"].item()) is True
    assert decoded["meta"]["left_context_size"] == 12
    assert torch.equal(decoded["codes"]["audio"], torch.tensor([1, 2, 3], dtype=torch.int64))

    expected = to_dict(struct)
    assert set(decoded.keys()) == set(expected.keys())
    assert set(decoded["meta"].keys()) == set(expected["meta"].keys())
    assert set(decoded["codes"].keys()) == set(expected["codes"].keys())
