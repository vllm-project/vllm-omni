# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import torch
from PIL import Image

from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
native = pytest.importorskip("_omni_connector")


def _worker(stage, scope, atomic=False, backend="rust"):
    extra = dict(shm_backend=backend, wakeup_scope=scope, atomic_chunk_shm=atomic)
    config = SimpleNamespace(stage_id=stage, stage_connector_config={"name": "SharedMemoryConnector", "extra": extra})
    return closing(OmniRunnerDataPlane._create_connector(config))


def test_worker_setup_failure_releases_registration(monkeypatch):
    error = RuntimeError("enable failed")
    close = SharedMemoryConnector.close
    closed: list[SharedMemoryConnector] = []

    def failing_close(connector):
        close(connector)
        closed.append(connector)
        raise OSError("teardown failed")

    monkeypatch.setattr(SharedMemoryConnector, "enable_worker_payloads", Mock(side_effect=error))
    monkeypatch.setattr(SharedMemoryConnector, "close", failing_close)
    with pytest.raises(RuntimeError, match="Failed to create connector") as failure:
        _worker(0, uuid4().hex, atomic=True)
    assert failure.value.__cause__ is error
    assert len(closed) == 1 and closed[0]._visibility_path is None and closed[0]._scope_fd is None


@pytest.mark.parametrize("atomic", [False, True])
def test_mixed_worker_roundtrip(monkeypatch, atomic):
    encode = Mock(wraps=native.encode_tensor)
    decode = Mock(wraps=native.decode_tensor)
    monkeypatch.setattr(native, "encode_tensor", encode)
    monkeypatch.setattr(native, "decode_tensor", decode)
    scope = uuid4().hex
    with _worker(0, scope, atomic, "python") as python, _worker(1, scope, atomic) as rust:
        assert python.worker_payload_codec is None
        assert rust.worker_payload_codec is native
        assert bool(rust._atomic_dir) == atomic
        tensors = [torch.arange(6).reshape(2, 3).T.bfloat16(), torch.tensor(2.5), torch.empty(2, 0)]
        payload = {"codes": {"audio": tensors}, "mask": np.arange(4), "image": Image.new("RGB", (2, 2))}
        wire = OmniSerde().serialize(payload)
        assert rust._serde.serialize(payload) == wire
        for sender, receiver in ((rust, python), (python, rust)):
            src, dst = str(sender.stage_id), str(receiver.stage_id)
            key = uuid4().hex
            ok, size, _ = sender.put(src, dst, key, payload)
            assert ok and size == len(wire)
            restored, received = receiver.get(src, dst, key)
            assert received == size and receiver.get(src, dst, key) is None
            torch.testing.assert_close(restored["codes"]["audio"], tensors)
            np.testing.assert_array_equal(restored["mask"], payload["mask"])
            assert restored["image"] == payload["image"]
        assert encode.call_count == 2 * len(tensors) and decode.call_count == len(tensors)
        key = uuid4().hex
        bad = {"__tensor__": True, "dtype": "float32", "shape": [2], "data": b"short"}
        assert python.put("0", "1", key, bad)[0]
        with pytest.raises(PermanentTransferError, match="Cannot read claimed SHM payload"):
            rust.get("0", "1", key)
        assert rust.get("0", "1", key) is None
        assert decode.call_count == len(tensors) + 1


def test_only_worker_instances_select_tensor_hooks():
    with closing(SharedMemoryConnector({"shm_backend": "rust"})) as direct:
        assert direct.worker_payload_codec is None and type(direct._serde) is OmniSerde
    with _worker(0, uuid4().hex) as rust:
        plain = OmniSerde()
        stride = torch.arange(5)[::2]
        for value in (stride[:1], stride[:0], torch.tensor([1 + 2j]).conj(), torch.tensor(True)):
            expected = value.clone(memory_format=torch.contiguous_format)
            wire = rust._serde.serialize(value)
            assert wire == plain.serialize(expected)
            torch.testing.assert_close(plain.deserialize(wire), expected)
            torch.testing.assert_close(rust._serde.deserialize(wire), expected)
        source = torch.tensor([4, 8])
        out = native.decode_tensor(native.encode_tensor(source))
        source.zero_()
        out.add_(1)
        assert out.tolist() == [5, 9] and source.tolist() == [0, 0]


@pytest.mark.parametrize("dtype,shape", [("float32", [1]), ("float32", [2**62]), ("float32", [-1]), ("qint8", [2])])
def test_invalid_tensor(dtype, shape):
    with pytest.raises((ValueError, OverflowError)):
        native.decode_tensor({"dtype": dtype, "shape": shape, "data": b"xx"})


@pytest.mark.parametrize(
    "start, end, override",
    [(0, 2, False), (1, 2, False), (2, 2, False), (4, 2, False), (None, 2, False), (0, 0, False), (0, 2, True)],
)
def test_decode_spans_and_overrides(start, end, override):
    overrides = [["codes", "audio"], "list"]
    if override:
        overrides.append(("embed", "decode"))
    origin = {
        "embed": {"decode": torch.arange(end), "decode_token_start": 0, "decode_token_end": end},
        "codes": {"audio": [1], "text": [2]},
        "meta": {"flags": [1]},
        "list": [1],
        "rows": torch.tensor([1]),
        "changed": 1,
    }
    incoming = {
        "embed": {
            "decode": torch.tensor([3.0, 4.0]),
            "decode_token_start": start,
            "decode_token_end": (start or 0) + 2,
        },
        "codes": {"audio": [3], "text": [4]},
        "meta": {"override_keys": overrides, "flags": [2]},
        "list": [3],
        "rows": torch.tensor([2]),
        "changed": {"values": [2]},
    }
    plane = SimpleNamespace(_send_side_request_payload={"r": origin})
    expected = OmniRunnerDataPlane._accumulate_payload(plane, "r", incoming)
    actual = native.merge_payload(origin, incoming)
    assert actual.pop("meta") == expected.pop("meta")
    torch.testing.assert_close(actual, expected)
    assert origin["codes"] == {"audio": [1], "text": [2]}
    assert incoming["codes"] == {"audio": [3], "text": [4]}
