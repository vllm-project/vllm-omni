# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for MoriTransferEngineConnector unread-chunk cleanup and in-flight protection."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from unittest.mock import MagicMock

import msgspec
import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors import mori_transfer_engine_connector as mori
from vllm_omni.distributed.omni_connectors.utils.memory_pool import ManagedBuffer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeTransferStatus:
    def __init__(self, *, failed: bool = False, message: str = "") -> None:
        self._failed = failed
        self._message = message

    def Wait(self) -> None:
        pass

    def Failed(self) -> bool:
        return self._failed

    def Message(self) -> str:
        return self._message


class _FakeIOEngine:
    def __init__(self, *args, **kwargs) -> None:
        self.batch_write_mock = MagicMock(return_value=[_FakeTransferStatus()])

    def create_backend(self, *args, **kwargs) -> None:
        pass

    def get_engine_desc(self) -> MagicMock:
        desc = MagicMock()
        desc.pack.return_value = b"engine-desc"
        return desc

    def register_torch_tensor(self, tensor: torch.Tensor) -> MagicMock:
        mem = MagicMock()
        mem.pack.return_value = b"pool-mem-desc"
        return mem

    def deregister_memory(self, mem_desc: object) -> None:
        pass

    def register_remote_engine(self, desc: object) -> None:
        pass

    def deregister_remote_engine(self, desc: object) -> None:
        pass

    def allocate_transfer_uid(self) -> int:
        return 1

    def batch_write(self, *args, **kwargs):
        return self.batch_write_mock(*args, **kwargs)


@pytest.fixture
def mori_sender(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    blocks = getattr(request, "param", 1)
    monkeypatch.setattr(mori, "IOEngine", _FakeIOEngine, raising=False)
    monkeypatch.setattr(mori, "IOEngineConfig", MagicMock(), raising=False)
    monkeypatch.setattr(mori, "BackendType", MagicMock(), raising=False)
    monkeypatch.setattr(mori, "PollCqMode", MagicMock(), raising=False)
    monkeypatch.setattr(mori, "RdmaBackendConfig", MagicMock(), raising=False)
    monkeypatch.setattr(mori, "EngineDesc", MagicMock(), raising=False)
    monkeypatch.setattr(mori, "MemoryDesc", MagicMock(), raising=False)
    monkeypatch.setattr(
        mori.MoriTransferEngineConnector,
        "_zmq_listener_loop",
        lambda self: self._listener_ready.set(),
    )
    monkeypatch.setattr(mori.MoriTransferEngineConnector, "_notify_listener", lambda self, addr: None)

    config = {
        "host": "127.0.0.1",
        "memory_pool_device": "cpu",
        "memory_pool_size": blocks * 4096,
    }
    with mori.MoriTransferEngineConnector(config) as connector:
        yield connector


def _pull_payload(raw_key: str, from_stage: str = "0", to_stage: str = "1", length: int = 4) -> bytes:
    full_key = mori.MoriTransferEngineConnector._make_key(raw_key, from_stage, to_stage)
    return msgspec.msgpack.encode(mori.MoriPullRequest(full_key, b"eng", b"mem", 0, length))


def test_cleanup_prefix_reclaims_unread_mori_buffer_before_ttl(mori_sender):
    data = torch.arange(128, dtype=torch.uint8)
    assert mori_sender.put("0", "1", "a_0_0", data)[0]
    assert not mori_sender.put("0", "1", "b_0_0", data)[0]

    assert mori_sender.cleanup_prefix("a_0_") == 1
    assert mori_sender.cleanup_prefix("a_0_") == 0
    assert mori_sender.allocator.free_blocks == [(0, 4096)]
    assert mori_sender.put("0", "1", "b_0_0", data)[0]


def test_query_alone_does_not_claim_chunk(mori_sender):
    data = torch.ones(1)
    assert mori_sender.put("0", "1", "a_0_0", data)[0]
    full_key = mori.MoriTransferEngineConnector._make_key("a_0_0", "0", "1")
    query_payload = mori.QUERY_INFO + msgspec.msgpack.encode(mori.QueryRequest(full_key))

    responses: Queue[tuple[bytes, bytes]] = Queue()
    mori_sender._handle_pull_request(responses, "", b"id", query_payload)
    reply = msgspec.msgpack.decode(responses.get_nowait()[1], type=mori.QueryResponse)
    assert reply.request_id == full_key
    assert reply.data_size == data.nbytes
    assert reply.is_fast_path is True
    assert not mori_sender._in_flight_buffers
    assert mori_sender.cleanup_prefix("a_0_") == 1
    assert mori_sender.allocator.free_blocks == [(0, 4096)]


def test_cleanup_prefix_before_late_pull_rejects_transfer(mori_sender):
    assert mori_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert mori_sender.cleanup_prefix("a_0_") == 1
    assert mori_sender.put("0", "1", "b_0_0", torch.ones(1))[0]

    responses: Queue[tuple[bytes, bytes]] = Queue()
    mori_sender._handle_pull_request(responses, "", b"id", _pull_payload("a_0_0"))
    assert responses.get_nowait()[1] == mori.TRANS_ERROR
    mori_sender.engine.batch_write_mock.assert_not_called()
    assert not mori_sender.allocator.free_blocks


def test_cleanup_prefix_preserves_external_managed_buffer_owner(mori_sender):
    offset = mori_sender.allocator.alloc(128)
    with ManagedBuffer(mori_sender.allocator, offset, 128, mori_sender.pool) as borrowed:
        assert mori_sender.put("0", "1", "a_0_0", borrowed)[0]
        assert mori_sender.cleanup_prefix("a_0_") == 1
        assert not mori_sender._local_buffers
        assert not mori_sender.allocator.free_blocks
    assert mori_sender.allocator.free_blocks == [(0, 4096)]


@pytest.mark.parametrize("mori_sender", [6], indirect=True)
def test_cleanup_prefix_matches_only_own_chunks(mori_sender):
    for key in ("a@b_0_0", "a@b_0_12", "a@b_0_other_0_0", "a@b_1_0", "other_0_0"):
        assert mori_sender.put("0", "1", key, torch.ones(1))[0]
    assert mori_sender.put("1", "2", "a@b_0_0", torch.ones(1))[0]

    assert mori_sender.cleanup_prefix("a@b_0_") == 2
    assert set(mori_sender._local_buffers) == {
        "a@b_0_other_0_0@0_1",
        "a@b_1_0@0_1",
        "other_0_0@0_1",
        "a@b_0_0@1_2",
    }


@pytest.mark.parametrize("mori_sender", [2], indirect=True)
@pytest.mark.parametrize("outcome", ["ok", "failed", "error"])
def test_in_flight_write_blocks_cleanup_ttl_duplicate_pull_and_put(
    mori_sender, monkeypatch: pytest.MonkeyPatch, outcome: str
):
    started, finish = threading.Event(), threading.Event()

    def _write(*args, **kwargs):
        started.set()
        assert finish.wait(timeout=5)
        if outcome == "error":
            raise RuntimeError("write failed")
        return [_FakeTransferStatus(failed=(outcome == "failed"), message="rdma error")]

    mori_sender.engine.batch_write_mock.side_effect = _write
    assert mori_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert mori_sender.put("0", "1", "a_0_1", torch.ones(1))[0]

    pull_payload = _pull_payload("a_0_0")
    responses: Queue[tuple[bytes, bytes]] = Queue()
    with ThreadPoolExecutor(max_workers=1) as executor:
        pull = executor.submit(mori_sender._handle_pull_request, responses, "", b"id", pull_payload)
        try:
            assert started.wait(timeout=5)

            dup: Queue[tuple[bytes, bytes]] = Queue()
            mori_sender._handle_pull_request(dup, "", b"retry", pull_payload)
            assert dup.get_nowait()[1] == mori.TRANS_ERROR
            assert mori_sender.engine.batch_write_mock.call_count == 1

            mori_sender.cleanup("a_0_0", "0", "1")
            assert "a_0_0@0_1" in mori_sender._deferred_cleanup_buffers
            future_now = mori._time_mod.monotonic() + mori._BUFFER_TTL_SECONDS + 1.0
            monkeypatch.setattr(mori._time_mod, "monotonic", lambda: future_now)
            mori_sender._cleanup_stale_buffers()
            assert "a_0_0@0_1" in mori_sender._local_buffers
            assert "a_0_1@0_1" not in mori_sender._local_buffers
            assert mori_sender.allocator.free_blocks == [(4096, 4096)]
            assert not mori_sender.put("0", "1", "a_0_0", torch.zeros(1))[0]
            assert mori_sender.cleanup_prefix("a_0_") == 0
            assert mori_sender.put("0", "1", "b_0_0", torch.ones(1))[0]
        finally:
            finish.set()
        pull.result(timeout=5)

    assert responses.get_nowait()[1] == (mori.TRANS_DONE if outcome == "ok" else mori.TRANS_ERROR)
    assert not mori_sender._in_flight_buffers
    assert not mori_sender._deferred_cleanup_buffers
    assert "a_0_0@0_1" not in mori_sender._local_buffers
    assert mori_sender.cleanup_prefix("a_0_") == 0
    assert mori_sender.allocator.free_blocks == [(0, 4096)]
    assert "b_0_0@0_1" in mori_sender._local_buffers


def test_mismatched_length_pull_does_not_block_cleanup_prefix(mori_sender):
    assert mori_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    responses: Queue[tuple[bytes, bytes]] = Queue()
    mori_sender._handle_pull_request(responses, "", b"id", _pull_payload("a_0_0", length=8))
    assert responses.get_nowait()[1] == mori.TRANS_ERROR
    mori_sender.engine.batch_write_mock.assert_not_called()

    assert not mori_sender._in_flight_buffers
    assert mori_sender.cleanup_prefix("a_0_") == 1
    assert mori_sender.allocator.free_blocks == [(0, 4096)]


@pytest.mark.parametrize("outcome", ["failed", "error"])
def test_failed_pull_restores_unread_for_cleanup_prefix(mori_sender, monkeypatch: pytest.MonkeyPatch, outcome: str):
    free_calls: list[tuple[int, int]] = []
    orig_free = mori_sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(mori_sender.allocator, "free", _spy_free)
    mori_sender.engine.batch_write_mock.side_effect = [
        RuntimeError("write failed") if outcome == "error" else [_FakeTransferStatus(failed=True)]
    ]

    assert mori_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    pull_payload = _pull_payload("a_0_0")
    responses: Queue[tuple[bytes, bytes]] = Queue()

    mori_sender._handle_pull_request(responses, "", b"id", pull_payload)
    assert responses.get_nowait()[1] == mori.TRANS_ERROR
    assert not mori_sender._in_flight_buffers
    assert not mori_sender._deferred_cleanup_buffers
    assert free_calls == []
    assert "a_0_0@0_1" in mori_sender._local_buffers

    assert mori_sender.cleanup_prefix("a_0_") == 1
    assert free_calls == [(0, 4)]
    assert not mori_sender._local_buffers
    assert not mori_sender._unread_chunks
    assert mori_sender.allocator.free_blocks == [(0, 4096)]

    mori_sender._handle_pull_request(responses, "", b"late", pull_payload)
    assert responses.get_nowait()[1] == mori.TRANS_ERROR
    assert mori_sender.engine.batch_write_mock.call_count == 1


@pytest.mark.parametrize("mori_sender", [2], indirect=True)
@pytest.mark.parametrize("outcome", ["ok", "failed", "error"])
def test_cleanup_prefix_during_in_flight_pull_defers_retirement(
    mori_sender, monkeypatch: pytest.MonkeyPatch, outcome: str
):
    started, finish = threading.Event(), threading.Event()
    free_calls: list[tuple[int, int]] = []
    orig_free = mori_sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    def _write(*args, **kwargs):
        started.set()
        assert finish.wait(timeout=5)
        if outcome == "error":
            raise RuntimeError("write failed")
        return [_FakeTransferStatus(failed=(outcome == "failed"), message="rdma error")]

    monkeypatch.setattr(mori_sender.allocator, "free", _spy_free)
    mori_sender.engine.batch_write_mock.side_effect = _write
    assert mori_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert mori_sender.put("0", "1", "a_0_1", torch.ones(1))[0]

    pull_payload = _pull_payload("a_0_0")
    responses: Queue[tuple[bytes, bytes]] = Queue()
    with ThreadPoolExecutor(max_workers=1) as executor:
        pull = executor.submit(mori_sender._handle_pull_request, responses, "", b"id", pull_payload)
        try:
            assert started.wait(timeout=5)

            assert mori_sender.cleanup_prefix("a_0_") == 1
            assert free_calls == [(4096, 4)]
            assert "a_0_0@0_1" in mori_sender._local_buffers
            assert "a_0_0@0_1" in mori_sender._deferred_cleanup_buffers
            assert mori_sender.cleanup_prefix("a_0_") == 0
            assert free_calls == [(4096, 4)]

            full_key = mori.MoriTransferEngineConnector._make_key("a_0_0", "0", "1")
            query_payload = mori.QUERY_INFO + msgspec.msgpack.encode(mori.QueryRequest(full_key))
            q_resp: Queue[tuple[bytes, bytes]] = Queue()
            mori_sender._handle_pull_request(q_resp, "", b"q", query_payload)
            assert q_resp.get_nowait()[1] == mori.INFO_NOT_FOUND
        finally:
            finish.set()
        pull.result(timeout=5)

    assert responses.get_nowait()[1] == (mori.TRANS_DONE if outcome == "ok" else mori.TRANS_ERROR)
    assert free_calls == [(4096, 4), (0, 4)]
    assert not mori_sender._local_buffers
    assert not mori_sender._unread_chunks
    assert not mori_sender._in_flight_buffers
    assert not mori_sender._deferred_cleanup_buffers
    assert mori_sender.allocator.free_blocks == [(0, 8192)]
    assert mori_sender.cleanup_prefix("a_0_") == 0

    mori_sender._handle_pull_request(responses, "", b"late", pull_payload)
    assert responses.get_nowait()[1] == mori.TRANS_ERROR
    assert mori_sender.engine.batch_write_mock.call_count == 1


@pytest.mark.parametrize("outcome", ["failed", "error"])
def test_retry_after_failed_pull_releases_once(mori_sender, monkeypatch: pytest.MonkeyPatch, outcome: str):
    free_calls: list[tuple[int, int]] = []
    orig_free = mori_sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(mori_sender.allocator, "free", _spy_free)
    first_result = RuntimeError("write failed") if outcome == "error" else [_FakeTransferStatus(failed=True)]
    mori_sender.engine.batch_write_mock.side_effect = [first_result, [_FakeTransferStatus(failed=False)]]

    assert mori_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    pull_payload = _pull_payload("a_0_0")
    responses: Queue[tuple[bytes, bytes]] = Queue()

    mori_sender._handle_pull_request(responses, "", b"id", pull_payload)
    assert responses.get_nowait()[1] == mori.TRANS_ERROR
    assert not mori_sender._in_flight_buffers
    assert not mori_sender._deferred_cleanup_buffers
    assert "a_0_0@0_1" in mori_sender._unread_chunks.get("a_0_", set())
    assert free_calls == []

    mori_sender._handle_pull_request(responses, "", b"retry", pull_payload)
    assert responses.get_nowait()[1] == mori.TRANS_DONE
    assert not mori_sender._local_buffers
    assert not mori_sender._unread_chunks
    assert not mori_sender._in_flight_buffers
    assert not mori_sender._deferred_cleanup_buffers
    assert mori_sender.cleanup_prefix("a_0_") == 0
    assert free_calls == [(0, 4)]


@pytest.mark.parametrize("mori_sender", [2], indirect=True)
def test_duplicate_put_on_unclaimed_key_preserves_unread_tracking(mori_sender):
    assert mori_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert mori_sender.put("0", "1", "a_0_0", torch.zeros(1))[0]
    assert mori_sender.cleanup_prefix("a_0_") == 1
    assert not mori_sender._local_buffers
    assert not mori_sender._unread_chunks
    assert mori_sender.allocator.free_blocks == [(0, 8192)]


def test_cleanup_prefix_and_ttl_reclaim_once_concurrently(mori_sender, monkeypatch: pytest.MonkeyPatch):
    free_calls: list[tuple[int, int]] = []
    orig_free = mori_sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(mori_sender.allocator, "free", _spy_free)
    assert mori_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    future_now = mori._time_mod.monotonic() + mori._BUFFER_TTL_SECONDS + 1.0
    monkeypatch.setattr(mori._time_mod, "monotonic", lambda: future_now)

    with ThreadPoolExecutor(max_workers=1) as executor:
        sweep = executor.submit(mori_sender._cleanup_stale_buffers)
        mori_sender.cleanup_prefix("a_0_")
        sweep.result(timeout=5)

    assert mori_sender.cleanup_prefix("a_0_") == 0
    assert len(free_calls) == 1
    assert mori_sender.allocator.free_blocks == [(0, 4096)]
