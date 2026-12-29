# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for YuanrongTransferEngineConnector unread-chunk reclamation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import msgspec
import pytest
import torch

from vllm_omni.distributed.omni_connectors.utils.memory_pool import ManagedBuffer
from vllm_omni.platforms.npu.omni_connectors import yuanrong_transfer_engine_connector as yuanrong

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeStatus:
    def is_error(self) -> bool:
        return False

    def to_string(self) -> str:
        return "OK"


class _FakeTransferEngine:
    def initialize(self, endpoint: str, protocol: str, device_name: str) -> _FakeStatus:
        return _FakeStatus()

    def get_rpc_port(self) -> int:
        return 60001

    def register_memory(self, ptr: int, size: int) -> _FakeStatus:
        return _FakeStatus()

    def unregister_memory(self, ptr: int) -> _FakeStatus:
        return _FakeStatus()

    def finalize(self) -> _FakeStatus:
        return _FakeStatus()


@pytest.fixture
def yuanrong_sender(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    blocks = getattr(request, "param", 1)
    monkeypatch.setattr(yuanrong, "TransferEngine", _FakeTransferEngine)
    monkeypatch.setattr(
        yuanrong.YuanrongTransferEngineConnector,
        "_zmq_listener_loop",
        lambda self: self._listener_ready.set(),
    )
    monkeypatch.setattr(yuanrong.YuanrongTransferEngineConnector, "_notify_listener", lambda self, addr: None)

    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        device = kwargs.get("device")
        if isinstance(device, str) and (device == "npu" or device.startswith("npu:")):
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)

    config = {
        "host": "127.0.0.1",
        "zmq_port": 0,
        "rpc_port": 0,
        "memory_pool_device": "npu",
        "memory_pool_size": blocks * 4096,
    }
    with yuanrong.YuanrongTransferEngineConnector(config) as connector:
        yield connector


def _query_payload(key: str) -> bytes:
    return msgspec.msgpack.encode(yuanrong.QueryRequest(request_id=key))


def _cleanup_payload(key: str) -> bytes:
    return msgspec.msgpack.encode(yuanrong.CleanupRequest(request_id=key))


def test_cleanup_prefix_reclaims_unread_buffer_before_ttl(yuanrong_sender):
    data = torch.arange(128, dtype=torch.uint8)
    assert yuanrong_sender.put("0", "1", "a_0_0", data)[0]
    assert not yuanrong_sender.put("0", "1", "b_0_0", data)[0]

    assert yuanrong_sender.cleanup_prefix("a_0_") == 1
    assert yuanrong_sender.cleanup_prefix("a_0_") == 0
    assert yuanrong_sender.allocator.free_blocks == [(0, 4096)]
    assert yuanrong_sender.put("0", "1", "b_0_0", data)[0]


def test_cleanup_prefix_preserves_external_managed_buffer_owner(yuanrong_sender):
    offset = yuanrong_sender.allocator.alloc(128)
    with ManagedBuffer(yuanrong_sender.allocator, offset, 128, yuanrong_sender.pool) as borrowed:
        assert yuanrong_sender.put("0", "1", "a_0_0", borrowed)[0]
        assert yuanrong_sender.cleanup_prefix("a_0_") == 1
        assert not yuanrong_sender._local_buffers
        assert not yuanrong_sender.allocator.free_blocks
    assert yuanrong_sender.allocator.free_blocks == [(0, 4096)]


@pytest.mark.parametrize("yuanrong_sender", [6], indirect=True)
def test_cleanup_prefix_matches_only_own_chunks(yuanrong_sender):
    for key in ("a@b_0_0", "a@b_0_12", "a@b_0_other_0_0", "a@b_1_0", "other_0_0"):
        assert yuanrong_sender.put("0", "1", key, torch.ones(1))[0]
    assert yuanrong_sender.put("1", "2", "a@b_0_0", torch.ones(1))[0]

    assert yuanrong_sender.cleanup_prefix("a@b_0_") == 2
    assert set(yuanrong_sender._local_buffers) == {
        "a@b_0_other_0_0@0_1",
        "a@b_1_0@0_1",
        "other_0_0@0_1",
        "a@b_0_0@1_2",
    }


@pytest.mark.parametrize("yuanrong_sender", [2], indirect=True)
def test_query_claims_buffer_against_cleanup_prefix_and_duplicate_put(yuanrong_sender):
    assert yuanrong_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert yuanrong_sender.put("0", "1", "a_0_1", torch.ones(1))[0]
    full_key = yuanrong.YuanrongTransferEngineConnector._make_key("a_0_0", "0", "1")

    responses: Queue[tuple[bytes, bytes]] = Queue()
    yuanrong_sender._handle_query_request(responses, "", b"id", _query_payload(full_key))
    reply = responses.get_nowait()[1]
    assert reply != yuanrong.INFO_NOT_FOUND

    assert yuanrong_sender.cleanup_prefix("a_0_") == 1
    assert full_key in yuanrong_sender._local_buffers
    assert yuanrong_sender.allocator.free_blocks == [(4096, 4096)]
    errors_before = yuanrong_sender._metrics["errors"]
    assert not yuanrong_sender.put("0", "1", "a_0_0", torch.zeros(1))[0]
    assert yuanrong_sender._metrics["errors"] == errors_before + 1
    assert yuanrong_sender.allocator.free_blocks == [(4096, 4096)]

    yuanrong_sender._handle_cleanup_request(responses, "", b"id", _cleanup_payload(full_key))
    assert responses.get_nowait()[1] == yuanrong.ACK_OK
    assert not yuanrong_sender._local_buffers
    assert not yuanrong_sender._claimed_buffers
    assert yuanrong_sender.allocator.free_blocks == [(0, 8192)]


def test_cleanup_prefix_before_late_query_returns_not_found(yuanrong_sender):
    assert yuanrong_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert yuanrong_sender.cleanup_prefix("a_0_") == 1

    full_key = yuanrong.YuanrongTransferEngineConnector._make_key("a_0_0", "0", "1")
    responses: Queue[tuple[bytes, bytes]] = Queue()
    yuanrong_sender._handle_query_request(responses, "", b"id", _query_payload(full_key))
    assert responses.get_nowait()[1] == yuanrong.INFO_NOT_FOUND


@pytest.mark.parametrize("cleanup_first", ["ttl", "explicit"])
def test_cleanup_before_cleanup_prefix_releases_once(yuanrong_sender, monkeypatch: pytest.MonkeyPatch, cleanup_first):
    free_calls: list[tuple[int, int]] = []
    orig_free = yuanrong_sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(yuanrong_sender.allocator, "free", _spy_free)
    assert yuanrong_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert yuanrong_sender._unread_chunks

    if cleanup_first == "ttl":
        future_now = yuanrong._time_mod.monotonic() + yuanrong._BUFFER_TTL_SECONDS + 1.0
        monkeypatch.setattr(yuanrong._time_mod, "monotonic", lambda: future_now)
        yuanrong_sender._cleanup_stale_buffers()
    else:
        yuanrong_sender.cleanup("a_0_0", "0", "1")

    assert not yuanrong_sender._unread_chunks
    assert not yuanrong_sender._local_buffers
    assert yuanrong_sender.cleanup_prefix("a_0_") == 0
    assert len(free_calls) == 1
    assert yuanrong_sender.allocator.free_blocks == [(0, 4096)]


def test_ttl_reclaims_claimed_buffer_and_allows_reput(yuanrong_sender, monkeypatch: pytest.MonkeyPatch):
    assert yuanrong_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    full_key = yuanrong.YuanrongTransferEngineConnector._make_key("a_0_0", "0", "1")
    responses: Queue[tuple[bytes, bytes]] = Queue()
    yuanrong_sender._handle_query_request(responses, "", b"id", _query_payload(full_key))
    assert responses.get_nowait()[1] != yuanrong.INFO_NOT_FOUND
    assert full_key in yuanrong_sender._claimed_buffers

    future_now = yuanrong._time_mod.monotonic() + yuanrong._BUFFER_TTL_SECONDS + 1.0
    monkeypatch.setattr(yuanrong._time_mod, "monotonic", lambda: future_now)
    yuanrong_sender._cleanup_stale_buffers()

    assert not yuanrong_sender._local_buffers
    assert not yuanrong_sender._claimed_buffers
    assert yuanrong_sender.allocator.free_blocks == [(0, 4096)]
    assert yuanrong_sender.put("0", "1", "a_0_0", torch.zeros(1))[0]


@pytest.mark.parametrize("yuanrong_sender", [2], indirect=True)
def test_duplicate_put_on_unclaimed_key_preserves_unread_tracking(yuanrong_sender):
    assert yuanrong_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert yuanrong_sender.put("0", "1", "a_0_0", torch.zeros(1))[0]
    assert yuanrong_sender.cleanup_prefix("a_0_") == 1
    assert not yuanrong_sender._local_buffers
    assert not yuanrong_sender._unread_chunks
    assert yuanrong_sender.allocator.free_blocks == [(0, 8192)]


def test_cleanup_prefix_and_ttl_reclaim_once_concurrently(yuanrong_sender, monkeypatch: pytest.MonkeyPatch):
    free_calls: list[tuple[int, int]] = []
    orig_free = yuanrong_sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(yuanrong_sender.allocator, "free", _spy_free)
    assert yuanrong_sender.put("0", "1", "a_0_0", torch.ones(1))[0]
    future_now = yuanrong._time_mod.monotonic() + yuanrong._BUFFER_TTL_SECONDS + 1.0
    monkeypatch.setattr(yuanrong._time_mod, "monotonic", lambda: future_now)

    with ThreadPoolExecutor(max_workers=1) as executor:
        sweep = executor.submit(yuanrong_sender._cleanup_stale_buffers)
        yuanrong_sender.cleanup_prefix("a_0_")
        sweep.result(timeout=5)

    assert yuanrong_sender.cleanup_prefix("a_0_") == 0
    assert len(free_calls) == 1
    assert yuanrong_sender.allocator.free_blocks == [(0, 4096)]
