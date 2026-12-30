# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for YuanrongTransferEngineConnector unread-chunk reclamation."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_omni.distributed.omni_connectors.utils.memory_pool import ManagedBuffer
from vllm_omni.platforms.npu.omni_connectors import yuanrong_transfer_engine_connector as yuanrong
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeStatus:
    def __init__(self, *, error: str = "") -> None:
        self._error = error

    def is_error(self) -> bool:
        return bool(self._error)

    def to_string(self) -> str:
        return self._error or "OK"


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


def _make_release_plane(connector: yuanrong.YuanrongTransferEngineConnector) -> OmniRunnerDataPlane:
    """Build a minimal OmniRunnerDataPlane wired to the real release_shm_resources path."""
    plane = object.__new__(OmniRunnerDataPlane)
    plane.__dict__.update(
        _omni_connector=connector,
        _stage_id=0,
        _native_requests={},
        _native_output_lock=threading.RLock(),
        _native_state_lock=threading.Lock(),
        _native_failed_send_req_ids=set(),
        _request_ids_mapping={},
        _uncommitted_payloads={},
        _paused_chunk_receivers=set(),
        _chunk_receiver_handles={},
        _pending_streaming_prefills={},
        _deferred_shm_releases=set(),
    )
    plane.cleanup_finished_request = lambda req_id: None
    return plane


@pytest.fixture
def yuanrong_pair(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """Real ZMQ sender/receiver pair with a deterministic pauseable TransferEngine read."""
    blocks = getattr(request, "param", 1)
    state: dict[str, object] = {
        "read_started": threading.Event(),
        "allow_read_finish": threading.Event(),
        "pause_read": False,
        "read_calls": 0,
        "read_outcomes": [],
    }

    class _LoopbackTransferEngine:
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

        def batch_transfer_sync_read(
            self,
            target_hostname: str,
            dst_addrs: list[int],
            source_addrs: list[int],
            lengths: list[int],
        ) -> _FakeStatus:
            state["read_calls"] = int(state["read_calls"]) + 1
            if state["pause_read"]:
                read_started = state["read_started"]
                allow_finish = state["allow_read_finish"]
                assert isinstance(read_started, threading.Event)
                assert isinstance(allow_finish, threading.Event)
                read_started.set()
                assert allow_finish.wait(timeout=5)
            outcomes = state["read_outcomes"]
            assert isinstance(outcomes, list)
            if outcomes:
                outcome = outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                if outcome == "error_status":
                    return _FakeStatus(error="fftsplus sdma error")
            sender_conn: yuanrong.YuanrongTransferEngineConnector = state["sender"]  # type: ignore[assignment]
            recv_conn: yuanrong.YuanrongTransferEngineConnector = state["receiver"]  # type: ignore[assignment]
            for dst_addr, src_addr, length in zip(dst_addrs, source_addrs, lengths):
                src_off = src_addr - sender_conn.base_ptr
                dst_off = dst_addr - recv_conn.base_ptr
                recv_conn.pool[dst_off : dst_off + length].copy_(sender_conn.pool[src_off : src_off + length])
            return _FakeStatus()

    monkeypatch.setattr(yuanrong, "TransferEngine", _LoopbackTransferEngine)

    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        device = kwargs.get("device")
        if isinstance(device, str) and (device == "npu" or device.startswith("npu:")):
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)

    sender_cfg = {
        "host": "127.0.0.1",
        "zmq_port": "auto",
        "rpc_port": "auto",
        "role": "sender",
        "memory_pool_device": "npu",
        "memory_pool_size": blocks * 4096,
    }
    receiver_cfg = {
        "host": "127.0.0.1",
        "zmq_port": "auto",
        "rpc_port": "auto",
        "role": "receiver",
        "memory_pool_device": "npu",
        "memory_pool_size": blocks * 4096,
    }
    with (
        yuanrong.YuanrongTransferEngineConnector(sender_cfg) as sender,
        yuanrong.YuanrongTransferEngineConnector(receiver_cfg) as receiver,
    ):
        state["sender"] = sender
        state["receiver"] = receiver
        plane = _make_release_plane(sender)
        yield plane, sender, receiver, state


@pytest.mark.parametrize("release_mode", ["immediate", "deferred"])
def test_full_metadata_read_survives_release_and_reclaims_once(
    yuanrong_pair, monkeypatch: pytest.MonkeyPatch, release_mode: str
):
    """Pause full-metadata get(), run MRv2 release_shm_resources(), verify no reuse and single reclaim."""
    plane, sender, receiver, state = yuanrong_pair
    free_calls: list[tuple[int, int]] = []
    orig_free = sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(sender.allocator, "free", _spy_free)

    payload_a = torch.arange(128, dtype=torch.uint8)
    payload_b = torch.full((128,), 0xEE, dtype=torch.uint8)
    ok, size, metadata = sender.put("0", "1", "a_0_0", payload_a)
    assert ok and metadata is not None
    assert metadata["source_host"] and metadata["source_port"] and metadata["source_rpc_port"]
    assert metadata["source_addrs"] and metadata["lengths"]

    full_key = yuanrong.YuanrongTransferEngineConnector._make_key("a_0_0", "0", "1")
    state["pause_read"] = True
    read_started: threading.Event = state["read_started"]
    allow_finish: threading.Event = state["allow_read_finish"]

    if release_mode == "deferred":
        plane._native_requests["internal"] = SimpleNamespace(external_req_id="a")

    with ThreadPoolExecutor(max_workers=1) as executor:
        read_fut = executor.submit(receiver.get, "0", "1", "a_0_0", metadata)
        try:
            assert read_started.wait(timeout=5)
            if release_mode == "immediate":
                assert plane.release_shm_resources(["a"]) == 0
            else:
                assert plane.release_shm_resources(["internal"]) == 0
                plane._cleanup_finished_entries(["internal"])

            assert full_key in sender._local_buffers
            assert full_key in sender._claimed_buffers
            assert not free_calls
            assert not sender.allocator.free_blocks
            assert not sender.put("0", "1", "b_0_0", payload_b)[0]
        finally:
            allow_finish.set()
        result = read_fut.result(timeout=5)

    assert result is not None
    recv_buf, recv_size = result
    try:
        assert recv_size == size
        assert torch.equal(recv_buf.tensor[: len(payload_a)], payload_a)
    finally:
        recv_buf.release()

    assert len(free_calls) == 1
    assert not sender._local_buffers
    assert not sender._claimed_buffers
    assert sender.allocator.free_blocks == [(0, 4096)]
    assert plane.release_shm_resources(["a"]) == 0
    assert len(free_calls) == 1
    assert sender.put("0", "1", "b_0_0", payload_b)[0]


@pytest.mark.parametrize("yuanrong_pair", [2], indirect=True)
def test_full_metadata_read_with_unread_sibling_prevents_source_overwrite(
    yuanrong_pair, monkeypatch: pytest.MonkeyPatch
):
    """While chunk 0 is read via full metadata, release reclaims only unread chunk 1 and keeps chunk 0 intact."""
    plane, sender, receiver, state = yuanrong_pair
    free_calls: list[tuple[int, int]] = []
    orig_free = sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(sender.allocator, "free", _spy_free)

    payload_a0 = torch.arange(128, dtype=torch.uint8)
    payload_a1 = torch.full((128,), 0x55, dtype=torch.uint8)
    payload_b = torch.full((128,), 0xCC, dtype=torch.uint8)
    ok0, _, meta0 = sender.put("0", "1", "a_0_0", payload_a0)
    ok1, _, _ = sender.put("0", "1", "a_0_1", payload_a1)
    assert ok0 and ok1 and meta0 is not None

    state["pause_read"] = True
    read_started: threading.Event = state["read_started"]
    allow_finish: threading.Event = state["allow_read_finish"]

    with ThreadPoolExecutor(max_workers=1) as executor:
        read_fut = executor.submit(receiver.get, "0", "1", "a_0_0", meta0)
        try:
            assert read_started.wait(timeout=5)
            assert plane.release_shm_resources(["a"]) == 1
            assert [off for off, _ in free_calls] == [4096]
            ok_b, _, meta_b = sender.put("0", "1", "b_0_0", payload_b)
            assert ok_b and meta_b is not None
            assert meta_b["source_addrs"][0] == sender.base_ptr + 4096
        finally:
            allow_finish.set()
        result = read_fut.result(timeout=5)

    assert result is not None
    recv_buf, _ = result
    try:
        assert torch.equal(recv_buf.tensor[: len(payload_a0)], payload_a0)
    finally:
        recv_buf.release()

    assert sorted(off for off, _ in free_calls) == [0, 4096]
    assert sender.allocator.free_blocks == [(0, 4096)]
    assert set(sender._local_buffers) == {"b_0_0@0_1"}


def test_release_before_late_full_metadata_get_skips_reused_slot(yuanrong_pair):
    """If release_shm_resources() reclaims a slot before a late full-metadata get(), get() must not read reused data."""
    plane, sender, receiver, state = yuanrong_pair
    payload_a = torch.arange(128, dtype=torch.uint8)
    payload_b = torch.full((128,), 0xDD, dtype=torch.uint8)

    ok, _, meta_a = sender.put("0", "1", "a_0_0", payload_a)
    assert ok and meta_a is not None
    assert plane.release_shm_resources(["a"]) == 1
    assert sender.put("0", "1", "b_0_0", payload_b)[0]

    assert receiver.get("0", "1", "a_0_0", meta_a) is None
    assert state["read_calls"] == 0


@pytest.mark.parametrize("failure_mode", ["read_error", "read_exception", "receiver_oom"])
@pytest.mark.parametrize("use_metadata", [True, False])
def test_failed_get_after_claim_restores_unread_for_cleanup_prefix(
    yuanrong_pair, failure_mode: str, use_metadata: bool
):
    plane, sender, receiver, state = yuanrong_pair
    payload_a = torch.arange(128, dtype=torch.uint8)
    ok, _, meta_a = sender.put("0", "1", "a_0_0", payload_a)
    assert ok and meta_a is not None
    if not use_metadata:
        receiver.update_sender_info(sender.host, sender.zmq_port)

    pinned_offset: int | None = None
    if failure_mode == "receiver_oom":
        pinned_offset = receiver.allocator.alloc(4096)
    elif failure_mode == "read_error":
        state["read_outcomes"].append("error_status")
    else:
        state["read_outcomes"].append(RuntimeError("fftsplus sdma error"))

    try:
        assert receiver.get("0", "1", "a_0_0", meta_a if use_metadata else None) is None
    finally:
        if pinned_offset is not None:
            receiver.allocator.free(pinned_offset, 4096)

    assert not sender._claimed_buffers
    assert not sender._deferred_cleanup_buffers
    assert "a_0_0@0_1" in sender._unread_chunks.get("a_0_", set())
    assert plane.release_shm_resources(["a"]) == 1
    assert not sender._local_buffers
    assert not sender._unread_chunks
    assert sender.allocator.free_blocks == [(0, 4096)]
    assert sender.put("0", "1", "b_0_0", payload_a)[0]


def test_failed_get_after_claim_allows_live_retry(yuanrong_pair, monkeypatch: pytest.MonkeyPatch):
    plane, sender, receiver, state = yuanrong_pair
    free_calls: list[tuple[int, int]] = []
    orig_free = sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(sender.allocator, "free", _spy_free)
    payload_a = torch.arange(128, dtype=torch.uint8)
    ok, size, meta_a = sender.put("0", "1", "a_0_0", payload_a)
    assert ok and meta_a is not None

    state["read_outcomes"].append(RuntimeError("fftsplus sdma error"))
    assert receiver.get("0", "1", "a_0_0", meta_a) is None
    assert not sender._claimed_buffers
    assert free_calls == []
    assert "a_0_0@0_1" in sender._unread_chunks.get("a_0_", set())

    result = receiver.get("0", "1", "a_0_0", meta_a)
    assert result is not None
    recv_buf, recv_size = result
    try:
        assert recv_size == size
        assert torch.equal(recv_buf.tensor[: len(payload_a)], payload_a)
    finally:
        recv_buf.release()

    assert len(free_calls) == 1
    assert not sender._local_buffers
    assert not sender._unread_chunks
    assert not sender._claimed_buffers
    assert sender.allocator.free_blocks == [(0, 4096)]
    assert plane.release_shm_resources(["a"]) == 0


@pytest.mark.parametrize("failure_mode", ["read_error", "read_exception"])
def test_release_during_failed_get_defers_and_reclaims_after_read_ends(
    yuanrong_pair, monkeypatch: pytest.MonkeyPatch, failure_mode: str
):
    plane, sender, receiver, state = yuanrong_pair
    free_calls: list[tuple[int, int]] = []
    orig_free = sender.allocator.free

    def _spy_free(offset: int, size: int) -> None:
        free_calls.append((offset, size))
        orig_free(offset, size)

    monkeypatch.setattr(sender.allocator, "free", _spy_free)
    payload_a = torch.arange(128, dtype=torch.uint8)
    ok, _, meta_a = sender.put("0", "1", "a_0_0", payload_a)
    assert ok and meta_a is not None

    state["pause_read"] = True
    state["read_outcomes"].append(
        "error_status" if failure_mode == "read_error" else RuntimeError("fftsplus sdma error")
    )
    read_started: threading.Event = state["read_started"]
    allow_finish: threading.Event = state["allow_read_finish"]

    with ThreadPoolExecutor(max_workers=1) as executor:
        read_fut = executor.submit(receiver.get, "0", "1", "a_0_0", meta_a)
        try:
            assert read_started.wait(timeout=5)
            assert plane.release_shm_resources(["a"]) == 0
            assert not free_calls
            assert "a_0_0@0_1" in sender._local_buffers
            assert "a_0_0@0_1" in sender._deferred_cleanup_buffers
            assert sender._query_metadata_at("a_0_0@0_1", sender.host, sender.zmq_port) is None
        finally:
            allow_finish.set()
        assert read_fut.result(timeout=5) is None

    assert len(free_calls) == 1
    assert not sender._local_buffers
    assert not sender._unread_chunks
    assert not sender._claimed_buffers
    assert not sender._deferred_cleanup_buffers
    assert sender.allocator.free_blocks == [(0, 4096)]
    assert plane.release_shm_resources(["a"]) == 0
