# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import queue
import threading
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors import mori_transfer_engine_connector as mori
from vllm_omni.distributed.omni_connectors.utils.memory_pool import BufferAllocator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_sender(pool_size: int = 4096, engine=None):
    connector = object.__new__(mori.MoriTransferEngineConnector)
    connector.host = "127.0.0.1"
    connector.zmq_port = 50051
    connector.can_put = True
    connector.pool_device = "cpu"
    connector.pool_size = pool_size
    connector.allocator = BufferAllocator(pool_size)
    connector.pool = torch.empty(pool_size, dtype=torch.uint8)
    connector.pool_mem_desc = object()
    connector.engine = engine or SimpleNamespace(
        allocate_transfer_uid=lambda: 1,
        batch_write=lambda *a, **kw: [SimpleNamespace(Wait=lambda: None, Failed=lambda: False, Message=lambda: "")],
    )
    connector._local_buffers = {}
    connector._unread_chunks = {}
    connector._in_flight_buffers = set()
    connector._local_buffers_lock = threading.Lock()
    connector._registered_engines = {}
    connector._registered_engines_lock = threading.Lock()
    connector._last_ttl_check = 0.0
    connector._metrics = {"puts": 0, "gets": 0, "bytes_transferred": 0, "errors": 0, "timeouts": 0}
    connector._closed = False
    connector._stop_event = threading.Event()
    connector._listener_thread = None
    connector._sender_executor = None
    connector._req_local = threading.local()
    connector._ensure_remote_registered = lambda _packed: None
    connector._notify_listener = lambda _addr: None
    return connector


def test_cleanup_prefix_reclaims_unread_chunks_immediately():
    connector = _make_sender(pool_size=4096 * 2)

    ok1, _, _ = connector.put("0", "1", "reqA_0_0", torch.ones(4, dtype=torch.float32))
    ok2, _, _ = connector.put("0", "1", "reqA_0_1", torch.ones(4, dtype=torch.float32))
    assert ok1 and ok2
    assert connector.allocator.free_blocks == []

    # Pool is full; another put fails before cleanup_prefix.
    ok_full, _, _ = connector.put("0", "1", "reqB_0_0", torch.ones(4, dtype=torch.float32))
    assert not ok_full

    # Unrelated prefix reclaims nothing.
    assert connector.cleanup_prefix("reqB_0_") == 0
    assert connector.cleanup_prefix("reqA_1_") == 0

    # Reclaiming reqA stage 0 immediately frees both unread chunks.
    assert connector.cleanup_prefix("reqA_0_") == 2
    assert connector._local_buffers == {}
    assert connector._unread_chunks == {}
    assert connector.allocator.free_blocks == [(0, 4096 * 2)]

    # Subsequent puts succeed immediately without waiting for TTL.
    ok_after, _, _ = connector.put("0", "1", "reqB_0_0", torch.ones(4, dtype=torch.float32))
    assert ok_after


def test_in_flight_rdma_write_protects_buffer_from_cleanup_ttl_and_pull(monkeypatch):
    entered = threading.Event()
    release_write = threading.Event()
    write_calls = 0

    def blocking_batch_write(*args, **kwargs):
        nonlocal write_calls
        write_calls += 1
        entered.set()
        assert release_write.wait(timeout=5.0)
        return [SimpleNamespace(Wait=lambda: None, Failed=lambda: False, Message=lambda: "")]

    engine = SimpleNamespace(
        allocate_transfer_uid=lambda: 42,
        batch_write=blocking_batch_write,
    )
    connector = _make_sender(pool_size=4096, engine=engine)
    monkeypatch.setattr(mori, "MemoryDesc", SimpleNamespace(unpack=lambda b: b), raising=False)

    ok, size, _ = connector.put("0", "1", "a_0_0", torch.ones(4, dtype=torch.float32))
    assert ok and size > 0
    put_key = "a_0_0@0_1"
    # Age timestamp past TTL to also verify _cleanup_stale_buffers skips in-flight buffers.
    offset, sz, holder, sr, fast, _ = connector._local_buffers[put_key]
    connector._local_buffers[put_key] = (offset, sz, holder, sr, fast, 0.0)

    pull_payload = msgspec.msgpack.encode(
        mori.MoriPullRequest(
            request_id=put_key,
            engine_desc_packed=b"eng",
            mem_desc_packed=b"mem",
            dst_offset=0,
            length=size,
        )
    )
    resp_q: queue.Queue = queue.Queue()
    worker = threading.Thread(
        target=connector._handle_pull_request,
        args=(resp_q, "inproc://notify", b"id1", pull_payload),
    )
    worker.start()
    assert entered.wait(timeout=5.0)

    try:
        # While batch_write is in flight:
        assert put_key in connector._in_flight_buffers

        # 1. cleanup() must not release the active source slice.
        connector.cleanup("a_0_0", "0", "1")
        assert put_key in connector._local_buffers
        assert connector.allocator.free_blocks == []

        # 2. cleanup_prefix() must not release the active source slice.
        assert connector.cleanup_prefix("a_0_") == 0
        assert connector.allocator.free_blocks == []

        # 3. TTL sweep must not release the active source slice.
        connector._last_ttl_check = 0.0
        connector._cleanup_stale_buffers()
        assert put_key in connector._local_buffers
        assert connector.allocator.free_blocks == []

        # 4. Concurrent put of a new key on a 1-block pool cannot overwrite offset 0 mid-RDMA.
        ok_b, _, _ = connector.put("0", "1", "b_0_0", torch.zeros(4, dtype=torch.float32))
        assert not ok_b

        # 5. Duplicate concurrent pull is rejected with TRANS_ERROR without another RDMA write.
        dup_q: queue.Queue = queue.Queue()
        connector._handle_pull_request(dup_q, "inproc://notify", b"id2", pull_payload)
        assert dup_q.get_nowait() == (b"id2", mori.TRANS_ERROR)
        assert write_calls == 1
    finally:
        release_write.set()
        worker.join(timeout=5.0)

    assert resp_q.get_nowait() == (b"id1", mori.TRANS_DONE)
    assert connector._in_flight_buffers == set()
    assert connector._local_buffers == {}
    assert connector.allocator.free_blocks == [(0, 4096)]

    # Once RDMA write finishes, pool space is reclaimed and new puts succeed.
    ok_after, _, _ = connector.put("0", "1", "b_0_0", torch.zeros(4, dtype=torch.float32))
    assert ok_after


def test_duplicate_put_rejected_for_in_flight_key_with_free_pool_space(monkeypatch):
    entered = threading.Event()
    release_write = threading.Event()

    def blocking_batch_write(*args, **kwargs):
        entered.set()
        assert release_write.wait(timeout=5.0)
        return [SimpleNamespace(Wait=lambda: None, Failed=lambda: False, Message=lambda: "")]

    engine = SimpleNamespace(
        allocate_transfer_uid=lambda: 43,
        batch_write=blocking_batch_write,
    )
    # Use a 2-block pool so the duplicate put succeeds in allocating a block and
    # genuinely exercises the _in_flight_buffers guard rather than failing on OOM.
    connector = _make_sender(pool_size=4096 * 2, engine=engine)
    monkeypatch.setattr(mori, "MemoryDesc", SimpleNamespace(unpack=lambda b: b), raising=False)

    ok, size, _ = connector.put("0", "1", "a_0_0", torch.ones(4, dtype=torch.float32))
    assert ok and size > 0
    put_key = "a_0_0@0_1"
    orig_entry = connector._local_buffers[put_key]
    assert connector.allocator.free_blocks == [(4096, 4096)]

    pull_payload = msgspec.msgpack.encode(
        mori.MoriPullRequest(
            request_id=put_key,
            engine_desc_packed=b"eng",
            mem_desc_packed=b"mem",
            dst_offset=0,
            length=size,
        )
    )
    resp_q: queue.Queue = queue.Queue()
    worker = threading.Thread(
        target=connector._handle_pull_request,
        args=(resp_q, "inproc://notify", b"id1", pull_payload),
    )
    worker.start()
    assert entered.wait(timeout=5.0)

    try:
        assert put_key in connector._in_flight_buffers
        ok_dup, _, _ = connector.put("0", "1", "a_0_0", torch.zeros(4, dtype=torch.float32))
        assert not ok_dup
        # Original in-flight entry stays intact and the temporary allocation is released.
        assert connector._local_buffers[put_key] == orig_entry
        assert connector.allocator.free_blocks == [(4096, 4096)]
    finally:
        release_write.set()
        worker.join(timeout=5.0)

    assert resp_q.get_nowait() == (b"id1", mori.TRANS_DONE)
    assert connector._in_flight_buffers == set()
    assert connector._local_buffers == {}
    assert connector.allocator.free_blocks == [(0, 4096 * 2)]


@pytest.mark.parametrize("failure_mode", ["failed_status", "batch_write_raises", "wait_raises"])
def test_failed_or_raised_rdma_write_restores_unread_and_retains_buffer_for_retry(monkeypatch, failure_mode):
    def failing_batch_write(*args, **kwargs):
        if failure_mode == "batch_write_raises":
            raise RuntimeError("rdma transport error")
        if failure_mode == "wait_raises":

            def raise_on_wait():
                raise RuntimeError("rdma wait error")

            return [SimpleNamespace(Wait=raise_on_wait, Failed=lambda: False, Message=lambda: "")]
        return [SimpleNamespace(Wait=lambda: None, Failed=lambda: True, Message=lambda: "rdma err")]

    engine = SimpleNamespace(
        allocate_transfer_uid=lambda: 7,
        batch_write=failing_batch_write,
    )
    connector = _make_sender(pool_size=4096, engine=engine)
    monkeypatch.setattr(mori, "MemoryDesc", SimpleNamespace(unpack=lambda b: b), raising=False)

    ok, size, _ = connector.put("0", "1", "retry_0_0", torch.ones(4, dtype=torch.float32))
    assert ok
    put_key = "retry_0_0@0_1"
    pull_payload = msgspec.msgpack.encode(
        mori.MoriPullRequest(
            request_id=put_key,
            engine_desc_packed=b"eng",
            mem_desc_packed=b"mem",
            dst_offset=0,
            length=size,
        )
    )
    resp_q: queue.Queue = queue.Queue()
    connector._handle_pull_request(resp_q, "inproc://notify", b"id1", pull_payload)

    assert resp_q.get_nowait() == (b"id1", mori.TRANS_ERROR)
    assert put_key not in connector._in_flight_buffers
    assert put_key in connector._local_buffers
    assert put_key in connector._unread_chunks.get("retry_0_", set())

    # After failure restores unread tracking, cleanup_prefix immediately reclaims the slot.
    assert connector.cleanup_prefix("retry_0_") == 1
    assert connector._local_buffers == {}
    assert connector._unread_chunks == {}
    assert connector.allocator.free_blocks == [(0, 4096)]


def test_length_mismatch_does_not_mark_in_flight_or_drop_unread(monkeypatch):
    connector = _make_sender(pool_size=4096)
    monkeypatch.setattr(mori, "MemoryDesc", SimpleNamespace(unpack=lambda b: b), raising=False)

    ok, size, _ = connector.put("0", "1", "badlen_0_0", torch.ones(4, dtype=torch.float32))
    assert ok
    put_key = "badlen_0_0@0_1"
    bad_payload = msgspec.msgpack.encode(
        mori.MoriPullRequest(
            request_id=put_key,
            engine_desc_packed=b"eng",
            mem_desc_packed=b"mem",
            dst_offset=0,
            length=size + 16,
        )
    )
    resp_q: queue.Queue = queue.Queue()
    connector._handle_pull_request(resp_q, "inproc://notify", b"id1", bad_payload)

    assert resp_q.get_nowait() == (b"id1", mori.TRANS_ERROR)
    assert connector._in_flight_buffers == set()
    # Unread tracking stayed intact so cleanup_prefix still reclaims the chunk.
    assert connector.cleanup_prefix("badlen_0_") == 1
    assert connector.allocator.free_blocks == [(0, 4096)]
