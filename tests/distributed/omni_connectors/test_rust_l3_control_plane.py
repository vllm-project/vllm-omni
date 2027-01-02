# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Real multi-process TCP tests for PR 5/6 L3 Rust control plane."""

from __future__ import annotations

import ctypes
import enum
import hashlib
import multiprocessing as mp
import os
import queue
import signal
import socket
import struct
import threading
import time
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.distributed.omni_connectors.connectors import mooncake_transfer_engine_connector as mc_mod
from vllm_omni.worker.delivery import OmniDeliveryManager
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

# CPU tests opt in via @pytest.mark.cpu; CUDA tests use @hardware_test.
pytestmark = [pytest.mark.core_model]

try:
    import _vllm_omni_native

    _HAS_NATIVE = True
except ImportError:
    _vllm_omni_native = None
    _HAS_NATIVE = False

skip_without_native = pytest.mark.skipif(not _HAS_NATIVE, reason="_vllm_omni_native extension not built")


class LoopbackTcpTransferEngine:
    """Real POSIX loopback TCP TransferEngine reading/writing registered memory."""

    def __init__(
        self,
        *,
        sock_buf_bytes: int = 0,
        chunk_bytes: int = 65536,
        on_first_recv_chunk: Any = None,
        prepend_byte: bytes = b"",
    ) -> None:
        self._sock_buf = sock_buf_bytes
        self._chunk = chunk_bytes
        self._on_first = on_first_recv_chunk
        self._prepend = prepend_byte
        self._regions: dict[int, int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._srv: socket.socket | None = None
        self._port = 0

    def initialize(self, host: str, metadata_server: str, protocol: str, device_name: str) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if self._sock_buf > 0:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self._sock_buf)
        srv.bind((host, 0))
        srv.listen(32)
        srv.settimeout(0.2)
        self._srv, self._port = srv, int(srv.getsockname()[1])
        threading.Thread(target=self._accept_loop, daemon=True).start()
        return 0

    def get_rpc_port(self) -> int:
        return self._port

    def register_memory(self, addr: int, size: int) -> int:
        with self._lock:
            self._regions[int(addr)] = int(size)
        return 0

    def unregister_memory(self, addr: int) -> int:
        with self._lock:
            self._regions.pop(int(addr), None)
        return 0

    def _is_registered(self, addr: int, length: int) -> bool:
        with self._lock:
            return any(base <= addr and addr + length <= base + sz for base, sz in self._regions.items())

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            if self._sock_buf > 0:
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self._sock_buf)
            hdr = conn.recv(16, socket.MSG_WAITALL)
            if len(hdr) != 16:
                return
            dst_addr, length = struct.unpack("!QQ", hdr)
            dst_off = len(self._prepend)
            if not self._is_registered(dst_addr, length + dst_off):
                conn.sendall(b"\x01")
                return
            if dst_off:
                ctypes.memmove(dst_addr, self._prepend, dst_off)
            pos, notified = 0, False
            while pos < length:
                chunk = conn.recv(min(self._chunk, length - pos))
                if not chunk:
                    return
                ctypes.memmove(dst_addr + dst_off + pos, chunk, len(chunk))
                pos += len(chunk)
                if not notified and self._on_first is not None:
                    notified = True
                    self._on_first()
            conn.sendall(b"\x00")
        except Exception:
            pass
        finally:
            conn.close()

    def _accept_loop(self) -> None:
        assert self._srv is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def batch_transfer_sync_write(
        self, remote_session: str, src_addrs: list[int], dst_addrs: list[int], lengths: list[int]
    ) -> int:
        host, port_s = remote_session.rsplit(":", 1)
        for src, dst, length in zip(src_addrs, dst_addrs, lengths, strict=True):
            if not self._is_registered(src, length):
                return -1
            try:
                with socket.create_connection((host, int(port_s)), timeout=30.0) as sock:
                    if self._sock_buf > 0:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self._sock_buf)
                    sock.sendall(struct.pack("!QQ", dst, length))
                    for pos in range(0, length, self._chunk):
                        sock.sendall(ctypes.string_at(src + pos, min(self._chunk, length - pos)))
                    if sock.recv(1) != b"\x00":
                        return -1
            except Exception:
                return -1
        return 0


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _l3_cfg(role: str, *, zmq_port: int = 0, sender_port: int | None = None, **extra: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "role": role,
        "host": "127.0.0.1",
        "protocol": "tcp",
        "memory_pool_device": "cpu:0",
        "extra": {"rust_l3_control_plane": True, **extra},
    }
    if zmq_port:
        cfg["zmq_port"] = zmq_port
    if sender_port is not None:
        cfg["sender_host"], cfg["sender_zmq_port"] = "127.0.0.1", sender_port
    return cfg


def _mk_conn(role: str, **extra: Any) -> mc_mod.MooncakeTransferEngineConnector:
    port = extra.pop("zmq_port", _open_port() if role == "sender" else 0)
    return mc_mod.MooncakeTransferEngineConnector(_l3_cfg(role, zmq_port=port, **extra))


def _stop_procs(cmd_qs: list[mp.Queue], procs: list[mp.Process]) -> None:
    for q in cmd_qs:
        q.put(None)
    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)


def _spawn_receiver_worker(
    reader_id: int, cfg: dict[str, Any], cmd_q: mp.Queue, ack_q: mp.Queue, sock_buf: int, notify_chunk: bool
) -> None:
    cb = (lambda: ack_q.put(("chunk_started", reader_id, os.getpid()))) if notify_chunk else None
    mc_mod.TransferEngine = lambda: LoopbackTcpTransferEngine(sock_buf_bytes=sock_buf, on_first_recv_chunk=cb)
    conn = mc_mod.MooncakeTransferEngineConnector(cfg)
    try:
        ack_q.put(("ready", reader_id, os.getpid(), conn.health()["register_count"]))
        while (msg := cmd_q.get()) is not None:
            res = conn.get("0", "1", msg[1], msg[2])
            if res is None:
                ack_q.put(("result", reader_id, None, 0))
                continue
            buf, sz = res
            raw = buf.to_bytes() if hasattr(buf, "to_bytes") else bytes(buf)
            if hasattr(buf, "release"):
                buf.release()
            ack_q.put(("result", reader_id, hashlib.sha256(raw).hexdigest(), sz))
    finally:
        conn.close()


@pytest.mark.cpu
@skip_without_native
@pytest.mark.parametrize("fanout", [2, 4])
def test_l3_1_to_n_fanout_single_slot_real_tcp(monkeypatch: pytest.MonkeyPatch, fanout: int) -> None:
    monkeypatch.setattr(mc_mod, "TransferEngine", LoopbackTcpTransferEngine)
    zmq_port, num_slots, slot_bytes = _open_port(), 2, 64 * 1024
    sender = _mk_conn(
        "sender", zmq_port=zmq_port, expected_readers=fanout, rust_l3_num_slots=num_slots, rust_l3_slot_bytes=slot_bytes
    )
    ctx = mp.get_context("spawn")
    cmd_qs, ack_q = [ctx.Queue() for _ in range(fanout)], ctx.Queue()
    procs = [
        ctx.Process(
            target=_spawn_receiver_worker,
            args=(
                i,
                _l3_cfg(
                    "receiver", sender_port=zmq_port, reader_id=i, rust_l3_num_slots=2, rust_l3_slot_bytes=slot_bytes
                ),
                cmd_qs[i],
                ack_q,
                0,
                False,
            ),
        )
        for i in range(fanout)
    ]
    for p in procs:
        p.start()
    try:
        assert sender.health()["register_count"] == 1
        for _ in range(fanout):
            tag, _, _, reg_cnt = ack_q.get(timeout=30)
            assert tag == "ready" and reg_cnt == 1

        payload = torch.arange(8192, dtype=torch.int32)
        exp_digest = hashlib.sha256(payload.view(torch.uint8).numpy().tobytes()).hexdigest()
        ok, size, meta = sender.put("0", "1", "fanout_req", payload)
        assert ok and meta is not None and size == payload.nbytes
        decoded = _vllm_omni_native.decode_rdma_frame(meta["rdma_frame"])
        assert decoded["remote_addr"] == 0 and decoded["payload_bytes"] == size

        for i in range(fanout - 1):
            cmd_qs[i].put(("get", "fanout_req", None if i == 0 else meta))
            assert ack_q.get(timeout=30) == ("result", i, exp_digest, size)
        assert sender._tx_slab.stats()["free"] == num_slots - 1 and sender._tx_slab.stats()["pending"] == 1

        cmd_qs[fanout - 1].put(("get", "fanout_req", meta))
        assert ack_q.get(timeout=30) == ("result", fanout - 1, exp_digest, size)
        st_end, h = sender._tx_slab.stats(), sender.health()
        assert st_end["free"] == num_slots and st_end["pending"] == 0 and st_end["in_flight"] == 0
        assert h["register_count"] == 1 and h["rust_l3_puts"] == 1
        assert h["rust_l3_pulls"] == fanout and h["rust_l3_acks"] == fanout
    finally:
        _stop_procs(cmd_qs, procs)
        sender.close()


@pytest.mark.cpu
@skip_without_native
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX SIGSTOP/SIGCONT")
def test_l3_paused_receiver_inflight_dma_protection_and_abort_reclaim(monkeypatch: pytest.MonkeyPatch) -> None:
    sock_buf, payload_bytes = 32 * 1024, 2 * 1024 * 1024
    monkeypatch.setattr(
        mc_mod, "TransferEngine", lambda: LoopbackTcpTransferEngine(sock_buf_bytes=sock_buf, chunk_bytes=16384)
    )
    sender = _mk_conn("sender", expected_readers=1, rust_l3_num_slots=2, rust_l3_slot_bytes=payload_bytes)
    ctx = mp.get_context("spawn")
    cmd_q0, cmd_q1, ack_q0, ack_q1 = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
    rx_cfg = _l3_cfg("receiver", reader_id=0, rust_l3_num_slots=2, rust_l3_slot_bytes=payload_bytes)
    p0 = ctx.Process(target=_spawn_receiver_worker, args=(0, rx_cfg, cmd_q0, ack_q0, sock_buf, True))
    p1 = ctx.Process(target=_spawn_receiver_worker, args=(1, rx_cfg, cmd_q1, ack_q1, 0, False))
    p0.start()
    p1.start()
    stopped, p0_pid = False, None
    try:
        tag0, _, p0_pid, _ = ack_q0.get(timeout=30)
        assert tag0 == "ready" and ack_q1.get(timeout=30)[0] == "ready" and p0_pid is not None

        b_in, b_pend, b_ok, b_over = (bytes([v]) * payload_bytes for v in (0xA5, 0x5A, 0xCC, 0xDD))
        exp_in, exp_ok = hashlib.sha256(b_in).hexdigest(), hashlib.sha256(b_ok).hexdigest()
        ok0, _, m0 = sender.put("0", "1", "req_inflight", b_in)
        assert ok0 and m0 is not None and sender.put("0", "1", "req_pending", b_pend)[0]
        assert not sender.put("0", "1", "req_full", b_ok)[0]

        cmd_q0.put(("get", "req_inflight", m0))
        assert ack_q0.get(timeout=30)[0] == "chunk_started"
        os.kill(p0_pid, signal.SIGSTOP)
        stopped = True
        assert os.WIFSTOPPED(os.waitpid(p0_pid, os.WUNTRACED)[1])

        st = sender._tx_slab.stats()
        assert st["in_flight"] == 1 and st["pending"] == 1 and st["free"] == 0
        assert sender.abort_request("req_inflight") == 0 and sender.abort_request("req_pending") == 1
        assert not sender.put("0", "1", "req_pending", b_ok)[0]
        assert sender._tx_slab.stats()["in_flight"] == 1 and sender._tx_slab.stats()["free"] == 1

        ok_h, _, m_h = sender.put("0", "1", "req_healthy", b_ok)
        assert ok_h and m_h is not None and not sender.put("0", "1", "req_overflow", b_over)[0]

        os.kill(p0_pid, signal.SIGCONT)
        stopped = False
        assert ack_q0.get(timeout=30) == ("result", 0, exp_in, payload_bytes)
        cmd_q1.put(("get", "req_healthy", m_h))
        assert ack_q1.get(timeout=30) == ("result", 1, exp_ok, payload_bytes)
        assert sender._tx_slab.stats()["free"] == 2
    finally:
        if stopped and p0_pid is not None:
            os.kill(p0_pid, signal.SIGCONT)
        _stop_procs([cmd_q0, cmd_q1], [p0, p1])
        sender.close()


@pytest.mark.cpu
@skip_without_native
def test_l3_quarantine_reap_evict_validation_and_nonfast_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ErrEngine(LoopbackTcpTransferEngine):
        def __init__(self, gate: threading.Event | None = None) -> None:
            super().__init__()
            self._gate = gate

        def batch_transfer_sync_write(self, remote_session, src_addrs, dst_addrs, lengths) -> int:
            if self._gate is not None:
                self._gate.wait(timeout=5.0)
            return -1

    gate = threading.Event()
    engines = [
        _ErrEngine(),
        LoopbackTcpTransferEngine(),
        _ErrEngine(gate),
        LoopbackTcpTransferEngine(),
        LoopbackTcpTransferEngine(),
        LoopbackTcpTransferEngine(),
    ]
    monkeypatch.setattr(mc_mod, "TransferEngine", lambda: engines.pop(0))
    with pytest.raises(ValueError):
        _mk_conn("sender", rust_l3_slot_bytes=0)

    s_fail = _mk_conn("sender", rust_l3_num_slots=2, rust_l3_slot_bytes=4096)
    r_fail = _mk_conn("receiver", rust_l3_num_slots=2, rust_l3_slot_bytes=4096)
    try:
        ok, _, meta = s_fail.put("0", "1", "tx_fail", b"abcd")
        assert ok and meta is not None and r_fail.get("0", "1", "tx_fail", meta) is None
        assert s_fail._tx_slab.stats()["quarantined"] == 1 and s_fail.health()["rust_l3_quarantined"] == 1
        assert r_fail._rx_slab.stats()["quarantined"] == 1 and r_fail.health()["rust_l3_rx_quarantined"] == 1
        assert len(s_fail._l3_entries) == 0 and len(s_fail._l3_req_index) == 0
        q_slot = _vllm_omni_native.decode_rdma_frame(meta["rdma_frame"])["slot"]
        r_slot, r_gen, _, _ = s_fail._tx_slab.reserve_slot()
        assert r_slot != q_slot
        with pytest.raises(MemoryError):
            s_fail._tx_slab.reserve_slot()
        assert s_fail._tx_slab.abort_reserve(r_slot, r_gen) is True
    finally:
        r_fail.close()
        s_fail.close()

    s_hang = _mk_conn("sender", rust_l3_num_slots=2, rust_l3_slot_bytes=4096)
    r_hang = _mk_conn("receiver", rust_l3_num_slots=2, rust_l3_slot_bytes=4096, rust_l3_transfer_timeout_ms=100)
    try:
        ok, _, meta2 = s_hang.put("0", "1", "rx_to", b"wxyz")
        assert ok and meta2 is not None and r_hang.get("0", "1", "rx_to", meta2) is None
        assert r_hang.health()["timeouts"] == 1 and r_hang.health()["rust_l3_rx_quarantined"] == 1
    finally:
        gate.set()
        r_hang.close()
        s_hang.close()

    s_ok = _mk_conn("sender", rust_l3_num_slots=3, rust_l3_slot_bytes=4096, rust_l3_lease_ttl_s=0.02)
    r_ok = _mk_conn("receiver", rust_l3_num_slots=3, rust_l3_slot_bytes=4096)
    try:
        assert s_ok.put("0", "1", "k_dup", b"1111")[0] and s_ok.put("0", "1", "k_dup", b"2222")[0]
        assert len(s_ok._l3_entries) == 1 and len(s_ok._l3_req_index["k_dup"]) == 1
        time.sleep(0.03)
        assert s_ok.reap_expired_pending() == 1 and not s_ok._l3_entries and not s_ok._l3_req_index

        s_ok._l3_lease_ttl_s = 60.0
        _, sz0, m0 = s_ok.put("0", "1", "k0", b"aaaa")
        _, _, m1 = s_ok.put("0", "1", "k1", b"bbbb")
        assert m0 is not None and m1 is not None
        f0 = _vllm_omni_native.decode_rdma_frame(m0["rdma_frame"])
        f1 = _vllm_omni_native.decode_rdma_frame(m1["rdma_frame"])
        k0_full = mc_mod.MooncakeTransferEngineConnector._make_key("k0", "0", "1")
        for args in (
            (f1["pool_id"], f1["slot"], f1["generation"], 0, 4096, sz0),
            (f0["pool_id"], f0["slot"], f0["generation"], 0, 4096, sz0 + 1),
            (f0["pool_id"], f0["slot"], f0["generation"], 0, 0, sz0),
            (f0["pool_id"], f0["slot"], f0["generation"], 9, 4096, sz0),
        ):
            req = mc_mod.L3PullRequest("127.0.0.1", 1234, k0_full, *args)
            rq: queue.Queue = queue.Queue()
            s_ok._handle_l3_pull_request(rq, "", b"id", msgspec.msgpack.encode(req))
            assert rq.get_nowait()[1] == mc_mod.TRANS_REJECTED
        assert s_ok._tx_slab.stats()["pending"] == 2 and s_ok._tx_slab.stats()["quarantined"] == 0

        no_frame = {"source_host": "127.0.0.1", "source_port": s_ok.zmq_port, "data_size": sz0, "is_fast_path": True}
        assert r_ok.get("0", "1", "missing_key", no_frame) is None
        got0 = r_ok.get("0", "1", "k0", no_frame)
        assert got0 is not None and got0[0].to_bytes() == b"aaaa"
        got0[0].release()
        assert s_ok.evict_reader(0, dma_stopped_confirmed=False)["cancelled_pending"] == 1
        assert s_ok.put("0", "1", "req_0_0", b"p0")[0] and s_ok.put("0", "1", "req_0_child_0_0", b"p1")[0]
        assert s_ok.cleanup_prefix("req_0_") == 1 and "req_0_child_0_0@0_1" in s_ok._l3_entries
        assert s_ok._tx_slab.stats()["pending"] == 1 and s_ok.cleanup_prefix("req_0_child_0_") == 1

        obj = {"k": [1, 2, 3], "pad": "x" * 100}
        for key_name, prefix in (("nonfast_pad", b"\x7f"), ("nonfast_raw", b"")):
            r_ok.engine._prepend = prefix
            ok_o, sz_o, mo = s_ok.put("0", "1", key_name, obj)
            assert ok_o and mo is not None and not mo["is_fast_path"]
            got_o = r_ok.get("0", "1", key_name, mo)
            assert got_o is not None and got_o[0] == obj and got_o[1] == sz_o
    finally:
        r_ok.close()
        s_ok.close()

    slab = _vllm_omni_native.RustRemoteSlab(0x1000_0000, 4096, 2)
    s0, g0, _, _ = slab.reserve_slot()
    slab.commit_slot(s0, g0, 64, 0b11, 100, 1, 0, b"ep", b"", 0)
    assert slab.begin_pull(s0, g0, 0) is not None and slab.reap_expired_pending(200) == 1
    assert slab.stats()["in_flight"] == 1 and slab.evict_reader(0, False)["quarantined_slots"] == 1
    s1, g1, _, _ = slab.reserve_slot()
    slab.commit_slot(s1, g1, 64, 0b01, 0, 1, 0, b"ep", b"", 0)
    assert slab.begin_pull(s1, g1, 0) is not None and slab.ack_pull(s1, g1, 0) == "released"
    s1b, g1b, _, _ = slab.reserve_slot()
    slab.commit_slot(s1b, g1b, 64, 0b01, 0, 1, 0, b"ep", b"", 0)
    assert slab.begin_pull(s1b, g1b, 0) is not None and slab.ack_pull(s1, g1, 0) == "stale_or_duplicate"
    assert slab.ack_pull(s1b, g1b, 0) == "released" and slab.ack_pull(s1b, g1b, 0) == "stale_or_duplicate"


@pytest.mark.cpu
@skip_without_native
def test_l3_worker_omni_data_plane_abort_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mc_mod, "TransferEngine", LoopbackTcpTransferEngine)
    connector = _mk_conn("sender", rust_l3_num_slots=2, rust_l3_slot_bytes=4096)
    plane = object.__new__(OmniRunnerDataPlane)
    emitted_terminals: list[str] = []
    dict_ks = (
        "_native_requests _chunk_receiver_handles _pending_full_payload_send "
        "_uncommitted_payloads _pending_streaming_prefills"
    ).split()
    set_ks = (
        "_native_failed_send_req_ids _native_terminal_pending _paused_chunk_receivers _deferred_shm_releases"
    ).split()
    plane.__dict__.update(
        _omni_connector=connector,
        _stage_id=0,
        _request_ids_mapping={"int_a": "ext_a", "int_b": "ext_b"},
        _native_output_lock=threading.RLock(),
        _native_send_lock=threading.Lock(),
        _native_state_lock=threading.Lock(),
        _native_output_error=None,
        _native_output_error_lock=threading.Lock(),
        _async_chunk=True,
        _can_send=True,
        _native_resumable=False,
        _delivery_manager=OmniDeliveryManager(delivery_timeout_s=1.0, shutdown_timeout_s=1.0),
        **{k: {} for k in dict_ks},
        **{k: set() for k in set_ks},
        **{k: defaultdict(int) for k in ("_native_outputs_in_flight", "_put_req_chunk")},
    )
    plane.cleanup_finished_request = lambda _req_id: None

    def _send_chunks(entries, **_kw):
        for snap, _ in entries:
            assert connector.put("0", "1", f"{snap.external_req_id}_0_99", b"term")[0]
            emitted_terminals.append(snap.external_req_id)
        return len(entries)

    def _req(rid: str, ext: str) -> SimpleNamespace:
        return SimpleNamespace(
            req_id=rid,
            external_req_id=ext,
            prompt_token_ids=[1],
            num_computed_tokens=1,
            resumable=False,
            additional_information=SimpleNamespace(entries={}),
            sampling_params=SimpleNamespace(stop_token_ids=[]),
        )

    plane.send_chunks = _send_chunks
    try:
        plane.register_request(_req("int_a", "ext_a"))
        assert connector.put("0", "1", "ext_a_0_0", b"aaaa")[0] and connector.put("0", "1", "ext_b_0_0", b"bbbb")[0]
        assert not connector.put("0", "1", "ext_c_0_0", b"cccc")[0]

        assert plane.abort_requests({"int_a"}) == 1 and emitted_terminals == ["ext_a"]
        assert "ext_a_0_99@0_1" in connector._l3_entries and connector._tx_slab.stats()["pending"] == 2
        assert not connector.put("0", "1", "ext_a_0_1", b"late")[0]

        assert plane.release_shm_resources(["int_b"]) == 1
        assert connector.put("0", "1", "ext_b_0_1", b"reused")[0]

        plane.register_request(_req("int_a2", "ext_a"))
        free_before = connector._tx_slab.stats()["free"]
        connector.cleanup("ext_a_0_99", "0", "1")
        assert connector._tx_slab.stats()["free"] == free_before + 1
        assert connector.put("0", "1", "ext_a_0_0", b"retry_ok")[0]
    finally:
        connector.close()


class _FakeScatterStatus(enum.IntEnum):
    COMPLETED = 0
    FAILED_DRAINED = -1
    COMPLETION_UNKNOWN = -2


class _FakeScatterTicket:
    """Mimics Mooncake v0.3.14 ScatterTransferTicket with non-blocking drain(0)."""

    undrained_destructions: int = 0

    def __init__(self, work_fn: Any, gate: threading.Event | None, fail: bool = False, hang: bool = False) -> None:
        self._work_fn = work_fn
        self._gate = gate
        self._fail = fail
        self._hang = hang
        self._drained = False
        self._status = _FakeScatterStatus.COMPLETION_UNKNOWN
        self.drain_calls = 0

    def __del__(self) -> None:
        if not getattr(self, "_drained", True):
            _FakeScatterTicket.undrained_destructions += 1

    @property
    def status(self) -> _FakeScatterStatus:
        return self._status

    @property
    def drained(self) -> bool:
        return self._drained

    def drain(self, timeout_ms: int) -> _FakeScatterStatus:
        assert timeout_ms == 0, "Non-blocking polling must call drain(0)"
        self.drain_calls += 1
        if self._drained:
            return self._status
        if self._hang:
            return _FakeScatterStatus.COMPLETION_UNKNOWN
        if self._gate is not None and not self._gate.is_set():
            return _FakeScatterStatus.COMPLETION_UNKNOWN
        if self._fail:
            self._status = _FakeScatterStatus.FAILED_DRAINED
        else:
            ok = self._work_fn()
            self._status = _FakeScatterStatus.COMPLETED if ok else _FakeScatterStatus.FAILED_DRAINED
        self._drained = True
        return self._status


class _ScatterTicketTransferEngine(LoopbackTcpTransferEngine):
    """Loopback engine exposing Mooncake v0.3.14 submit_scatter_write + ScatterTransferTicket."""

    def __init__(self, *, gate: threading.Event | None = None, fail: bool = False, hang: bool = False) -> None:
        super().__init__()
        self.gate = gate
        self.fail = fail
        self.hang = hang
        self.scatter_calls: list[dict[str, Any]] = []
        self.tickets: list[_FakeScatterTicket] = []

    def submit_scatter_write(
        self,
        endpoint: str,
        local_base_addresses: list[int],
        local_capacities: list[int],
        remote_base_addresses: list[int],
        remote_capacities: list[int],
        local_offsets: list[list[int]],
        remote_offsets: list[list[int]],
        lengths: list[list[int]],
    ) -> _FakeScatterTicket:
        assert len(local_base_addresses) == len(local_capacities) == len(remote_base_addresses)
        assert len(remote_capacities) == len(local_offsets) == len(remote_offsets) == len(lengths)
        src_addrs: list[int] = []
        dst_addrs: list[int] = []
        flat_lengths: list[int] = []
        for lb, lc, rb, rc, los, ros, ls in zip(
            local_base_addresses,
            local_capacities,
            remote_base_addresses,
            remote_capacities,
            local_offsets,
            remote_offsets,
            lengths,
            strict=True,
        ):
            for lo, ro, n in zip(los, ros, ls, strict=True):
                assert lo + n <= lc and ro + n <= rc
                src_addrs.append(lb + lo)
                dst_addrs.append(rb + ro)
                flat_lengths.append(n)
        self.scatter_calls.append(
            {
                "endpoint": endpoint,
                "src_addrs": src_addrs,
                "dst_addrs": dst_addrs,
                "lengths": flat_lengths,
            }
        )

        def _do_copy() -> bool:
            return self.batch_transfer_sync_write(endpoint, src_addrs, dst_addrs, flat_lengths) == 0

        ticket = _FakeScatterTicket(_do_copy, self.gate, fail=self.fail, hang=self.hang)
        self.tickets.append(ticket)
        return ticket


@pytest.mark.cpu
def test_base_get_timeout_quarantines_rx_and_validates_pull_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Base path must quarantine RX buffers on timeout/error and reject invalid dst_addrs/lengths."""
    monkeypatch.setattr(mc_mod, "TransferEngine", LoopbackTcpTransferEngine)
    base_cfg_sender = {
        "role": "sender",
        "host": "127.0.0.1",
        "zmq_port": _open_port(),
        "protocol": "tcp",
        "memory_pool_device": "cpu:0",
        "memory_pool_size": 8192,
    }
    base_cfg_receiver = {
        "role": "receiver",
        "host": "127.0.0.1",
        "protocol": "tcp",
        "memory_pool_device": "cpu:0",
        "memory_pool_size": 4096,  # single 4096-byte block
    }
    sender = mc_mod.MooncakeTransferEngineConnector(base_cfg_sender)
    receiver = mc_mod.MooncakeTransferEngineConnector(base_cfg_receiver)
    try:
        payload = b"ABCD1234"
        ok, size, meta = sender.put("0", "1", "base_k", payload)
        assert ok and size == len(payload) and meta is not None
        full_key = mc_mod.MooncakeTransferEngineConnector._make_key("base_k", "0", "1")

        # 1) Invalid dst_addrs / lengths must be rejected with TRANS_REJECTED before DMA starts
        #    and must leave the sender buffer intact.
        write_calls: list[Any] = []
        orig_write = sender.engine.batch_transfer_sync_write

        def _spy_write(*args: Any) -> int:
            write_calls.append(args)
            return orig_write(*args)

        monkeypatch.setattr(sender.engine, "batch_transfer_sync_write", _spy_write)
        bad_cases = [
            ([], [size]),
            ([4096], []),
            ([4096, 8192], [size]),
            ([4096], [size, size]),
            ([0], [size]),
            ([-16], [size]),
            ([4096], [size + 1]),
            ([4096], [size - 1]),
        ]
        for dst_addrs, lengths in bad_cases:
            rq: queue.Queue = queue.Queue()
            bad_meta = mc_mod.MooncakeAgentMetadata("127.0.0.1", receiver.rpc_port, full_key, dst_addrs, lengths)
            sender._handle_pull_request(rq, "", b"id", msgspec.msgpack.encode(bad_meta))
            assert rq.get_nowait()[1] == mc_mod.TRANS_REJECTED
        assert write_calls == []
        assert full_key in sender._local_buffers

        # 2) Explicit TRANS_REJECTED on base receiver releases buffer immediately back to allocator.
        orig_req_transfer = receiver._request_transfer
        monkeypatch.setattr(receiver, "_request_transfer", lambda **_kw: mc_mod.TRANS_REJECTED)
        assert receiver.get("0", "1", "base_k", meta) is None
        assert receiver.allocator.free_blocks == [(0, 4096)]
        assert receiver.health()["base_rx_quarantined"] == 0

        # 3) zmq.Again timeout quarantines the RX buffer (not freed back to BufferAllocator!).
        def _raise_again(**_kw: Any) -> bytes:
            raise mc_mod.zmq.Again()

        monkeypatch.setattr(receiver, "_request_transfer", _raise_again)
        assert receiver.get("0", "1", "base_k", meta) is None
        assert receiver.health()["timeouts"] == 1
        assert receiver.health()["base_rx_quarantined"] == 1
        assert receiver.allocator.free_blocks == []
        with pytest.raises(MemoryError):
            receiver.allocator.alloc(size)

        # Restore and verify sender buffer can still be pulled into a fresh receiver.
        monkeypatch.setattr(receiver, "_request_transfer", orig_req_transfer)
        receiver2 = mc_mod.MooncakeTransferEngineConnector(base_cfg_receiver)
        try:
            got = receiver2.get("0", "1", "base_k", meta)
            assert got is not None and got[0].to_bytes() == payload
            got[0].release()
        finally:
            receiver2.close()
    finally:
        receiver.close()
        sender.close()


@pytest.mark.cpu
def test_sync_receive_buffer_uses_gpudirect_flush_not_stream_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """_sync_receive_buffer_if_needed must probe & call GPUDirect RDMA flush, never current_stream().synchronize()."""

    class _FakeCudaPool:
        is_cuda = True
        device = SimpleNamespace(index=0, type="cuda")

    class _NoStreamSync:
        def synchronize(self) -> None:
            raise AssertionError("current_stream().synchronize() must NEVER be called")

    monkeypatch.setattr(mc_mod.torch.cuda, "current_stream", lambda *_a, **_kw: _NoStreamSync())
    monkeypatch.setattr(mc_mod, "_GPUDIRECT_FLUSH_CACHE", {})
    monkeypatch.setattr(mc_mod, "_CUDART_LIB_CACHE", [])

    # Make `with torch.cuda.device(...)` a no-op so this test runs cleanly on CPU-only machines too.
    class _NoopCtx:
        def __init__(self, _dev: Any) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr(mc_mod.torch.cuda, "device", _NoopCtx)

    # Case 1: Host flush supported, ordering == 0 (None) -> calls cudaDeviceFlushGPUDirectRDMAWrites(0, 100)
    calls: list[tuple[int, int]] = []
    attr_calls: list[tuple[int, int]] = []
    last_err_calls = 0

    class _FakeCudart:
        def __init__(self, *, flush_rc: int = 0, ordering: int = 0, flush_opts: int = 1) -> None:
            self._flush_rc = flush_rc
            self._ordering = ordering
            self._flush_opts = flush_opts

        def cudaDeviceGetAttribute(self, val_ptr: Any, attr: int, dev: int) -> int:
            attr_calls.append((attr, dev))
            val_ptr._obj.value = self._ordering if attr == 118 else self._flush_opts
            return 0

        def cudaDeviceFlushGPUDirectRDMAWrites(self, target: int, scope: int) -> int:
            calls.append((target, scope))
            return self._flush_rc

        def cudaGetLastError(self) -> int:
            nonlocal last_err_calls
            last_err_calls += 1
            return 0

    conn = object.__new__(mc_mod.MooncakeTransferEngineConnector)
    conn._use_rust_l3 = False
    conn._rx_pool = None
    conn.pool = _FakeCudaPool()

    monkeypatch.setattr(mc_mod, "_load_cudart", lambda: _FakeCudart(flush_rc=0, ordering=0, flush_opts=1))
    conn._sync_receive_buffer_if_needed()
    conn._sync_receive_buffer_if_needed()
    assert calls == [(0, 100), (0, 100)]
    assert len(attr_calls) == 2  # cached after first probe

    # Case 2: cudaErrorNotSupported (801) -> graceful fallback to no-op and disables cached flush
    calls.clear()
    attr_calls.clear()
    mc_mod._GPUDIRECT_FLUSH_CACHE.clear()
    monkeypatch.setattr(mc_mod, "_load_cudart", lambda: _FakeCudart(flush_rc=801, ordering=0, flush_opts=1))
    conn._sync_receive_buffer_if_needed()
    conn._sync_receive_buffer_if_needed()
    assert calls == [(0, 100)]
    assert last_err_calls == 1
    assert mc_mod._GPUDIRECT_FLUSH_CACHE[0] is None

    # Case 3: Native ordering >= Owner (100) -> no flush needed (no-op)
    calls.clear()
    mc_mod._GPUDIRECT_FLUSH_CACHE.clear()
    monkeypatch.setattr(mc_mod, "_load_cudart", lambda: _FakeCudart(flush_rc=0, ordering=100, flush_opts=1))
    conn._sync_receive_buffer_if_needed()
    assert calls == []
    assert mc_mod._GPUDIRECT_FLUSH_CACHE[0] is None


@pytest.mark.cpu
@skip_without_native
def test_l3_prealloc_rx_non_torch_bytes_and_concurrent_lockfree_put(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify rust_l3_prealloc_rx, prealloc_non_torch_gpu_bytes()==0, and lock-free concurrent put()."""
    monkeypatch.setattr(mc_mod, "TransferEngine", LoopbackTcpTransferEngine)
    s_default = _mk_conn("sender", rust_l3_num_slots=2, rust_l3_slot_bytes=4096)
    s_prealloc = _mk_conn("sender", rust_l3_num_slots=2, rust_l3_slot_bytes=4096, rust_l3_prealloc_rx=True)
    try:
        assert s_default.prealloc_non_torch_gpu_bytes() == 0
        assert s_default.health()["register_count"] == 1
        assert s_default._rx_slab is None

        assert s_prealloc.prealloc_non_torch_gpu_bytes() == 0
        assert s_prealloc.health()["register_count"] == 2
        assert s_prealloc._rx_slab is not None
        assert "rx_slab_stats" in s_prealloc.health()

        # Verify two threads enter _copy_tensor_to_pool concurrently (no _put_lock around copy).
        entered = threading.Barrier(2, timeout=5.0)
        orig_copy = s_default._copy_tensor_to_pool

        def _barrier_copy(dst: torch.Tensor, src: torch.Tensor) -> None:
            entered.wait()
            orig_copy(dst, src)

        monkeypatch.setattr(s_default, "_copy_tensor_to_pool", _barrier_copy)
        results: list[tuple[bool, int, dict[str, Any] | None]] = []

        def _do_put(idx: int) -> None:
            results.append(s_default.put("0", "1", f"par_{idx}", torch.full((64,), idx + 1, dtype=torch.uint8)))

        t1 = threading.Thread(target=_do_put, args=(0,))
        t2 = threading.Thread(target=_do_put, args=(1,))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert len(results) == 2 and all(r[0] for r in results)
    finally:
        s_prealloc.close()
        s_default.close()


@pytest.mark.cpu
@skip_without_native
def test_l3_submit_scatter_write_multispan_and_nonblocking_ticket_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-span scatter write + non-blocking ticket.drain(0) polling & fallback."""
    gate = threading.Event()
    tx_engine = _ScatterTicketTransferEngine(gate=gate)
    rx_engine = LoopbackTcpTransferEngine()
    engines: list[Any] = [tx_engine, rx_engine]
    monkeypatch.setattr(mc_mod, "TransferEngine", lambda: engines.pop(0))

    sender = _mk_conn("sender", rust_l3_num_slots=4, rust_l3_slot_bytes=4096, rust_l3_transfer_timeout_ms=5000)
    receiver = _mk_conn("receiver", rust_l3_num_slots=4, rust_l3_slot_bytes=4096)
    try:
        payload = bytes(range(256)) + b"XYZ!" * 16  # 320 bytes split across 3 non-contiguous spans
        ok, size, meta = sender.put("0", "1", "ms_req", payload)
        assert ok and size == len(payload) and meta is not None
        frame = _vllm_omni_native.decode_rdma_frame(meta["rdma_frame"])
        full_key = mc_mod.MooncakeTransferEngineConnector._make_key("ms_req", "0", "1")

        # 3 non-contiguous destination spans inside receiver's registered RX pool
        spans = [(0, 100), (512, 120), (1536, 100)]
        dst_addrs = [receiver.base_ptr + off for off, _ in spans]
        lengths = [ln for _, ln in spans]

        pull_req = mc_mod.L3PullRequest(
            receiver.host,
            receiver.rpc_port,
            full_key,
            bytes(frame["pool_id"]),
            int(frame["slot"]),
            int(frame["generation"]),
            0,
            0,
            size,
            dst_addrs=dst_addrs,
            lengths=lengths,
        )

        # Send pull request on a background thread; ticket stays COMPLETION_UNKNOWN until gate is set.
        zmq_addr = f"tcp://{sender.host}:{sender.zmq_port}"
        resp_box: list[bytes] = []

        def _client_pull() -> None:
            sock = receiver.zmq_ctx.socket(mc_mod.zmq.REQ)
            sock.setsockopt(mc_mod.zmq.RCVTIMEO, 5000)
            sock.connect(zmq_addr)
            try:
                sock.send(mc_mod.L3_PULL_REQ + msgspec.msgpack.encode(pull_req))
                resp_box.append(sock.recv())
            finally:
                sock.close(linger=0)

        t = threading.Thread(target=_client_pull)
        t.start()

        # Wait until scatter ticket is submitted and polled at least twice while in-flight.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if tx_engine.tickets and tx_engine.tickets[0].drain_calls >= 2:
                break
            time.sleep(0.005)
        assert len(tx_engine.tickets) == 1
        assert tx_engine.tickets[0].drain_calls >= 2
        assert not tx_engine.tickets[0].drained

        # While ticket is in-flight, another request (metadata query) succeeds without blocking!
        queried = receiver._query_metadata_at(full_key, sender.host, sender.zmq_port)
        assert queried is not None and queried["data_size"] == size

        # Release gate -> listener's drain(0) completes ticket and sends TRANS_DONE.
        gate.set()
        t.join(timeout=5.0)
        assert resp_box == [mc_mod.TRANS_DONE]
        assert tx_engine.tickets[0].drained and tx_engine.tickets[0].status == _FakeScatterStatus.COMPLETED
        assert sender.health()["rust_l3_scatter_submissions"] == 1
        assert sender._tx_slab.stats()["free"] == 4

        # Verify all 3 non-contiguous destination spans received the exact bytes!
        reassembled = b"".join(bytes(receiver.pool[off : off + ln].numpy().tobytes()) for off, ln in spans)
        assert reassembled == payload

        # Invalid multi-span requests must return TRANS_REJECTED before submit_scatter_write.
        ok2, sz2, m2 = sender.put("0", "1", "ms_bad", b"0123456789abcdef")
        assert ok2 and m2 is not None
        f2 = _vllm_omni_native.decode_rdma_frame(m2["rdma_frame"])
        k2 = mc_mod.MooncakeTransferEngineConnector._make_key("ms_bad", "0", "1")
        calls_before = len(tx_engine.scatter_calls)
        for bad_dsts, bad_lens in (
            ([receiver.base_ptr], [8, 8]),
            ([0, receiver.base_ptr], [8, 8]),
            ([receiver.base_ptr, receiver.base_ptr + 64], [8, 9]),
            ([], []),
        ):
            bad_req = mc_mod.L3PullRequest(
                receiver.host,
                receiver.rpc_port,
                k2,
                bytes(f2["pool_id"]),
                int(f2["slot"]),
                int(f2["generation"]),
                0,
                0,
                sz2,
                dst_addrs=bad_dsts,
                lengths=bad_lens,
            )
            rq: queue.Queue = queue.Queue()
            sender._handle_l3_pull_request(rq, "", b"id", msgspec.msgpack.encode(bad_req))
            assert rq.get_nowait()[1] == mc_mod.TRANS_REJECTED
        assert len(tx_engine.scatter_calls) == calls_before

        # FAILED_DRAINED ticket quarantines TX slot and returns TRANS_ERROR.
        tx_engine.fail = True
        fail_req = mc_mod.L3PullRequest(
            receiver.host,
            receiver.rpc_port,
            k2,
            bytes(f2["pool_id"]),
            int(f2["slot"]),
            int(f2["generation"]),
            0,
            receiver.base_ptr,
            sz2,
        )
        rq_fail: queue.Queue = queue.Queue()
        sender._handle_l3_pull_request(rq_fail, "", b"id", msgspec.msgpack.encode(fail_req))
        assert rq_fail.get_nowait()[1] == mc_mod.TRANS_ERROR
        assert sender._tx_slab.stats()["quarantined"] == 1
    finally:
        receiver.close()
        sender.close()

    # Fallback check: engine without submit_scatter_write handles multi-span via batch_transfer_sync_write.
    monkeypatch.setattr(mc_mod, "TransferEngine", LoopbackTcpTransferEngine)
    s_fb = _mk_conn("sender", rust_l3_num_slots=2, rust_l3_slot_bytes=4096)
    r_fb = _mk_conn("receiver", rust_l3_num_slots=2, rust_l3_slot_bytes=4096)
    try:
        fb_payload = b"FALLBACK_MULTISPAN_PAYLOAD_12345"
        ok_fb, sz_fb, m_fb = s_fb.put("0", "1", "fb_ms", fb_payload)
        assert ok_fb and m_fb is not None
        f_fb = _vllm_omni_native.decode_rdma_frame(m_fb["rdma_frame"])
        k_fb = mc_mod.MooncakeTransferEngineConnector._make_key("fb_ms", "0", "1")
        fb_spans = [(0, 12), (256, len(fb_payload) - 12)]
        fb_req = mc_mod.L3PullRequest(
            r_fb.host,
            r_fb.rpc_port,
            k_fb,
            bytes(f_fb["pool_id"]),
            int(f_fb["slot"]),
            int(f_fb["generation"]),
            0,
            0,
            sz_fb,
            dst_addrs=[r_fb.base_ptr + o for o, _ in fb_spans],
            lengths=[n for _, n in fb_spans],
        )
        rq_fb: queue.Queue = queue.Queue()
        s_fb._handle_l3_pull_request(rq_fb, "", b"id", msgspec.msgpack.encode(fb_req))
        assert rq_fb.get_nowait()[1] == mc_mod.TRANS_DONE
        got_fb = b"".join(bytes(r_fb.pool[o : o + n].numpy().tobytes()) for o, n in fb_spans)
        assert got_fb == fb_payload
    finally:
        r_fb.close()
        s_fb.close()


@pytest.mark.cpu
@skip_without_native
def test_l3_close_drains_residual_scatter_ticket_after_listener_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Residual undrained scatter ticket after listener exit must quarantine TX pool and skip unregister_memory."""
    import gc

    tx_engine = _ScatterTicketTransferEngine(hang=True)
    monkeypatch.setattr(mc_mod, "TransferEngine", lambda: tx_engine)
    sender = _mk_conn("sender", rust_l3_num_slots=2, rust_l3_slot_bytes=4096)
    baseline_quarantine = len(mc_mod._PROCESS_QUARANTINED_DMA)
    baseline_undrained_dels = _FakeScatterTicket.undrained_destructions
    ticket = _FakeScatterTicket(lambda: False, gate=None, hang=True)
    try:
        ok, _, meta = sender.put("0", "1", "close_race", b"payload_bytes")
        assert ok and meta is not None
        frame = _vllm_omni_native.decode_rdma_frame(meta["rdma_frame"])
        slot, gen = int(frame["slot"]), int(frame["generation"])
        full_key = mc_mod.MooncakeTransferEngineConnector._make_key("close_race", "0", "1")
        assert sender._tx_slab.begin_pull(slot, gen, 0) is not None

        pending = mc_mod._PendingScatterTicket(
            ticket=ticket,
            identity=b"cid",
            request_id=full_key,
            slot=slot,
            generation=gen,
            reader_id=0,
            deadline=time.monotonic() + 30.0,
        )
        orig_shutdown = sender._sender_executor.shutdown

        def _shutdown_inject_residual(*args: Any, **kwargs: Any) -> None:
            orig_shutdown(*args, **kwargs)
            sender._l3_pending_tickets.put(pending)

        unreg_calls: list[int] = []
        orig_unreg = sender.engine.unregister_memory

        def _spy_unreg(addr: int) -> int:
            unreg_calls.append(addr)
            return orig_unreg(addr)

        monkeypatch.setattr(sender._sender_executor, "shutdown", _shutdown_inject_residual)
        monkeypatch.setattr(sender.engine, "unregister_memory", _spy_unreg)

        tx_slab_ref = sender._tx_slab
        pool_ref = sender.pool
        sender.close()
        gc.collect()

        assert ticket.drain_calls == 1
        assert tx_slab_ref.stats()["quarantined"] == 1
        assert sender._metrics["rust_l3_quarantined"] == 1
        assert unreg_calls == [], "Must skip unregister_memory when TX pool has quarantined undrained DMA"
        assert len(mc_mod._PROCESS_QUARANTINED_DMA) == baseline_quarantine + 1
        retained = mc_mod._PROCESS_QUARANTINED_DMA[-1]
        assert ticket in retained and pool_ref in retained
        assert _FakeScatterTicket.undrained_destructions == baseline_undrained_dels
    finally:
        sender.close()
        ticket._drained = True
        with mc_mod._PROCESS_QUARANTINE_LOCK:
            del mc_mod._PROCESS_QUARANTINED_DMA[baseline_quarantine:]


class _CudaInProcessTransferEngine:
    """Real CUDA device-to-device TransferEngine for single-process GPU tests."""

    _pools: dict[int, torch.Tensor] = {}

    def __init__(self) -> None:
        self._port = _open_port()
        self._copy_stream = torch.cuda.Stream()

    def initialize(self, host: str, metadata_server: str, protocol: str, device_name: str) -> int:
        return 0

    def get_rpc_port(self) -> int:
        return self._port

    def register_memory(self, addr: int, size: int) -> int:
        return 0

    def unregister_memory(self, addr: int) -> int:
        return 0

    @classmethod
    def register_pool_tensor(cls, tensor: torch.Tensor) -> None:
        cls._pools[tensor.data_ptr()] = tensor

    @classmethod
    def _slice_for(cls, addr: int, length: int) -> torch.Tensor:
        for base, tensor in cls._pools.items():
            if base <= addr and addr + length <= base + tensor.numel():
                off = addr - base
                return tensor[off : off + length]
        raise RuntimeError(f"Unregistered CUDA address {addr:#x} (+{length})")

    def batch_transfer_sync_write(
        self, remote_session: str, src_addrs: list[int], dst_addrs: list[int], lengths: list[int]
    ) -> int:
        # Run D2D copy on an independent CUDA stream (simulating async RDMA write not serialized
        # with the receiver's compute stream!).
        with torch.cuda.stream(self._copy_stream):
            for src, dst, length in zip(src_addrs, dst_addrs, lengths, strict=True):
                self._slice_for(dst, length).copy_(self._slice_for(src, length), non_blocking=True)
        ev = torch.cuda.Event(enable_timing=False)
        ev.record(self._copy_stream)
        ev.synchronize()
        return 0


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@skip_without_native
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for real GPU L3 test")
def test_l3_cuda_copy_stream_handoff_and_deferred_rx_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real GPU test: copy-stream handoff (no current_stream.synchronize()) + deferred RX slab release."""
    _CudaInProcessTransferEngine._pools.clear()
    monkeypatch.setattr(mc_mod, "TransferEngine", _CudaInProcessTransferEngine)
    slot_bytes = 64 * 1024
    s_cfg = {
        "role": "sender",
        "host": "127.0.0.1",
        "zmq_port": _open_port(),
        "protocol": "tcp",
        "memory_pool_device": "cuda:0",
        "extra": {
            "rust_l3_control_plane": True,
            "rust_l3_num_slots": 2,
            "rust_l3_slot_bytes": slot_bytes,
        },
    }
    r_cfg = {
        "role": "receiver",
        "host": "127.0.0.1",
        "protocol": "tcp",
        "memory_pool_device": "cuda:0",
        "extra": {
            "rust_l3_control_plane": True,
            "rust_l3_num_slots": 1,  # 1-slot RX slab forces reuse & tests oldest-event sync!
            "rust_l3_slot_bytes": slot_bytes,
        },
    }
    sender = mc_mod.MooncakeTransferEngineConnector(s_cfg)
    receiver = mc_mod.MooncakeTransferEngineConnector(r_cfg)
    _CudaInProcessTransferEngine.register_pool_tensor(sender.pool)
    _CudaInProcessTransferEngine.register_pool_tensor(receiver.pool)

    try:
        # Warm up cuBLAS
        work_a = torch.randn((2048, 2048), device="cuda:0", dtype=torch.float32)
        work_b = torch.randn((2048, 2048), device="cuda:0", dtype=torch.float32)
        _ = work_a @ work_b
        torch.cuda.current_stream().synchronize()

        # 1) Producer put() uses dedicated _copy_stream handoff and NEVER calls current_stream().synchronize().
        s_compute = torch.cuda.Stream()
        sync_called_on_caller = False
        orig_stream_sync = torch.cuda.Stream.synchronize

        def _guarded_stream_sync(self_stream: torch.cuda.Stream) -> None:
            if self_stream == s_compute:
                nonlocal sync_called_on_caller
                sync_called_on_caller = True
                raise AssertionError("put()/get() must NEVER call current_stream().synchronize()!")
            orig_stream_sync(self_stream)

        def _forbid_device_sync(*_args: Any, **_kwargs: Any) -> None:
            nonlocal sync_called_on_caller
            sync_called_on_caller = True
            raise AssertionError("put()/get() must NEVER call torch.cuda.synchronize()!")

        monkeypatch.setattr(torch.cuda, "synchronize", _forbid_device_sync)

        with torch.cuda.stream(s_compute):
            for _ in range(8):
                _ = work_a @ work_b
            t1 = torch.full((slot_bytes,), 0x42, dtype=torch.uint8, device="cuda:0")
            t2 = torch.full((slot_bytes,), 0xEE, dtype=torch.uint8, device="cuda:0")

            monkeypatch.setattr(torch.cuda.Stream, "synchronize", _guarded_stream_sync)
            ok1, sz1, m1 = sender.put("0", "1", "gpu_k1", t1)
            ok2, sz2, m2 = sender.put("0", "1", "gpu_k2", t2)
            monkeypatch.setattr(torch.cuda.Stream, "synchronize", orig_stream_sync)

        assert ok1 and ok2 and sz1 == slot_bytes and sz2 == slot_bytes and m1 is not None and m2 is not None
        assert not sync_called_on_caller
        assert sender._copy_stream is not None and sender._copy_stream != s_compute

        # 2) Receiver get() pulls into 1-slot CUDA RX slab, runs GPUDirect flush (no current_stream.synchronize),
        #    and defers RX slab release until async clone() completes on s_consume!
        with torch.cuda.stream(s_compute):
            monkeypatch.setattr(torch.cuda.Stream, "synchronize", _guarded_stream_sync)
            got1 = receiver.get("0", "1", "gpu_k1", m1)
            monkeypatch.setattr(torch.cuda.Stream, "synchronize", orig_stream_sync)
        assert got1 is not None and not sync_called_on_caller
        buf1, rsz1 = got1
        assert rsz1 == slot_bytes

        s_consume = torch.cuda.Stream()
        with torch.cuda.stream(s_consume):
            for _ in range(24):
                _ = work_a @ work_b
            cloned1 = buf1.tensor.clone()
            buf1.release()

        # Slot MUST still be held pending while s_consume is busy!
        assert receiver._rx_slab.stats()["free"] == 0
        assert len(receiver._rx_pending_releases) == 1

        # Second get() into the SAME 1-slot CUDA RX slab hits MemoryError -> syncs oldest pending event first,
        # THEN overwrites slot 0 with 0xEE on the transfer engine's independent stream!
        got2 = receiver.get("0", "1", "gpu_k2", m2)
        assert got2 is not None
        buf2, rsz2 = got2
        assert rsz2 == slot_bytes

        s_consume.synchronize()
        # cloned1 MUST still be 100% 0x42 (proving slot 0 was NOT overwritten while clone() was in flight)!
        assert torch.all(cloned1 == 0x42).item()
        assert torch.all(buf2.tensor == 0xEE).item()

        # 3) Release buf2 while s_consume is busy, then close() -> close() must drain/sync pending releases!
        with torch.cuda.stream(s_consume):
            for _ in range(16):
                _ = work_a @ work_b
            cloned2 = buf2.tensor.clone()
            buf2.release()
        assert len(receiver._rx_pending_releases) == 1
        receiver.close()
        assert len(receiver._rx_pending_releases) == 0
        assert torch.all(cloned2 == 0xEE).item()
    finally:
        receiver.close()
        sender.close()
        _CudaInProcessTransferEngine._pools.clear()
