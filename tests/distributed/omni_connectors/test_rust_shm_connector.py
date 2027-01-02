# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit and multi-process safety tests for RustShmConnector."""

from __future__ import annotations

import array
import gc
import multiprocessing as mp
import os
import struct
import threading
import time
import uuid
from typing import Any

import msgspec
import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import (
    _TENSOR_EXT_CODE,
    RustShmConnector,
    _decode_structured,
    _decode_tensor_table,
    _encode_structured,
    _encode_tensor_table,
    _tensor_raw_view,
)
from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVCacheTransferData,
    OmniKVCacheConfig,
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec
from vllm_omni.distributed.omni_connectors.utils.initialization import (
    compute_rust_shm_name,
    create_connectors_from_config,
    load_omni_transfer_config,
    resolve_connector_spec,
    resolve_omni_kv_config_for_stage,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
from vllm_omni.engine.stage_init_utils import get_stage_connector_spec

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

try:
    import _vllm_omni_native  # noqa: F401

    _HAS_NATIVE = True
except ImportError:
    _HAS_NATIVE = False

skip_without_native = pytest.mark.skipif(not _HAS_NATIVE, reason="_vllm_omni_native extension not built")


def _unique_shm(tag: str) -> str:
    return f"/omni_test_{tag}_{uuid.uuid4().hex[:12]}"


def _fanout_reader_proc(shm_name: str, reader_id: int, desc_bytes: bytes, out_q: mp.Queue) -> None:
    reader = RustShmConnector({"role": "reader", "shm_name": shm_name, "reader_id": reader_id})
    try:
        res = reader.get_lease("0", "1", "k_fanout", {"descriptor": desc_bytes})
        assert res is not None
        obj, size, lease = res
        assert reader.get_lease("0", "1", "k_fanout", {"descriptor": desc_bytes}) is None
        checksum = float(obj["k"].sum(dtype=torch.float32).item() + obj["v"].sum(dtype=torch.float32).item())
        del obj
        lease.release()
        out_q.put((reader_id, size, checksum))
    finally:
        reader.close()


def _wait_get(reader: RustShmConnector, key: str, timeout: float) -> tuple[Any, int] | None:
    deadline = time.monotonic() + timeout
    while True:
        gen = reader.get_wakeup_generation()
        if gen is None:
            return None
        res = reader.get_with_deadline("0", "1", key, deadline=deadline)
        if res is not None:
            return res
        rem = deadline - time.monotonic()
        if rem <= 0 or not reader.wait_for_change(gen, timeout=rem):
            return reader.get_with_deadline("0", "1", key, deadline=deadline)


def _deadline_reader_proc(shm_name: str, key: str, out_q: mp.Queue) -> None:
    reader = RustShmConnector({"role": "reader", "shm_name": shm_name, "reader_id": 0})
    try:
        t0 = time.monotonic()
        res = _wait_get(reader, key, 2.0)
        elapsed = time.monotonic() - t0
        assert res is not None
        tensor, size = res
        out_q.put((size, float(tensor.sum(dtype=torch.float32).item()), elapsed))
    finally:
        reader.close()


def _dead_marker_reader_proc(shm_name: str, scope: str, conn: Any) -> None:
    reader = RustShmConnector({"role": "receiver", "shm_name": shm_name, "stage_id": 1, "wakeup_scope": scope})
    conn.send(reader._marker_path)
    conn.close()
    os._exit(0)


def _crashing_writer_proc(shm_name: str, scope: str, ready_conn: Any, kill_conn: Any) -> None:
    writer = RustShmConnector(
        {"role": "sender", "stage_id": 0, "wakeup_scope": scope, "shm_name": shm_name, "slot_payload_bytes": 16 * 1024}
    )
    ready_conn.send(writer._marker_path)
    ready_conn.close()
    kill_conn.recv()
    os._exit(0)


def test_pure_python_codec_and_init_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    encoded = _encode_tensor_table([(b"k", 9, (2, 3), 0, 24)])
    assert _decode_tensor_table(encoded, 24) == [("k", torch.float32, (2, 3), 0, 24)]
    for bad in (b"", encoded[:-1], encoded + b"\x00"):
        with pytest.raises(ValueError):
            _decode_tensor_table(bad, 24)
    with pytest.raises(ValueError):
        _decode_tensor_table(encoded, 16)
    with pytest.raises(ValueError):
        _encode_tensor_table([(b"x", 9, (1,) * 17, 0, 4)])
    with pytest.raises(ValueError, match="contiguous"):
        _tensor_raw_view(torch.zeros(4, 4).t())
    with pytest.raises(ValueError, match="Unsupported tensor dtype"):
        _tensor_raw_view(torch.zeros(2, dtype=torch.complex64))
    with pytest.raises(ValueError, match="role"):
        RustShmConnector({"role": "invalid"})
    with pytest.raises(ValueError, match="reader_id"):
        RustShmConnector({"role": "reader", "reader_id": -1})

    def _missing() -> None:
        raise ImportError("missing native")

    monkeypatch.setattr(
        "vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector._load_native_module", _missing
    )
    with pytest.raises(ImportError):
        RustShmConnector({"role": "writer"})
    gc.collect()


@skip_without_native
def test_payload_codecs_key_lookup_and_copy_on_read() -> None:
    shm = _unique_shm("codecs")
    writer = RustShmConnector({"role": "writer", "shm_name": shm, "num_slots": 4, "slot_payload_bytes": 64 * 1024})
    reader = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 0})
    reader_copy = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 1, "copy_on_read": True})
    try:
        payload = {
            "bf16": torch.randn(17, 31, dtype=torch.bfloat16),
            "i64": torch.arange(13, dtype=torch.int64),
            "flag": torch.tensor([True, False], dtype=torch.bool),
            "scalar": torch.tensor(3.5, dtype=torch.float32),
            "empty": torch.empty(0, 4, dtype=torch.float16),
        }
        ok, size, meta = writer.put("0", "1", "req_dt", payload, expected_readers=2)
        assert ok and meta is not None and size > 0
        got = reader.get("0", "1", "req_dt", meta)
        assert got is not None and got[1] == size
        for k, ref in payload.items():
            assert got[0][k].dtype == ref.dtype and got[0][k].shape == ref.shape and torch.equal(got[0][k], ref)
        got_copy = reader_copy.get("0", "1", "req_dt", None)
        assert got_copy is not None
        got_copy[0]["i64"].fill_(-1)
        assert torch.equal(got[0]["i64"], payload["i64"])
        del got
        gc.collect()
        assert writer.stats()["free_slots"] == 4

        single = torch.arange(8, dtype=torch.float32)
        writer.put("0", "1", "single_t", single)
        got_single = reader.get("0", "1", "single_t", None)
        assert got_single is not None and torch.equal(got_single[0], single)

        typed_mv = memoryview(array.array("f", [1.0, 2.0, 3.0]))
        ok, bsize, meta_b = writer.put("0", "1", "req_mv", typed_mv)
        assert ok and bsize == typed_mv.nbytes
        assert reader.get("0", "1", "req_mv", meta_b) == (typed_mv.tobytes(), typed_mv.nbytes)

        obj_in = {"tag": "fallback", "nums": [1, 2, 3]}
        _, _, meta_o = writer.put("0", "1", "req_obj", obj_in)
        assert reader.get("0", "1", "req_obj", meta_o) == (obj_in, len(writer._serde.serialize(obj_in)))

        c64 = torch.tensor([1 + 2j, 3 - 4j], dtype=torch.complex64)
        assert writer.put("0", "1", "req_c64_dict", {"z": c64})[0] is True
        got_c64_dict = reader.get("0", "1", "req_c64_dict")
        assert got_c64_dict is not None and torch.equal(got_c64_dict[0]["z"], c64)
        assert writer.put("0", "1", "req_c64_one", c64)[0] is True
        got_c64_one = reader.get("0", "1", "req_c64_one")
        assert got_c64_one is not None and torch.equal(got_c64_one[0], c64)
    finally:
        reader.close()
        reader_copy.close()
        writer.close()


@skip_without_native
def test_retained_slice_and_deterministic_close_unlink() -> None:
    shm = _unique_shm("retain")
    writer = RustShmConnector({"role": "writer", "shm_name": shm, "num_slots": 2, "slot_payload_bytes": 16 * 1024})
    reader = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 0})
    try:
        t0 = torch.full((256,), 7.0, dtype=torch.float32)
        t1 = torch.full((256,), 9.0, dtype=torch.float32)
        _, _, m0 = writer.put("0", "1", "k0", t0)
        _, _, m1 = writer.put("0", "1", "k1", t1)
        res0 = reader.get_lease("0", "1", "k0", m0)
        assert res0 is not None
        view0, _, lease0 = res0
        del res0
        sliced = view0[10:50]
        del view0
        lease0.release()
        reader.close()
        gc.collect()

        assert writer.stats()["free_slots"] == 0
        with pytest.raises(MemoryError):
            writer.put("0", "1", "k2", t0)
        assert torch.equal(sliced, torch.full((40,), 7.0, dtype=torch.float32))

        writer.close()
        assert not os.path.exists(f"/dev/shm{shm}")
        assert torch.equal(sliced, torch.full((40,), 7.0, dtype=torch.float32))
        del sliced
        gc.collect()
    finally:
        writer.close()


@skip_without_native
def test_cancel_bounds_and_deadline_exits_on_writer_close() -> None:
    shm = _unique_shm("cancel")
    writer = RustShmConnector({"role": "writer", "shm_name": shm, "num_slots": 4, "slot_payload_bytes": 1024})
    reader = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 0})
    try:
        with pytest.raises(ValueError):
            writer.put("0", "1", "oversize", torch.zeros(512, dtype=torch.float32))
        writer.put("0", "1", "reqA_0", b"a0")
        writer.put("0", "1", "reqA_1", b"a1")
        writer.put("0", "1", "reqA_other", b"ao")
        assert writer.cleanup_prefix("reqA_") == 2
        assert writer.stats()["free_slots"] == 3
        assert writer.cleanup("reqA_other") is True
        assert writer.stats()["free_slots"] == 4

        t_nb = time.monotonic()
        assert reader.get_with_deadline("0", "1", "missing", deadline=t_nb + 600.0) is None
        assert time.monotonic() - t_nb < 0.2
        writer.put("0", "1", "ready_now", b"ok")
        assert reader.get_with_deadline("0", "1", "ready_now", deadline=time.monotonic() - 1.0) is None
        assert reader.get_with_deadline("0", "1", "ready_now", deadline=time.monotonic() + 5.0) == (b"ok", 2)
        gen = reader.get_wakeup_generation()
        wait_err: list[BaseException] = []
        wait_res: list[bool] = []

        def _waiter() -> None:
            try:
                wait_res.append(reader.wait_for_change(gen, timeout=5.0))
            except BaseException as exc:
                wait_err.append(exc)

        t_wait = threading.Thread(target=_waiter)
        t_wait.start()
        time.sleep(0.05)
        t_close0 = time.monotonic()
        reader.close()
        t_wait.join(timeout=2.0)
        assert not t_wait.is_alive() and not wait_err and wait_res == [False] and time.monotonic() - t_close0 < 0.5

        reader2 = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 1})
        try:
            g_open = reader2.get_wakeup_generation()
            writer.close()
            t0 = time.monotonic()
            assert reader2.wait_for_change(g_open, timeout=5.0) is True
            assert _wait_get(reader2, "never", 5.0) is None
            assert time.monotonic() - t0 < 0.5
        finally:
            reader2.close()
    finally:
        reader.close()
        writer.close()


@skip_without_native
def test_multiprocess_fanout_and_futex_deadline() -> None:
    ctx = mp.get_context("spawn")
    shm = _unique_shm("mp")
    writer = RustShmConnector({"role": "writer", "shm_name": shm, "num_slots": 4, "slot_payload_bytes": 256 * 1024})
    try:
        payload = {
            "k": torch.arange(4096, dtype=torch.float32).reshape(64, 64),
            "v": torch.full((64, 64), 2.0, dtype=torch.float32),
        }
        expected_sum = float(payload["k"].sum().item() + payload["v"].sum().item())
        ok, size, meta = writer.put("0", "1", "k_fanout", payload, expected_readers=4)
        assert ok and meta is not None

        q = ctx.Queue()
        procs = [ctx.Process(target=_fanout_reader_proc, args=(shm, i, meta["descriptor"], q)) for i in range(4)]
        for p in procs:
            p.start()
        results = [q.get(timeout=30) for _ in range(4)]
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0
        assert len(results) == 4
        for _, r_size, r_sum in results:
            assert r_size == size and r_sum == pytest.approx(expected_sum)
        assert writer.stats()["free_slots"] == 4

        q2 = ctx.Queue()
        p_wait = ctx.Process(target=_deadline_reader_proc, args=(shm, "wake_me", q2))
        p_wait.start()
        try:
            time.sleep(0.2)
            writer.put("0", "1", "wake_me", torch.ones(128, dtype=torch.float32))
            r_size, r_sum, elapsed = q2.get(timeout=30)
        finally:
            p_wait.join(timeout=30)
        assert p_wait.exitcode == 0 and r_size == 512 and r_sum == 128.0 and elapsed < 2.0
    finally:
        writer.close()


def test_factory_and_stage_kv_resolution() -> None:
    assert "RustShmConnector" in OmniConnectorFactory.list_registered_connectors()
    scope = f"dep_{uuid.uuid4().hex[:12]}"
    cfg = load_omni_transfer_config(
        config_dict={
            "connectors": {"rshm": {"name": "RustShmConnector", "extra": {"num_slots": 4}}},
            "stages": [
                {"stage_id": 0, "output_connectors": {"to_stage_1": "rshm"}},
                {"stage_id": 1, "input_connectors": {"from_stage_0": "rshm"}},
            ],
        },
        deployment_scope=scope,
    )
    assert cfg is not None
    assert cfg.connectors[("0", "1")].extra["wakeup_scope"] == scope

    auto_cfg = load_omni_transfer_config(
        config_dict={"stages": [{"stage_id": 0}, {"stage_id": 1, "engine_input_source": [0]}]},
        deployment_scope=scope,
    )
    assert auto_cfg is not None and auto_cfg.connectors[("0", "1")].name == "SharedMemoryConnector"

    s0_spec = get_stage_connector_spec(cfg, 0, async_chunk=True)
    s1_spec = get_stage_connector_spec(cfg, 1, async_chunk=True)
    assert s0_spec["extra"]["from_stage"] == 0 and s0_spec["extra"]["to_stage"] == 1
    assert s1_spec["extra"]["from_stage"] == 0 and s1_spec["extra"]["to_stage"] == 1

    r0 = resolve_connector_spec(ConnectorSpec(**s0_spec), stage_id=0, role="sender", local_rank=0, replica_id=0)
    r1 = resolve_connector_spec(ConnectorSpec(**s1_spec), stage_id=1, role="receiver", local_rank=0, replica_id=0)
    assert r0.extra["role"] == "writer" and r1.extra["role"] == "reader"
    assert (
        r0.extra["shm_name"]
        == r1.extra["shm_name"]
        == compute_rust_shm_name(wakeup_scope=scope, from_stage=0, to_stage=1, channel="stage", replica_id=0, rank=0)
    )
    for empty_name in ("", None):
        r_empty = resolve_connector_spec(
            ConnectorSpec(name="RustShmConnector", extra={**s0_spec["extra"], "shm_name": empty_name}),
            stage_id=0,
            role="sender",
            local_rank=0,
            replica_id=0,
        )
        assert r_empty.extra["shm_name"] == r0.extra["shm_name"]

    kv0 = resolve_connector_spec(
        ConnectorSpec(**s0_spec), stage_id=0, role="sender", purpose="kv_transfer", local_rank=0, replica_id=0
    )
    kv1 = resolve_connector_spec(
        ConnectorSpec(**s0_spec), stage_id=0, role="sender", purpose="kv_transfer", local_rank=1, replica_id=0
    )
    kv_rep1 = resolve_connector_spec(
        ConnectorSpec(**s0_spec), stage_id=0, role="sender", purpose="kv_transfer", local_rank=0, replica_id=1
    )
    assert len({r0.extra["shm_name"], kv0.extra["shm_name"], kv1.extra["shm_name"], kv_rep1.extra["shm_name"]}) == 4

    with pytest.raises(ValueError, match="leader rank 0"):
        resolve_connector_spec(ConnectorSpec(**s0_spec), stage_id=0, role="sender", local_rank=1)
    with pytest.raises(ValueError, match="equal TP"):
        resolve_connector_spec(
            ConnectorSpec(name="RustShmConnector", extra={**s0_spec["extra"], "from_tp": 2, "to_tp": 1}),
            stage_id=0,
            role="sender",
            purpose="kv_transfer",
        )

    middle_cfg = load_omni_transfer_config(
        config_dict={
            "connectors": {"rshm": {"name": "RustShmConnector"}},
            "stages": [
                {"stage_id": 0, "output_connectors": {"to_stage_1": "rshm"}},
                {
                    "stage_id": 1,
                    "input_connectors": {"from_stage_0": "rshm"},
                    "output_connectors": {"to_stage_2": "rshm"},
                },
                {"stage_id": 2, "input_connectors": {"from_stage_1": "rshm"}},
            ],
        },
        deployment_scope=scope,
    )
    with pytest.raises(ValueError, match="middle stage"):
        get_stage_connector_spec(middle_cfg, 1, async_chunk=True)
    with pytest.raises(ValueError, match="middle stage"):
        resolve_omni_kv_config_for_stage(middle_cfg, 1)

    branch_cfg = load_omni_transfer_config(
        config_dict={
            "connectors": {"rshm": {"name": "RustShmConnector"}},
            "stages": [
                {"stage_id": 0, "output_connectors": {"to_stage_1": "rshm", "to_stage_2": "rshm"}},
                {"stage_id": 1, "input_connectors": {"from_stage_0": "rshm"}},
                {"stage_id": 2, "input_connectors": {"from_stage_0": "rshm"}},
            ],
        },
        deployment_scope=scope,
    )
    with pytest.raises(ValueError, match="branched"):
        get_stage_connector_spec(branch_cfg, 0, async_chunk=True)
    with pytest.raises(ValueError, match="branched"):
        resolve_omni_kv_config_for_stage(branch_cfg, 0)


@skip_without_native
def test_visibility_lazy_attach_duplicate_writer_and_epoch_loss() -> None:
    scope = f"vis_{uuid.uuid4().hex[:12]}"
    shm_stage = compute_rust_shm_name(wakeup_scope=scope, from_stage=0, to_stage=1, channel="stage", rank=0)
    shm_kv0 = compute_rust_shm_name(wakeup_scope=scope, from_stage=0, to_stage=1, channel="kv", rank=0)
    shm_kv1 = compute_rust_shm_name(wakeup_scope=scope, from_stage=0, to_stage=1, channel="kv", rank=1)

    reader = OmniConnectorFactory.create_connector(
        ConnectorSpec(
            name="RustShmConnector",
            extra={"role": "receiver", "stage_id": 1, "wakeup_scope": scope, "shm_name": shm_stage},
        )
    )
    writer: RustShmConnector | None = None
    kv_writer0: RustShmConnector | None = None
    kv_reader0: RustShmConnector | None = None
    kv_writer1: RustShmConnector | None = None
    try:
        assert reader.get_wakeup_generation() == -1
        assert reader.get("0", "1", "early") is None
        assert reader.wait_for_change(-1, timeout=0.02) is False

        conns = create_connectors_from_config(
            {("0", "1"): ConnectorSpec(name="RustShmConnector", extra={"wakeup_scope": scope, "num_slots": 4})},
            purpose="request_forwarding",
            caller_stage_id=0,
            is_sender=True,
        )
        writer = conns[("0", "1")]
        assert writer.shm_name == shm_stage

        with pytest.raises(RuntimeError):
            RustShmConnector({"role": "sender", "stage_id": 0, "wakeup_scope": scope, "shm_name": shm_stage})

        ok, _, _ = writer.put("0", "1", "hello", torch.arange(4, dtype=torch.float32))
        assert ok is True
        assert reader.wait_for_change(-1, timeout=1.0) is True
        got = reader.get("0", "1", "hello")
        assert got is not None and torch.equal(got[0], torch.arange(4, dtype=torch.float32))

        kv_writer0 = RustShmConnector({"role": "sender", "stage_id": 0, "wakeup_scope": scope, "shm_name": shm_kv0})
        assert kv_writer0.put("0", "1", "cross_ch", torch.ones(2)) == (False, 0, None)

        kv_reader0 = RustShmConnector({"role": "receiver", "stage_id": 1, "wakeup_scope": scope, "shm_name": shm_kv0})
        kv_writer1 = RustShmConnector({"role": "sender", "stage_id": 0, "wakeup_scope": scope, "shm_name": shm_kv1})
        assert kv_writer0.put("0", "1", "kv0_ok", torch.ones(2))[0] is True
        assert kv_writer1.put("0", "1", "cross_rk", torch.ones(2)) == (False, 0, None)

        writer.close()
        assert reader.is_closed() is True
        assert reader.get_wakeup_generation() is None
        assert reader.get("0", "1", "after_close") is None
        t_dead0 = time.monotonic()
        assert _wait_get(reader, "never", 2.0) is None
        assert time.monotonic() - t_dead0 < 0.2
        writer2 = RustShmConnector({"role": "sender", "stage_id": 0, "wakeup_scope": scope, "shm_name": shm_stage})
        try:
            assert reader.get("0", "1", "new_epoch") is None
            assert reader.health()["status"] == "epoch_lost"
        finally:
            writer2.close()
    finally:
        for c in (reader, writer, kv_writer0, kv_reader0, kv_writer1):
            if c is not None:
                c.close()

    dead_scope = f"dead_{uuid.uuid4().hex[:12]}"
    dead_shm = compute_rust_shm_name(wakeup_scope=dead_scope, from_stage=0, to_stage=1, channel="stage", rank=0)
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_dead_marker_reader_proc, args=(dead_shm, dead_scope, child_conn))
    proc.start()
    child_conn.close()
    assert parent_conn.poll(30)
    marker_path = parent_conn.recv()
    parent_conn.close()
    proc.join(timeout=30)
    assert proc.exitcode == 0 and os.path.exists(marker_path)
    w_dead = RustShmConnector({"role": "sender", "stage_id": 0, "wakeup_scope": dead_scope, "shm_name": dead_shm})
    try:
        assert w_dead.put("0", "1", "stale_peer", torch.ones(4)) == (False, 0, None)
    finally:
        w_dead.close()
        if os.path.exists(marker_path):
            os.unlink(marker_path)

    crash_scope = f"crash_{uuid.uuid4().hex[:12]}"
    crash_shm = compute_rust_shm_name(wakeup_scope=crash_scope, from_stage=0, to_stage=1, channel="kv", rank=0)
    r_parent, r_child = ctx.Pipe(duplex=False)
    k_child, k_parent = ctx.Pipe(duplex=False)
    w_proc = ctx.Process(target=_crashing_writer_proc, args=(crash_shm, crash_scope, r_child, k_child))
    w_proc.start()
    r_child.close()
    k_child.close()
    w_marker: str | None = None
    crash_mgr: OmniKVTransferManager | None = None
    try:
        assert r_parent.poll(30)
        w_marker = r_parent.recv()
        r_parent.close()
        crash_mgr = OmniKVTransferManager(
            OmniKVCacheConfig(
                connector_config={
                    "type": "RustShmConnector",
                    "wakeup_scope": crash_scope,
                    "slot_payload_bytes": 16 * 1024,
                },
                from_stage="0",
                to_stage="1",
                stage_id=1,
                need_recv_cache=True,
                recv_timeout=5.0,
            )
        )
        assert crash_mgr.connector is not None
        assert crash_mgr.connector.get_wakeup_generation() == 0
        k_parent.send(True)
        k_parent.close()
        w_proc.join(timeout=30)
        assert w_proc.exitcode == 0
        assert crash_mgr.connector.is_closed() is True
        assert crash_mgr.connector.get_wakeup_generation() is None
        calls = 0
        orig_gen = crash_mgr.connector.get_wakeup_generation

        def _counting_gen() -> int | None:
            nonlocal calls
            calls += 1
            return orig_gen()

        crash_mgr.connector.get_wakeup_generation = _counting_gen
        t_crash = time.monotonic()
        assert crash_mgr.receive_kv_cache_for_request("missing_after_crash") == (None, 0)
        assert time.monotonic() - t_crash < 0.5 and calls <= 5
    finally:
        if crash_mgr is not None:
            crash_mgr.close()
        if w_proc.is_alive():
            w_proc.kill()
            w_proc.join(timeout=5)
        for pth in (w_marker, f"/dev/shm{crash_shm}"):
            if pth and os.path.exists(pth):
                os.unlink(pth)


@skip_without_native
def test_nested_omni_payload_and_kv_fast_path_bypass_serde(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("forbidden legacy serialization path called")

    monkeypatch.setattr(OmniSerde, "serialize", _forbid)
    monkeypatch.setattr(KVCacheTransferData, "to_bytes", _forbid)
    monkeypatch.setattr(KVCacheTransferData, "to_gpu_tensor", _forbid)

    scope = f"fast_{uuid.uuid4().hex[:12]}"
    shm = compute_rust_shm_name(wakeup_scope=scope, from_stage=0, to_stage=1, channel="stage", rank=0)
    reader = RustShmConnector({"role": "receiver", "stage_id": 1, "wakeup_scope": scope, "shm_name": shm})
    writer = RustShmConnector(
        {"role": "sender", "stage_id": 0, "wakeup_scope": scope, "shm_name": shm, "slot_payload_bytes": 64 * 1024}
    )
    try:
        non_contig = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
        assert not non_contig.is_contiguous()
        omni_payload = {
            "embed": {
                "decode": torch.randn(8, 16, dtype=torch.bfloat16),
                "non_contig": non_contig,
                "decode_token_end": 8,
            },
            "codes": {"audio": torch.arange(24, dtype=torch.int64).reshape(4, 6)},
            "meta": {"finished": True, "override_keys": ["embed.decode"], "empty": None},
        }
        ok, size, _ = writer.put("0", "1", "omni_1", omni_payload)
        assert ok and size > 0
        got = reader.get("0", "1", "omni_1")
        assert got is not None
        out, got_size = got
        assert got_size == size
        assert torch.equal(out["embed"]["decode"], omni_payload["embed"]["decode"])
        assert torch.equal(out["embed"]["non_contig"], non_contig)
        assert torch.equal(out["codes"]["audio"], omni_payload["codes"]["audio"])
        assert out["embed"]["decode_token_end"] == 8 and out["meta"] == omni_payload["meta"]
    finally:
        reader.close()
        writer.close()

    kv_scope = f"kv_{uuid.uuid4().hex[:12]}"
    recv_mgr = OmniKVTransferManager(
        OmniKVCacheConfig(
            connector_config={"type": "RustShmConnector", "wakeup_scope": kv_scope, "slot_payload_bytes": 64 * 1024},
            from_stage="0",
            to_stage="1",
            stage_id=1,
            need_recv_cache=True,
            recv_timeout=2.0,
        )
    )
    send_mgr = OmniKVTransferManager(
        OmniKVCacheConfig(
            connector_config={"type": "RustShmConnector", "wakeup_scope": kv_scope, "slot_payload_bytes": 64 * 1024},
            from_stage="0",
            to_stage="1",
            stage_id=0,
            need_send_cache=True,
        )
    )
    try:
        assert recv_mgr._connector is not None and recv_mgr._connector is not False
        k0 = torch.randn(4, 2, 8, dtype=torch.bfloat16)
        v0 = torch.randn(4, 2, 8, dtype=torch.bfloat16)
        k2 = torch.randn(4, 2, 8, dtype=torch.bfloat16)
        v2 = torch.randn(4, 2, 8, dtype=torch.bfloat16)
        kv_in = KVCacheTransferData(
            request_id="req_kv_1",
            layer_blocks={"key_cache": [k0, None, k2, None], "value_cache": [v0, None, v2, None]},
            block_ids=[0, 1],
            metadata={"seq_len": 4, "num_layers": 4},
        )
        send_mgr._transfer_kv_cache(kv_in, "req_kv_1")
        kv_out, kv_bytes = recv_mgr.receive_kv_cache_for_request("req_kv_1")
        assert kv_out is not None and kv_bytes > 0
        assert kv_out["request_id"] == "req_kv_1" and kv_out["block_ids"] == [0, 1]
        assert kv_out["metadata"] == {"seq_len": 4, "num_layers": 4}
        assert kv_out["layer_blocks"]["key_cache"][1] is None and kv_out["layer_blocks"]["value_cache"][3] is None
        assert torch.equal(kv_out["layer_blocks"]["key_cache"][0], k0)
        assert torch.equal(kv_out["layer_blocks"]["value_cache"][2], v2)

        async_out: list[tuple[dict[str, Any] | None, int]] = []
        recv_thread = threading.Thread(
            target=lambda: async_out.append(recv_mgr.receive_kv_cache_for_request("req_kv_async"))
        )
        recv_thread.start()
        time.sleep(0.05)
        send_mgr._transfer_kv_cache(kv_in, "req_kv_async")
        recv_thread.join(timeout=5.0)
        assert not recv_thread.is_alive() and len(async_out) == 1
        assert async_out[0][0] is not None and async_out[0][1] > 0
        assert torch.equal(async_out[0][0]["layer_blocks"]["key_cache"][0], k0)
    finally:
        recv_mgr.close()
        send_mgr.close()

    with pytest.raises(ValueError, match="equal TP"):
        OmniKVTransferManager(
            OmniKVCacheConfig(
                connector_config={"type": "RustShmConnector", "wakeup_scope": kv_scope},
                from_stage="0",
                to_stage="1",
                stage_id=0,
                need_send_cache=True,
                from_tp=2,
                to_tp=1,
            )
        )


@skip_without_native
def test_structured_malformed_ext_and_cancel_retention() -> None:
    sample = {"a": torch.arange(4, dtype=torch.float32)}
    enc = _encode_structured(sample)
    assert enc is not None
    meta, _, pay_len = enc
    (skel_len,) = struct.unpack_from("<I", meta, 0)
    table = meta[4 + skel_len :]

    class _DummyLease:
        def __init__(self, buf: bytes) -> None:
            self._buf = buf

        def slice_exporter(self, offset: int, nbytes: int) -> memoryview:
            return memoryview(self._buf)[offset : offset + nbytes]

    dummy_lease = _DummyLease(bytes(pay_len))
    for bad_skel in (
        msgspec.msgpack.encode({"a": msgspec.msgpack.Ext(_TENSOR_EXT_CODE, struct.pack("<I", 99))}),
        msgspec.msgpack.encode({"a": msgspec.msgpack.Ext(_TENSOR_EXT_CODE, b"\x00\x00")}),
        msgspec.msgpack.encode({"a": msgspec.msgpack.Ext(0x55, struct.pack("<I", 0))}),
        msgspec.msgpack.encode(
            [
                msgspec.msgpack.Ext(_TENSOR_EXT_CODE, struct.pack("<I", 0)),
                msgspec.msgpack.Ext(_TENSOR_EXT_CODE, struct.pack("<I", 0)),
            ]
        ),
        msgspec.msgpack.encode({"empty": True}),
    ):
        bad_meta = struct.pack("<I", len(bad_skel)) + bad_skel + table
        with pytest.raises(ValueError):
            _decode_structured(bad_meta, dummy_lease, pay_len, copy_on_read=True)

    shm = _unique_shm("struct_retain")
    writer = RustShmConnector({"role": "writer", "shm_name": shm, "num_slots": 2, "slot_payload_bytes": 16 * 1024})
    reader = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 0})
    try:
        t0 = torch.full((128,), 3.0, dtype=torch.float32)
        t1 = torch.full((128,), 5.0, dtype=torch.float32)
        writer.put("0", "1", "s0", {"embed": {"decode": t0}, "meta": {"id": 0}})
        writer.put("0", "1", "s1", {"embed": {"decode": t1}, "meta": {"id": 1}})
        got0 = reader.get("0", "1", "s0")
        assert got0 is not None
        view0 = got0[0]["embed"]["decode"][8:24]
        del got0
        gc.collect()
        assert writer.cleanup("s0") is False
        with pytest.raises(MemoryError):
            writer.put("0", "1", "s2", {"embed": {"decode": t0}})
        assert writer.cleanup("s1") is True
        c_tensor = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64)
        ok_fb, _, _ = writer.put("0", "1", "s_complex", {"nested": {"c": c_tensor}})
        assert ok_fb is True
        got_fb = reader.get("0", "1", "s_complex")
        assert got_fb is not None and torch.equal(got_fb[0]["nested"]["c"], c_tensor)
        reader.close()
        writer.close()
        assert torch.equal(view0, torch.full((16,), 3.0, dtype=torch.float32))
        del view0
        gc.collect()
    finally:
        reader.close()
        writer.close()


@skip_without_native
def test_tp2_init_and_full_payload_recv_loop_nonblocking_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_runtime as rt
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )

    class _Runner(_OmniConnectorPayloadTransportMixin):
        def _get_local_tp_group(self) -> Any:
            return None

    scope = f"tp2_{uuid.uuid4().hex[:12]}"
    s_cfg = SimpleNamespace(
        stage_id=0,
        async_chunk=False,
        worker_type="ar",
        custom_process_next_stage_input_func="dummy.hook",
        stage_connector_config={
            "name": "RustShmConnector",
            "extra": {
                "role": "sender",
                "from_stage": 0,
                "to_stage": 1,
                "wakeup_scope": scope,
                "num_slots": 4,
                "slot_payload_bytes": 64 * 1024,
            },
        },
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    r_cfg = SimpleNamespace(
        stage_id=1,
        async_chunk=False,
        worker_type="ar",
        stage_connector_config={
            "name": "RustShmConnector",
            "extra": {
                "role": "receiver",
                "from_stage": 0,
                "to_stage": 1,
                "wakeup_scope": scope,
                "num_slots": 4,
                "slot_payload_bytes": 64 * 1024,
            },
        },
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    sender0, sender1, recv0, recv1 = _Runner(), _Runner(), _Runner(), _Runner()
    try:
        monkeypatch.setattr(rt, "get_local_tp_rank", lambda: 0)
        recv0.init_omni_connectors(r_cfg)
        sender0.init_omni_connectors(s_cfg)
        assert isinstance(recv0._omni_connector, RustShmConnector)
        assert isinstance(sender0._omni_connector, RustShmConnector)

        monkeypatch.setattr(rt, "get_local_tp_rank", lambda: 1)
        recv1.init_omni_connectors(r_cfg)
        sender1.init_omni_connectors(s_cfg)
        assert recv1._omni_connector is None and recv1._recv_thread is None
        assert sender1._omni_connector is None and sender1._save_thread is None
        sender1._local_rank = 1
        assert sender1.send_full_payload_outputs(None, {"r1": {"x": 1}}) == ["r1"]
        assert sender1.send_chunk(SimpleNamespace(request_id="r1"), {}) is True
        assert sender1.send_chunks([(SimpleNamespace(request_id="r1"), {})]) == 1

        bad_cfg = SimpleNamespace(
            stage_id=0,
            stage_connector_config={"name": "RustShmConnector", "extra": {"role": "sender"}},
        )
        with pytest.raises(ValueError, match="from_stage"):
            _Runner._create_connector(bad_cfg)

        req_a = SimpleNamespace(request_id="req_A", external_req_id="req_A", payload_sender_info=None)
        req_b = SimpleNamespace(request_id="req_B", external_req_id="req_B", payload_sender_info=None)
        recv0.register_chunk_recv(req_a)
        recv0.register_chunk_recv(req_b)
        time.sleep(0.05)
        payload_b = {"embed": {"decode": torch.full((4, 8), 3.0, dtype=torch.float32)}}
        assert sender0._omni_connector.put("0", "1", "req_B_0_0", payload_b)[0] is True
        deadline = time.monotonic() + 1.5
        got = None
        while time.monotonic() < deadline and got is None:
            got = recv0.recv_full_payload_inputs(scheduler_output=None)
            if got is None:
                time.sleep(0.01)
        assert got is not None and "req_B" in got and "req_A" not in got
        assert torch.equal(got["req_B"]["embed"]["decode"], payload_b["embed"]["decode"])

        t_stop = time.monotonic()
        recv0.shutdown_omni_connectors()
        assert time.monotonic() - t_stop < 1.0
        assert recv0._recv_thread is not None and not recv0._recv_thread.is_alive()
    finally:
        for r in (recv0, recv1, sender0, sender1):
            if getattr(r, "_omni_connector_initialized", False):
                r.shutdown_omni_connectors()


@skip_without_native
def test_diffusion_model_runner_eager_rust_shm_init(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from vllm.config import VllmConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    scope = f"diff_eager_{uuid.uuid4().hex[:12]}"
    base_cfg = {
        "type": "RustShmConnector",
        "wakeup_scope": scope,
        "num_slots": 4,
        "slot_payload_bytes": 64 * 1024,
    }

    def _make_runner(stage_id: int, *, send: bool) -> DiffusionModelRunner:
        return DiffusionModelRunner(
            Mock(spec=VllmConfig),
            OmniDiffusionConfig(
                stage_id=stage_id,
                omni_kv_config={
                    "stage_id": stage_id,
                    "omni_from_stage": "0",
                    "omni_to_stage": "1",
                    "connector_config": {
                        **base_cfg,
                        "role": "sender" if send else "receiver",
                        "from_stage": 0,
                        "to_stage": 1,
                    },
                },
            ),
            torch.device("cpu"),
        )

    sender_runner = _make_runner(0, send=True)
    recv_runner = _make_runner(1, send=False)
    kv_tp = "vllm_omni.distributed.omni_connectors.kv_transfer_manager.get_local_tp_rank"
    rt_tp = "vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime.get_local_tp_rank"
    monkeypatch.setattr(kv_tp, lambda: 1)
    monkeypatch.setattr(rt_tp, lambda: 1)
    non_leader_runner = _make_runner(1, send=False)
    try:
        assert sender_runner.kv_transfer_manager is not None
        assert recv_runner.kv_transfer_manager is not None
        assert non_leader_runner.kv_transfer_manager is not None
        assert isinstance(sender_runner.kv_transfer_manager._connector, RustShmConnector)
        assert isinstance(recv_runner.kv_transfer_manager._connector, RustShmConnector)
        assert non_leader_runner.kv_transfer_manager._connector is None
        t = torch.arange(8, dtype=torch.float32)
        ok, _, meta = sender_runner.kv_transfer_manager._connector.put("0", "1", "req1", {"x": t})
        assert ok is True
        got = recv_runner.kv_transfer_manager._connector.get("0", "1", "req1", meta)
        assert got is not None and torch.equal(got[0]["x"], t)
        del got
        gc.collect()
    finally:
        for runner in (non_leader_runner, recv_runner, sender_runner):
            if runner.kv_transfer_manager is not None:
                runner.kv_transfer_manager.close()

    monkeypatch.setattr(kv_tp, lambda: 0)
    monkeypatch.setattr(rt_tp, lambda: 0)
    monkeypatch.setattr(OmniConnectorFactory, "create_connector", Mock(side_effect=OSError("boom")))
    with pytest.raises(RuntimeError, match="Failed to initialize RustShmConnector for diffusion stage 1"):
        _make_runner(1, send=False)


@skip_without_native
def test_gpu_ipc_cpu_fallback_control_plane_and_poison(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    mod = "vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector._load_cuda_ipc_module"
    monkeypatch.setattr(mod, lambda: types.SimpleNamespace(is_cuda_ipc_available=lambda: False))
    shm = _unique_shm("ipc_cpu_fb")
    wcfg = {"role": "writer", "shm_name": shm, "num_slots": 2, "slot_payload_bytes": 16384, "gpu_ipc": True}
    w, r = RustShmConnector(wcfg), RustShmConnector({"role": "reader", "shm_name": shm, "gpu_ipc": True})
    try:
        assert not w.supports_gpu_ipc and not r.supports_gpu_ipc and not w._pool.has_ipc()
        t = torch.arange(32, dtype=torch.float32)
        ok, _, meta = w.put("0", "1", "fb_k", {"x": t})
        assert ok and meta is not None and (got := r.get("0", "1", "fb_k", meta)) is not None
        assert torch.equal(got[0]["x"], t)
        del got
        gc.collect()
    finally:
        r.close()
        w.close()

    ipc_shm = _unique_shm("ipc_ctrl")
    wp, rp = _vllm_omni_native.RustShmPool.create(ipc_shm, 2, 4096, 4096, True, True), None
    try:
        rp = _vllm_omni_native.RustShmPool.attach(ipc_shm, True)
        wp.publish_ipc_writer(os.getpid(), 0, b"\x01" * 16, 8192, 4096, b"\x02" * 64, b"\x03" * 128)
        assert wp.reserve_ipc_slot() == (0, 0)
        wp.abort_ipc_slot(0)
        assert wp.reserve_ipc_slot()[0] == 1
        lease = rp.claim_by_descriptor(wp.commit_ipc_slot(1, b"ipc_raw", b"m", 5, 0, 1, 128), 0)
        assert lease is not None and lease.is_ipc is True and lease.payload_len == 128
        pytest.raises(ValueError, lease.slice_exporter, 0, 1)
        lease.complete_ipc()
        lease.release()
        for exp in ((0, 0), (1, 1)):
            assert wp.reserve_ipc_slot() == exp
            wp.abort_ipc_slot(exp[0])
        rp.publish_ipc_reader(0, os.getpid(), 0, b"\x04" * 16, b"\x05" * 128)
        assert wp.ipc_reader_info(0)["state"] == 1
        assert wp.is_ipc_stopping() is False and rp.is_ipc_stopping() is False
        wp.mark_ipc_stopping()
        assert wp.is_ipc_stopping() is True and rp.is_ipc_stopping() is True
        assert rp.is_closed() is True and wp.is_closed() is False
        with pytest.raises(RuntimeError, match="closed"):
            wp.reserve_ipc_slot()
        rp.mark_ipc_reader_closed(0)
        assert wp.ipc_reader_info(0)["state"] == 4
        wp.poison_ipc()
        assert rp.is_ipc_poisoned() is True
        with pytest.raises(RuntimeError, match="closed|poisoned"):
            wp.reserve_ipc_slot()
    finally:
        rp is not None and rp.close()
        wp.close()
    assert w.prealloc_non_torch_gpu_bytes() == 0 and r.prealloc_non_torch_gpu_bytes() == 0
    scfg = {"role": "writer", "shm_name": _unique_shm("s"), "gpu_ipc": True, "gpu_ipc_strict": True}
    with pytest.raises(RuntimeError, match="gpu_ipc_strict"):
        RustShmConnector(scfg)


def test_diffusion_output_defers_to_cpu_only_when_gpu_ipc_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace as Ns

    from vllm_omni.diffusion.data import DiffusionOutput, defer_diffusion_output_to_cpu
    from vllm_omni.diffusion.worker.stage_payload import DiffusionStagePayloadMixin

    cpu_calls, orig = [], torch.Tensor.cpu
    monkeypatch.setattr(torch.Tensor, "cpu", lambda s, *a, **k: (cpu_calls.append(s.data_ptr()), orig(s, *a, **k))[1])

    def _run(gpu_ipc: bool, ok: bool, custom: dict[str, Any], send: bool = True) -> tuple[DiffusionOutput, list[Any]]:
        sent: list[Any] = []
        put = lambda _f, _t, k, d: (sent.append(d), (ok, 16, {"k": k}) if ok else (False, 0, None))[1]  # noqa: E731
        s = DiffusionStagePayloadMixin()
        s.od_config = Ns(stage_id=0, stage_output_payload_keys=("prompt_embeds",))  # type: ignore[misc]
        s._kv_transfer_manager = Ns(send_stages=("0", "1"), connector=Ns(supports_gpu_ipc=gpu_ipc, put=put))
        s._synchronous_payload_transport, s._local_rank = True, 0
        s.is_data_transfer_rank = lambda: True  # type: ignore[method-assign]
        s._broadcast_tp_payload_packet = lambda pkt, **kw: pkt  # type: ignore[method-assign]
        assert s._stage_payload_keeps_device_tensors() is gpu_ipc
        with defer_diffusion_output_to_cpu(s._stage_payload_keeps_device_tensors()):
            out = DiffusionOutput(output=None, custom_output=custom, to_cpu=True)
        if send:
            assert (not cpu_calls and out._deferred_to_cpu) if gpu_ipc else not out._deferred_to_cpu
            s._maybe_send_stage_payload([Ns(request_id="r1", external_req_id="r1")], [out])  # type: ignore[list-item]
        return out, sent

    t0, t1, t2, t3 = torch.ones(4), torch.ones(4), torch.zeros(2), torch.ones(4)
    assert not _run(False, True, {"prompt_embeds": t0}, send=False)[0]._deferred_to_cpu and t0.data_ptr() in cpu_calls
    cpu_calls.clear()
    out_on, sent_on = _run(True, True, {"prompt_embeds": t1, "keep": t2})
    assert not out_on._deferred_to_cpu and sent_on[0]["prompt_embeds"] is t1
    assert t1.data_ptr() not in cpu_calls and t2.data_ptr() in cpu_calls
    cpu_calls.clear()
    assert not _run(True, False, {"prompt_embeds": t3})[0]._deferred_to_cpu and t3.data_ptr() in cpu_calls


@skip_without_native
def test_ipc_dekker_begin_attach_vs_stopping() -> None:
    shm = _unique_shm("dekker_attach")
    w = _vllm_omni_native.RustShmPool.create(shm, 2, 1024, 1024, False, True)
    r = _vllm_omni_native.RustShmPool.attach(shm, False)
    try:
        r.begin_ipc_reader_attach(0, os.getpid())
        assert r.ipc_reader_info(0)["state"] == 2
        assert r.ipc_reader_info(0)["reader_pid"] == os.getpid()
        r.mark_ipc_reader_closed(0)
        assert r.ipc_reader_info(0)["state"] == 4

        w.mark_ipc_stopping()
        with pytest.raises(RuntimeError):
            r.begin_ipc_reader_attach(1, os.getpid())
        assert w.ipc_reader_info(1)["state"] == 4
    finally:
        r.close()
        w.close()
