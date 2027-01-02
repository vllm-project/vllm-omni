# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit and multi-process safety tests for RustShmConnector."""

from __future__ import annotations

import array
import gc
import multiprocessing as mp
import os
import threading
import time
import uuid
from typing import Any

import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import (
    RustShmConnector,
    _decode_tensor_table,
    _encode_tensor_table,
    _tensor_raw_view,
)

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
