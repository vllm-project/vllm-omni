# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Multi-process 2-GPU CUDA IPC transport, async stream-race, and fault tests."""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace as Ns
from typing import Any

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import RustShmConnector
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVCacheTransferData,
    OmniKVCacheConfig,
    OmniKVTransferManager,
)
from vllm_omni.platforms import current_omni_platform as plat
from vllm_omni.platforms.cuda.ipc import get_device_uuid
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=2)]
try:
    import _vllm_omni_native  # noqa: F401
except ImportError:
    pytestmark.append(pytest.mark.skip(reason="_vllm_omni_native extension not built"))

_shm = lambda tag: f"/omni_gipc_{tag}_{uuid.uuid4().hex[:12]}"  # noqa: E731
_fsum = lambda t: float(t.sum(dtype=torch.float32).item())  # noqa: E731
_sq = lambda q, tag="ready", n=1: all(q.get(timeout=20) == tag for _ in range(n))  # noqa: E731
_chk_ipc = lambda wh, rh, n: (wh["gpu_ipc_puts"], wh["l2_fallback_puts"], rh["gpu_ipc_gets"]) == (n, 0, n)  # noqa: E731


def _cfg(role: str, shm: str, dev: int | None, **kw: Any) -> dict[str, Any]:
    w = dict(num_slots=4, slot_payload_bytes=256 << 10, gpu_slot_bytes=16 << 20, gpu_ipc_strict=True)
    b: dict[str, Any] = {"role": role, "shm_name": shm, "gpu_ipc": True, "gpu_ipc_handshake_timeout_s": 5.0}
    b.update(w if role == "writer" else {"reader_id": 0})
    return {**b, **({"gpu_device": dev} if dev is not None else {}), **{k: v for k, v in kw.items() if v is not None}}


@contextmanager
def _ban_cpu() -> Any:
    o0, o1, o2 = torch.Tensor.cpu, torch.Tensor.numpy, torch.Tensor.to

    def _to(s: torch.Tensor, *a: Any, **k: Any) -> Any:
        t = a[0] if a else k.get("device")
        bad = (isinstance(t, str) and t.startswith("cpu")) or getattr(t, "type", "") == "cpu"
        assert s.device.type == "cpu" or not bad
        return o2(s, *a, **k)

    def _g(fn: Any, s: torch.Tensor, *a: Any, **k: Any) -> Any:
        assert s.device.type == "cpu"
        return fn(s, *a, **k)

    torch.Tensor.cpu = lambda s, *a, **k: _g(o0, s, *a, **k)  # type: ignore[method-assign]
    torch.Tensor.numpy = lambda s, *a, **k: _g(o1, s, *a, **k)  # type: ignore[method-assign]
    torch.Tensor.to = _to  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.Tensor.cpu, torch.Tensor.numpy, torch.Tensor.to = o0, o1, o2  # type: ignore[method-assign]


def _wait_get(conn: RustShmConnector, key: str, timeout: float = 10.0) -> Any:
    dl = time.monotonic() + timeout
    while (gen := conn.get_wakeup_generation()) is not None:
        if (res := conn.get_with_deadline("0", "1", key, deadline=dl)) is not None:
            return res
        if (rem := dl - time.monotonic()) <= 0 or not conn.wait_for_change(gen, timeout=rem):
            return conn.get_with_deadline("0", "1", key, deadline=dl)
    return None


def _delay(dev: torch.device, mats: tuple[torch.Tensor, torch.Tensor] | None = None, iters: int = 14) -> Any:
    if mats is None:
        a = torch.full((4096, 4096), 1.0 / 4096.0, dtype=torch.float64, device=dev)
        b = a.clone()
        torch.mm(a, b)
        plat.synchronize()
        return a, b
    a, b = mats
    for _ in range(iters):
        a = torch.mm(a, b)
    return a


def _kv_chk(kc: list[Any], vc: list[Any], dev: torch.device | None = None) -> list[tuple[int, float, float]]:
    for i, (k, v) in enumerate(zip(kc, vc, strict=True)):
        assert (k is None and v is None) if i % 8 == 7 else (dev is None or (k.device == dev and v.device == dev))
    return [(i, _fsum(k), _fsum(v)) for i, (k, v) in enumerate(zip(kc, vc, strict=True)) if i % 8 != 7]


def _kv_worker(is_w: bool, scope: str, dev: torch.device, w2r: mp.Queue, r2w: mp.Queue, out: mp.Queue) -> None:
    c: dict[str, Any] = dict(
        type="RustShmConnector", wakeup_scope=scope, gpu_ipc=True, gpu_device=dev.index, gpu_ipc_handshake_timeout_s=5.0
    )
    if is_w:
        assert _sq(r2w, "recv_started")
        c.update(num_slots=2, slot_payload_bytes=256 << 10, gpu_slot_bytes=32 << 20, gpu_ipc_strict=True)
    kw = dict(from_stage="0", to_stage="1", stage_id=0 if is_w else 1, need_send_cache=is_w, need_recv_cache=not is_w)
    cfg = OmniKVCacheConfig(c, enable_kv_async_prefetch=not is_w, recv_timeout=15.0, **kw)
    mgr = OmniKVTransferManager(cfg, async_prefetch=not is_w)
    try:
        if is_w:
            dt = torch.bfloat16
            kc = [None if i % 8 == 7 else torch.full((16, 4, 64), i + 1.0, dtype=dt, device=dev) for i in range(32)]
            vc = [None if i % 8 == 7 else torch.full((16, 4, 64), i + 0.5, dtype=dt, device=dev) for i in range(32)]
            exp, lb, _ = _kv_chk(kc, vc), {"key_cache": kc, "value_cache": vc}, mgr.connector
            w2r.put("sender_ready")
            with _ban_cpu():
                for rid in ("kv_s", "kv_p"):
                    mgr._transfer_kv_cache(KVCacheTransferData(rid, lb, [0, 1], {"num_layers": 32}), rid)
            out.put(("w", exp, mgr.connector.health()))
            assert _sq(r2w, "done")
            return
        _ = mgr.connector
        r2w.put("recv_started")
        assert _sq(w2r, "sender_ready")
        mgr.receive_multi_kv_cache = lambda *a, **k: (_ for _ in ()).throw(AssertionError("sync"))  # type: ignore[misc]
        with _ban_cpu():
            data, size = mgr.receive_kv_cache_for_request("kv_s", target_device=dev)
            assert data is not None and size > 0
            mgr.start_prefetch({"request_id": "kv_p", "kv_sender_info": {"host": "127.0.0.1", "zmq_port": 1}}, dev)
            req = Ns(request_id="kv_p", sampling_params=None)
            assert "kv_p" in mgr._prefetch_futures and mgr.consume_and_distribute_kv_cache(req, target_device=dev)
        lb1, pkv = data["layer_blocks"], req.past_key_values
        g1, g2 = _kv_chk(lb1["key_cache"], lb1["value_cache"], dev), _kv_chk(pkv.key_cache, pkv.value_cache, dev)
        out.put(("r", g1, g2, mgr.connector.health()))
        r2w.put("done")
    finally:
        mgr.close()


def _plane_worker(is_w: bool, shm: str, dev: torch.device, w2r: mp.Queue, r2w: mp.Queue, out: mp.Queue) -> None:
    class _Plane(OmniRunnerDataPlane):
        _get_local_tp_group = lambda self: None  # noqa: E731

    ex = _cfg("writer" if is_w else "reader", shm, dev.index, num_slots=4, from_stage=0, to_stage=1)
    ex.update(role="sender" if is_w else "receiver", require_peer_visible=False)
    sc = {"name": "RustShmConnector", "extra": ex}
    mc = Ns(stage_id=0 if is_w else 1, async_chunk=True, worker_type="ar", stage_connector_config=sc)
    mc.custom_process_next_stage_input_func = "dummy.hook" if is_w else None
    assert is_w or _sq(w2r)
    plane = _Plane(Ns(scheduler_config=None, speculative_config=None), mc)
    try:
        if is_w:
            w2r.put("ready")
            assert _sq(r2w)
            stream, mats, comps = plat.Stream(), _delay(dev), []
            with _ban_cpu(), plat.stream(stream):
                for rid, val, fin in (("r1", 3.0, False), ("r1", 5.0, True), ("r2", 7.0, True)):
                    _delay(dev, mats, 10)
                    dec = torch.full((64, 16), val, device=dev)
                    pl = {"embed": {"decode": dec}, "meta": {"finished": torch.tensor(fin)}}
                    rq = Ns(request_id=rid, external_req_id=rid)
                    ok, c = plane._enqueue_chunk_payload(rq, pl, wait_for_delivery=True)
                    assert ok and c is not None
                    comps.append(c)
            [c.wait() for c in comps]
            out.put(("w", plane._omni_connector.health()))
            assert _sq(r2w, "done")
            return
        r2w.put("ready")
        [plane.register_chunk_recv(Ns(request_id=r, external_req_id=r, payload_sender_info=None)) for r in ("r1", "r2")]
        dl = time.monotonic() + 20.0
        while time.monotonic() < dl:
            with plane._lock:
                if {"r1", "r2"} <= plane._chunk_stream_completed:
                    break
            time.sleep(0.01)
        assert {"r1", "r2"} <= plane._chunk_stream_completed
        with plat.stream(plat.Stream()):
            pk = plane.get_local_stage_payload("r1")
            assert pk and "r1" in plane._recv_gpu_ready_events and tuple(pk["embed"]["decode"].shape) == (128, 16)
            p1, p2 = plane.pop_local_stage_payload("r1"), plane.pop_local_stage_payload("r2")
            assert p1 and p2 and not ({"r1", "r2"} & set(plane._recv_gpu_ready_events))
            d1, d2, f2 = p1["embed"]["decode"], p2["embed"]["decode"], p2["meta"]["finished"]
            assert d1.device == dev and d2.device == dev and f2.device.type == "cpu"
            res = (tuple(d1.shape), _fsum(d1), tuple(d2.shape), _fsum(d2), bool(f2.item()))
            out.put(("r", *res, plane._omni_connector.health()))
        r2w.put("done")
    finally:
        t0 = time.monotonic()
        plane.close()
        assert time.monotonic() - t0 < 1.0


def _ipc_worker(
    role: str, mode: str, arg: str, dev_idx: int, rid: int, w2r: mp.Queue, r2w: mp.Queue, out: mp.Queue
) -> None:
    assert mode != "iso" or torch.accelerator.device_count() == 1
    plat.set_device(dev_idx)
    dev, is_w = torch.device("cuda", dev_idx), role == "writer"
    if mode in ("kv", "plane"):
        return (_kv_worker if mode == "kv" else _plane_worker)(is_w, arg, dev, w2r, r2w, out)
    slots, n_r, extra = {"done": 1, "iso": 2, "ready": 2}.get(mode, 8), 2 if mode == "done" else 1, None
    assert (not is_w or _sq(r2w, "reader_up")) if mode == "iso" else (is_w or _sq(w2r))
    conn = RustShmConnector(_cfg(role, arg, None if mode == "iso" else dev_idx, num_slots=slots, reader_id=rid))
    if mode == "iso" and not is_w:
        r2w.put("reader_up")
    elif mode != "iso":
        if mode == "correct":
            extra = RustShmConnector(_cfg(role, arg + "_2", dev_idx, num_slots=2, gpu_slot_bytes=1 << 20))
            assert is_w or _fsum(torch.ones(16, device=dev) + 1.0) == 32.0
        if is_w:
            [w2r.put("ready") for _ in range(n_r)]
            assert _sq(r2w, "ready", n_r)
        elif mode != "done":
            r2w.put("ready")
    try:
        if mode == "iso" and is_w:
            m = {"finished": torch.tensor(True), "tags": torch.tensor([1, 2, 3]), "e": torch.empty((0, 4))}
            pl = {"embed": {"decode": torch.full((64, 32), 2.5, dtype=torch.bfloat16, device=dev)}, "meta": m}
            with _ban_cpu():
                assert conn.put("0", "1", "mix_0", pl)[0]
            w2r.put("sent")
            out.put(("w", get_device_uuid(0), conn.health()))
        elif mode == "iso":
            assert _sq(w2r, "sent")
            with _ban_cpu():
                o = _wait_get(conn, "mix_0")[0]
            m = o["meta"]
            assert o["embed"]["decode"].device == dev and m["finished"].device.type == "cpu"
            assert bool(m["finished"].item()) and m["tags"].tolist() == [1, 2, 3]
            assert m["e"].device.type == "cpu" and m["e"].shape == (0, 4)
            out.put(("r", get_device_uuid(0), _fsum(o["embed"]["decode"]), conn.health()))
        elif mode == "correct" and is_w:
            bf = torch.linspace(-2.0, 2.0, 4096, dtype=torch.bfloat16, device=dev).reshape(64, 64)
            nc = torch.arange(64, dtype=torch.float32, device=dev).reshape(8, 8).t()
            fl = {"bf16": bf, "nc": nc, "empty": torch.empty((0, 8), dtype=torch.float16, device=dev)}
            dec, ba = torch.full((128, 32), 3.25, device=dev), torch.arange(128, device=dev)
            m = {"finished": torch.tensor(True), "f": torch.tensor([True, False], device=dev)}
            ns = {"embed": {"decode": dec, "end": 128}, "meta": m}
            with _ban_cpu():
                for k, v in (("k1", fl), ("k2", ns), ("k3", ba), ("k4", {"meta": {"finished": True}})):
                    assert conn.put("0", "1", k, v)[0]
            out.put(("w", (_fsum(bf), _fsum(nc), _fsum(dec), int(ba.sum().item())), conn.health()))
        elif mode == "correct":
            with _ban_cpu():
                gs = [_wait_get(conn, k) for k in ("k1", "k2", "k3", "k4")]
            assert all(gs) and gs[3][0] == {"meta": {"finished": True}}
            fl, ns, ba = gs[0][0], gs[1][0], gs[2][0]
            assert fl["bf16"].device == fl["nc"].device == ba.device == fl["empty"].device == dev
            assert fl["empty"].shape == (0, 8) and ns["meta"]["finished"].device.type == "cpu"
            assert bool(ns["meta"]["finished"].item())
            s = (_fsum(fl["bf16"]), _fsum(fl["nc"]), _fsum(ns["embed"]["decode"]), int(ba.sum().item()))
            out.put(("r", (*s, ns["meta"]["f"].tolist()), conn.health(), conn.supports_gpu_ipc))
        elif mode == "ready" and is_w:
            stream, mats, wu = plat.Stream(), _delay(dev), torch.full((2 << 20,), 7.0, device=dev)
            assert conn.put("0", "1", "wu", {"x": wu})[0] and _sq(r2w, "wu_done")
            buf = torch.zeros(2 << 20, device=dev)
            plat.synchronize()
            with plat.stream(stream):
                _delay(dev, mats, 14)
                buf.fill_(42.5)
                assert conn.put("0", "1", "ready_race", {"x": buf})[0]
                del buf
                [torch.full((2 << 20,), -999.0, device=dev) for _ in range(2)]
            out.put(("w", conn.health()["gpu_ipc_puts"]))
        elif mode == "ready":
            assert _wait_get(conn, "wu") is not None
            r2w.put("wu_done")
            x = _wait_get(conn, "ready_race")[0]["x"]
            st = (bool((x == 42.5).all().item()), float(x.min().item()), float(x.max().item()))
            out.put(("r", *st, conn.health()["gpu_ipc_gets"]))
        elif mode == "done" and is_w:
            pa, pb = torch.full((4 << 20,), 11.0, device=dev), torch.full((4 << 20,), 99.0, device=dev)
            plat.synchronize()
            assert conn.put("0", "1", "pat_a", {"v": pa}, expected_readers=2)[0]
            [w2r.put("a_sent") for _ in range(2)]
            assert _sq(r2w, "rel", 2) and conn.put("0", "1", "pat_b", {"v": pb}, expected_readers=2)[0]
            out.put(("w", conn.health()["gpu_ipc_puts"]))
        elif mode == "done":
            mats = _delay(dev) if rid == 1 else None
            r2w.put("ready")
            assert _sq(w2r, "a_sent")
            if rid == 1 and mats is not None:
                with plat.stream(conn._ipc_reader.consumer_stream):
                    _delay(dev, mats, 14)
            assert (ra := _wait_get(conn, "pat_a")) is not None
            r2w.put("rel")
            assert (rb := _wait_get(conn, "pat_b")) is not None
            va, vb = ra[0]["v"], rb[0]["v"]
            ok = (bool((va == 11.0).all().item()), bool((vb == 99.0).all().item()))
            out.put((f"r{rid}", *ok, float(va.min().item()), float(va.max().item()), conn.health()["gpu_ipc_gets"]))
        assert _sq(r2w, "done", n_r) if is_w else (r2w.put("done") or True)
    finally:
        extra is not None and extra.close()
        conn.close()


def _run_mode(mode: str, arg: str, n_r: int = 1, w_vis: str | None = None, r_vis: str | None = None) -> dict[str, Any]:
    ctx, r_dev = mp.get_context("spawn"), 0 if r_vis is not None else 1
    w2r, r2w, out = ctx.Queue(), ctx.Queue(), ctx.Queue()

    def _spawn(vis: str | None, args: tuple[Any, ...]) -> mp.Process:
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        vis is not None and os.environ.__setitem__("CUDA_VISIBLE_DEVICES", vis)
        try:
            (p := ctx.Process(target=_ipc_worker, args=args)).start()
            return p
        finally:
            if vis is not None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None) if prev is None else os.environ.update(
                    CUDA_VISIBLE_DEVICES=prev
                )

    procs = [_spawn(w_vis, ("writer", mode, arg, 0, 0, w2r, r2w, out))] + [
        _spawn(r_vis, ("reader", mode, arg, r_dev, i, w2r, r2w, out)) for i in range(n_r)
    ]
    res = {item[0]: item[1:] for item in [out.get(timeout=45) for _ in range(1 + n_r)]}
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    return res


def test_gpu_ipc_correctness_and_isolation() -> None:
    (exp, wh), (got, rh, sup) = (r0 := _run_mode("correct", _shm("correct")))["w"], r0["r"]
    assert sup and got[3] == exp[3] and got[4] == [True, False] and [got[i] for i in range(3)] == pytest.approx(exp[:3])
    assert _chk_ipc(wh, rh, 3)
    raw = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    a, b = (raw[0], raw[1]) if len(raw) >= 2 else ("0", "1")
    for tag, wv, rv, same in (("disjoint", a, b, False), ("samegpu", a, a, True)):
        (w_u, wh), (r_u, r_sum, rh) = (ri := _run_mode("iso", _shm(tag), w_vis=wv, r_vis=rv))["w"], ri["r"]
        assert (w_u == r_u) is same and r_sum == pytest.approx(5120.0) and _chk_ipc(wh, rh, 1)


def test_gpu_ipc_async_races_kv_and_data_plane() -> None:
    assert (r1 := _run_mode("ready", _shm("ready")))["w"] == (2,) and r1["r"] == (True, 42.5, 42.5, 2)
    r2 = _run_mode("done", _shm("done"), n_r=2)
    assert r2["w"] == (2,) and r2["r0"] == (True, True, 11.0, 11.0, 2) and r2["r1"] == (True, True, 11.0, 11.0, 2)
    (ke, ks), (gs, gp, kr) = (rk := _run_mode("kv", f"kv_gipc_{uuid.uuid4().hex[:10]}"))["w"], rk["r"]
    assert _chk_ipc(ks, kr, 2) and gs == ke == gp
    (pw_h,), (sh1, s1, sh2, s2, fin2, pr_h) = (rp := _run_mode("plane", _shm("plane")))["w"], rp["r"]
    assert _chk_ipc(pw_h, pr_h, 3) and sh1 == (128, 16) and s1 == pytest.approx(8192.0)
    assert sh2 == (64, 16) and s2 == pytest.approx(7168.0) and fin2


def _fault_proc(role: str, shm: str, dev_idx: int, cq: mp.Queue, oq: mp.Queue, scope: str | None = None) -> None:
    plat.set_device(dev_idx)
    if role == "writer":
        _ = RustShmConnector(_cfg("writer", shm, dev_idx, num_slots=1, gpu_slot_bytes=64 << 10, gpu_ipc_strict=False))
        oq.put("w_up")
        cq.get(timeout=20)
        os._exit(1)
    r = RustShmConnector(_cfg("reader", shm, dev_idx, wakeup_scope=scope))
    oq.put("ready")
    while (cmd := cq.get(timeout=20)) is not None:
        if cmd == "oversize":
            chk = _fsum(_wait_get(r, "k_big", 5.0)[0]["x"])
            gc.collect()
            oq.put(("oversize_ok", chk, r.health()["gpu_ipc_gets"]))
        elif cmd == "hold_crash":
            assert (held := r.get_lease("0", "1", "k_hold")) is not None
            oq.put("held")
            oq.close()
            oq.join_thread()
            os._exit(1) if held else None
        elif cmd == "wait_blocked":
            oq.put("entering_wait")
            t0 = time.monotonic()
            oq.put(("unblocked", _wait_get(r, "never", 10.0) is None, time.monotonic() - t0))
            return r.close()


def test_gpu_ipc_fault_peer_death_full_pool_and_oversize_fallback() -> None:
    ctx, shm, dev0 = mp.get_context("spawn"), _shm("faults"), torch.device("cuda", 0)
    plat.set_device(0)
    w = RustShmConnector(_cfg("writer", shm, 0, num_slots=1, gpu_slot_bytes=4096, gpu_ipc_strict=False))
    cq, oq = ctx.Queue(), ctx.Queue()
    (pr := ctx.Process(target=_fault_proc, args=("reader", shm, 1, cq, oq))).start()
    try:
        assert _sq(oq) and w.put("0", "1", "k_big", {"x": torch.full((4096,), 2.0, device=dev0)})[0]
        assert (w.health()["l2_fallback_puts"], w.health()["gpu_ipc_puts"]) == (1, 0)
        cq.put("oversize")
        assert oq.get(timeout=20) == ("oversize_ok", pytest.approx(8192.0), 0)
        sm = torch.full((128,), 5.0, device=dev0)
        assert w.put("0", "1", "k_hold", {"x": sm})[0] and w.health()["gpu_ipc_puts"] == 1
        pytest.raises(MemoryError, w.put, "0", "1", "k_full", {"x": sm})
        cq.put("hold_crash")
        assert _sq(oq, "held")
        pr.join(timeout=15)
        pytest.raises(RuntimeError, w.put, "0", "1", "k_after", {"x": sm})
        assert w._pool.is_ipc_poisoned()
    finally:
        w.close()
        pr.is_alive() and (pr.terminate(), pr.join(timeout=5))
    for scope, crash in ((None, False), (f"psc_{uuid.uuid4().hex[:8]}", False), (None, True)):
        u, rc, ro, wc, wo = _shm("ub"), ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
        pw_live, pw, ur = None, None, ctx.Process(target=_fault_proc, args=("reader", u, 1, rc, ro, scope))
        try:
            if crash:
                (pw := ctx.Process(target=_fault_proc, args=("writer", u, 0, wc, wo))).start()
                assert _sq(wo, "w_up")
            else:
                pc = _cfg("writer", u, 0, num_slots=1, gpu_slot_bytes=4096, gpu_ipc_strict=False, wakeup_scope=scope)
                pw_live = RustShmConnector(pc)
            ur.start()
            assert _sq(ro)
            rc.put("wait_blocked")
            assert _sq(ro, "entering_wait")
            time.sleep(0.15)
            (pw.kill(), pw.join(timeout=15)) if pw else pw_live._pool.poison_ipc()  # type: ignore[union-attr]
            tag, is_none, elapsed = ro.get(timeout=15)
            assert tag == "unblocked" and is_none and elapsed < 1.5
            ur.join(timeout=15)
            assert ur.exitcode == 0
        finally:
            pw_live and pw_live.close()
            [p.terminate() or p.join(timeout=5) for p in (ur, pw) if p is not None and p.is_alive()]
            crash and os.path.exists(f"/dev/shm{u}") and os.unlink(f"/dev/shm{u}")


class _NoKeyScanProxy:
    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def claim_by_key(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("key scan must not run")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _desc_abort_worker(role: str, shm: str, dev_idx: int, w2r: mp.Queue, r2w: mp.Queue, out: mp.Queue) -> None:
    import _vllm_omni_native

    plat.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)
    if role == "writer":
        w = RustShmConnector(_cfg("writer", shm, dev_idx, num_slots=2, gpu_slot_bytes=16 << 20, gpu_ipc_strict=True))
        tracker = _vllm_omni_native.RustLeaseTracker(16)
        w2r.put("ready")
        assert _sq(r2w)
        try:
            with _ban_cpu():
                t_desc = torch.full((1 << 18,), 3.5, dtype=torch.float32, device=dev)
                ok0, _, m0 = w.put("0", "1", "k_desc", {"x": t_desc})
                assert ok0 and m0 is not None
                w2r.put(("desc", m0["descriptor"]))
                assert _sq(r2w, "desc_done")

                t_act = torch.full((2 << 20,), 13.0, dtype=torch.float32, device=dev)
                t_pend = torch.full((2 << 20,), 27.0, dtype=torch.float32, device=dev)
                t_ok = torch.full((2 << 20,), 88.0, dtype=torch.float32, device=dev)
                plat.synchronize()

                ok_a, _, m_a = w.put("0", "1", "k_act", {"v": t_act})
                ok_p, _, m_p = w.put("0", "1", "k_pend", {"v": t_pend})
                assert ok_a and ok_p and m_a is not None and m_p is not None
                assert tracker.register_descriptor("req_act", shm, m_a["descriptor"], 1)["tracked"] is True
                assert tracker.register_descriptor("req_pend", shm, m_p["descriptor"], 1)["tracked"] is True

                w2r.put(("claim_act", m_a["descriptor"]))
                assert _sq(r2w, "act_claimed")
                with pytest.raises(MemoryError):
                    w.put("0", "1", "k_full", {"v": t_ok})

                rep_a = tracker.abort_request("req_act")
                rep_p = tracker.abort_request("req_pend")
                assert rep_a["cancelled_slots"] == 0 and rep_a["already_claimed_or_stale"] == 1
                assert rep_p["cancelled_slots"] == 1
                assert w.stats()["claimed_slots"] == 1 and w.stats()["free_slots"] == 1

                ok_h, _, m_h = w.put("0", "1", "k_healthy", {"v": t_ok})
                assert ok_h and m_h is not None
                w2r.put(("healthy", m_h["descriptor"]))
                assert _sq(r2w, "done")
            out.put(("w", w.health()))
        finally:
            tracker.close()
            w.close()
        return

    assert _sq(w2r)
    r = RustShmConnector(_cfg("reader", shm, dev_idx, reader_id=0))
    mats = _delay(dev)
    r2w.put("ready")
    try:
        r._pool = _NoKeyScanProxy(r._pool)
        tag, d0 = w2r.get(timeout=20)
        assert tag == "desc"
        with _ban_cpu():
            res0 = r.get("0", "1", "k_desc", {"descriptor": d0})
            assert res0 is not None and res0[0]["x"].device == dev
            s0 = _fsum(res0[0]["x"])
        r2w.put("desc_done")

        tag, d_act = w2r.get(timeout=20)
        assert tag == "claim_act"
        with _ban_cpu():
            with plat.stream(r._ipc_reader.consumer_stream):
                _delay(dev, mats, 14)
            lease_res = r.get_lease("0", "1", "k_act", {"descriptor": d_act})
            assert lease_res is not None
            act_obj, _, act_lease = lease_res
            del lease_res
        r2w.put("act_claimed")

        tag, d_h = w2r.get(timeout=20)
        assert tag == "healthy"
        with _ban_cpu():
            v_act = act_obj["v"]
            act_ok = bool((v_act == 13.0).all().item())
            act_min, act_max = float(v_act.min().item()), float(v_act.max().item())
            del act_obj, v_act
            act_lease.release()
            res_h = r.get("0", "1", "k_healthy", {"descriptor": d_h})
            assert res_h is not None
            v_h = res_h[0]["v"]
            h_ok = bool((v_h == 88.0).all().item())
        out.put(("r", s0, act_ok, act_min, act_max, h_ok, r.get_stats()))
        r2w.put("done")
    finally:
        r.close()


def test_gpu_ipc_descriptor_fast_path_and_abort_reclaim() -> None:
    ctx, shm = mp.get_context("spawn"), _shm("desc_abort")
    w2r, r2w, out = ctx.Queue(), ctx.Queue(), ctx.Queue()
    pw = ctx.Process(target=_desc_abort_worker, args=("writer", shm, 0, w2r, r2w, out))
    pr = ctx.Process(target=_desc_abort_worker, args=("reader", shm, 1, w2r, r2w, out))
    pw.start()
    pr.start()
    try:
        res = {item[0]: item[1:] for item in [out.get(timeout=45) for _ in range(2)]}
    finally:
        for p in (pw, pr):
            p.join(timeout=30)
            assert p.exitcode == 0
    (wh,) = res["w"]
    s0, act_ok, act_min, act_max, h_ok, rs = res["r"]
    assert s0 == pytest.approx(3.5 * (1 << 18))
    assert act_ok and act_min == 13.0 and act_max == 13.0 and h_ok
    assert wh["gpu_ipc_puts"] == 4 and wh["l2_fallback_puts"] == 0
    assert rs["gpu_ipc_gets"] == 3 and rs["descriptor_hits"] == 3 and rs["key_scan_hits"] == 0


def _kv_sg_byte_sums(kc: list[Any], vc: list[Any], dev: torch.device | None = None) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for i, (k, v) in enumerate(zip(kc, vc, strict=True)):
        if k is None:
            assert v is None
            continue
        assert v is not None
        if dev is not None:
            assert k.device == dev and v.device == dev
        ks = int(k.contiguous().view(torch.uint8).sum(dtype=torch.int64).item()) if k.numel() else 0
        vs = int(v.contiguous().view(torch.uint8).sum(dtype=torch.int64).item()) if v.numel() else 0
        out.append((i, ks, vs))
    return out


@contextmanager
def _ban_legacy_kv_codecs() -> Any:
    import vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector as rsc_mod

    origs = (
        KVCacheTransferData.to_gpu_tensor,
        KVCacheTransferData.to_bytes,
        KVCacheTransferData.from_bytes,
        KVCacheTransferData.from_bytes_device,
        rsc_mod._encode_structured,
        rsc_mod._encode_gpu_ipc,
    )

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("forbidden legacy KV / Codec 4 / Codec 5 path called")

    KVCacheTransferData.to_gpu_tensor = _boom
    KVCacheTransferData.to_bytes = _boom
    KVCacheTransferData.from_bytes = staticmethod(_boom)
    KVCacheTransferData.from_bytes_device = staticmethod(_boom)
    rsc_mod._encode_structured = _boom
    rsc_mod._encode_gpu_ipc = _boom
    try:
        yield
    finally:
        KVCacheTransferData.to_gpu_tensor = origs[0]
        KVCacheTransferData.to_bytes = origs[1]
        KVCacheTransferData.from_bytes = staticmethod(origs[2])
        KVCacheTransferData.from_bytes_device = staticmethod(origs[3])
        rsc_mod._encode_structured = origs[4]
        rsc_mod._encode_gpu_ipc = origs[5]


def _make_gpu_kv_layers(num_layers: int, dev: torch.device, *, mixed: bool) -> KVCacheTransferData:
    dtypes: list[torch.dtype] = [torch.bfloat16, torch.float16, torch.int8]
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if isinstance(fp8, torch.dtype):
        dtypes.append(fp8)
    kc: list[torch.Tensor | None] = []
    vc: list[torch.Tensor | None] = []
    for i in range(num_layers):
        if i % 8 == 7:
            kc.append(None)
            vc.append(None)
        elif mixed and i == 5:
            kc.append(torch.empty((0, 4, 64), dtype=torch.bfloat16, device=dev))
            vc.append(torch.empty((0, 4, 64), dtype=torch.float16, device=dev))
        else:
            dt = dtypes[i % len(dtypes)] if mixed else torch.bfloat16
            if dt == torch.int8:
                k = torch.full((16, 4, 64), (i % 100) + 1, dtype=dt, device=dev)
                v = torch.full((16, 4, 64), (i % 90) + 2, dtype=dt, device=dev)
            elif dt == fp8:
                k = torch.full((16, 4, 64), float((i % 7) + 1), dtype=torch.float32, device=dev).to(dt)
                v = torch.full((16, 4, 64), float((i % 5) + 0.5), dtype=torch.float32, device=dev).to(dt)
            else:
                k = torch.full((16, 4, 64), float((i % 7) + 1), dtype=dt, device=dev)
                v = torch.full((16, 4, 64), float((i % 5) + 0.5), dtype=dt, device=dev)
            if mixed and i % 6 == 1:
                k = k.transpose(0, 1)
                v = v.transpose(0, 1)
            kc.append(k)
            vc.append(v)
    return KVCacheTransferData(
        request_id=f"kv_{num_layers}",
        layer_blocks={"key_cache": kc, "value_cache": vc},
        block_ids=[0, 1],
        metadata={"num_layers": num_layers},
    )


def _kv_sg_gpu_worker(
    is_w: bool, scope: str, reuse_scope: str, dev_idx: int, w2r: mp.Queue, r2w: mp.Queue, out: mp.Queue
) -> None:
    plat.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)
    c_main: dict[str, Any] = dict(
        type="RustShmConnector",
        wakeup_scope=scope,
        gpu_ipc=True,
        gpu_device=dev_idx,
        gpu_ipc_handshake_timeout_s=5.0,
    )
    c_reuse: dict[str, Any] = dict(
        type="RustShmConnector",
        wakeup_scope=reuse_scope,
        gpu_ipc=True,
        gpu_device=dev_idx,
        gpu_ipc_handshake_timeout_s=5.0,
    )
    if is_w:
        assert _sq(r2w, "recv_ready")
        c_main.update(num_slots=4, slot_payload_bytes=256 << 10, gpu_slot_bytes=16 << 20, gpu_ipc_strict=True)
        c_reuse.update(num_slots=1, slot_payload_bytes=256 << 10, gpu_slot_bytes=32 << 20, gpu_ipc_strict=True)
    kw = dict(from_stage="0", to_stage="1", stage_id=0 if is_w else 1, need_send_cache=is_w, need_recv_cache=not is_w)
    mgr = OmniKVTransferManager(OmniKVCacheConfig(c_main, recv_timeout=15.0, **kw))
    reuse_mgr = OmniKVTransferManager(OmniKVCacheConfig(c_reuse, recv_timeout=15.0, **kw))
    try:
        _ = mgr.connector
        _ = reuse_mgr.connector
        if not is_w:
            r2w.put("recv_ready")
            assert _sq(w2r, "send_ready")
            mats = _delay(dev)
            with _ban_legacy_kv_codecs(), _ban_cpu():
                d_wu, _ = mgr.receive_kv_cache_for_request("kv32_wu", target_device=dev)
                assert d_wu is not None
                r2w.put("wu_done")
                d_warm, _ = mgr.receive_kv_cache_for_request("kv32_warm", target_device=dev)
                d_mix, _ = mgr.receive_kv_cache_for_request("kv32_mix", target_device=dev)
                d_64, _ = mgr.receive_kv_cache_for_request("kv64", target_device=dev)
                d_coal, _ = mgr.receive_kv_cache_for_request("kv_coal", target_device=dev)
                assert d_warm and d_mix and d_64 and d_coal
                s_warm = _kv_sg_byte_sums(
                    d_warm["layer_blocks"]["key_cache"], d_warm["layer_blocks"]["value_cache"], dev
                )
                s_mix = _kv_sg_byte_sums(d_mix["layer_blocks"]["key_cache"], d_mix["layer_blocks"]["value_cache"], dev)
                s_64 = _kv_sg_byte_sums(d_64["layer_blocks"]["key_cache"], d_64["layer_blocks"]["value_cache"], dev)
                s_coal = _kv_sg_byte_sums(
                    d_coal["layer_blocks"]["key_cache"], d_coal["layer_blocks"]["value_cache"], dev
                )

                r2w.put("reuse_ready")
                assert _sq(w2r, "reuse_a_sent")
                with plat.stream(reuse_mgr.connector._ipc_reader.consumer_stream):
                    _delay(dev, mats, 16)
                d_ra, _ = reuse_mgr.receive_kv_cache_for_request("reuse_a", target_device=dev)
                assert d_ra is not None
                r2w.put("reuse_a_claimed")
                d_rb, _ = reuse_mgr.receive_kv_cache_for_request("reuse_b", target_device=dev)
                assert d_rb is not None
                ra_ok = all(
                    bool((t == 11.0).all().item())
                    for t in d_ra["layer_blocks"]["key_cache"] + d_ra["layer_blocks"]["value_cache"]
                )
                rb_ok = all(
                    bool((t == 99.0).all().item())
                    for t in d_rb["layer_blocks"]["key_cache"] + d_rb["layer_blocks"]["value_cache"]
                )
            out.put(
                ("r", s_warm, s_mix, s_64, s_coal, ra_ok, rb_ok, mgr.connector.health(), reuse_mgr.connector.health())
            )
            r2w.put("done")
            return

        kv32_contig = _make_gpu_kv_layers(32, dev, mixed=False)
        kv32_mixed = _make_gpu_kv_layers(32, dev, mixed=True)
        kv64 = _make_gpu_kv_layers(64, dev, mixed=True)
        backing = torch.arange(16 * 1024, dtype=torch.bfloat16, device=dev)
        coal_views = [backing[i * 1024 : (i + 1) * 1024].reshape(16, 64) for i in range(16)]
        kv_coal = KVCacheTransferData(
            request_id="kv_coal",
            layer_blocks={"key_cache": coal_views[:8], "value_cache": coal_views[8:]},
            block_ids=[0],
            metadata={"num_layers": 8},
        )
        e_warm = _kv_sg_byte_sums(kv32_contig.layer_blocks["key_cache"], kv32_contig.layer_blocks["value_cache"])
        e_mix = _kv_sg_byte_sums(kv32_mixed.layer_blocks["key_cache"], kv32_mixed.layer_blocks["value_cache"])
        e_64 = _kv_sg_byte_sums(kv64.layer_blocks["key_cache"], kv64.layer_blocks["value_cache"])
        e_coal = _kv_sg_byte_sums(kv_coal.layer_blocks["key_cache"], kv_coal.layer_blocks["value_cache"])

        kv_ra = KVCacheTransferData(
            request_id="reuse_a",
            layer_blocks={
                "key_cache": [torch.full((1 << 18,), 11.0, dtype=torch.float32, device=dev) for _ in range(4)],
                "value_cache": [torch.full((1 << 18,), 11.0, dtype=torch.float32, device=dev) for _ in range(4)],
            },
            block_ids=[0],
            metadata={"num_layers": 4},
        )
        kv_rb = KVCacheTransferData(
            request_id="reuse_b",
            layer_blocks={
                "key_cache": [torch.full((1 << 18,), 99.0, dtype=torch.float32, device=dev) for _ in range(4)],
                "value_cache": [torch.full((1 << 18,), 99.0, dtype=torch.float32, device=dev) for _ in range(4)],
            },
            block_ids=[0],
            metadata={"num_layers": 4},
        )
        w2r.put("send_ready")
        with _ban_legacy_kv_codecs(), _ban_cpu():
            mgr._transfer_kv_cache(kv32_contig, "kv32_wu")
            assert _sq(r2w, "wu_done")
            plat.synchronize()
            torch.accelerator.reset_peak_memory_stats(dev)
            before_alloc = int(torch.accelerator.memory_allocated(dev))
            mgr._transfer_kv_cache(kv32_contig, "kv32_warm")
            peak_delta = int(torch.accelerator.max_memory_allocated(dev)) - before_alloc

            mgr._transfer_kv_cache(kv32_mixed, "kv32_mix")
            mgr._transfer_kv_cache(kv64, "kv64")
            mgr._transfer_kv_cache(kv_coal, "kv_coal")
            coal_spans = int(mgr.connector._ipc_writer.last_sg_span_count)

            assert _sq(r2w, "reuse_ready")
            plat.synchronize()
            reuse_mgr._transfer_kv_cache(kv_ra, "reuse_a")
            w2r.put("reuse_a_sent")
            assert _sq(r2w, "reuse_a_claimed")
            reuse_mgr._transfer_kv_cache(kv_rb, "reuse_b")
        out.put(
            (
                "w",
                peak_delta,
                coal_spans,
                e_warm,
                e_mix,
                e_64,
                e_coal,
                mgr.connector.health(),
                reuse_mgr.connector.health(),
            )
        )
        assert _sq(r2w, "done")
    finally:
        reuse_mgr.close()
        mgr.close()


def test_gpu_ipc_kv_scatter_gather_zero_vram_coalescing_and_reuse() -> None:
    ctx = mp.get_context("spawn")
    scope = f"kvsg_m_{uuid.uuid4().hex[:10]}"
    reuse_scope = f"kvsg_r_{uuid.uuid4().hex[:10]}"
    w2r, r2w, out = ctx.Queue(), ctx.Queue(), ctx.Queue()
    pw = ctx.Process(target=_kv_sg_gpu_worker, args=(True, scope, reuse_scope, 0, w2r, r2w, out))
    pr = ctx.Process(target=_kv_sg_gpu_worker, args=(False, scope, reuse_scope, 1, w2r, r2w, out))
    pw.start()
    pr.start()
    try:
        res = {item[0]: item[1:] for item in [out.get(timeout=60) for _ in range(2)]}
    finally:
        for p in (pw, pr):
            p.join(timeout=30)
            assert p.exitcode == 0
    peak_delta, coal_spans, e_warm, e_mix, e_64, e_coal, wh, rwh = res["w"]
    s_warm, s_mix, s_64, s_coal, ra_ok, rb_ok, rh, rrh = res["r"]
    assert peak_delta == 0
    assert coal_spans == 1
    assert s_warm == e_warm and s_mix == e_mix and s_64 == e_64 and s_coal == e_coal
    assert ra_ok and rb_ok
    assert wh["kv_sg_puts"] == 5 and rh["kv_sg_gets"] == 5
    assert _chk_ipc(wh, rh, 5)
    assert rwh["kv_sg_puts"] == 2 and rrh["kv_sg_gets"] == 2
    assert _chk_ipc(rwh, rrh, 2)


def _kv_sg_oversize_worker(role: str, shm: str, dev_idx: int, w2r: mp.Queue, r2w: mp.Queue, out: mp.Queue) -> None:
    plat.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)
    if role == "writer":
        w_fb = RustShmConnector(
            _cfg(
                "writer",
                shm,
                dev_idx,
                num_slots=2,
                slot_payload_bytes=256 << 10,
                gpu_slot_bytes=4096,
                gpu_ipc_strict=False,
            )
        )
        w_st = RustShmConnector(
            _cfg(
                "writer",
                shm + "_st",
                dev_idx,
                num_slots=2,
                slot_payload_bytes=256 << 10,
                gpu_slot_bytes=4096,
                gpu_ipc_strict=True,
            )
        )
        w2r.put("ready")
        assert _sq(r2w)
        try:
            big_nc = torch.arange(4096, dtype=torch.float32, device=dev).reshape(64, 64).t()
            assert not big_nc.is_contiguous()
            kv_big = KVCacheTransferData(
                request_id="big",
                layer_blocks={"key_cache": [big_nc], "value_cache": [big_nc]},
                block_ids=[0],
                metadata={"num_layers": 1},
            )
            ok, _, _ = w_fb.put("0", "1", "kv_big", kv_big)
            assert ok
            w2r.put("sent_big")
            assert _sq(r2w, "got_big")

            plat.synchronize()
            torch.accelerator.reset_peak_memory_stats(dev)
            before = int(torch.accelerator.memory_allocated(dev))
            with pytest.raises(RuntimeError, match="gpu_ipc_strict"):
                w_st.put("0", "1", "kv_big_strict", kv_big)
            strict_vram_delta = int(torch.accelerator.max_memory_allocated(dev)) - before

            slab = w_st._ipc_writer
            assert slab is not None
            with pytest.raises(ValueError, match="slot_idx"):
                slab.write_sg_slot(-1, 0, [], [])
            with pytest.raises(ValueError, match="slot_idx"):
                slab.write_sg_slot(slab.num_slots, 0, [], [])

            t0 = torch.ones(256, dtype=torch.float32, device=dev)
            t1 = torch.full((256,), 2.0, dtype=torch.float32, device=dev)
            orig_rt = slab._rt
            calls = [0]

            class _PartialFailRt:
                def __getattr__(self, name: str) -> Any:
                    return getattr(orig_rt, name)

                def cudaMemcpyAsync(self, dst: int, src: int, nbytes: int, kind: int, stream: int) -> int:
                    calls[0] += 1
                    if calls[0] == 2:
                        return 1
                    return orig_rt.cudaMemcpyAsync(dst, src, nbytes, kind, stream)

            recorded: list[int] = []
            orig_rs = torch.Tensor.record_stream

            def _spy_rs(self_t: torch.Tensor, s: Any) -> None:
                recorded.append(int(self_t.untyped_storage().data_ptr()))
                orig_rs(self_t, s)

            slab._rt = _PartialFailRt()
            torch.Tensor.record_stream = _spy_rs
            try:
                with pytest.raises(RuntimeError, match="cudaMemcpyAsync"):
                    slab.write_sg_slot(0, 0, [t0, t1], [0, 1024])
            finally:
                torch.Tensor.record_stream = orig_rs
                slab._rt = orig_rt

            out.put(
                (
                    "w",
                    w_fb.health(),
                    strict_vram_delta,
                    set(recorded) == {int(t0.untyped_storage().data_ptr()), int(t1.untyped_storage().data_ptr())},
                )
            )
            assert _sq(r2w, "done")
        finally:
            w_st.close()
            w_fb.close()
        return

    assert _sq(w2r)
    r_fb = RustShmConnector(_cfg("reader", shm, dev_idx, reader_id=0))
    r_st = RustShmConnector(_cfg("reader", shm + "_st", dev_idx, reader_id=0))
    r2w.put("ready")
    try:
        assert _sq(w2r, "sent_big")
        got = _wait_get(r_fb, "kv_big", 10.0)
        assert got is not None
        exp = torch.arange(4096, dtype=torch.float32).reshape(64, 64).t()
        k_ok = torch.equal(got[0]["layer_blocks"]["key_cache"][0], exp)
        r2w.put("got_big")
        out.put(("r", k_ok, r_fb.health()))
        r2w.put("done")
    finally:
        r_st.close()
        r_fb.close()


def test_gpu_ipc_kv_sg_oversize_fallback_strict_and_partial_failure() -> None:
    ctx, shm = mp.get_context("spawn"), _shm("kvsg_ov")
    w2r, r2w, out = ctx.Queue(), ctx.Queue(), ctx.Queue()
    pw = ctx.Process(target=_kv_sg_oversize_worker, args=("writer", shm, 0, w2r, r2w, out))
    pr = ctx.Process(target=_kv_sg_oversize_worker, args=("reader", shm, 1, w2r, r2w, out))
    pw.start()
    pr.start()
    try:
        res = {item[0]: item[1:] for item in [out.get(timeout=45) for _ in range(2)]}
    finally:
        for p in (pw, pr):
            p.join(timeout=30)
            assert p.exitcode == 0
    wh, strict_vram_delta, rs_preserved = res["w"]
    k_ok, rh = res["r"]
    assert k_ok and strict_vram_delta == 0 and rs_preserved
    assert wh["l2_fallback_puts"] == 1 and wh["gpu_ipc_puts"] == 0 and wh["kv_sg_puts"] == 1
    assert rh["gpu_ipc_gets"] == 0 and rh["kv_sg_gets"] == 1


def _teardown_worker(
    role: str, scenario: str, shm: str, dev_idx: int, timeout_s: float, w2r: mp.Queue, r2w: mp.Queue, out: mp.Queue
) -> None:
    from vllm_omni.platforms.cuda import ipc as cuda_ipc_mod

    plat.set_device(dev_idx)
    dev = torch.device("cuda", dev_idx)
    rt = cuda_ipc_mod._cudart()

    if role == "writer":
        w = RustShmConnector(
            _cfg(
                "writer",
                shm,
                dev_idx,
                num_slots=2,
                gpu_slot_bytes=4096,
                gpu_ipc_strict=True,
                ipc_teardown_timeout_s=timeout_s,
            )
        )
        slab = w._ipc_writer
        assert slab is not None
        expected_slab_bytes = slab.slab_bytes
        prealloc_open = w.prealloc_non_torch_gpu_bytes()
        ready_ev_ptrs = set(slab._ready_events)
        slab_ptr = slab._slab_ptr

        free_calls: list[tuple[int, int, float]] = []
        destroyed_ready: list[int] = []
        orig_rt = slab._rt

        class _SpyRt:
            def __getattr__(self, name: str) -> Any:
                return getattr(orig_rt, name)

            def cudaFree(self, ptr: int) -> int:
                rc = orig_rt.cudaFree(ptr)
                free_calls.append((int(ptr), int(rc), time.monotonic()))
                return rc

            def cudaEventDestroy(self, ev: int) -> int:
                if int(ev) in ready_ev_ptrs:
                    destroyed_ready.append(int(ev))
                return orig_rt.cudaEventDestroy(ev)

        slab._rt = _SpyRt()
        w2r.put("ready")
        assert _sq(r2w)
        try:
            t = torch.full((256,), 6.25, dtype=torch.float32, device=dev)
            assert w.put("0", "1", "td_k", {"x": t})[0]
            w2r.put("sent")
            assert _sq(r2w, "got")

            if scenario == "reader_first":
                assert _sq(r2w, "reader_closed")
                reader_state_before = int(w._pool.ipc_reader_info(0)["state"])
            else:
                reader_state_before = int(w._pool.ipc_reader_info(0)["state"])

            if scenario == "writer_first":
                w2r.put("closing_writer")
            elif scenario == "stalled_reader":
                w2r.put("closing_writer")

            t0 = time.monotonic()
            w.close()
            close_elapsed = time.monotonic() - t0

            if scenario == "stalled_reader":
                w2r.put("release_reader")
                assert _sq(r2w, "reader_released")

            last_err = int(rt.cudaGetLastError())
            out.put(
                (
                    "w",
                    prealloc_open,
                    expected_slab_bytes,
                    w.prealloc_non_torch_gpu_bytes(),
                    reader_state_before,
                    close_elapsed,
                    w._ipc_quarantined,
                    slab.quarantined,
                    [(p == slab_ptr, rc) for p, rc, _ in free_calls],
                    free_calls[0][2] if free_calls else None,
                    len(destroyed_ready),
                    len(ready_ev_ptrs),
                    last_err,
                )
            )
        finally:
            w.close()
        return

    assert _sq(w2r)
    r = RustShmConnector(_cfg("reader", shm, dev_idx, reader_id=0))
    prealloc_reader = r.prealloc_non_torch_gpu_bytes()
    r2w.put("ready")
    try:
        assert _sq(w2r, "sent")
        got = _wait_get(r, "td_k", 10.0)
        assert got is not None and float(got[0]["x"].sum().item()) == pytest.approx(256 * 6.25)
        r2w.put("got")

        saw_stopping = False
        saw_poisoned = False
        t_reader_closed = 0.0
        if scenario == "reader_first":
            r.close()
            t_reader_closed = time.monotonic()
            r2w.put("reader_closed")
        elif scenario == "writer_first":
            assert _sq(w2r, "closing_writer")
            dl = time.monotonic() + 5.0
            while time.monotonic() < dl:
                if r._pool is not None and r._pool.is_ipc_stopping() and r.is_closed():
                    saw_stopping = True
                    break
                time.sleep(0.005)
            time.sleep(0.25)
            r.close()
            t_reader_closed = time.monotonic()
        elif scenario == "stalled_reader":
            assert _sq(w2r, "closing_writer")
            assert _sq(w2r, "release_reader")
            saw_stopping = bool(r._pool is not None and r._pool.is_ipc_stopping())
            saw_poisoned = bool(r._pool is not None and r._pool.is_ipc_poisoned())
            r.close()
            t_reader_closed = time.monotonic()
            r2w.put("reader_released")

        last_err = int(rt.cudaGetLastError())
        out.put(("r", prealloc_reader, saw_stopping, saw_poisoned, t_reader_closed, last_err))
    finally:
        r.close()


@pytest.mark.parametrize(
    ("scenario", "timeout_s"),
    [
        ("writer_first", 3.0),
        ("reader_first", 5.0),
        ("stalled_reader", 0.25),
    ],
)
def test_gpu_ipc_ordered_teardown_and_quarantine(scenario: str, timeout_s: float) -> None:
    ctx, shm = mp.get_context("spawn"), _shm(f"td_{scenario}")
    w2r, r2w, out = ctx.Queue(), ctx.Queue(), ctx.Queue()
    pw = ctx.Process(target=_teardown_worker, args=("writer", scenario, shm, 0, timeout_s, w2r, r2w, out))
    pr = ctx.Process(target=_teardown_worker, args=("reader", scenario, shm, 1, timeout_s, w2r, r2w, out))
    pw.start()
    pr.start()
    try:
        res = {item[0]: item[1:] for item in [out.get(timeout=45) for _ in range(2)]}
    finally:
        for p in (pw, pr):
            p.join(timeout=30)
            assert p.exitcode == 0

    (
        prealloc_open,
        expected_slab_bytes,
        prealloc_closed,
        reader_state_before,
        close_elapsed,
        conn_quarantined,
        slab_quarantined,
        free_calls,
        free_ts,
        n_destroyed_ready,
        n_ready_events,
        w_last_err,
    ) = res["w"]
    prealloc_reader, saw_stopping, saw_poisoned, t_reader_closed, r_last_err = res["r"]

    assert prealloc_open == expected_slab_bytes == 2 * 4096
    assert prealloc_closed == 0 and prealloc_reader == 0
    assert w_last_err == 0 and r_last_err == 0

    if scenario == "writer_first":
        assert reader_state_before == 1
        assert saw_stopping is True
        assert 0.20 <= close_elapsed < 2.0
        assert conn_quarantined is False and slab_quarantined is False
        assert free_calls == [(True, 0)] and n_destroyed_ready == n_ready_events
        assert free_ts is not None and free_ts >= t_reader_closed - 0.05
    elif scenario == "reader_first":
        assert reader_state_before == 4
        assert close_elapsed < 0.5
        assert conn_quarantined is False and slab_quarantined is False
        assert free_calls == [(True, 0)] and n_destroyed_ready == n_ready_events
    else:
        assert reader_state_before == 1
        assert saw_stopping is True and saw_poisoned is True
        assert 0.20 <= close_elapsed < 1.5
        assert conn_quarantined is True and slab_quarantined is True
        assert free_calls == [] and n_destroyed_ready == 0


def _hygiene_worker(out: mp.Queue) -> None:
    import ctypes

    from vllm_omni.platforms.cuda import ipc as cuda_ipc_mod

    plat.set_device(0)
    dev = torch.device("cuda", 0)
    rt = cuda_ipc_mod._cudart()

    # 1) _ck clears sticky error via cudaGetLastError
    rc_bad = rt.cudaSetDevice(9999)
    assert rc_bad != 0
    with pytest.raises(RuntimeError, match="cudaSetDevice failed"):
        cuda_ipc_mod._ck(rc_bad, "cudaSetDevice")
    sticky_after_ck = int(rt.cudaGetLastError())

    # 2) prealloc_non_torch_gpu_bytes: non-IPC writer == 0, IPC writer == slab_bytes
    w_shm = RustShmConnector({"role": "writer", "shm_name": _shm("noipc"), "gpu_ipc": False})
    w_ipc = RustShmConnector(_cfg("writer", _shm("hyg"), 0, num_slots=3, gpu_slot_bytes=5000))
    try:
        non_ipc_bytes = w_shm.prealloc_non_torch_gpu_bytes()
        slab = w_ipc._ipc_writer
        assert slab is not None
        aligned_slot = ((5000 + 255) // 256) * 256
        ipc_bytes = w_ipc.prealloc_non_torch_gpu_bytes()
        assert ipc_bytes == slab.slab_bytes == 3 * aligned_slot

        # 3) _cuda_dev skips redundant cudaSetDevice when already on target device
        set_dev_calls: list[int] = []
        record_ext_calls: list[tuple[int, int, int]] = []
        orig_rt = slab._rt

        class _HygieneSpyRt:
            def __getattr__(self, name: str) -> Any:
                return getattr(orig_rt, name)

            def cudaSetDevice(self, d: int) -> int:
                set_dev_calls.append(int(d))
                return orig_rt.cudaSetDevice(d)

            def cudaEventRecordWithFlags(self, ev: int, s: int, flags: int) -> int:
                record_ext_calls.append((int(ev), int(s), int(flags)))
                return orig_rt.cudaEventRecordWithFlags(ev, s, flags)

        spy_rt = _HygieneSpyRt()
        slab._rt = spy_rt
        t = torch.ones(64, dtype=torch.float32, device=dev)
        slab.write_slot(0, 0, [t], [(int(t.data_ptr()), 0, 256)], wait_done_events=False)
        slab.write_sg_slot(1, 0, [t], [0], wait_done_events=False)
        set_dev_on_same = len(set_dev_calls)

        # 4) CUDA Graph capture compatibility in _record_handoff_event
        cap_stream = torch.cuda.Stream(device=0)
        torch.ones(4, device=dev)
        plat.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap_stream):
            c_ptr = int(cap_stream.cuda_stream)
            st = ctypes.c_int(0)
            assert orig_rt.cudaStreamIsCapturing(c_ptr, ctypes.byref(st)) == 0 and st.value != 0
            cuda_ipc_mod._record_handoff_event(spy_rt, slab._handoff, c_ptr)
        ext_flags = [f for _, _, f in record_ext_calls]
        last_err = int(rt.cudaGetLastError())
    finally:
        w_ipc.close()
        w_shm.close()

    out.put((sticky_after_ck, non_ipc_bytes, ipc_bytes, 3 * aligned_slot, set_dev_on_same, ext_flags, last_err))


def test_gpu_ipc_prealloc_and_cuda_runtime_hygiene() -> None:
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    p = ctx.Process(target=_hygiene_worker, args=(out,))
    p.start()
    try:
        sticky_after_ck, non_ipc_bytes, ipc_bytes, exp_bytes, set_dev_on_same, ext_flags, last_err = out.get(timeout=30)
    finally:
        p.join(timeout=30)
        assert p.exitcode == 0
    assert sticky_after_ck == 0 and last_err == 0
    assert non_ipc_bytes == 0 and ipc_bytes == exp_bytes
    assert set_dev_on_same == 0
    assert ext_flags == [1]
