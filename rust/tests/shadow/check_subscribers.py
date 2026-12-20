# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Live shadow check: Rust and pinned Python subscribers on one Python OmniCoordinator.

Usage: ``python3 tests/shadow/check_subscribers.py path/to/coord_subscriber``
with ``$OMNI_SRC`` holding the pinned commit (blobs verified by
``upstream_loader``).  Both subscribers join the coordinator's loopback PUB
socket; frames are correlated by SHA-256 of their exact bytes (Rust reports it
per snapshot, the Python client is tapped at its JSON decoder input).  Each
step waits under a deadline for a digest both accepted, then Rust fields,
Python ``ReplicaList`` fields and raw frame JSON must be identical for every
common digest.  Steps: empty, multi-replica UP, removal, recovery after restart.
"""

import hashlib
import importlib
import json
import sys
import threading
import types
from dataclasses import asdict
from pathlib import Path

import zmq

RUST_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RUST_ROOT / "tests/compat"), str(RUST_ROOT / "rust-frontend/crates/omni-coordinator/tests/py")]
import upstream_loader  # noqa: E402
from coord_interop import Sub, load_pinned_coordinator, replica_event  # noqa: E402

STEP_TIMEOUT = 20.0
HEARTBEAT_TIMEOUT = 2.0


class HubTap:
    """Pinned OmniCoordClientForHub with every decoded frame recorded by digest."""

    def __init__(self, hub_mod, endpoint):
        self.lock = threading.Lock()
        self.rejected = set()
        self.accepted = {}
        local = threading.local()
        tap = self

        def loads(text, *args, **kwargs):
            local.digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            try:
                return json.loads(text, *args, **kwargs)
            except ValueError:
                with tap.lock:
                    tap.rejected.add(local.digest)
                raise

        class Tapped(hub_mod.OmniCoordClientForHub):
            def _decode_replica_list(self, payload):
                try:
                    decoded = super()._decode_replica_list(payload)
                except Exception:
                    with tap.lock:
                        tap.rejected.add(local.digest)
                    raise
                with tap.lock:
                    tap.accepted[local.digest] = (payload, json.loads(json.dumps(asdict(decoded))))
                return decoded

        self.module, self.original_json = hub_mod, hub_mod.json
        hub_mod.json = types.SimpleNamespace(loads=loads, JSONDecodeError=json.JSONDecodeError)
        try:
            self.client = Tapped(endpoint)
        except Exception:
            hub_mod.json = self.original_json
            raise

    def close(self):
        try:
            self.client.close()
        finally:
            self.module.json = self.original_json


class Replicas(threading.Thread):
    """Owns the only DEALER: sends updates on change and heartbeats for UP replicas."""

    def __init__(self, ctx):
        super().__init__(daemon=True)
        self.ctx, self.lock, self.stop_ev, self.err = ctx, threading.Lock(), threading.Event(), []
        self.router, self.want = None, {}

    def set(self, router, want):
        with self.lock:
            self.router, self.want = router, dict(want)

    def run(self):
        dealer, cur, sent = None, None, {}
        try:
            while not self.stop_ev.wait(0.25):
                with self.lock:
                    router, want = self.router, dict(self.want)
                if router != cur:
                    if dealer is not None:
                        dealer.close()
                    dealer, cur, sent = None, router, {}
                    if router is not None:
                        dealer = self.ctx.socket(zmq.DEALER)
                        dealer.setsockopt(zmq.LINGER, 0)
                        dealer.connect(router)
                if dealer is None:
                    continue
                for addr, (stage, status, queue) in want.items():
                    kind = "heartbeat" if sent.get(addr) == (stage, status, queue) else "update"
                    if kind == "update" or status == "up":
                        dealer.send(frame(addr, status, stage, queue, kind))
                    sent[addr] = (stage, status, queue)
        except Exception as e:
            self.err.append(e)
        finally:
            if dealer is not None:
                dealer.close()


def frame(addr, status, stage, queue, kind):
    msg = json.loads(replica_event(addr, status, stage_id=stage, event_type=kind))
    msg["queue_length"] = queue
    return json.dumps(msg).encode()


class Correlator:
    def __init__(self, rust, tap):
        self.rust, self.tap, self.rust_seen, self.used = rust, tap, {}, set()

    def observe(self, ev):
        if ev["event"] in ("rejected", "transport_error"):
            raise AssertionError(f"Rust subscriber refused a coordinator frame: {ev}")
        if ev["event"] == "disconnected":
            self.used.update(self.rust_seen)
        if ev["event"] == "snapshot":
            self.rust_seen[ev["digest"]] = ev
        return ev["event"]

    def wait(self, pred, what):
        found = []

        def on_line(ev):
            self.observe(ev)
            with self.tap.lock:
                common = [d for d in self.rust_seen if d in self.tap.accepted and d not in self.used]
                hits = [d for d in common if pred(self.tap.accepted[d][0])]
            found[:] = hits[-1:]
            return bool(found)

        self.rust.expect(on_line, what, STEP_TIMEOUT)
        self.used.add(found[0])
        self.compare_all()
        print(f"[both] ok: {what}: digest {found[0][:16]}", flush=True)
        return self.tap.accepted[found[0]][0]

    def compare_all(self):
        with self.tap.lock:
            accepted, rejected = dict(self.tap.accepted), set(self.tap.rejected)
        for d, ev in self.rust_seen.items():
            if d in rejected:
                raise AssertionError(f"Python refused a frame Rust accepted: {d}")
            if d in accepted:
                raw, py = accepted[d]
                rust = {"replicas": ev["replicas"], "timestamp": ev["timestamp"]}
                if not raw == py == rust:
                    raise AssertionError(f"field mismatch for {d}:\nraw={raw}\npy={py}\nrust={rust}")
        return len(set(self.rust_seen) & set(accepted)), len(self.rust_seen), len(accepted)


def up_set(payload):
    ups = [r for r in payload["replicas"] if r["status"] == "up"]
    return sorted((r["input_addr"], r["stage_id"], r["queue_length"]) for r in ups)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: check_subscribers.py path/to/coord_subscriber")
    upstream_loader.verify_pin()
    OmniCoordinator = load_pinned_coordinator()
    hub_mod = importlib.import_module("_pinned_omni_coord.omni_coord_client_for_hub")
    ctx = zmq.Context()
    replicas = Replicas(ctx)
    coords, rust, tap = [], None, None
    try:
        coords.append(OmniCoordinator("tcp://127.0.0.1:0", "tcp://127.0.0.1:0", heartbeat_timeout=HEARTBEAT_TIMEOUT))
        pub = coords[0].pub_zmq_addr
        rust = Sub(sys.argv[1], pub, "rust")
        tap = HubTap(hub_mod, pub)
        corr = Correlator(rust, tap)
        replicas.start()
        corr.wait(lambda p: p["replicas"] == [], "empty list")

        a, b, c = ("tcp://10.0.0.1:7000", 0, 2), ("tcp://10.0.0.2:7000", 0, 5), ("tcp://10.0.1.1:7000", 1, 0)
        replicas.set(coords[0].router_zmq_addr, {r[0]: (r[1], "up", r[2]) for r in (a, b, c)})
        corr.wait(lambda p: up_set(p) == sorted([a, b, c]), "three UP replicas over two stages")

        replicas.set(coords[0].router_zmq_addr, {a[0]: (0, "up", 2), b[0]: (0, "down", 5), c[0]: (1, "up", 0)})
        corr.wait(lambda p: up_set(p) == sorted([a, c]) and len(p["replicas"]) == 2, "removal of one replica")

        replicas.set(None, {})
        coords.pop().close()
        rust.expect(lambda e: corr.observe(e) == "disconnected", "disconnect after coordinator close")
        coords.append(OmniCoordinator("tcp://127.0.0.1:0", pub, heartbeat_timeout=HEARTBEAT_TIMEOUT))
        assert coords[0].pub_zmq_addr == pub
        recovered = (b[0], b[1], 17)
        replicas.set(coords[0].router_zmq_addr, {r[0]: (r[1], "up", r[2]) for r in (a, recovered)})
        corr.wait(lambda p: up_set(p) == sorted([a, recovered]), "new publication after restart, removed replica back")

        common, n_rust, n_py = corr.compare_all()
        print(f"PASS: {common} common digests fully equal (rust accepted {n_rust}, python {n_py})", flush=True)
    finally:
        replicas.stop_ev.set()
        if replicas.is_alive():
            replicas.join(timeout=3)
        if rust is not None:
            rust.stop()
        if tap is not None:
            tap.close()
        for c in coords:
            c.close()
        ctx.term()
    assert not replicas.err, replicas.err


if __name__ == "__main__":
    main()
