# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Live interop: pinned Python OmniCoordinator (PUB) -> Rust coord_subscriber (SUB).

Run with `python3 -I coord_interop.py --subscriber <path>`; needs env OMNI_SRC
pointing at the pinned upstream tree (containing vllm_omni/). Only
messages.py and omni_coordinator.py are imported, under a synthetic package
name, so the package __init__ (and the rest of vllm_omni) is never executed.
Upstream files are only read.
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import types
from dataclasses import asdict

import zmq

STEP_TIMEOUT = 8.0
MAX_AGE_MS = 2500


def load_pinned_coordinator():
    src = os.environ.get("OMNI_SRC")
    if not src:
        sys.exit("OMNI_SRC not set")
    pkg_dir = os.path.join(src, "vllm_omni", "distributed", "omni_coordinator")
    if not os.path.isfile(os.path.join(pkg_dir, "omni_coordinator.py")):
        sys.exit(f"pinned coordinator not found under {pkg_dir}")
    pkg = types.ModuleType("_pinned_omni_coord")
    pkg.__path__ = [pkg_dir]
    sys.modules[pkg.__name__] = pkg
    import importlib

    mod = importlib.import_module("_pinned_omni_coord.omni_coordinator")
    assert not any(m == "vllm_omni" or m.startswith("vllm_omni.") for m in sys.modules), "isolation broken"
    assert "_pinned_omni_coord.load_balancer" not in sys.modules
    return mod.OmniCoordinator


class Sub:
    """A running Rust subscriber with a line queue."""

    def __init__(self, exe, endpoint, name, max_age_ms=None):
        self.name = name
        self.proc = subprocess.Popen(
            [exe, endpoint] + ([str(max_age_ms)] if max_age_ms is not None else []),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.q = queue.Queue()
        self.last_snapshot_digest = None
        self.last_state = None
        self.forbid_snapshots = False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for raw in self.proc.stdout:
            self.q.put(raw)
        self.q.put(None)

    def expect(self, pred, what, timeout=STEP_TIMEOUT):
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise AssertionError(f"[{self.name}] timeout waiting for {what}")
            try:
                raw = self.q.get(timeout=left)
            except queue.Empty:
                continue
            if raw is None:
                raise AssertionError(f"[{self.name}] subscriber exited waiting for {what} (rc={self.proc.poll()})")
            ev = json.loads(raw)
            self.check_invariants(ev)
            if ev["event"] == "snapshot":
                self.last_snapshot_digest = ev["digest"]
            if pred(ev):
                print(f"[{self.name}] ok: {what}: {ev['event']}/{ev['state']}", flush=True)
                return ev

    def check_invariants(self, ev):
        e, st = ev["event"], ev["state"]
        if e == "error":
            raise AssertionError(f"[{self.name}] subscriber error: {ev}")
        assert ev["routable"] == (st == "fresh"), ev
        if st == "fresh" and self.last_state != "fresh":
            assert e == "snapshot", (self.last_state, ev)
        self.last_state = st
        if e == "snapshot" and self.forbid_snapshots:
            raise AssertionError(f"[{self.name}] snapshot leaked while publications were dropped: {ev}")
        if e == "snapshot":
            assert st == "fresh", ev
        if e == "disconnected":
            assert st in ("invalidated", "startup") and not ev["routable"], ev
        if e == "rejected":
            assert ev["digest"] == self.last_snapshot_digest, ev

    def stop(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
            self.proc.wait()


class PublishGate:
    """Test seam on one coordinator instance: while held, every publication the
    periodic loop attempts is recorded and dropped. It reports success so the
    coordinator does not retry, like a PUB frame lost without notice; only the
    next keepalive rebroadcast can repair the subscriber afterwards."""

    def __init__(self, coord):
        self._coord = coord
        self._orig = coord.publish_replica_list_update
        self._cv = threading.Condition()
        self._held = False
        self.dropped = []
        coord.publish_replica_list_update = self._publish

    def _publish(self):
        with self._cv:
            if self._held:
                self.dropped.append(asdict(self._coord.get_active_replicas()))
                self._cv.notify_all()
                return True
        return self._orig()

    def hold(self):
        with self._cv:
            self._held = True

    def release(self):
        with self._cv:
            self._held = False

    def wait_dropped(self, pred, what, timeout=STEP_TIMEOUT):
        with self._cv:
            ok = self._cv.wait_for(lambda: any(pred(p) for p in self.dropped), timeout)
        assert ok, f"timeout waiting for dropped publication: {what}"
        print(f"[gate] ok: dropped publication: {what}", flush=True)


class Injector:
    """Background thread: malformed frames on the real PUB socket plus replica
    heartbeats (own DEALER), so replicas do not time out while the gate holds."""

    def __init__(self, ctx, coord, heartbeat_addrs, period=0.2):
        self._stop = threading.Event()
        self._err = []
        self._t = threading.Thread(target=self._run, args=(ctx, coord, heartbeat_addrs, period), daemon=True)
        self._t.start()

    def _run(self, ctx, coord, addrs, period):
        dealer = ctx.socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        try:
            dealer.connect(coord.router_zmq_addr)
            while True:
                for addr in addrs:
                    dealer.send(replica_event(addr, "up", event_type="heartbeat"))
                with coord._pub_lock:
                    coord._pub.send(b'{"replicas": [', flags=zmq.NOBLOCK)
                if self._stop.wait(period):
                    break
        except Exception as e:
            self._err.append(e)
        finally:
            dealer.close()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=3)
        assert not self._t.is_alive() and not self._err, self._err


def ups(ev, stage=None):
    return [r for r in ev.get("replicas", []) if r["status"] == "up" and (stage is None or r["stage_id"] == stage)]


def replica_event(input_addr, status, stage_id=0, event_type="update"):
    return json.dumps(
        {
            "input_addr": input_addr,
            "output_addr": input_addr.replace("tcp://", "tcp://out-"),
            "stage_id": stage_id,
            "event_type": event_type,
            "status": status,
            "queue_length": 0,
        }
    ).encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subscriber", required=True)
    args = ap.parse_args()

    OmniCoordinator = load_pinned_coordinator()
    ctx = zmq.Context()
    subs = []
    coords = []
    try:
        coord = OmniCoordinator("tcp://127.0.0.1:0", "tcp://127.0.0.1:0", heartbeat_timeout=2.0)
        coords.append(coord)
        gate = PublishGate(coord)
        pub_addr = coord.pub_zmq_addr
        print(f"coordinator pub={pub_addr} router={coord.router_zmq_addr}", flush=True)
        time.sleep(0.3)

        a = Sub(args.subscriber, pub_addr, "A", max_age_ms=MAX_AGE_MS)
        subs.append(a)
        a.expect(lambda e: e["event"] == "started" and e["state"] == "startup", "startup state")
        a.expect(lambda e: e["event"] == "snapshot" and e["replicas"] == [], "valid empty list")

        dealer = ctx.socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.connect(coord.router_zmq_addr)
        dealer.send(replica_event("tcp://10.0.0.1:7000", "up"))
        a.expect(lambda e: e["event"] == "snapshot" and len(ups(e, 0)) == 1, "stage0 replica UP")

        b = Sub(args.subscriber, pub_addr, "B")
        subs.append(b)
        b.expect(lambda e: e["event"] == "snapshot" and len(ups(e, 0)) == 1, "late joiner sees UP replica")
        b.stop()

        with coord._pub_lock:
            coord._pub.send(b"not json")
            coord._pub.send(b'{"replicas": [], "timestamp": 1.0, "unexpected": true}')
        a.expect(lambda e: e["event"] == "rejected", "garbage rejected")
        a.expect(lambda e: e["event"] == "rejected", "unexpected field rejected")

        gate.hold()
        injector = Injector(ctx, coord, ["tcp://10.0.0.1:7000", "tcp://10.0.0.3:7000"])
        try:
            a.expect(lambda e: e["event"] == "rejected" and e["state"] == "stale", "stale during malformed frames")
            a.forbid_snapshots = True
            dealer.send(replica_event("tcp://10.0.0.3:7000", "up"))
            gate.wait_dropped(
                lambda p: any(r["input_addr"] == "tcp://10.0.0.3:7000" for r in p["replicas"]),
                "membership update with 10.0.0.3",
            )
            a.expect(lambda e: e["event"] == "rejected" and e["state"] == "stale", "still stale after dropped update")
            a.forbid_snapshots = False
            gate.release()
            ev = a.expect(lambda e: e["event"] == "snapshot", "recovery via periodic full snapshot")
            assert [r["input_addr"] for r in ups(ev, 0)] == ["tcp://10.0.0.1:7000", "tcp://10.0.0.3:7000"], ev
        finally:
            injector.stop()

        dealer.send(replica_event("tcp://10.0.0.1:7000", "down"))
        dealer.send(replica_event("tcp://10.0.0.3:7000", "down"))
        a.expect(lambda e: e["event"] == "snapshot" and e["replicas"] == [], "empty after DOWN")
        dealer.close()

        coord.close()
        coords.remove(coord)
        a.expect(lambda e: e["event"] == "disconnected", "disconnect detected")

        coord2 = OmniCoordinator("tcp://127.0.0.1:0", pub_addr, heartbeat_timeout=2.0)
        coords.append(coord2)
        assert coord2.pub_zmq_addr == pub_addr
        dealer = ctx.socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.connect(coord2.router_zmq_addr)
        dealer.send(replica_event("tcp://10.0.0.2:7000", "up", stage_id=1))
        a.expect(lambda e: e["event"] == "connected" and not e["routable"], "reconnected, still invalidated", 15)
        ev = a.expect(lambda e: e["event"] == "snapshot", "fresh snapshot after reconnect")
        if not ups(ev, 1):
            ev = a.expect(lambda e: e["event"] == "snapshot" and len(ups(e, 1)) == 1, "stage1 replica after reconnect")
        assert [r["input_addr"] for r in ev["replicas"]] == ["tcp://10.0.0.2:7000"], ev
        dealer.close()
        print("PASS", flush=True)
    finally:
        for s in subs:
            s.stop()
        for c in coords:
            c.close()
        ctx.term()


if __name__ == "__main__":
    main()
