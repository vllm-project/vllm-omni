# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU test: the ``ipc_ce`` hop protocol neither deadlocks nor overwrites a slot still in use.

Unlike ``test_ring_ce_comm`` (ranks in lockstep, no-op handshakes), every rank here is its own
thread with its own fake GPU: a worker thread that runs the rank's "kernels" (the quantize that
fills the outgoing K/V, the attention that reads a hop's block) later than the host enqueued
them, after random delays. The ready/free tickets block like DeepSymm's ``RingControl`` (one
value per (rank, slot), waited on with ``>=``) and the fake relay follows DeepSymm's
``_IpcPayloadCache``: a slot is reused only after the event recorded for its last reader, and a
copy runs on the host the moment it is submitted. So

* a cycle of waits between ranks shows up as a timeout instead of a passing lockstep run;
* a peer writing a slot before its reader ran, or a copy reading K/V before the quantize
  wrote them, makes the attention see the wrong block.
"""

import random
import sys
import threading
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TIMEOUT_S = 20.0


def _slot_of_ticket(ticket, num_buffers):
    return (ticket - 1) % num_buffers


class _Gpu:
    """One rank's stream: runs submitted work in order on its own thread, each item late."""

    def __init__(self, rng: random.Random):
        self._rng = rng
        self._cv = threading.Condition()
        self._queue: list = []
        self.error: BaseException | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._queue or self._stop)
                if not self._queue:
                    return
                fn = self._queue.pop(0)
            threading.Event().wait(self._rng.random() * 1e-3)
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001 - reported by the rank thread
                self.error = self.error or exc

    def submit(self, fn):
        with self._cv:
            self._queue.append(fn)
            self._cv.notify_all()

    def event(self) -> threading.Event:
        done = threading.Event()
        self.submit(done.set)
        return done

    def synchronize(self):
        if not self.event().wait(TIMEOUT_S):
            raise TimeoutError("stream synchronize timed out")

    def stop(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()


class _Control:
    """DeepSymm RingControl: ready/free epochs per (owner rank, slot); store, wait for >=."""

    def __init__(self):
        self._cv = threading.Condition()
        self._v: dict = {}

    def _publish(self, kind, owner, slot, ticket):
        with self._cv:
            self._v[(kind, owner, slot)] = ticket
            self._cv.notify_all()

    def _wait(self, kind, owner, slot, ticket):
        with self._cv:
            if not self._cv.wait_for(lambda: self._v.get((kind, owner, slot), 0) >= ticket, TIMEOUT_S):
                raise TimeoutError(f"hang: {kind}[rank={owner}][slot={slot}] never reached ticket {ticket}")

    def publish_ready(self, owner, slot, ticket):
        self._publish("ready", owner, slot, ticket)

    def wait_ready(self, owner, slot, ticket):
        self._wait("ready", owner, slot, ticket)

    def publish_free(self, owner, slot, ticket):
        self._publish("free", owner, slot, ticket)

    def wait_free(self, owner, slot, ticket):
        self._wait("free", owner, slot, ticket)


def _make_fake_deepsymm(write: bool, direct_push: bool, gpus: dict, local: threading.local):
    registry: dict = {}  # (metadata, specs) -> (control, {rank: relay})
    lock = threading.Lock()

    class _Relay:
        def __init__(self, rank, world, specs, metadata):
            ((shape, dtype),) = specs
            self.rank, self.world_size = rank, world
            self.next_rank, self.prev_rank = (rank + 1) % world, (rank - 1) % world
            self.num_buffers = min(3, world - 1)
            self.staging_slot = self.num_buffers
            self.slots = [torch.full(shape, -1.0).to(dtype) for _ in range(self.num_buffers + 1)]
            for t in self.slots:
                # The ring's staging copy into a slot is a stream op; the copies below are CE.
                t.copy_ = lambda src, t=t: gpus[rank].submit(lambda: torch.Tensor.copy_(t, src))
            self.arena = torch.empty(0, dtype=torch.uint8)
            self.slot_compute_done: list = [None] * (self.num_buffers + 1)
            self.slot_export_ticket: list = [None] * (self.num_buffers + 1)
            self.epoch = 0
            with lock:
                self.control, self.peers = registry.setdefault((metadata, specs), (_Control(), {}))
                self.peers[rank] = self

        # -- same logic as deep_symm.ring_attn.ring_attn._IpcPayloadCache
        def acquire_local_slot(self, slot):
            done = self.slot_compute_done[slot]
            if done is not None:
                if not done.wait(TIMEOUT_S):
                    raise TimeoutError(f"rank {self.rank}: slot {slot} compute never finished")
                self.slot_compute_done[slot] = None
            ticket = self.slot_export_ticket[slot]
            if ticket is not None:
                self.control.wait_free(self.rank, _slot_of_ticket(ticket, self.num_buffers), ticket)
                self.slot_export_ticket[slot] = None

        def acquire_pass(self):
            self.epoch += 1
            self.acquire_local_slot(self.staging_slot)
            return (self.epoch - 1) * (self.world_size - 1)

        def end_pass(self, failed=False):
            assert not failed

        def source_slot(self, pass_base, step):
            return self.staging_slot if step == 0 else _slot_of_ticket(pass_base + step, self.num_buffers)

        def publish_source(self, source_slot, ticket):
            control_slot = _slot_of_ticket(ticket, self.num_buffers)
            if ticket - self.num_buffers > 0:
                self.control.wait_free(self.rank, control_slot, ticket - self.num_buffers)
            assert self.slot_export_ticket[source_slot] is None
            self.slot_export_ticket[source_slot] = ticket
            self.control.publish_ready(self.rank, control_slot, ticket)

        def slot_payloads(self, slot):
            return (self.slots[slot],)

        def pull_payloads(self, peer_source_slot, local_dest_slot):
            torch.Tensor.copy_(self.slots[local_dest_slot], self.peers[self.prev_rank].slots[peer_source_slot])
            return []

        def record_local_consumer(self, slot):
            assert self.slot_compute_done[slot] is None, f"slot {slot} still tracks earlier compute"
            self.slot_compute_done[slot] = gpus[self.rank].event()

        @staticmethod
        def wait(pending):
            pass

    class _RelayCurrent(_Relay):
        def push_payloads(self, source_slot, source_payloads, peer_dest_slot):
            src = self.slots[source_slot] if source_slot is not None else source_payloads[0]
            torch.Tensor.copy_(self.peers[self.next_rank].slots[peer_dest_slot], src)
            return []

    class _RelayOlder(_Relay):
        def push_payloads(self, local_source_slot, peer_dest_slot):
            torch.Tensor.copy_(self.peers[self.next_rank].slots[peer_dest_slot], self.slots[local_source_slot])
            return []

    relay_cls = _RelayCurrent if direct_push else _RelayOlder

    def get_relay(group, specs, device, metadata, reuse_cache):
        with lock:
            existing = registry.get((metadata, specs), (None, {}))[1].get(group.rank)
        return existing or relay_cls(group.rank, group.world_size, specs, metadata)

    ds_ring: Any = types.ModuleType("deep_symm.ring_attn.ring_attn")
    ds_ring._IpcPayloadCache = relay_cls
    ds_ring._slot_of_ticket = _slot_of_ticket
    ds_ring._ipc_ce_write_enabled = lambda: write
    ds_ring._get_payload_cache_for_specs = get_relay
    return ds_ring


def _block(src_rank, lane, pass_idx, shape, dtype):
    return torch.full(shape, float(src_rank * 10 + lane + pass_idx * 20 % 200)).to(dtype)


@pytest.mark.parametrize("world", [2, 3, 4, 8])
@pytest.mark.parametrize(
    "write, direct_push",
    [(True, True), (True, False), (False, True)],
    ids=["push-current", "push-older", "pull"],
)
def test_ipc_ce_ring_free_running_ranks(monkeypatch: pytest.MonkeyPatch, world, write, direct_push):
    local = threading.local()
    gpus = {r: _Gpu(random.Random(1000 * world + r)) for r in range(world)}
    ds_ring = _make_fake_deepsymm(write, direct_push, gpus, local)
    pkg: Any = types.ModuleType("deep_symm")
    sub: Any = types.ModuleType("deep_symm.ring_attn")
    pkg.ring_attn, sub.ring_attn = sub, ds_ring
    monkeypatch.setitem(sys.modules, "deep_symm", pkg)
    monkeypatch.setitem(sys.modules, "deep_symm.ring_attn", sub)
    monkeypatch.setitem(sys.modules, "deep_symm.ring_attn.ring_attn", ds_ring)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: group.rank)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: group.world_size)
    monkeypatch.setattr(torch.xpu, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.xpu, "current_stream", lambda device=None: SimpleNamespace(synchronize=gpus[local.rank].synchronize)
    )
    from vllm_omni.platforms.xpu.distributed import ring_ce_comm as rcc

    passes = 8
    errors: list = []

    def rank_main(rank):
        local.rank = rank
        gpu = gpus[rank]
        try:
            st = rcc._CeRingState(SimpleNamespace(group_name="g", rank=rank, world_size=world))
            st.device = torch.device("cpu")
            for p in range(passes):
                seq = 6 if p % 2 == 0 else 4
                lanes = [((1, seq, 2, 4), torch.bfloat16), ((24,), torch.uint8), ((5,), torch.float32)]
                kv = [torch.empty(s, dtype=dt) for s, dt in lanes]

                def quantize(kv=kv, p=p, lanes=lanes):
                    for i, (s, dt) in enumerate(lanes):
                        kv[i].copy_(_block(rank, i, p, s, dt))

                gpu.submit(quantize)
                comm = st.make_comm()
                for step in range(world):
                    last = step + 1 == world
                    if not last:
                        nxt = [comm.send_recv(t) for t in kv]
                        comm.commit()

                    def attention(cur=list(kv), src=(rank - step) % world, p=p, step=step, lanes=lanes):
                        for i, (s, dt) in enumerate(lanes):
                            want = _block(src, i, p, s, dt)
                            assert torch.equal(cur[i].float(), want.float()), (
                                f"rank {rank} pass {p} step {step} lane {i}: got {cur[i].flatten()[0].item()}, "
                                f"want block of rank {src} ({want.flatten()[0].item()})"
                            )

                    gpu.submit(attention)
                    if not last:
                        comm.wait()
                        kv = nxt
            gpu.synchronize()
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=rank_main, args=(r,), daemon=True) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(3 * TIMEOUT_S)
    for g in gpus.values():
        g.stop()
    assert not any(t.is_alive() for t in threads), "a rank thread never finished: ring deadlock"
    errors += [g.error for g in gpus.values() if g.error is not None]
    assert not errors, errors[0]
