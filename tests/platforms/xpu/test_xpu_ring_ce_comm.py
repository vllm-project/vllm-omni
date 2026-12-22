# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU test of the ``ipc_ce`` hop protocol in ``ring_ce_comm``.

DeepSymm's relay is replaced by an in-process fake with the same method surface: every rank
lives in this process, the handshakes are no-ops, and a push/pull copies straight between the
fake arenas. The ranks run in lockstep (all ``send_recv``, all ``commit``, attention, all
``wait``), which is enough to check that each hop reads and writes the slots DeepSymm's ticket
protocol prescribes, that every rank sees every other rank's block in ring order, and that
both relay generations (``push_payloads`` with and without caller-owned payloads) and pull
mode deliver the same data.
"""

import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _slot_of_ticket(ticket, num_buffers):
    return (ticket - 1) % num_buffers


class _NoopControl:
    def publish_free(self, *a):
        pass

    def wait_free(self, *a):
        pass

    def publish_ready(self, *a):
        pass

    def wait_ready(self, *a):
        pass


def _make_fake_deepsymm(write: bool, direct_push: bool):
    relays: dict = {}  # (metadata, specs) -> {rank: relay}

    class _Relay:
        def __init__(self, group, specs, metadata):
            ((shape, dtype),) = specs
            self.rank, self.world_size = group.rank, group.world_size
            self.next_rank = (self.rank + 1) % self.world_size
            self.prev_rank = (self.rank - 1) % self.world_size
            self.num_buffers = min(3, self.world_size - 1)
            self.staging_slot = self.num_buffers
            self.slots = [torch.full(shape, -1.0).to(dtype) for _ in range(self.num_buffers + 1)]
            self.arena = torch.empty(0, dtype=torch.uint8)
            self.control = _NoopControl()
            self.epoch = 0
            self.open = False
            self.peers = relays.setdefault((metadata, specs), {})
            self.peers[self.rank] = self

        def acquire_pass(self):
            assert not self.open, "pass lock already held"
            self.open = True
            self.epoch += 1
            return (self.epoch - 1) * (self.world_size - 1)

        def end_pass(self, failed=False):
            assert self.open and not failed
            self.open = False

        def acquire_local_slot(self, slot):
            pass

        def publish_source(self, slot, ticket):
            pass

        def record_local_consumer(self, slot):
            pass

        def slot_payloads(self, slot):
            return (self.slots[slot],)

        def source_slot(self, pass_base, step):
            return self.staging_slot if step == 0 else _slot_of_ticket(pass_base + step, self.num_buffers)

        def pull_payloads(self, peer_source_slot, local_dest_slot):
            self.slots[local_dest_slot].copy_(self.peers[self.prev_rank].slots[peer_source_slot])
            return []

        @staticmethod
        def wait(pending):
            pass

    def push_payloads_current(self, source_slot, source_payloads, peer_dest_slot):
        src = self.slots[source_slot] if source_slot is not None else source_payloads[0]
        self.peers[self.next_rank].slots[peer_dest_slot].copy_(src)
        return []

    def push_payloads_older(self, local_source_slot, peer_dest_slot):
        self.peers[self.next_rank].slots[peer_dest_slot].copy_(self.slots[local_source_slot])
        return []

    setattr(_Relay, "push_payloads", push_payloads_current if direct_push else push_payloads_older)

    ds_ring: Any = types.ModuleType("deep_symm.ring_attn.ring_attn")
    ds_ring._IpcPayloadCache = _Relay
    ds_ring._slot_of_ticket = _slot_of_ticket
    ds_ring._ipc_ce_write_enabled = lambda: write
    ds_ring._get_payload_cache_for_specs = lambda group, specs, device, metadata, reuse_cache: (
        relays.get((metadata, specs), {}).get(group.rank) or _Relay(group, specs, metadata)
    )
    return ds_ring


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch):
    def install(write: bool, direct_push: bool):
        ds_ring = _make_fake_deepsymm(write, direct_push)
        pkg: Any = types.ModuleType("deep_symm")
        sub: Any = types.ModuleType("deep_symm.ring_attn")
        pkg.ring_attn, sub.ring_attn = sub, ds_ring
        monkeypatch.setitem(sys.modules, "deep_symm", pkg)
        monkeypatch.setitem(sys.modules, "deep_symm.ring_attn", sub)
        monkeypatch.setitem(sys.modules, "deep_symm.ring_attn.ring_attn", ds_ring)
        monkeypatch.setattr(dist, "get_rank", lambda group=None: group.rank)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: group.world_size)
        monkeypatch.setattr(torch.xpu, "current_device", lambda: 0)
        monkeypatch.setattr(torch.xpu, "current_stream", lambda device=None: SimpleNamespace(synchronize=lambda: None))

    return install


def _block(src_rank: int, lane: int, pass_idx: int, shape, dtype):
    # Values stay below 256, so they are exact in uint8 and bf16.
    return torch.full(shape, float(src_rank * 10 + lane + pass_idx * 20)).to(dtype)


@pytest.mark.parametrize("world", [2, 3, 4, 8])
@pytest.mark.parametrize(
    "write, direct_push",
    [(True, True), (True, False), (False, True)],
    ids=["push-current", "push-older", "pull"],
)
def test_ipc_ce_ring_delivers_every_block_in_ring_order(fake_env, world, write, direct_push):
    fake_env(write, direct_push)
    from vllm_omni.platforms.xpu.distributed import ring_ce_comm as rcc

    states = []
    for rank in range(world):
        st = rcc._CeRingState(SimpleNamespace(group_name="g", rank=rank, world_size=world))
        st.device = torch.device("cpu")
        states.append(st)
    assert all(st.direct_push == direct_push for st in states)

    # Four lanes, like the packed sage v3 payload; two shapes alternate so several relays exist.
    for p in range(6):
        seq = 6 if p % 2 == 0 else 4
        lanes = [
            ((1, seq, 2, 4), torch.bfloat16),
            ((1, seq, 2, 4), torch.bfloat16),
            ((24,), torch.uint8),
            ((5,), torch.float32),
        ]
        kv = [[_block(r, i, p, s, dt) for i, (s, dt) in enumerate(lanes)] for r in range(world)]
        comms = [st.make_comm() for st in states]
        for step in range(world):
            last = step + 1 == world
            if not last:
                nxt = [[comms[r].send_recv(t) for t in kv[r]] for r in range(world)]
                for r in range(world):
                    comms[r].commit()
            for r in range(world):  # the "attention" reads this hop's block
                src = (r - step) % world
                for i, (s, dt) in enumerate(lanes):
                    assert torch.equal(kv[r][i].float(), _block(src, i, p, s, dt).float()), (p, step, r, i)
            if not last:
                for r in range(world):
                    comms[r].wait()
                kv = nxt
        assert all(st.open_pass is None for st in states)


def test_ipc_ce_rejects_a_foreign_tensor_after_the_first_hop(fake_env):
    fake_env(True, True)
    from vllm_omni.platforms.xpu.distributed import ring_ce_comm as rcc

    states = [rcc._CeRingState(SimpleNamespace(group_name="g", rank=r, world_size=3)) for r in range(3)]
    for st in states:
        st.device = torch.device("cpu")
    comms = [st.make_comm() for st in states]
    k = [torch.zeros(4) for _ in range(3)]
    nxt = [comms[r].send_recv(k[r]) for r in range(3)]
    for c in comms:
        c.commit()
    for c in comms:
        c.wait()
    assert nxt[0].shape == k[0].shape
    with pytest.raises(RuntimeError, match="tensors received on the hop before"):
        comms[0].send_recv(torch.zeros(4))
