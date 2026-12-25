# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``ipc_ce``: the ring-attention K/V ring on DeepSymm's copy-engine IPC relay.

Selected in ``ring_pull_comm`` with ``VLLM_OMNI_RING_COMM_TRANSPORT=ipc_ce`` (or ``auto``).
It needs no torch symmetric memory at all: it reuses the relay DeepSymm's own ring attention
moves K/V with (``deep_symm.ring_attn.ring_attn._IpcPayloadCache``) -- an explicitly owned
Level Zero arena exported over IPC, a POSIX-shm ``RingControl`` for the ready/free tickets,
and Level Zero copy-engine copies, so the hop never occupies the EUs the attention runs on.

Direction is DeepSymm's process-wide ``IPC_CE_WRITE``: ``1`` (default) pushes this rank's
block into the next rank's arena, ``0`` pulls the previous rank's block out of its arena.
Both the current relay and older ring builds (whose push only takes an arena slot) are
supported.

The relay is compiled only into deep_symm wheels built with ring attention
(``DEEPSYMM_ENABLE_RING_ATTN``); without it ``ipc_ce`` is unavailable and the selection in
``ring_pull_comm`` keeps the ring on ``xccl``.

Per hop, ``DeepSymmCeRingComm`` runs the same ticket protocol as one step of
``ring_attn_ipc_forward`` -- only split at ``send_recv`` (push: free the receive slot),
``commit`` (handshake + copy submit) and ``wait`` (copy completion + handshake), with the
caller's attention in between. Each tensor of a hop
(K and V, or the four packed sage v3 tensors) has its own relay, keyed by its position in the
hop and its shape/dtype, so every relay keeps DeepSymm's one-payload-layout contract. All of
the synchronization is on the host: a ring pass starts with one synchronize of the caller's
stream (the CE is not ordered after it otherwise), and ``wait`` blocks until the copies of
the hop have landed. The attention launched before ``wait`` keeps the GPU busy meanwhile.

Contract (the one the ring loops in ``ring_flash_attn`` and ``ring_pytorch_attn`` follow):

* every rank calls ``send_recv`` with the same shapes and dtypes in the same order, and a
  pass is ``world_size - 1`` hops of ``send_recv``\\* / ``commit`` / ``wait``;
* after the first hop of a pass, the tensors sent are the ones received on the hop before
  (they already sit in the relay arena, so nothing is copied);
* a tensor returned by ``send_recv`` lives in the arena and is only valid for the next hop.

A pass that raises midway poisons the relays it was using (DeepSymm refuses to reuse them),
so the next ring call on the group raises instead of exchanging garbage.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)

# Methods of DeepSymm's private relay this transport drives. A deep_symm without all of them
# is treated as having no relay rather than failing mid-pass.
_RELAY_METHODS = (
    "acquire_pass",
    "acquire_local_slot",
    "end_pass",
    "publish_source",
    "pull_payloads",
    "push_payloads",
    "record_local_consumer",
    "slot_payloads",
    "source_slot",
    "wait",
)
_RELAY_SYMBOLS = (
    "RingControl",
    "ring_attn_ipc_make_arena",
    "ring_attn_ipc_get_handle",
    "ring_attn_ipc_p2p_copy_from_peer_ptr",
    "ring_attn_ipc_p2p_copy_to_peer_ptr",
    "ring_attn_ipc_p2p_copy_wait",
)

# Part of every relay's layout key, so these never share a relay (or its POSIX shm control
# segment) with the DeepSymm ring kernel's own.
_METADATA_TAG = "vllm-omni-ring-kv"


def probe() -> tuple[bool, str]:
    """Local check that deep_symm carries the CE relay. Import-only, no allocation."""
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return False, "torch.xpu is not available"
    try:
        from deep_symm import _C
        from deep_symm.ring_attn import ring_attn as ds_ring
    except Exception as exc:  # noqa: BLE001 - any import failure means "no relay"
        return False, f"deep_symm is not importable: {type(exc).__name__}: {exc}"
    missing = [name for name in _RELAY_SYMBOLS if not hasattr(_C, name)]
    if missing:
        return False, f"deep_symm._C has no {missing[0]} (built without DEEPSYMM_ENABLE_RING_ATTN=1?)"
    relay = getattr(ds_ring, "_IpcPayloadCache", None)
    if relay is None or not hasattr(ds_ring, "_get_payload_cache_for_specs"):
        return False, "deep_symm.ring_attn has no _IpcPayloadCache relay"
    missing = [name for name in _RELAY_METHODS if not hasattr(relay, name)]
    if missing:
        return False, f"deep_symm's _IpcPayloadCache has no {missing[0]}(); this deep_symm is too old"
    return True, ""


class _Lane:
    """One tensor's slot in one hop."""

    __slots__ = ("relay", "pass_base", "source", "source_slot", "dest_slot", "ticket", "pending")

    def __init__(self, relay, pass_base, source, source_slot, dest_slot, ticket):
        self.relay = relay
        self.pass_base = pass_base
        self.source = source
        self.source_slot = source_slot
        self.dest_slot = dest_slot
        self.ticket = ticket
        self.pending: list[int] = []


class _CeRingState:
    """Relays and pass bookkeeping for one group, shared by every pass on it."""

    def __init__(self, group: dist.ProcessGroup) -> None:
        from deep_symm.ring_attn import ring_attn as ds_ring

        self._ds = ds_ring
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.write = ds_ring._ipc_ce_write_enabled()
        # Newer DeepSymm builds push a caller-owned tensor straight into the peer's slot
        # (push_payloads(source_slot, source_payloads, peer_dest_slot)); older ring builds
        # only push a local arena slot (push_payloads(source_slot, peer_dest_slot)), so
        # the first hop is staged like a pull first.
        self.direct_push = len(inspect.signature(ds_ring._IpcPayloadCache.push_payloads).parameters) == 4
        self.device = torch.device("xpu", torch.xpu.current_device())
        self._relays: dict[tuple, Any] = {}  # -> DeepSymm _IpcPayloadCache
        # (relay, slot) pairs read by the last hop of the previous pass. Their consumer, the
        # pass's final attention, is enqueued after the last wait(), so it is recorded when
        # the next pass starts -- an event recorded later on the same stream covers it.
        self.tail: list[tuple[Any, int]] = []
        # Relays of a pass that has acquired them and not finished yet.
        self.open_pass: list[tuple[Any, int]] | None = None

    def relay(self, index: int, t: torch.Tensor) -> Any:
        """Collective on first use per (index, shape, dtype): DeepSymm exchanges IPC handles."""
        key = (index, tuple(t.shape), t.dtype)
        relay = self._relays.get(key)
        if relay is None:
            relay = self._ds._get_payload_cache_for_specs(
                self.group,
                ((tuple(t.shape), t.dtype),),
                self.device,
                (_METADATA_TAG, index),
                reuse_cache=True,
            )
            self._relays[key] = relay
            logger.debug(
                "Ring ipc_ce relay %d %s %s: %.1f MiB",
                index,
                tuple(t.shape),
                t.dtype,
                relay.arena.numel() / 2**20,
            )
        return relay

    def warm_up(self) -> None:
        """Collective: build one tiny relay, so a rank whose IPC open fails is found at
        selection time rather than on the first ring hop."""
        self.relay(-1, torch.empty(256, dtype=torch.uint8, device=self.device))

    def allocated_bytes(self) -> int:
        """Device bytes held by this group's relay arenas, outside the caching allocator."""
        return sum(r.arena.numel() for r in self._relays.values() if getattr(r, "arena", None) is not None)

    def release(self) -> None:
        """Orderly teardown. Collective: only call it where every rank does.

        DeepSymm owns the arenas and tears every relay down together, its ring kernel's
        included, so this ends all of them.
        """
        if self._relays:
            self._ds.ring_attn_ipc_clear_cache()
            self._relays.clear()
        self.tail = []
        self.open_pass = None

    def make_comm(self) -> DeepSymmCeRingComm:
        return DeepSymmCeRingComm(self)


class DeepSymmCeRingComm:
    """``RingComm`` over DeepSymm's CE relay. Cheap to construct; see the module docstring."""

    name = "ipc_ce"

    def __init__(self, state: _CeRingState) -> None:
        self._st = state
        self.rank = state.rank
        self.world_size = state.world_size
        if state.open_pass is not None:
            # The previous pass raised between its first send_recv and its last wait. Its
            # relays may hold half-done tickets that the peers will never match, so DeepSymm
            # marks them failed and refuses them from now on.
            for relay, _ in state.open_pass:
                relay.end_pass(failed=True)
            state.open_pass = None
            raise RuntimeError(
                "Ring ipc_ce: the previous ring pass on this group was interrupted; its DeepSymm relays are "
                "poisoned and cannot be resumed. Restart, or run with VLLM_OMNI_RING_COMM_TRANSPORT=xccl."
            )
        for relay, slot in state.tail:
            relay.record_local_consumer(slot)
        state.tail = []
        self._hop = 0
        self._passes: list[tuple[Any, int]] = []
        self._lanes: list[_Lane] = []
        self._inflight = False

    @torch.compiler.disable
    def send_recv(self, to_send: torch.Tensor, recv_tensor: torch.Tensor | None = None) -> torch.Tensor:
        st = self._st
        if self._inflight:
            raise RuntimeError("Ring ipc_ce: send_recv() with a hop in flight; call wait() first")
        if recv_tensor is not None:
            raise NotImplementedError("Ring ipc_ce: recv_tensor is not supported")
        if self._hop >= self.world_size - 1:
            raise RuntimeError(f"Ring ipc_ce: a ring pass has {self.world_size - 1} hops; this is one more")

        index = len(self._lanes)
        if self._hop == 0:
            if not to_send.is_contiguous():
                to_send = to_send.contiguous()
            relay = st.relay(index, to_send)
            pass_base = relay.acquire_pass()
            self._passes.append((relay, pass_base))
            st.open_pass = self._passes
            if st.write and st.direct_push:
                # The CE pushes the caller's tensor itself; no staging copy.
                source_slot = None
            else:
                source_slot = relay.staging_slot
                relay.slot_payloads(source_slot)[0].copy_(to_send)
        else:
            if index >= len(self._passes):
                raise RuntimeError("Ring ipc_ce: more tensors in this hop than in the first one")
            relay, pass_base = self._passes[index]
            source_slot = relay.source_slot(pass_base, self._hop)
            staged = relay.slot_payloads(source_slot)[0]
            if to_send.data_ptr() != staged.data_ptr() or to_send.shape != staged.shape:
                raise RuntimeError(
                    "Ring ipc_ce: after the first hop, send_recv() must be given the tensors received on the "
                    "hop before, in the same order"
                )

        ticket = pass_base + self._hop + 1
        dest_slot = self._st._ds._slot_of_ticket(ticket, relay.num_buffers)
        if st.write:
            # Free the receive slot for the previous rank now rather than in commit(): on the
            # first hop this overlaps the previous pass's tail instead of following the stream
            # synchronize. Only local waits and a publish move here, never a wait on a peer.
            relay.acquire_local_slot(dest_slot)
            relay.control.publish_free(relay.rank, dest_slot, ticket)
        self._lanes.append(_Lane(relay, pass_base, to_send, source_slot, dest_slot, ticket))
        return relay.slot_payloads(dest_slot)[0]

    @torch.compiler.disable
    def commit(self) -> None:
        st = self._st
        if self._inflight:
            raise RuntimeError("Ring ipc_ce: commit called twice")
        if not self._lanes:
            raise RuntimeError("Ring ipc_ce: commit() with nothing to send")
        if len(self._lanes) != len(self._passes):
            raise RuntimeError("Ring ipc_ce: every hop of a pass must send the same tensors")
        if self._hop == 0:
            # The CE queue is not ordered after the caller's stream: whatever produced the
            # outgoing K/V (or the staging copies) has to be finished before any copy starts.
            torch.xpu.current_stream(st.device).synchronize()

        for lane in self._lanes:
            relay, slot, ticket = lane.relay, lane.dest_slot, lane.ticket
            if st.write:
                relay.control.wait_free(relay.next_rank, slot, ticket)
                if lane.source_slot is None:
                    lane.pending = relay.push_payloads(None, (lane.source,), slot)
                elif st.direct_push:
                    lane.pending = relay.push_payloads(lane.source_slot, None, slot)
                else:
                    lane.pending = relay.push_payloads(lane.source_slot, slot)
            else:
                relay.publish_source(lane.source_slot, ticket)
                relay.acquire_local_slot(slot)
                relay.control.wait_ready(relay.prev_rank, slot, ticket)
                lane.pending = relay.pull_payloads(lane.source_slot, slot)
        self._inflight = True

    @torch.compiler.disable
    def wait(self) -> None:
        st = self._st
        if not self._inflight:
            raise RuntimeError("Ring ipc_ce: wait called before commit")
        for lane in self._lanes:
            relay = lane.relay
            if lane.source_slot is not None:
                # This hop's attention, enqueued since commit(), reads the source slot.
                relay.record_local_consumer(lane.source_slot)
            relay.wait(lane.pending)
            if st.write:
                relay.control.publish_ready(relay.next_rank, lane.dest_slot, lane.ticket)
            else:
                relay.control.publish_free(relay.prev_rank, lane.dest_slot, lane.ticket)
        if st.write:
            # Only after every lane's ready is out: waiting per lane would hold lane i's
            # publish behind lane i-1's arrival, a wake-up chain across the ring on every hop.
            for lane in self._lanes:
                lane.relay.control.wait_ready(lane.relay.rank, lane.dest_slot, lane.ticket)

        self._hop += 1
        if self._hop == self.world_size - 1:
            st.tail = [(lane.relay, lane.dest_slot) for lane in self._lanes]
            for relay, _ in self._passes:
                relay.end_pass(False)
            st.open_pass = None
        self._lanes = []
        self._inflight = False
