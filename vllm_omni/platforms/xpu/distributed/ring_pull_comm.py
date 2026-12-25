# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""K/V transport selection for the generic ring-attention loop.

``RingComm`` moves each hop's K/V with ``dist.batch_isend_irecv``, which is
inefficient on a single XPU host. That is harmless for the DeepSymm ring kernel
(``sycl_tla``), which does its own IPC inside the kernel, but every other ring
kernel -- the deepklox sage v3 rings in particular -- goes through the generic
loop in ``ring_flash_attn`` and waits on it.

Selected by ``VLLM_OMNI_RING_COMM_TRANSPORT``:

``xccl`` (default)
    ``RingComm``, unchanged. Nothing here runs until the variable is set.
``ipc_ce``
    DeepSymm's copy-engine IPC relay (``ring_ce_comm.DeepSymmCeRingComm``), a drop-in for
    ``RingComm``'s ``send_recv`` / ``commit`` / ``wait``. Push by default, pull with
    ``IPC_CE_WRITE=0``. Needs a deep_symm built with ring attention on every rank; without
    it, the ring stays on ``xccl`` with a warning.
``auto``
    Same as ``ipc_ce``, without the warning when it falls back.
``ipc_pull``
    Deprecated alias of ``ipc_ce``. The torch symmetric-memory pull this name used to
    select is gone: torch 2.15 broke its allocation on XPU, and its compute-engine signal
    kernels queued behind attention, while the copy-engine relay keeps the hop off the EUs.
"""

from __future__ import annotations

import os
import socket

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_omni.platforms.xpu.distributed import ring_ce_comm
from vllm_omni.platforms.xpu.distributed.ring_ce_comm import DeepSymmCeRingComm, _CeRingState

logger = init_logger(__name__)

RING_COMM_TRANSPORT_ENV = "VLLM_OMNI_RING_COMM_TRANSPORT"

TRANSPORT_XCCL = "xccl"
TRANSPORT_IPC_CE = "ipc_ce"
TRANSPORT_AUTO = "auto"
TRANSPORT_IPC_PULL = "ipc_pull"  # deprecated alias of ipc_ce
_CHOICES = (TRANSPORT_XCCL, TRANSPORT_IPC_CE, TRANSPORT_AUTO)

# group_name -> per-group relay state, or None (None == use RingComm)
_states: dict[str, _CeRingState | None] = {}


def requested_transport() -> str:
    """The configured transport name, lowercased. An unknown value falls back to xccl."""
    value = os.environ.get(RING_COMM_TRANSPORT_ENV, TRANSPORT_XCCL).strip().lower()
    if value == TRANSPORT_IPC_PULL:
        logger.warning_once(
            "%s=%s is deprecated: the torch symmetric-memory pull was removed. Using %s.",
            RING_COMM_TRANSPORT_ENV,
            value,
            TRANSPORT_IPC_CE,
        )
        return TRANSPORT_IPC_CE
    if value not in _CHOICES:
        logger.warning(
            "Unknown %s=%r; expected one of %s. Using %s.",
            RING_COMM_TRANSPORT_ENV,
            value,
            ", ".join(_CHOICES),
            TRANSPORT_XCCL,
        )
        return TRANSPORT_XCCL
    return value


@torch.compiler.disable
def _agree(group, world_size, ok: bool, reason: str) -> tuple[bool, str]:
    """Collective: one answer for the whole group, plus a same-host check.

    Every rank must pick the same transport.  A group where some ranks pull and others post
    p2p sends does not raise, it hangs, which is far worse than falling back.
    """
    info: list = [None] * world_size
    dist.all_gather_object(info, (ok, socket.gethostname(), reason), group=group)
    bad = [r for r, (o, _, _) in enumerate(info) if not o]
    if bad:
        return False, f"rank {bad[0]}: {info[bad[0]][2]}"
    hosts = {h for _, h, _ in info}
    if len(hosts) != 1:
        return False, f"the group spans hosts {sorted(hosts)}; IPC needs one host"
    return True, ""


def get_ring_pull_comm(group: dist.ProcessGroup | None) -> DeepSymmCeRingComm | None:
    """A copy-engine IPC comm for `group`, or None to use ``RingComm``.

    Kept out of dynamo, like the three per-hop methods: the ring loop runs inside the DiT's
    regional torch.compile, and tracing into the ProcessGroup or the DeepSymm relay raises
    UnsafeScriptObjectError. None of it is tensor math, so the graph break is free.

    Reads the variable before touching `group`, so the default costs one environment lookup
    and never calls into torch.distributed. Collective on the first call per group and cached
    after that. Every failure mode -- no DeepSymm relay, ranks on different hosts, an IPC
    handle exchange that raises on one rank -- resolves to None on *every* rank, because a
    group where some ranks push on the copy engine and others post xccl sends does not raise,
    it hangs.
    """
    choice = requested_transport()
    if choice == TRANSPORT_XCCL or group is None:
        return None

    key = group.group_name
    if key in _states:
        state = _states[key]
        return None if state is None else state.make_comm()

    rank, world_size = dist.get_rank(group), dist.get_world_size(group)
    state, reason = _build_ce_state(group, world_size)
    if state is None:
        if rank == 0 and choice != TRANSPORT_AUTO:
            logger.warning(
                "%s=%s requested but unavailable (%s); ring K/V stays on %s.",
                RING_COMM_TRANSPORT_ENV,
                choice,
                reason,
                TRANSPORT_XCCL,
            )
        _states[key] = None
        return None

    if rank == 0:
        logger.info(
            "Ring attention K/V transport: %s (DeepSymm L0 copy engine, %s mode).",
            TRANSPORT_IPC_CE,
            "push" if state.write else "pull",
        )
    _states[key] = state
    return state.make_comm()


def _build_ce_state(group: dist.ProcessGroup, world_size: int) -> tuple[_CeRingState | None, str]:
    """Collective: a DeepSymm CE relay state on every rank, or None on every rank."""
    ok, reason = ring_ce_comm.probe()
    if ok and world_size < 2:
        ok, reason = False, "the group has fewer than 2 ranks"
    ok, reason = _agree(group, world_size, ok, reason)
    if not ok:
        return None, reason
    state: _CeRingState | None = None
    err = ""
    try:
        state = _CeRingState(group)
        state.warm_up()
    except Exception as exc:  # noqa: BLE001 - agreed collectively just below
        err = f"{type(exc).__name__}: {exc}"
        state = None
    ok, reason = _agree(group, world_size, state is not None, err)
    # A relay built on some ranks only is left to DeepSymm's teardown: closing it here
    # would wait on ranks that never built one.
    return (state if ok else None), reason


def release_all() -> None:
    """Orderly teardown of every ring relay. Collective: every rank must call it."""
    for key in list(_states):
        state = _states.pop(key, None)
        if state is not None:
            state.release()


def allocated_bytes() -> int:
    """Device bytes held by live ring relays in this process, for a memory budget."""
    return sum(s.allocated_bytes() for s in _states.values() if s is not None)
