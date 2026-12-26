# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight transfers for the opt-in Vidu S3 Pro TP4 profile.

Only immutable checkpoint buffers may survive the lifetime of a stage.
Runtime KV, generated latents and prompt-dependent state stay with the model.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist
from torch import Tensor, nn

_MIB = 1 << 20
_CHUNK_BYTES = 4 * _MIB
MIN_STAGED_BYTES = 256 * 1024


def select_experts(buffers: Iterable[tuple[str, Tensor]], budget: int) -> dict[str, Tensor]:
    """Keep a bounded prefix of complete packed expert buffers in checkpoint order."""
    selected = {}
    for name, tensor in buffers:
        if ".x_mlp.experts.linear_fc" not in name or not name.endswith((".weight", ".group_scale")):
            continue
        if tensor.dtype != torch.uint8 or not tensor.is_contiguous():
            raise ValueError(f"Expected contiguous packed W4A8 expert data for {name}")
        if tensor.untyped_storage().nbytes() != tensor.nbytes:
            raise ValueError(f"Expected independently allocated expert data for {name}")
        if tensor.nbytes > budget:
            break
        selected[name] = tensor.detach()
        budget -= tensor.nbytes
    return selected


class _Upload:
    """Stage a CPU checkpoint through two pinned slots on the current device stream."""

    def __init__(self, device: torch.device):
        self.device = device
        self.slots = torch.empty((2, _CHUNK_BYTES), dtype=torch.uint8, device="cpu", pin_memory=True)
        self.events = [torch.Event(device=device), torch.Event(device=device)]
        self.copies = 0

    def __call__(self, tensor: Tensor) -> Tensor:
        if tensor.device.type != "cpu":
            return tensor
        if tensor.nbytes < MIN_STAGED_BYTES or not tensor.is_contiguous():
            return tensor.to(self.device, non_blocking=True)
        result = torch.empty_like(tensor, device=self.device)
        source = tensor.detach().view(torch.uint8).view(-1)
        target = result.view(torch.uint8).view(-1)
        for offset in range(0, source.numel(), _CHUNK_BYTES):
            index = self.copies % len(self.events)
            if self.copies >= len(self.events):
                self.events[index].synchronize()
            chunk = source[offset : offset + _CHUNK_BYTES]
            slot = self.slots[index, : chunk.numel()]
            slot.copy_(chunk)
            target[offset : offset + chunk.numel()].copy_(slot, non_blocking=True)
            self.events[index].record()
            self.copies += 1
        return result


@torch.no_grad()
def upload(module: nn.Module, device: torch.device) -> None:
    """Complete all copies, including the last two pinned chunks, before returning."""
    transfer = _Upload(device)
    try:
        module._apply(transfer)
    finally:
        torch.accelerator.current_stream(device).synchronize()


class _RankStatus:
    """One CPU status word shared by the nested calls of an eager TP4 forward."""

    def __init__(self, group: dist.ProcessGroup):
        self.group = group
        self.failed = torch.zeros(1, device="cpu", dtype=torch.int32)

    def check(self, operation: str) -> None:
        dist.all_reduce(self.failed, group=self.group)
        if self.failed.item():
            raise RuntimeError(f"Vidu S3 {operation} failed on another TP rank")

    def report(self) -> None:
        if not self.failed.item():
            self.failed.fill_(1)
            dist.all_reduce(self.failed, group=self.group)


_step: ContextVar[_RankStatus | None] = ContextVar("vidu_tp4_step", default=None)


@contextmanager
def tp4_step(cpu_group: dist.ProcessGroup | None, operation: str) -> Iterator[None]:
    """Cover local work between device collectives, including calls into shared layers.

    A rank leaving early reports failure at the same Gloo reduction its peers
    enter before their next collective (or at the end of this step). Only the
    outermost scope checks on return. Never span a device collective without
    a matching rank_local or before_collective check immediately before it.
    """
    if cpu_group is None or _step.get() is not None:
        yield
        return
    token = _step.set(_RankStatus(cpu_group))
    try:
        with rank_local(cpu_group, operation):
            yield
    finally:
        _step.reset(token)


def before_collective(operation: str) -> None:
    """Check after preparing all send and receive buffers in a TP4 step."""
    status = _step.get()
    if status is not None:
        status.check(operation)


@contextmanager
def rank_local(cpu_group: dist.ProcessGroup | None, operation: str) -> Iterator[None]:
    """Publish synchronous local failures, preserving the original error.

    Shared layers inherit the active step's Gloo group, including on fallback
    paths. Outside a step only an explicit CPU group enables the check.
    """
    status = _step.get()
    if status is None:
        if cpu_group is None:
            yield
            return
        status = _RankStatus(cpu_group)
    try:
        yield
    except Exception:
        status.report()
        raise
    else:
        status.check(operation)
