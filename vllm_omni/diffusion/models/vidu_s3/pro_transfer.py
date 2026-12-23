# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight transfers for the opt-in Vidu S3 Pro TP4 profile.

Only immutable checkpoint buffers may survive the lifetime of a stage.
Runtime KV, generated latents and prompt-dependent state stay with the model.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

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


@contextmanager
def rank_local(cpu_group: dist.ProcessGroup | None, operation: str) -> Iterator[None]:
    """Report host-side failures to peers before their next device collective.

    Use the existing Gloo group so checking a small status word never drains
    the device stream. A failing rank keeps its original exception. Other
    profiles omit the group and perform no status exchange.
    """
    if cpu_group is None:
        yield
        return
    failed = torch.zeros(1, device="cpu", dtype=torch.int32)
    try:
        yield
    except Exception:
        failed.fill_(1)
        raise
    finally:
        dist.all_reduce(failed, group=cpu_group)
    if failed.item():
        raise RuntimeError(f"Vidu S3 {operation} failed on another TP rank")
