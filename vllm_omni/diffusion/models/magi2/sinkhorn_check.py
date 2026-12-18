# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Collect Sinkhorn failures for one MAGI-2 transformer forward."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist

from .parallel import Magi2ParallelGroup

_invalid: ContextVar[torch.Tensor | None] = ContextVar("magi2_sinkhorn_invalid", default=None)


def sinkhorn_result_usable(result: torch.Tensor) -> bool:
    """Defer the host read only when a caller will validate the whole prediction."""
    finite = torch.isfinite(result).all()
    flag = _invalid.get()
    if flag is None:
        return bool(finite.item())
    flag.logical_or_(~finite)
    return True


@contextmanager
def check_sinkhorn_step(device: torch.device, group: Magi2ParallelGroup) -> Iterator[None]:
    """Reject the entire prediction before CFG or scheduler state can consume it."""
    flag = torch.zeros((), device=device, dtype=torch.bool)
    token = _invalid.set(flag)
    try:
        yield
    finally:
        _invalid.reset(token)

    # Vote even when this rank skipped the vendor kernel. Peers may have used it.
    if group.world_size > 1:
        flag = flag.to(torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.group)
    if flag.item():
        raise FloatingPointError("MAGI-2 Sinkhorn produced non-finite values; discarding the denoising step")
