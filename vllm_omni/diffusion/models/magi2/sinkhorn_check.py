# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Collect Sinkhorn failures for one MAGI-2 transformer forward."""

import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NoReturn

import torch
import torch.distributed as dist

from .parallel import Magi2ParallelGroup

logger = logging.getLogger(__name__)
_EXIT_TIMEOUT_S = 60.0
_invalid: ContextVar[torch.Tensor | None] = ContextVar("magi2_sinkhorn_invalid", default=None)


def sinkhorn_result_usable(result: torch.Tensor) -> bool:
    """Defer the host read only when a caller will validate the whole prediction."""
    finite = torch.isfinite(result).all()
    flag = _invalid.get()
    if flag is None:
        return bool(finite.item())
    flag.logical_or_(~finite)
    return True


def retire_sinkhorn_worker(group: Magi2ParallelGroup, exc: Exception) -> NoReturn:
    """Exit a failed replica member without issuing another collective."""
    watchdog = threading.Timer(_EXIT_TIMEOUT_S, os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    logger.exception("MAGI-2 sampling step failed on rank %d", group.rank)
    raise SystemExit(70) from exc


@contextmanager
def check_sinkhorn_step(device: torch.device, group: Magi2ParallelGroup) -> Iterator[None]:
    """Reject the entire prediction before CFG or scheduler state can consume it."""
    distributed = group.world_size > 1
    try:
        flag = torch.zeros((), device=device, dtype=torch.bool)
        token = _invalid.set(flag)
        try:
            yield
        finally:
            _invalid.reset(token)

        if distributed:
            flag = flag.to(torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.group)
        invalid = flag.item()
    except Exception as exc:
        if not distributed:
            raise
        retire_sinkhorn_worker(group, exc)

    if invalid:
        raise FloatingPointError("MAGI-2 Sinkhorn produced non-finite values; discarding the denoising step")
