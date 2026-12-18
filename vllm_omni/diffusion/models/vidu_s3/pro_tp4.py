# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Collectives for the Vidu S3 Pro four-rank sequence and head layouts."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist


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
