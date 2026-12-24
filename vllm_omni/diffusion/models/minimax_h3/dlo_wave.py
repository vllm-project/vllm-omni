# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Coordinate independent H3 requests that share DiT weight collectives."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch.distributed as dist

from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.errors import OmniClientError


class DLOWaveError(Exception):
    """A synchronized, request-scoped failure. The workers can serve the next wave."""


class DLOWave:
    """Each rank either joins the next weight collective or reports why it stopped."""

    def __init__(self) -> None:
        self.group = get_world_group().cpu_group
        self._in_checkpoint = False

    @contextmanager
    def run(self) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            # A rejected checkpoint already reached every rank. A second vote
            # would wait for peers that have left the wave.
            if not self._in_checkpoint:
                self.check("failed", error=exc)
            raise
        else:
            self.check("complete")

    def check(self, stage: str = "model evaluation", *plan: object, error: Exception | None = None) -> None:
        self._in_checkpoint = True
        status = "ready" if error is None else "invalid" if isinstance(error, ValueError) else "failed"
        local = (stage, plan, status)
        peers = [local] * dist.get_world_size(self.group)
        dist.all_gather_object(peers, local, group=self.group)
        if any(state == "failed" for _, _, state in peers):
            if status == "failed":
                return
            raise RuntimeError("MiniMax H3 DLO DP execution failed on another rank")
        if error is not None:
            if isinstance(error, OmniClientError):
                return
            raise DLOWaveError(str(error)) from error
        if any(state == "invalid" for _, _, state in peers):
            raise DLOWaveError("Another request in the MiniMax H3 DLO DP wave failed. Retry this request.")
        if any(peer != local for peer in peers):
            raise DLOWaveError(f"MiniMax H3 DLO DP wave has incompatible plans at {stage}")
        check_request_cancellation(synchronize=True)
        self._in_checkpoint = False
