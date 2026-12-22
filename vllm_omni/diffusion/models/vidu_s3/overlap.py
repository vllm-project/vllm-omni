# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run the next chunk's backbone beside the current chunk's Refiner and VAE.

The backbone reads only its own low-resolution history, so chunk ``i + 1`` can
start as soon as chunk ``i`` leaves the backbone. ``BackboneLane`` launches it
from a second host thread on a second CUDA stream: while one model waits for a
collective, the device runs the other model's kernels.

Collectives of the two models use separate communicators, and every rank must
launch them in the same order. ``LaunchTurns`` fixes that order: exactly one
thread launches at a time, and the turn moves only after a fixed number of
blocks, never according to timing.

A rank-local failure leaves peers with collectives the failed rank never
launched. Every rank therefore votes on each overlapped step's outcome before it
waits on the device; if any rank failed, all ranks abort the backbone
communicator together and refuse further overlapped sessions.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import Tensor

from vllm_omni.diffusion.forward_context import (
    ForwardContext,
    get_forward_context,
    is_forward_context_available,
    thread_forward_context,
)
from vllm_omni.platforms import current_omni_platform

REFINER_SIDE = 0
BACKBONE_SIDE = 1

VOTE_TIMEOUT = timedelta(minutes=5)

_CURRENT = threading.local()


class ChunkOverlapAbortedError(RuntimeError):
    """An overlapped step failed on at least one rank."""


class LaunchTurns:
    """Strict alternation between the Refiner thread and the backbone thread.

    The turn moves once its holder has launched ``blocks_per_turn`` blocks. An
    eager model yields after every block and a segmented graph after every
    segment, so counting blocks keeps both sides launching the same share of
    their work per turn.
    """

    def __init__(self, blocks_per_turn: int = 1) -> None:
        self._condition = threading.Condition()
        self._running = [True, True]
        self._turn = REFINER_SIDE
        self._blocks_per_turn = blocks_per_turn
        # Each counter is touched only by the thread of its own side.
        self._launched = [0, 0]

    @contextmanager
    def hold(self, side: int) -> Iterator[None]:
        """Take part as ``side``; leaving hands every later turn to the other side."""
        with self._condition:
            self._condition.wait_for(lambda: self._turn == side)
        _CURRENT.turns = (self, side)
        try:
            yield
        finally:
            _CURRENT.turns = None
            with self._condition:
                self._running[side] = False
                self._turn = 1 - side
                self._condition.notify_all()

    def switch(self, side: int, blocks: int) -> None:
        self._launched[side] += blocks
        if self._launched[side] < self._blocks_per_turn:
            return
        self._launched[side] = 0
        with self._condition:
            if not self._running[1 - side]:
                return
            self._turn = 1 - side
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._turn == side)


def captures_allowed() -> bool:
    """Whether this thread may capture a graph: no other thread launches until it returns."""
    return getattr(_CURRENT, "turns", None) is None and not getattr(_CURRENT, "concurrent", False)


def yield_launch_turn(blocks: int = 1) -> None:
    """Record that ``blocks`` blocks were launched and hand over the turn when it is used up.

    Does nothing outside an overlapped chunk.
    """
    if current_omni_platform.is_graph_capturing():
        return
    current = getattr(_CURRENT, "turns", None)
    if current is not None:
        turns, side = current
        turns.switch(side, blocks)


class BackboneLane:
    """One host thread and one CUDA stream that own every backbone launch of a session.

    ``communicator`` is the backbone's private group, aborted when the ranks
    disagree; ``vote_group`` is a CPU group that every rank uses to agree on
    each step's outcome.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        communicator: dist.ProcessGroup | None = None,
        vote_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.communicator = communicator
        self.vote_group = vote_group
        self.aborted = False
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vidu-s3-backbone", initializer=self._bind_thread
        )

    def _bind_thread(self) -> None:
        if self.stream is not None:
            current_omni_platform.set_device(self.device)

    def submit(
        self,
        produce: Callable[[], Tensor],
        *,
        turns: LaunchTurns | None = None,
        inputs: tuple[Tensor, ...] = (),
        concurrent: bool = False,
    ) -> Future:
        """Launch ``produce`` after the work already queued on the caller's stream.

        ``inputs`` are tensors the caller may release before the lane is done.
        ``concurrent`` says the caller keeps launching work meanwhile without
        ``turns``, so ``produce`` must not capture graphs.
        """
        if self.aborted:
            raise ChunkOverlapAbortedError("Vidu S3 chunk overlap was aborted on every rank; restart the server")
        ready = None
        if self.stream is not None:
            ready = torch.cuda.current_stream(self.device).record_event()
            for tensor in inputs:
                if tensor.is_cuda:
                    tensor.record_stream(self.stream)
        context = get_forward_context() if is_forward_context_available() else None
        return self._executor.submit(self._run, produce, turns, ready, context, concurrent)

    def _run(
        self,
        produce: Callable[[], Tensor],
        turns: LaunchTurns | None,
        ready: torch.cuda.Event | None,
        context: ForwardContext | None,
        concurrent: bool,
    ) -> tuple[Tensor, torch.cuda.Event | None]:
        turn = nullcontext() if turns is None else turns.hold(BACKBONE_SIDE)
        _CURRENT.concurrent = concurrent
        try:
            with turn, torch.inference_mode(), thread_forward_context(context):
                if self.stream is None:
                    return produce(), None
                with torch.cuda.stream(self.stream):
                    self.stream.wait_event(ready)
                    window = produce()
                    return window, self.stream.record_event()
        finally:
            _CURRENT.concurrent = False

    def settle(self, step: Callable[[], object], *, pending: Future | None = None) -> object:
        """Run ``step`` and return its result only if it succeeded on every rank.

        Otherwise wait for ``pending`` to stop launching, abort the backbone
        communicator and raise :class:`ChunkOverlapAbortedError` on every rank.
        """
        if self.aborted:
            raise ChunkOverlapAbortedError("Vidu S3 chunk overlap was aborted on every rank; restart the server")
        error = None
        result = None
        try:
            result = step()
        except Exception as exc:  # noqa: BLE001 - every rank must vote before any rank raises
            error = exc
        try:
            agreed = self._all_ranks_succeeded(error is None)
        except Exception as exc:  # noqa: BLE001 - a missing peer is a failure too
            agreed = False
            error = error or exc
        if not agreed:
            self._abort(pending)
            raise ChunkOverlapAbortedError("Vidu S3 chunk overlap failed on at least one rank") from error
        return result

    def _all_ranks_succeeded(self, succeeded: bool) -> bool:
        vote = torch.tensor(int(succeeded))
        if self.vote_group is not None:
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.vote_group)
        return bool(vote.item())

    def _abort(self, pending: Future | None) -> None:
        self.aborted = True
        if pending is not None:
            wait((pending,))
        if self.communicator is not None:
            dist.distributed_c10d._abort_process_group(self.communicator)
            self.communicator = None
        if self.stream is not None:
            self.stream.synchronize()

    def take(self, future: Future) -> Tensor:
        """Agree on the window's outcome, then hand it to the refiner."""
        window, done = self.settle(future.result)
        if done is not None:
            self.settle(done.synchronize)
            window.record_stream(torch.cuda.current_stream(self.device))
        return window

    def drain(self, future: Future) -> None:
        """Wait until the host and the device are both done; raise on every rank if one failed."""
        if self.aborted:
            wait((future,))
            return
        self.settle(future.result)
        if self.stream is not None:
            self.settle(self.stream.synchronize)
