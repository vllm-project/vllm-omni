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
waits on the device. Failure retires the worker group: either communicator
may have unmatched collectives, so even synchronizing to clean up is unsafe.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from enum import IntEnum, auto

import torch
import torch.distributed as dist
from torch import Tensor

from vllm_omni.diffusion.data import FatalDiffusionWorkerError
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


class VotePhase(IntEnum):
    REFINE = auto()
    OUTPUT = auto()
    TAKE = auto()
    READY = auto()
    DRAIN = auto()
    DRAINED = auto()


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

    The CPU vote group stays independent of both device communicators.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        vote_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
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
            raise FatalDiffusionWorkerError("Vidu S3 chunk overlap already failed")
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

    def settle(self, step: Callable[[], object], phase: VotePhase) -> object:
        """Only commit the same successful phase on every rank."""
        if self.aborted:
            raise FatalDiffusionWorkerError("Vidu S3 chunk overlap already failed")
        error = None
        result = None
        try:
            result = step()
        except Exception as exc:  # noqa: BLE001 - vote even on a local failure
            error = exc
        try:
            if self.vote_group is not None:
                # One reduction computes min and max. A failed rank votes
                # zero, and a drain cannot accidentally authorize a take.
                vote = torch.tensor([phase, -phase] if error is None else [0, 0], device="cpu")
                dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.vote_group)
                if error is None and vote.tolist() != [phase, -phase]:
                    error = RuntimeError("A peer failed or entered a different overlap phase")
        except Exception as exc:  # noqa: BLE001 - a missing peer is fatal too
            error = error or exc
        if error is not None:
            self.aborted = True
            raise FatalDiffusionWorkerError(f"Vidu S3 overlap failed during {phase.name}") from error
        return result

    def take(self, future: Future) -> Tensor:
        """Agree on the window's outcome, then hand it to the refiner."""
        window, done = self.settle(lambda: future.result(timeout=VOTE_TIMEOUT.total_seconds()), VotePhase.TAKE)
        if done is not None:

            def consume() -> None:
                done.synchronize()
                window.record_stream(torch.cuda.current_stream(self.device))

            self.settle(consume, VotePhase.READY)
        return window

    def drain(self, future: Future) -> None:
        """Normal cancellation retires the pending window before releasing KV."""
        self.settle(lambda: future.result(timeout=VOTE_TIMEOUT.total_seconds()), VotePhase.DRAIN)
        if self.stream is not None:
            self.settle(self.stream.synchronize, VotePhase.DRAINED)
