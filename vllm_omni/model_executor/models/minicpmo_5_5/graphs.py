# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded, exact-shape CUDA graphs for the duplex worker's single execution stream."""

from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass

import torch
from vllm.logger import init_logger

from vllm_omni.platforms.interface import pause_gc_during_capture

logger = init_logger(__name__)
Tensors = tuple[torch.Tensor, ...]


@dataclass
class _Replay:
    graph: torch.cuda.CUDAGraph
    inputs: Tensors
    outputs: Tensors

    def run(self, args: Tensors) -> Tensors:
        for buf, arg in zip(self.inputs, args, strict=True):
            buf.copy_(arg)
        self.graph.replay()
        return tuple(out.clone(memory_format=torch.contiguous_format) for out in self.outputs)


class UnitGraphs:
    """Capture after two eager calls. Callers supply all non-tensor control flow in key."""

    def __init__(self, name: str, limit: int):
        self.name = name
        self.limit = limit
        self._graphs: dict[Hashable, _Replay] = {}
        self._seen: Counter = Counter()
        self._stream = None
        self._capture_disabled = False

    def run(self, key: Hashable, fn: Callable[..., Tensors], *args: torch.Tensor) -> Tensors:
        if not args[0].is_cuda or torch.cuda.is_current_stream_capturing():
            return fn(*args)
        signature = (key, tuple((x.shape, x.dtype, x.device) for x in args))
        entry = self._graphs.get(signature)
        if entry is None:
            if self._capture_disabled or len(self._graphs) >= self.limit:
                return fn(*args)
            if len(self._seen) >= 256:
                self._seen.clear()
            self._seen[signature] += 1
            if self._seen[signature] <= 2:
                return fn(*args)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=args[0].device)
            buffers = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in args)
            graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream(args[0].device)
            self._stream.wait_stream(current)
            try:
                with torch.cuda.stream(self._stream), pause_gc_during_capture():
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        outputs = fn(*buffers)
                    finally:
                        graph.capture_end()
            except RuntimeError as exc:
                if "captur" not in str(exc).lower():
                    raise
                self._capture_disabled = True
                logger.warning("Disabling MiniCPM-o 5.5 %s graph capture: %s", self.name, exc)
            finally:
                current.wait_stream(self._stream)
            if self._capture_disabled:
                return fn(*args)
            entry = self._graphs[signature] = _Replay(graph, buffers, outputs)
            logger.info(
                "Captured MiniCPM-o 5.5 %s graph %s (%d/%d)",
                self.name,
                tuple(args[0].shape),
                len(self._graphs),
                self.limit,
            )
        return entry.run(args)
