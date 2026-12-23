# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Piecewise CUDA graphs for overlapped Vidu S3 chunks.

An overlapped chunk hands the launch turn between the Refiner and the backbone
after every few blocks (``overlap.LaunchTurns``). A graph of a whole model would
launch all of its blocks in one go, so each model is cut into segments of a few
blocks and every segment is replayed as its own graph, with a launch turn
yielded after each segment.

Every segment is one ``GraphedForward``. A segment takes keyword arguments and
returns ``(carry, extra)``: the carry is the next segment's ``state`` argument,
and the extras of all segments go to ``combine`` together with the last carry.

A capture must not run while the other model's thread launches work, so a key
without resident graphs runs eagerly on such a thread
(``overlap.captures_allowed``). The pipeline predicts which chunks capture and
runs them without overlap; the eager run only covers a wrong prediction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.cuda_graph import GraphedForward, kwargs_signature

from .overlap import captures_allowed, yield_launch_turn

logger = init_logger(__name__)


def last_carry(carry: Any, extras: list[Any]) -> Any:
    """``combine`` for models whose segments return nothing besides the carry."""
    del extras
    return carry


@dataclass
class _GraphPool:
    """One graph memory pool shared by the segments of one model."""

    handle: Any = None


class _SegmentGraphedForward(GraphedForward):
    """A segment's graphs, captured into the model's shared pool."""

    def __init__(self, module: Callable[..., Any], *, pool: _GraphPool, **kwargs: Any) -> None:
        super().__init__(module, **kwargs)
        self._shared_pool = pool

    def _capture_graph(self, body: Callable[[], Any]) -> tuple[Any, Any]:
        if self._shared_pool.handle is None:
            self._shared_pool.handle = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        # The other model's thread may still launch work on its own stream.
        with torch.cuda.graph(graph, pool=self._shared_pool.handle, capture_error_mode="thread_local"):
            outputs = body()
        return graph, outputs


class SegmentedGraph:
    """Replay a model as consecutive segment graphs and yield the launch turn after each one."""

    def __init__(
        self,
        segments: Sequence[Callable[..., tuple[Any, Any]]],
        *,
        blocks: Sequence[int],
        carried: tuple[str, ...],
        combine: Callable[[Any, list[Any]], Any],
        device: torch.device,
        max_entries: int,
        group: torch.distributed.ProcessGroup | None,
        name: str,
    ) -> None:
        pool = _GraphPool()
        self.segments = tuple(segments)
        # Model blocks in each segment, reported to the launch turn after its replay.
        self.blocks = tuple(blocks)
        self.graphs = tuple(
            _SegmentGraphedForward(
                segment,
                pool=pool,
                device=device,
                max_entries=max_entries,
                group=group,
                name=f"{name}[{index}]",
            )
            for index, segment in enumerate(self.segments)
        )
        self.carried = carried
        self.combine = combine
        self.name = name
        self.eager_fallbacks = 0
        # Keys whose segment graphs are all resident.
        self._ready: set[tuple[Any, Any]] = set()
        self._evictions = 0

    @property
    def enabled(self) -> bool:
        return all(graph.enabled for graph in self.graphs)

    def has_variant(self, variant: Any) -> bool:
        """Whether a call with ``variant`` can replay without capturing."""
        if not self.enabled:
            return True
        signature = kwargs_signature(variant)
        return any(key[0] == signature for key in self._ready)

    def count_variant(self, variant: Any) -> int:
        """How many resident keys carry ``variant``."""
        signature = kwargs_signature(variant)
        return sum(1 for key in self._ready if key[0] == signature)

    def clear(self) -> None:
        for graph in self.graphs:
            graph.clear()
        self._ready.clear()

    def __call__(self, *, variant: Any = None, keep_alive: tuple[Any, ...] = (), **kwargs: Any) -> Any:
        key = (kwargs_signature(variant), kwargs_signature(kwargs))
        use_graphs = self.enabled and (key in self._ready or captures_allowed())
        if self.enabled and not use_graphs:
            self.eager_fallbacks += 1
            if self.eager_fallbacks == 1:
                logger.warning(
                    "%s: no resident graph for %s while the other model launches; running it eagerly",
                    self.name,
                    variant,
                )
        carried = {name: kwargs[name] for name in self.carried}
        state = None
        extras = []
        for index, (segment, graph, blocks) in enumerate(zip(self.segments, self.graphs, self.blocks, strict=True)):
            if index == 0:
                inputs = kwargs
            else:
                inputs = {"state": state, **carried}
            if use_graphs:
                state, extra = graph(variant=variant, keep_alive=keep_alive, **inputs)
            else:
                state, extra = segment(**inputs)
            extras.append(extra)
            yield_launch_turn(blocks)
        if use_graphs:
            # A capture may have evicted another key's segment graphs.
            evictions = sum(graph.evictions for graph in self.graphs)
            if evictions != self._evictions:
                self._evictions = evictions
                self._ready.clear()
            if self.enabled:
                self._ready.add(key)
        return self.combine(state, extras)
