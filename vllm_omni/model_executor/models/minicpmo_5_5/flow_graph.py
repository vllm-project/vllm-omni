# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact-shape StepAudio2 DiT replay for one-second streaming chunks."""

import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

import torch

logger = logging.getLogger(__name__)


class FlowGraph:
    """Capture the tensor-only part of each Euler step after timestep embedding.

    StepAudio2 writes directly to the estimator's fixed scratch buffers. Its
    solver consumes those buffers and the borrowed output before the next step.
    """

    def __init__(
        self, forward: Callable[..., torch.Tensor], *, capture_guard: Callable[[], AbstractContextManager] = nullcontext
    ):
        self.forward = forward
        self.capture_guard = capture_guard
        self.canonical_chunk = True
        self.graph_replays = 0
        self.eager_fallbacks = 0
        self._graphs: dict[tuple, tuple | None] = {}

    def __call__(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor | None,
        cnn_cache: torch.Tensor | list[None],
        att_cache: torch.Tensor | list[None],
        cnn_cache_buffer: torch.Tensor,
        att_cache_buffer: torch.Tensor,
    ) -> torch.Tensor:
        args = (x, t, mask, cnn_cache, att_cache, cnn_cache_buffer, att_cache_buffer)
        if not isinstance(att_cache, torch.Tensor) or not isinstance(cnn_cache, torch.Tensor):
            return self.forward(*args)
        if (
            not self.canonical_chunk
            or x.shape[-1] != 50
            or mask is not None
            or not x.is_cuda
            or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            self.eager_fallbacks += 1
            return self.forward(*args)

        inputs = (x, t, cnn_cache, att_cache)
        buffers = (cnn_cache_buffer, att_cache_buffer)
        key = (
            torch.cuda.current_stream(x.device),
            torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else None,
            tuple((v.shape, v.dtype, v.device) for v in inputs),
            tuple((v.shape, v.data_ptr()) for v in buffers),
        )
        if key not in self._graphs and len(self._graphs) < 3:
            try:
                self._graphs[key] = self._capture(inputs, buffers)
            except RuntimeError:
                logger.warning("StepAudio2 graph capture failed, keeping this shape eager", exc_info=True)
                self._graphs[key] = None
        entry = self._graphs.get(key)
        if entry is None:
            self.eager_fallbacks += 1
            return self.forward(*args)
        static, graph, output = entry
        for dest, src in zip(static, inputs, strict=True):
            dest.copy_(src)
        graph.replay()
        self.graph_replays += 1
        return output

    def _capture(self, inputs: tuple[torch.Tensor, ...], buffers: tuple[torch.Tensor, torch.Tensor]) -> tuple:
        static = tuple(v.clone() for v in inputs)
        args = (*static[:2], None, *static[2:], *buffers)
        current = torch.cuda.current_stream(inputs[0].device)
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(current)
        try:
            with (
                torch.cuda.stream(stream),
                torch.autocast(
                    inputs[0].device.type, enabled=torch.is_autocast_enabled(inputs[0].device.type), cache_enabled=False
                ),
            ):
                self.forward(*args)
                graph = torch.cuda.CUDAGraph()
                with self.capture_guard(), torch.cuda.graph(graph, stream=stream):
                    output = self.forward(*args)
        finally:
            current.wait_stream(stream)
        return static, graph, output
