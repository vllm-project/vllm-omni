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
_CUDA_STREAM_TYPE = torch.cuda.Stream


@dataclass
class _Replay:
    graph: torch.cuda.CUDAGraph
    inputs: Tensors
    outputs: Tensors

    def run(self, args: Tensors) -> Tensors:
        for buf, arg in zip(self.inputs, args, strict=True):
            buf.copy_(arg, non_blocking=True)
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
        self._pool = None
        self._capture_disabled = False
        self._npu = None
        self._npu_captured: set[Hashable] = set()

    def run_with_upload(
        self, key: Hashable, fn: Callable[..., Tensors], device: torch.device, host: torch.Tensor, *args: torch.Tensor
    ) -> Tensors:
        """Upload directly into the first static input on a graph hit."""
        if (
            self._graphs
            and host.device.type == "cpu"
            and host.is_pinned()
            and not torch.cuda.is_current_stream_capturing()
        ):
            inputs = ((host.shape, host.dtype, device), *((x.shape, x.dtype, x.device) for x in args))
            entry = self._graphs.get((key, inputs))
            if entry is not None:
                return entry.run((host, *args))
        return self.run(key, fn, host.to(device, non_blocking=True), *args)

    def run(self, key: Hashable, fn: Callable[..., Tensors], *args: torch.Tensor) -> Tensors:
        if args and all(x.device.type == "npu" for x in args):
            if (
                self._capture_disabled
                or len({x.device for x in args}) != 1
                or not hasattr(torch.npu, "graph_pool_handle")
                or torch.npu.is_current_stream_capturing()
            ):
                return fn(*args)
            from vllm_omni.model_executor.models.minicpmo_4_5.encoder_graph import NPUEncoderGraphRunners
            from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

            if not NPUExactGraphRunner.is_supported():
                self._capture_disabled = True
                return fn(*args)
            if self._npu is None:
                self._npu = NPUEncoderGraphRunners(
                    max_graphs=self.limit,
                    component_name="MiniCPM-o 5.5 " + self.name,
                    disable_config_hint="disable the matching duplex encoder graph",
                )
            device = args[0].device
            npu_key = (device, torch.npu.current_stream(device).npu_stream)
            signature = (key, tuple((x.shape, x.dtype, x.device) for x in args))
            if signature not in self._npu_captured:
                if len(self._seen) >= 256:
                    self._seen.clear()
                self._seen[signature] += 1
                if self._seen[signature] < 3:
                    return fn(*args)
            runner = self._npu.get(npu_key)
            if runner is None:
                return fn(*args)
            try:
                out = runner.run(self.name, args, (key,), fn)
            except RuntimeError as exc:
                self._capture_disabled = True
                logger.warning("Disabling %s NPU graph capture after failure: %s", self.name, exc)
                return fn(*args)
            self._npu_captured.add(signature)
            return out
        if not args or any(not x.is_cuda for x in args) or torch.cuda.is_current_stream_capturing():
            return fn(*args)
        signature = (key, tuple((x.shape, x.dtype, x.device) for x in args))
        entry = self._graphs.get(signature)
        if entry is None:
            if self._capture_disabled or len(self._graphs) >= self.limit:
                return fn(*args)
            if len(self._seen) >= 256:
                self._seen.clear()
            self._seen[signature] += 1
            count = self._seen[signature]
            if count == 1:
                return fn(*args)
            device = args[0].device
            current = torch.cuda.current_stream(device)
            if self._stream is None or (isinstance(self._stream, _CUDA_STREAM_TYPE) and self._stream.device != device):
                self._stream = torch.cuda.Stream(device=device)
            if count == 2:
                self._stream.wait_stream(current)
                try:
                    with torch.cuda.stream(self._stream):
                        if isinstance(self._stream, _CUDA_STREAM_TYPE):
                            for arg in args:
                                arg.record_stream(self._stream)
                        outputs = fn(*args)
                        if isinstance(current, _CUDA_STREAM_TYPE):
                            for out in outputs:
                                if isinstance(out, torch.Tensor) and out.is_cuda:
                                    out.record_stream(current)
                finally:
                    current.wait_stream(self._stream)
                return outputs
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            buffers = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in args)
            graph = torch.cuda.CUDAGraph()
            self._stream.wait_stream(current)
            inner_exc: BaseException | None = None
            try:
                try:
                    with torch.cuda.stream(self._stream), pause_gc_during_capture():
                        graph.capture_begin(pool=self._pool, capture_error_mode="thread_local")
                        try:
                            outputs = fn(*buffers)
                        except BaseException as exc:
                            inner_exc = exc
                            raise
                        finally:
                            try:
                                graph.capture_end()
                            except RuntimeError:
                                if inner_exc is None:
                                    raise
                finally:
                    current.wait_stream(self._stream)
            except RuntimeError as exc:
                if hasattr(graph, "reset"):
                    graph.reset()
                msg = str(exc).lower()
                if isinstance(exc, torch.OutOfMemoryError) or not any(
                    token in msg for token in ("captur", "cudagraph", "cuda graph")
                ):
                    raise
                self._capture_disabled = True
                logger.warning("Disabling MiniCPM-o 5.5 %s graph capture: %s", self.name, exc)
                return fn(*args)
            except BaseException:
                if hasattr(graph, "reset"):
                    graph.reset()
                raise
            entry = self._graphs[signature] = _Replay(graph, buffers, outputs)
            logger.info(
                "Captured MiniCPM-o 5.5 %s graph %s (%d/%d)",
                self.name,
                tuple(args[0].shape),
                len(self._graphs),
                self.limit,
            )
        return entry.run(args)
