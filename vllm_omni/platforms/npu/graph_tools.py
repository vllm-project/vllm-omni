# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reusable exact-signature NPUGraph capture and replay helpers."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


class NPUGraphCaptureError(RuntimeError):
    """The stage must restart before executing more device work."""


class _ReplayGraph(Protocol):
    def replay(self) -> None: ...


@dataclass
class CapturedDeviceGraph:
    graph: _ReplayGraph
    static_inputs: tuple[torch.Tensor, ...]
    static_outputs: tuple[torch.Tensor, ...]

    def replay(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        with torch.inference_mode():
            for static, current in zip(self.static_inputs, inputs, strict=True):
                static.copy_(current)
            self.graph.replay()
            # Graph outputs are persistent and overwritten by the next replay.
            # Clone before they become request-owned streaming cache entries.
            return tuple(output.detach().clone() for output in self.static_outputs)


def _tensor_signature(value: torch.Tensor) -> tuple[tuple[int, ...], str, str]:
    return tuple(value.shape), str(value.dtype), str(value.device)


class NPUExactGraphRunner:
    """Capture and replay tensor-only functions for exact NPU signatures."""

    def __init__(
        self,
        *,
        max_graphs: int = 32,
        component_name: str = "device graph",
        disable_config_hint: str = "disable graph capture",
        use_shared_pool: bool = True,
    ) -> None:
        self.max_graphs = max(0, int(max_graphs))
        self.component_name = component_name
        self.disable_config_hint = disable_config_hint
        self._use_shared_pool = use_shared_pool
        self._enabled = self.max_graphs > 0
        self._frozen = False
        self._graphs: dict[tuple[object, ...], CapturedDeviceGraph] = {}
        self._failed_keys: set[tuple[object, ...]] = set()
        self._hits = 0
        self._graph_pool: object | None = None

    @staticmethod
    def is_supported() -> bool:
        npu = getattr(torch, "npu", None)
        return npu is not None and all(
            hasattr(npu, name)
            for name in (
                "NPUGraph",
                "graph",
                "is_current_stream_capturing",
                "synchronize",
            )
        )

    @staticmethod
    def _stream_is_capturing() -> bool:
        npu = getattr(torch, "npu", None)
        is_capturing = getattr(npu, "is_current_stream_capturing", None)
        if not callable(is_capturing):
            return False
        try:
            return bool(is_capturing())
        except (RuntimeError, TypeError):
            return False

    def _eligible(self, inputs: tuple[torch.Tensor, ...]) -> bool:
        return (
            self._enabled
            and bool(inputs)
            and all(value.device.type == "npu" for value in inputs)
            and self.is_supported()
            and not self._stream_is_capturing()
        )

    @property
    def stats(self) -> dict[str, int]:
        return {
            "captures": len(self._graphs),
            "failed": len(self._failed_keys),
            "hits": self._hits,
        }

    def freeze(self) -> None:
        """Stop capturing: unseen signatures run eagerly, captured ones replay."""
        self._frozen = True

    def capture(
        self,
        inputs: tuple[torch.Tensor, ...],
        compute: Callable[..., tuple[torch.Tensor, ...]],
    ) -> CapturedDeviceGraph:
        npu = torch.npu
        static_inputs = tuple(value.detach().clone() for value in inputs)
        npu.synchronize()
        graph = npu.NPUGraph()
        if self._graph_pool is None:
            if self._use_shared_pool:
                from vllm.platforms import current_platform

                self._graph_pool = current_platform.get_global_graph_pool()
            else:
                # run() keeps this runner eager when torch.npu cannot provide
                # a dedicated pool handle, so reaching this line without one
                # means capture() was called directly past that guard; fail
                # loudly instead of silently sharing the global pool (the
                # configuration this dedicated-pool mode exists to avoid).
                if not hasattr(npu, "graph_pool_handle"):
                    raise RuntimeError(
                        f"{self.component_name}: torch.npu.graph_pool_handle is "
                        "unavailable; refusing to share the global graph pool"
                    )
                self._graph_pool = torch.npu.graph_pool_handle()
        with torch.inference_mode(), npu.graph(graph, pool=self._graph_pool):
            static_outputs = compute(*static_inputs)
        npu.synchronize()
        return CapturedDeviceGraph(
            graph=graph,
            static_inputs=static_inputs,
            static_outputs=static_outputs,
        )

    def run(
        self,
        operation: str,
        inputs: tuple[torch.Tensor, ...],
        constants: tuple[object, ...],
        compute: Callable[..., tuple[torch.Tensor, ...]],
    ) -> tuple[torch.Tensor, ...]:
        if self._failed_keys:
            raise NPUGraphCaptureError(
                f"{self.component_name} cannot continue after a failed NPUGraph capture; "
                f"restart the stage process and {self.disable_config_hint} before retrying."
            )
        if not self._eligible(inputs):
            return compute(*inputs)

        key = (
            operation,
            constants,
            tuple(_tensor_signature(value) for value in inputs),
        )
        graph = self._graphs.get(key)
        if graph is not None:
            self._hits += 1
            if self._hits == 1:
                logger.info("%s started NPUGraph replay", self.component_name)
            return graph.replay(inputs)
        if self._frozen:
            return compute(*inputs)

        # Prime lazy kernels and allocator state before capture. The next call
        # with the same exact tensor signature replays this graph.
        eager_outputs = compute(*inputs)
        if not self._use_shared_pool and not hasattr(torch.npu, "graph_pool_handle"):
            # This torch_npu cannot provide a dedicated graph pool. Sharing
            # the global pool here is exactly the configuration the dedicated
            # pool exists to avoid, so keep the runner eager and say so.
            logger.warning_once(
                "%s: torch.npu.graph_pool_handle unavailable; running eager instead of sharing the global graph pool",
                self.component_name,
            )
            return eager_outputs
        if len(self._graphs) >= self.max_graphs:
            logger.warning_once(
                "%s reached the %d-entry NPUGraph limit; new tensor shapes will use eager execution.",
                self.component_name,
                self.max_graphs,
            )
            return eager_outputs
        try:
            self._graphs[key] = self.capture(inputs, compute)
        except Exception as exc:
            self._failed_keys.add(key)
            self._enabled = False
            logger.exception(
                "%s failed to capture NPUGraph for %s; the torch-npu "
                "allocator/RNG capture state may be invalid and this stage "
                "process must be restarted.",
                self.component_name,
                operation,
            )
            raise NPUGraphCaptureError(
                f"{self.component_name} NPUGraph capture failed for {operation}; "
                f"restart the stage process. To run eagerly, {self.disable_config_hint}."
            ) from exc
        logger.info(
            "%s captured NPUGraph %d/%d for %s",
            self.component_name,
            len(self._graphs),
            self.max_graphs,
            operation,
        )
        return eager_outputs


def prepare_aclnn_graph_runtime(component_name: str) -> None:
    """Select graph-capturable ACLNN kernels before NPU graph capture."""
    if os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
        raise RuntimeError(
            f"{component_name} NPUGraph capture is incompatible with "
            "ASCEND_LAUNCH_BLOCKING=1; unset it or set it to 0 before startup."
        )
    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)
    logger.info("Configured %s NPUGraph runtime (allow_internal_format=False, jit_compile=False)", component_name)


@dataclass(frozen=True)
class PaddedGraphAttrs:
    """Attribute names on an owner object storing padded NPUGraph state."""

    graphs: str
    failed: str
    lock: str
    done: str
    pool: str
    replay_calls: str
    eager_calls: str
    max_buckets: str
    default_max_buckets: int = 2


def _pad_batch_dim(tensor: torch.Tensor, target_batch: int) -> torch.Tensor:
    orig_batch = int(tensor.shape[0])
    if target_batch <= orig_batch:
        return tensor.clone()
    pad_slice = tensor[:1].expand(target_batch - orig_batch, *(-1 for _ in range(tensor.ndim - 1)))
    return torch.cat((tensor, pad_slice), dim=0).contiguous()


def run_padded_npu_batch_graph(
    owner: object,
    attrs: PaddedGraphAttrs,
    *,
    device: torch.device,
    component_name: str,
    runtime_name: str,
    frames: int,
    inputs: tuple[torch.Tensor, ...],
    capture_fn: Callable[..., tuple[torch.Tensor, ...]],
    eager_fn: Callable[[], tuple[torch.Tensor, ...]],
    before_capture: Callable[[], None] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Capture/replay power-of-2 batch-padded NPUGraphs with lock and stream-event sync."""
    orig_batch = int(inputs[0].shape[0])
    graph_batch = 1 << (orig_batch - 1).bit_length() if device.type == "npu" and 1 < orig_batch <= 8 else orig_batch
    key: int | tuple[int, int] = frames if graph_batch == 1 else (graph_batch, frames)

    graphs, failed = getattr(owner, attrs.graphs), getattr(owner, attrs.failed)
    with getattr(owner, attrs.lock):
        entry = graphs.get(key)
        if entry is None:
            max_buckets = getattr(owner, attrs.max_buckets, attrs.default_max_buckets)
            if device.type != "npu" or key in failed or len(graphs) >= max_buckets:
                setattr(owner, attrs.eager_calls, getattr(owner, attrs.eager_calls) + 1)
                return eager_fn()
            prepare_aclnn_graph_runtime(runtime_name)
            stream = torch.npu.current_stream(device)
            done = getattr(owner, attrs.done, None)
            if done is not None:
                stream.wait_event(done)
            try:
                if before_capture is not None:
                    before_capture()
                static_inputs = tuple(_pad_batch_dim(t, graph_batch) for t in inputs)
                for _ in range(2):
                    capture_fn(*static_inputs)
                torch.npu.synchronize()
                pool = getattr(owner, attrs.pool, None)
                if pool is None and hasattr(torch.npu, "graph_pool_handle"):
                    pool = torch.npu.graph_pool_handle()
                    setattr(owner, attrs.pool, pool)
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, **({"pool": pool} if pool is not None else {})):
                    static_outputs = capture_fn(*static_inputs)
                torch.npu.synchronize()
                # Replay once before publishing so a broken first replay never registers a bucket.
                graph.replay()
                outputs = tuple(out[:orig_batch].clone() for out in static_outputs)
                graphs[key] = (graph, static_inputs, static_outputs)
                replays = getattr(owner, attrs.replay_calls) + 1
                setattr(owner, attrs.replay_calls, replays)
                setattr(owner, attrs.done, stream.record_event())
                logger.info(
                    "%s graph captured for batch=%d frames=%d (replays so far: %d, eager calls: %d)",
                    component_name,
                    graph_batch,
                    frames,
                    replays,
                    getattr(owner, attrs.eager_calls),
                )
                return outputs
            except Exception as exc:  # noqa: BLE001
                failed.add(key)
                logger.warning(
                    "%s graph capture failed for batch=%d frames=%d (%s); falling back to eager for this bucket",
                    component_name,
                    graph_batch,
                    frames,
                    exc,
                )
                return eager_fn()

        stream = torch.npu.current_stream(device) if device.type == "npu" else None
        done = getattr(owner, attrs.done, None)
        if stream is not None and done is not None:
            stream.wait_event(done)
        graph, static_inputs, static_outputs = entry
        for static_t, cur_t in zip(static_inputs, inputs, strict=True):
            static_t[:orig_batch].copy_(cur_t)
            if graph_batch > orig_batch:
                static_t[orig_batch:].copy_(cur_t[:1])
        graph.replay()
        outputs = tuple(out[:orig_batch].clone() for out in static_outputs)
        setattr(owner, attrs.done, stream.record_event() if stream is not None else None)
        replays = getattr(owner, attrs.replay_calls) + 1
        setattr(owner, attrs.replay_calls, replays)
        if replays in (1, 10, 100, 1000):
            logger.info(
                "%s graph replay #%d (eager calls so far: %d)",
                component_name,
                replays,
                getattr(owner, attrs.eager_calls),
            )
        return outputs
