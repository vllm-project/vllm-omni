# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reusable exact-signature NPUGraph capture and replay helpers."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Protocol

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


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
        attention_update_workers: int = 0,
        kv_capacity: int = 0,
    ) -> None:
        self.max_graphs = max(0, int(max_graphs))
        self.component_name = component_name
        self.disable_config_hint = disable_config_hint
        if attention_update_workers < 0 or (attention_update_workers and (kv_capacity < 1 or max_graphs < 2)):
            raise ValueError(
                "Attention prefetch requires nonnegative workers, two graph slots and positive KV capacity"
            )
        self._attention_update_workers = attention_update_workers
        self._kv_capacity = kv_capacity
        self._prepared: tuple[int, int] | None = None
        self._pending_updates: tuple[Future, ...] = ()
        self._attention_streams: tuple[torch.Stream, ...] = ()
        self._update_pool: ThreadPoolExecutor | None = None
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
        if self._attention_update_workers:
            from vllm_ascend.compilation.updatable_graph import UpdatableGraph

            graph = UpdatableGraph()
            if not self._attention_streams:
                self._attention_streams = tuple(
                    npu.Stream(device=inputs[0].device) for _ in range(self._attention_update_workers)
                )
                self._update_pool = ThreadPoolExecutor(
                    max_workers=len(self._attention_streams),
                    initializer=npu.set_device,
                    initargs=(inputs[0].device,),
                )
        else:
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
        if self._attention_update_workers and not graph.tasks:
            raise RuntimeError("No attention tasks registered during graph capture")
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
        *,
        kv_length: int | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Prefetch mode requires serial single-token calls on one device/stream.

        Register attention tasks with providers resolving the supplied one-element
        KV length list. Call finish_request() before releasing the request buffers.
        """
        if self._failed_keys:
            raise RuntimeError(
                f"{self.component_name} cannot continue after a failed NPUGraph capture; "
                f"restart the stage process and {self.disable_config_hint} before retrying."
            )
        if not self._eligible(inputs):
            return compute(*inputs)

        key: tuple[object, ...] = (
            operation,
            constants,
            tuple(_tensor_signature(value) for value in inputs),
        )
        if self._attention_update_workers:
            if kv_length is None or not 1 <= kv_length <= self._kv_capacity:
                raise ValueError("Expected a valid KV length for attention prefetch")
            slot = kv_length % 2
            alternate = self._graphs.get((*key, 1 - slot))
            key = (*key, slot)
        graph = self._graphs.get(key)
        if graph is not None:
            self._hits += 1
            if self._hits == 1:
                logger.info("%s started NPUGraph replay", self.component_name)
            if self._attention_update_workers:
                return self._replay_with_attention_updates(graph, alternate, inputs, kv_length)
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
            raise RuntimeError(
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

    def _submit_attention(self, graph, kv_length):
        length = [kv_length]
        tasks = tuple(task.bind(task.provider.resolve(length)) for task in graph.graph.tasks)
        streams = self._attention_streams
        pool = self._update_pool
        assert pool is not None
        self._pending_updates = tuple(
            pool.submit(self._update_tasks, graph.graph, stream, tasks[i :: len(streams)])
            for i, stream in enumerate(streams[: len(tasks)])
        )

    def _join_attention(self):
        futures, self._pending_updates = self._pending_updates, ()
        try:
            for future in futures:
                future.result()
        except Exception:
            wait(futures)
            self._failed_keys.add(("attention update",))
            raise

    def finish_request(self):
        self._prepared = None
        try:
            self._join_attention()
        finally:
            for stream in self._attention_streams:
                stream.synchronize()

    def _replay_with_attention_updates(self, graph, alternate, inputs, kv_length):
        self._join_attention()
        replay_done = torch.npu.current_stream().record_event()
        for stream in self._attention_streams:
            stream.wait_event(replay_done)
        if self._prepared != (id(graph), kv_length):
            self._submit_attention(graph, kv_length)
            self.finish_request()
        self._prepared = None
        outputs = graph.replay(inputs)
        if alternate is not None and kv_length < self._kv_capacity:
            self._submit_attention(alternate, kv_length + 1)
            self._prepared = (id(alternate), kv_length + 1)
        return outputs

    @staticmethod
    @torch.inference_mode()
    def _update_tasks(graph, stream, tasks):
        graph.update(stream, tasks)
