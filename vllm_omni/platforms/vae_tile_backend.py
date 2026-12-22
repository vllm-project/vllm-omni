# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run on the caller stream. A side stream exists only during device graph capture."""

from __future__ import annotations

from collections.abc import Hashable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni.diffusion.vae_tile_admission import VaeTileAdmissionError
from vllm_omni.diffusion.vae_tile_backend import EagerTileBackend, Forward, packed_signature
from vllm_omni.diffusion.vae_tile_runtime import CaptureAuthorization


@dataclass
class _Graph:
    graph: Any
    static_input: torch.Tensor
    static_output: torch.Tensor


class TorchVaeTileBackend(EagerTileBackend):
    device_type: str
    graph_name: str

    @classmethod
    def graph_supported(cls) -> bool:
        api = getattr(torch, cls.device_type, None)
        graph = getattr(api, cls.graph_name, None)
        return (
            callable(graph)
            and callable(getattr(graph, "pool", None))
            and all(callable(getattr(api, name, None)) for name in ("graph", "Stream", "memory_snapshot"))
        )

    def __init__(self, device: torch.device | str, *, enable_graph: bool = False, warmup_iters: int = 2):
        super().__init__(device)
        if self.device.type != self.device_type:
            raise ValueError(f"{type(self).__name__} cannot run on {self.device}")
        self.api = torch.get_device_module(self.device)
        if enable_graph and not self.graph_supported():
            raise RuntimeError(f"{self.graph_name} APIs are not available")
        self.enable_graph = enable_graph
        self.warmup_iters = max(0, warmup_iters)
        self._graphs: dict[Hashable, _Graph] = {}
        self._baseline: tuple[int, int] | None = None

    def capture(self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization) -> int:
        """Return the cumulative peak across all resident signatures."""
        authorization.require_active()
        if not self.enable_graph:
            raise RuntimeError("Graph capture disabled")
        sig = packed_signature(example)
        if sig in self._graphs:
            raise RuntimeError("Duplicate graph signature")
        with self._device_context():
            if self._baseline is None:
                self._memory.reset_peak_memory_stats(self.device)
                self._baseline = (self._memory.memory_allocated(self.device), self._memory.memory_reserved(self.device))
            allocated, reserved = self._baseline
            stream = self.api.Stream(device=self.device)
            stream.wait_stream(self.api.current_stream(self.device))
            try:
                self._graphs[sig] = self._capture_one(execute, example, stream)
            finally:
                stream.synchronize()
            return max(
                self._memory.max_memory_allocated(self.device) - allocated,
                self._memory.max_memory_reserved(self.device) - reserved,
                self._resident_bytes(),
            )

    def replay(self, tensor: torch.Tensor) -> torch.Tensor:
        with self._device_context():
            entry = self._graphs[packed_signature(tensor)]
            entry.static_input.copy_(tensor)
            entry.graph.replay()
            return entry.static_output

    def release(self, reason: str) -> None:
        with self._device_context():
            first_error = None
            for key in list(self._graphs):
                try:
                    reset = getattr(self._graphs[key].graph, "reset", None)
                    if callable(reset):
                        reset()
                except Exception as error:
                    if first_error is None:
                        first_error = error
                else:
                    del self._graphs[key]
            if first_error is not None:
                raise first_error
            self._baseline = None

    @property
    def _memory(self) -> Any:
        return self.api

    def _device_context(self) -> Any:
        return nullcontext()

    def _resident_bytes(self) -> int:
        """Charge each live private pool once, even when profiling freed cached blocks."""
        try:
            pools = {tuple(entry.graph.pool()) for entry in self._graphs.values()}
            snapshot = self.api.memory_snapshot()
        except (RuntimeError, TypeError) as exc:
            raise VaeTileAdmissionError("Unable to inspect VAE graph private pools") from exc
        try:
            segments = [
                segment
                for segment in snapshot
                if (self.device.index is None or segment["device"] == self.device.index)
                and tuple(segment["segment_pool_id"]) in pools
            ]
            if (0, 0) in pools or {tuple(seg["segment_pool_id"]) for seg in segments} != pools:
                raise VaeTileAdmissionError("Missing VAE graph private pool")
            external = {}
            for entry in self._graphs.values():
                for tensor in (entry.static_input, entry.static_output):
                    storage = tensor.untyped_storage()
                    ptr = storage.data_ptr()
                    if not any(0 <= ptr - seg["address"] < seg["total_size"] for seg in segments):
                        external[ptr] = storage.nbytes()
            return sum(seg["total_size"] for seg in segments) + sum(external.values())
        except (KeyError, TypeError) as exc:
            raise VaeTileAdmissionError("Unsupported VAE graph memory snapshot") from exc

    def _capture_one(
        self,
        execute: Forward,
        example: torch.Tensor,
        stream: Any,
    ) -> _Graph:
        with torch.inference_mode(), self.api.stream(stream):
            with torch.inference_mode(False):
                static_input = torch.empty_strided(
                    example.shape, example.stride(), dtype=example.dtype, device=self.device
                )
            static_input.copy_(example)
            for _ in range(self.warmup_iters):
                warm = execute(static_input)
                del warm
            stream.synchronize()
            graph = getattr(self.api, self.graph_name)()
            with self.api.graph(graph, stream=stream):
                static_output = execute(static_input)
            graph.replay()
            stream.synchronize()
        return _Graph(graph, static_input, static_output)
