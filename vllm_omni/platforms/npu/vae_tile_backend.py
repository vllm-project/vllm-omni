# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPU backend for ``VaeTileRunner`` (RFC #10537 PR3).

Same runner-facing contract as the CUDA backend. Graph capture is only enabled
when ``torch.npu.NPUGraph`` / ``torch.npu.graph`` are present; otherwise the
backend stays eager multi-stream and reports ``enable_graph=False``. Combined
K>1 and N>1 with Graph must be combination-qualified on the target SKU (see
the PR3 A2 verification plan); unsupported combinations raise at prepare time.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni.diffusion.vae_tile_admission import (
    DEFAULT_QUALIFIED_STREAM_CAP,
    SignatureCost,
    VaeTileCostProfile,
)
from vllm_omni.diffusion.vae_tile_runtime import CaptureAuthorization


def npu_graph_supported() -> bool:
    npu = getattr(torch, "npu", None)
    return npu is not None and all(hasattr(npu, name) for name in ("NPUGraph", "graph", "Stream", "Event"))


@dataclass
class _NpuHandle:
    slot: int
    event: Any
    output: torch.Tensor
    replica: _NpuGraphReplica | None


@dataclass
class _NpuGraphReplica:
    graph: Any
    static_input: torch.Tensor
    static_output: torch.Tensor
    resident_bytes: int
    busy: bool = False


class NpuVaeTileBackend:
    """Multi-stream eager Ascend backend with optional NPUGraph replicas."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        max_streams: int = DEFAULT_QUALIFIED_STREAM_CAP,
        enable_graph: bool = False,
        warmup_iters: int = 2,
        allow_batch_and_streams: bool = False,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError(f"NpuVaeTileBackend requires an NPU device, got {self.device}")
        if not hasattr(torch, "npu"):
            raise RuntimeError("torch.npu is not available")
        if max_streams < 1:
            raise ValueError("max_streams must be >= 1")
        if enable_graph and not npu_graph_supported():
            raise RuntimeError("NPUGraph APIs are not available on this torch_npu build")
        self.max_streams = max_streams
        self.enable_graph = enable_graph
        self.warmup_iters = max(0, warmup_iters)
        self.allow_batch_and_streams = allow_batch_and_streams

        self._streams: list[Any] = []
        self._events: list[Any] = []
        self._graphs: dict[Hashable, list[_NpuGraphReplica]] = {}
        self._last_capture_peak_bytes: int | None = None

    def open(self, streams: int) -> None:
        if streams < 1 or streams > self.max_streams:
            raise ValueError(f"streams must be in [1, {self.max_streams}], got {streams}")
        if len(self._streams) == streams:
            return
        self._streams = [torch.npu.Stream(device=self.device) for _ in range(streams)]
        self._events = [torch.npu.Event() for _ in range(streams)]

    def release(self, reason: str) -> None:
        for replicas in self._graphs.values():
            for replica in replicas:
                reset = getattr(replica.graph, "reset", None)
                if callable(reset):
                    reset()
        self._graphs.clear()
        self._streams = []
        self._events = []
        self._last_capture_peak_bytes = None

    def synchronize(self) -> None:
        for stream in self._streams:
            stream.synchronize()
        torch.npu.current_stream(self.device).synchronize()

    def measure_costs(
        self,
        representatives: Mapping[Hashable, torch.Tensor],
        *,
        authorization: CaptureAuthorization,
        decode: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> VaeTileCostProfile:
        authorization.require_active()
        self._ensure_at_least_one_stream()
        caller = torch.npu.current_stream(self.device)
        stream = self._streams[0]
        stream.wait_stream(caller)
        signatures: dict[Hashable, SignatureCost] = {}
        for sig, example in representatives.items():
            signatures[sig] = self._measure_signature(example, decode=decode, stream=stream)
        caller.wait_stream(stream)
        return VaeTileCostProfile(shared_bytes=0, signatures=signatures, max_streams=self.max_streams)

    def capture_replicas(
        self,
        representatives: Mapping[Hashable, torch.Tensor],
        decode: Callable[[torch.Tensor], torch.Tensor],
        replicas: Mapping[Hashable, int],
        *,
        authorization: CaptureAuthorization,
    ) -> dict[str, Any]:
        authorization.require_active()
        if not self.enable_graph:
            raise RuntimeError("Graph capture requires enable_graph=True")
        if not self._streams:
            raise RuntimeError("open() must run before capture_replicas()")

        caller = torch.npu.current_stream(self.device)
        torch.npu.reset_peak_memory_stats(self.device)
        baseline = torch.npu.memory_allocated(self.device)
        reserved = torch.npu.memory_reserved(self.device)
        captured: dict[str, int] = {}
        for sig, count in replicas.items():
            if count <= 0:
                continue
            example = representatives[sig]
            slots: list[_NpuGraphReplica] = []
            self._graphs[sig] = slots
            for replica_index in range(count):
                stream = self._streams[replica_index % len(self._streams)]
                stream.wait_stream(caller)
                slots.append(self._capture_one(decode, example, stream))
                caller.wait_stream(stream)
            captured[str(sig)] = len(slots)
        peak = max(
            torch.npu.max_memory_allocated(self.device) - baseline,
            torch.npu.max_memory_reserved(self.device) - reserved,
        )
        resident = sum(replica.resident_bytes for group in self._graphs.values() for replica in group)
        peak = max(peak, resident)
        self._last_capture_peak_bytes = peak
        return {"captured": captured, "capture_peak_bytes": peak}

    @property
    def last_capture_peak_bytes(self) -> int | None:
        return self._last_capture_peak_bytes

    def submit(self, slot: int, decode: Callable[[torch.Tensor], torch.Tensor], packed: torch.Tensor) -> _NpuHandle:
        if not self._streams:
            raise RuntimeError("Backend has no open streams; call open() first")
        if slot < 0 or slot >= len(self._streams):
            raise ValueError(f"slot {slot} out of range for {len(self._streams)} streams")
        if packed.device != self.device:
            raise ValueError("packed tensor device does not match backend")

        stream = self._streams[slot]
        caller = torch.npu.current_stream(self.device)
        stream.wait_stream(caller)
        event = self._events[slot]
        signature = (tuple(packed.shape), packed.dtype, str(packed.device))
        replicas = self._graphs.get(signature)

        replica = None
        with torch.npu.stream(stream):
            packed.record_stream(stream)
            if replicas:
                replica = next((item for item in replicas if not item.busy), None)
                if replica is None:
                    raise RuntimeError(f"No idle graph replica for {signature}")
                replica.static_input.copy_(packed)
                replica.graph.replay()
                output = replica.static_output.clone()
            else:
                output = decode(packed)
                if not isinstance(output, torch.Tensor):
                    raise TypeError("decode must return a torch.Tensor")
                output = output.detach().clone()
            output.record_stream(caller)
            event.record(stream)
        if replica is not None:
            replica.busy = True
        return _NpuHandle(slot=slot, event=event, output=output, replica=replica)

    def finish(self, handle: _NpuHandle) -> torch.Tensor:
        handle.event.synchronize()
        torch.npu.current_stream(self.device).wait_event(handle.event)
        if handle.replica is not None:
            handle.replica.busy = False
        return handle.output

    def discard(self, handle: _NpuHandle) -> None:
        try:
            handle.event.synchronize()
        except Exception:
            pass
        else:
            if handle.replica is not None:
                handle.replica.busy = False

    def check_combination(self, *, batch_size: int, streams: int) -> None:
        if batch_size > 1 and streams > 1 and not self.allow_batch_and_streams:
            raise RuntimeError(
                "NPU K>1 combined with N>1 is not combination-qualified; "
                "set allow_batch_and_streams=True only after A2 acceptance"
            )

    def _ensure_at_least_one_stream(self) -> None:
        if not self._streams:
            self.open(1)

    def _measure_signature(
        self,
        example: torch.Tensor,
        *,
        decode: Callable[[torch.Tensor], torch.Tensor] | None,
        stream: Any,
    ) -> SignatureCost:
        if decode is None:
            nbytes = example.untyped_storage().nbytes()
            return SignatureCost(nbytes, nbytes)
        with torch.inference_mode(), torch.npu.stream(stream):
            stream.synchronize()
            torch.npu.reset_peak_memory_stats(self.device)
            baseline = torch.npu.memory_allocated(self.device)
            packed = example.detach().clone()
            decoded = decode(packed)
            owned = decoded.detach().clone()
            stream.synchronize()
            cost = torch.npu.max_memory_allocated(self.device) - baseline
            if self.enable_graph:
                cost += packed.untyped_storage().nbytes()
            return SignatureCost(
                cost, cost, output_bytes=owned.nbytes, replay_staging_bytes=packed.nbytes + owned.nbytes
            )

    def _capture_one(
        self,
        decode: Callable[[torch.Tensor], torch.Tensor],
        example: torch.Tensor,
        stream: Any,
    ) -> _NpuGraphReplica:
        with torch.npu.stream(stream):
            static_input = torch.empty_strided(example.shape, example.stride(), dtype=example.dtype, device=self.device)
            static_input.copy_(example)
            for _ in range(self.warmup_iters):
                warm = decode(static_input)
                del warm
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                static_output = decode(static_input)
            graph.replay()
            stream.synchronize()
        resident = static_input.untyped_storage().nbytes() + static_output.untyped_storage().nbytes()
        return _NpuGraphReplica(graph, static_input, static_output, resident)
