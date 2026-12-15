# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stream, event and graph ownership shared by torch device modules with matching APIs."""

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


@dataclass
class _Handle:
    slot: int
    event: Any
    output: torch.Tensor
    replica: _GraphReplica | None


@dataclass
class _GraphReplica:
    graph: Any
    static_input: torch.Tensor
    static_output: torch.Tensor
    resident_bytes: int
    busy: bool = False


class TorchVaeTileBackend:
    """Device-local streams and private graph replicas for a torch accelerator."""

    device_type: str
    graph_name: str

    @classmethod
    def graph_supported(cls) -> bool:
        api = getattr(torch, cls.device_type, None)
        return all(callable(getattr(api, name, None)) for name in (cls.graph_name, "graph", "Stream", "Event"))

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
        if self.device.type != self.device_type:
            raise ValueError(f"{type(self).__name__} cannot run on {self.device}")
        self.api = torch.get_device_module(self.device)
        if max_streams < 1:
            raise ValueError("max_streams must be >= 1")
        if enable_graph and not self.graph_supported():
            raise RuntimeError(f"{self.graph_name} APIs are not available")
        self.max_streams = max_streams
        self.enable_graph = enable_graph
        self.warmup_iters = max(0, warmup_iters)
        self.allow_batch_and_streams = allow_batch_and_streams

        self._streams: list[Any] = []
        self._events: list[Any] = []
        self._graphs: dict[Hashable, list[_GraphReplica]] = {}
        self._last_capture_peak_bytes: int | None = None

    def open(self, streams: int) -> None:
        if streams < 1 or streams > self.max_streams:
            raise ValueError(f"streams must be in [1, {self.max_streams}], got {streams}")
        if len(self._streams) == streams:
            return
        self._streams = [self.api.Stream(device=self.device) for _ in range(streams)]
        self._events = [self.api.Event() for _ in range(streams)]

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
        self.api.current_stream(self.device).synchronize()

    def measure_costs(
        self,
        representatives: Mapping[Hashable, torch.Tensor],
        *,
        authorization: CaptureAuthorization,
        decode: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> VaeTileCostProfile:
        authorization.require_active()
        self._ensure_at_least_one_stream()
        caller = self.api.current_stream(self.device)
        stream = self._streams[0]
        stream.wait_stream(caller)
        signatures: dict[Hashable, SignatureCost] = {}
        for sig, example in representatives.items():
            first, additional = self._measure_signature(example, decode=decode, stream=stream)
            signatures[sig] = SignatureCost(first, additional)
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

        caller = self.api.current_stream(self.device)
        self.api.reset_peak_memory_stats(self.device)
        baseline = self.api.memory_allocated(self.device)
        reserved = self.api.memory_reserved(self.device)
        captured: dict[str, int] = {}
        for sig, count in replicas.items():
            if count <= 0:
                continue
            example = representatives[sig]
            slots: list[_GraphReplica] = []
            for replica_index in range(count):
                stream = self._streams[replica_index % len(self._streams)]
                stream.wait_stream(caller)
                slots.append(self._capture_one(decode, example, stream))
                caller.wait_stream(stream)
            self._graphs[sig] = slots
            captured[str(sig)] = len(slots)
        peak = max(
            self.api.max_memory_allocated(self.device) - baseline,
            self.api.max_memory_reserved(self.device) - reserved,
        )
        resident = sum(replica.resident_bytes for group in self._graphs.values() for replica in group)
        peak = max(peak, resident)
        self._last_capture_peak_bytes = peak
        return {"captured": captured, "capture_peak_bytes": peak}

    @property
    def last_capture_peak_bytes(self) -> int | None:
        return self._last_capture_peak_bytes

    def submit(self, slot: int, decode: Callable[[torch.Tensor], torch.Tensor], packed: torch.Tensor) -> _Handle:
        if not self._streams:
            raise RuntimeError("Backend has no open streams; call open() first")
        if slot < 0 or slot >= len(self._streams):
            raise ValueError(f"slot {slot} out of range for {len(self._streams)} streams")
        if packed.device != self.device:
            raise ValueError("packed tensor device does not match backend")

        stream = self._streams[slot]
        caller = self.api.current_stream(self.device)
        stream.wait_stream(caller)
        event = self._events[slot]
        signature = (tuple(packed.shape), packed.dtype, str(packed.device))
        replicas = self._graphs.get(signature)

        replica = None
        with self.api.stream(stream):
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
        return _Handle(slot=slot, event=event, output=output, replica=replica)

    def finish(self, handle: _Handle) -> torch.Tensor:
        handle.event.synchronize()
        self.api.current_stream(self.device).wait_event(handle.event)
        if handle.replica is not None:
            handle.replica.busy = False
        return handle.output

    def discard(self, handle: _Handle) -> None:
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
                f"{self.device_type} K>1 combined with N>1 is not combination-qualified; "
                "enable combined batching and streams only after device qualification"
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
    ) -> tuple[int, int]:
        if decode is None:
            nbytes = example.untyped_storage().nbytes()
            return nbytes, nbytes
        with torch.inference_mode(), self.api.stream(stream):
            stream.synchronize()
            self.api.reset_peak_memory_stats(self.device)
            baseline = self.api.memory_allocated(self.device)
            packed = example.detach().clone()
            decoded = decode(packed)
            owned = decoded.detach().clone()
            stream.synchronize()
            cost = self.api.max_memory_allocated(self.device) - baseline
            if self.enable_graph:
                cost += packed.untyped_storage().nbytes()
            del packed, decoded, owned
        return cost, cost

    def _capture_one(
        self,
        decode: Callable[[torch.Tensor], torch.Tensor],
        example: torch.Tensor,
        stream: Any,
    ) -> _GraphReplica:
        with torch.inference_mode(), self.api.stream(stream):
            # Replay can update this buffer outside the capture-time inference context.
            with torch.inference_mode(False):
                static_input = torch.empty_strided(
                    example.shape, example.stride(), dtype=example.dtype, device=self.device
                )
            static_input.copy_(example)
            for _ in range(self.warmup_iters):
                warm = decode(static_input)
                del warm
            stream.synchronize()
            graph = getattr(self.api, self.graph_name)()
            with self.api.graph(graph, stream=stream):
                static_output = decode(static_input)
            graph.replay()
            stream.synchronize()
        resident = static_input.untyped_storage().nbytes() + static_output.untyped_storage().nbytes()
        return _GraphReplica(graph, static_input, static_output, resident)
