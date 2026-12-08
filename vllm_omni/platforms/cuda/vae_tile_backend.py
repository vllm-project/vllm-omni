# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA backend for ``VaeTileRunner`` (RFC #10537 PR3).

Owns streams, events, optional CUDA Graph replicas (each with a graph-private
pool) and memory measurements. Policy (K/N admission, leases) stays in the
runner. Capture and cost measurement require an active
``CaptureAuthorization``; serving never captures.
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


@dataclass
class _CudaHandle:
    slot: int
    event: torch.cuda.Event
    output: torch.Tensor


@dataclass
class _CudaGraphReplica:
    graph: torch.cuda.CUDAGraph
    static_input: torch.Tensor
    static_output: torch.Tensor
    resident_bytes: int


class CudaVaeTileBackend:
    """Multi-stream eager CUDA backend with optional Graph replicas."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        max_streams: int = DEFAULT_QUALIFIED_STREAM_CAP,
        enable_graph: bool = False,
        warmup_iters: int = 2,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"CudaVaeTileBackend requires a CUDA device, got {self.device}")
        if max_streams < 1:
            raise ValueError("max_streams must be >= 1")
        self.max_streams = max_streams
        self.enable_graph = enable_graph
        self.warmup_iters = max(0, warmup_iters)

        self._streams: list[torch.cuda.Stream] = []
        self._events: list[torch.cuda.Event] = []
        self._graphs: dict[Hashable, list[_CudaGraphReplica]] = {}
        self._last_capture_peak_bytes: int | None = None
        self._shared_bytes = 0

    # ---- lifecycle -------------------------------------------------------

    def open(self, streams: int) -> None:
        if streams < 1 or streams > self.max_streams:
            raise ValueError(f"streams must be in [1, {self.max_streams}], got {streams}")
        if len(self._streams) == streams:
            return
        self._streams = [torch.cuda.Stream(device=self.device) for _ in range(streams)]
        self._events = [torch.cuda.Event() for _ in range(streams)]

    def release(self, reason: str) -> None:
        for replicas in self._graphs.values():
            for replica in replicas:
                replica.graph.reset()
        self._graphs.clear()
        self._streams = []
        self._events = []
        self._last_capture_peak_bytes = None

    def synchronize(self) -> None:
        for stream in self._streams:
            stream.synchronize()
        torch.cuda.current_stream(self.device).synchronize()

    # ---- preparation -----------------------------------------------------

    def measure_costs(
        self,
        representatives: Mapping[Hashable, torch.Tensor],
        *,
        authorization: CaptureAuthorization,
        decode: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> VaeTileCostProfile:
        """Measure shared + per-signature replica costs inside an authorized window.

        When ``decode`` is provided, runs a calibration decode per signature on a
        scratch stream. Graph capture is deferred to :meth:`capture_replicas`
        after admission so the replica count is known.
        """
        authorization.require_active()
        self._ensure_at_least_one_stream()
        caller = torch.cuda.current_stream(self.device)
        stream = self._streams[0]
        stream.wait_stream(caller)

        # Shared residency is whatever is already on the device for this decoder
        # (weights). We do not re-measure weights here; the Worker budget already
        # subtracts other resident work. Report 0 shared from the backend and
        # let the runtime budget include weight residency separately.
        self._shared_bytes = 0
        signatures: dict[Hashable, SignatureCost] = {}
        with torch.cuda.device(self.device.index if self.device.index is not None else self.device):
            for sig, example in representatives.items():
                first, additional = self._measure_signature(example, decode=decode, stream=stream)
                signatures[sig] = SignatureCost(first, additional)
        caller.wait_stream(stream)
        return VaeTileCostProfile(
            shared_bytes=self._shared_bytes,
            signatures=signatures,
            max_streams=self.max_streams,
        )

    def capture_replicas(
        self,
        representatives: Mapping[Hashable, torch.Tensor],
        decode: Callable[[torch.Tensor], torch.Tensor],
        replicas: Mapping[Hashable, int],
        *,
        authorization: CaptureAuthorization,
    ) -> dict[str, Any]:
        """Capture graph replicas for admitted signatures. Requires authorization."""
        authorization.require_active()
        if not self.enable_graph:
            raise RuntimeError("Graph capture requires enable_graph=True")
        if not self._streams:
            raise RuntimeError("open() must run before capture_replicas()")

        caller = torch.cuda.current_stream(self.device)
        peak = 0
        captured: dict[str, int] = {}
        with torch.cuda.device(self.device.index if self.device.index is not None else self.device):
            torch.accelerator.reset_peak_memory_stats(self.device)
            baseline = torch.accelerator.memory_allocated(self.device)
            for sig, count in replicas.items():
                if count <= 0:
                    continue
                example = representatives[sig]
                slots: list[_CudaGraphReplica] = []
                for replica_index in range(count):
                    stream = self._streams[replica_index % len(self._streams)]
                    stream.wait_stream(caller)
                    slots.append(self._capture_one(decode, example, stream))
                    caller.wait_stream(stream)
                self._graphs[sig] = slots
                captured[str(sig)] = len(slots)
            peak = max(0, torch.accelerator.max_memory_allocated(self.device) - baseline)
        self._last_capture_peak_bytes = peak
        return {"captured": captured, "capture_peak_bytes": peak}

    @property
    def last_capture_peak_bytes(self) -> int | None:
        return self._last_capture_peak_bytes

    # ---- execution -------------------------------------------------------

    def submit(self, slot: int, decode: Callable[[torch.Tensor], torch.Tensor], packed: torch.Tensor) -> _CudaHandle:
        if not self._streams:
            raise RuntimeError("Backend has no open streams; call open() first")
        if slot < 0 or slot >= len(self._streams):
            raise ValueError(f"slot {slot} out of range for {len(self._streams)} streams")
        if packed.device != self.device:
            raise ValueError("packed tensor device does not match backend")

        stream = self._streams[slot]
        caller = torch.cuda.current_stream(self.device)
        stream.wait_stream(caller)
        event = self._events[slot]
        signature = (tuple(packed.shape), packed.dtype, str(packed.device))
        replicas = self._graphs.get(signature)

        with torch.cuda.stream(stream):
            packed.record_stream(stream)
            if replicas:
                replica = replicas[slot % len(replicas)]
                replica.static_input.copy_(packed)
                replica.graph.replay()
                # Clone on the producing stream before the slot can be reused.
                output = replica.static_output.clone()
            else:
                output = decode(packed)
                if not isinstance(output, torch.Tensor):
                    raise TypeError("decode must return a torch.Tensor")
                output = output.detach().clone()
            output.record_stream(caller)
            event.record(stream)
        return _CudaHandle(slot=slot, event=event, output=output)

    def finish(self, handle: _CudaHandle) -> torch.Tensor:
        handle.event.synchronize()
        caller = torch.cuda.current_stream(self.device)
        caller.wait_event(handle.event)
        return handle.output

    def discard(self, handle: _CudaHandle) -> None:
        try:
            handle.event.synchronize()
        except Exception:
            # Best-effort drain of a failed unit; the runner will synchronize next.
            pass

    # ---- internals -------------------------------------------------------

    def _ensure_at_least_one_stream(self) -> None:
        if not self._streams:
            self.open(1)

    def _measure_signature(
        self,
        example: torch.Tensor,
        *,
        decode: Callable[[torch.Tensor], torch.Tensor] | None,
        stream: torch.cuda.Stream,
    ) -> tuple[int, int]:
        """Return (first_replica_bytes, additional_replica_bytes) for one signature."""
        # Without a decode fn we can only bound by the packed input itself; that
        # under-estimates workspace, so callers should pass decode for real budgets.
        if decode is None:
            nbytes = example.untyped_storage().nbytes()
            return nbytes, nbytes

        with torch.cuda.stream(stream):
            example = example.detach()
            example.record_stream(stream)
            torch.accelerator.synchronize(self.device)
            before = torch.accelerator.memory_allocated(self.device)
            out = decode(example)
            stream.synchronize()
            after_first = torch.accelerator.memory_allocated(self.device)
            first = max(0, after_first - before)
            # A second decode on the same stream approximates an additional
            # concurrent replica's steady incremental cost (allocator reuse may
            # make this lower than first). Keep a floor of first//2 so admission
            # never assumes free replicas.
            out2 = decode(example)
            stream.synchronize()
            after_second = torch.accelerator.memory_allocated(self.device)
            additional = max(first // 2, after_second - after_first)
            del out, out2
        return int(first), int(additional)

    def _capture_one(
        self,
        decode: Callable[[torch.Tensor], torch.Tensor],
        example: torch.Tensor,
        stream: torch.cuda.Stream,
    ) -> _CudaGraphReplica:
        with torch.cuda.stream(stream):
            static_input = torch.empty_strided(example.shape, example.stride(), dtype=example.dtype, device=self.device)
            static_input.copy_(example)
            for _ in range(self.warmup_iters):
                warm = decode(static_input)
                del warm
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            # Omitting pool => independent graph-private pool. Concurrent
            # replicas must not share a pool (MiniMax / RFC contract).
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="global"):
                static_output = decode(static_input)
            graph.replay()
            stream.synchronize()
        pool_id = graph.pool()
        pool_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if tuple(segment["segment_pool_id"]) == pool_id
        )
        resident = pool_bytes + static_input.untyped_storage().nbytes()
        return _CudaGraphReplica(graph, static_input, static_output, resident)
