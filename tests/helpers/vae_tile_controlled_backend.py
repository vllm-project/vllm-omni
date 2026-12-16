# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scriptable backend for ``VaeTileRunner`` tests (RFC #10537 PR2).

Decodes synchronously on the host, but records slot occupancy, authorization
and ordering so admission, exclusion and drain-before-invalidation can be
asserted without a real device.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Hashable, Mapping
from typing import Any

import torch

from vllm_omni.diffusion.vae_tile_admission import SignatureCost, VaeTileCostProfile
from vllm_omni.diffusion.vae_tile_runtime import CaptureAuthorization


class ControlledBackend:
    enable_graph = False
    allow_batch_and_streams = True
    owns_output = False

    def __init__(
        self,
        *,
        max_streams: int = 4,
        shared_bytes: int = 0,
        replica_cost: Callable[[Hashable], SignatureCost] | None = None,
        on_measure: Callable[[CaptureAuthorization], None] | None = None,
        fail_submit_at: int | None = None,
    ) -> None:
        self.max_streams = max_streams
        self.shared_bytes = shared_bytes
        self.replica_cost = replica_cost or (lambda sig: SignatureCost(100, 100))
        self.on_measure = on_measure
        self.fail_submit_at = fail_submit_at

        self.events: list[str] = []
        self.measure_calls = 0
        self.open_streams: list[int] = []
        self.releases: list[str] = []
        self.synchronizations = 0
        self.max_in_flight = 0
        self.discarded = 0
        self._in_flight: dict[int, int] = {}
        self._next_handle = 0
        self._submits = 0
        self._lock = threading.Lock()

    def measure_costs(
        self,
        representatives: Mapping[Hashable, torch.Tensor],
        *,
        authorization: CaptureAuthorization,
        execute=None,
    ) -> VaeTileCostProfile:
        authorization.require_active()
        self.measure_calls += 1
        self.events.append("measure")
        if self.on_measure is not None:
            self.on_measure(authorization)
        return VaeTileCostProfile(
            shared_bytes=self.shared_bytes,
            signatures={sig: self.replica_cost(sig) for sig in representatives},
            max_streams=self.max_streams,
        )

    def open(self, streams: int) -> None:
        self.open_streams.append(streams)
        self.events.append(f"open:{streams}")

    def submit(self, slot: int, execute: Callable[[torch.Tensor], torch.Tensor], packed: torch.Tensor) -> Any:
        with self._lock:
            self._submits += 1
            if self.fail_submit_at is not None and self._submits == self.fail_submit_at:
                raise RuntimeError("controlled submit failure")
            assert slot not in self._in_flight.values(), f"slot {slot} reused while in flight"
            handle = self._next_handle
            self._next_handle += 1
            self._in_flight[handle] = slot
            self.max_in_flight = max(self.max_in_flight, len(self._in_flight))
            self.events.append(f"submit:{slot}")
        output = execute(packed)
        return handle, output

    def finish(self, handle: Any) -> torch.Tensor:
        key, output = handle
        with self._lock:
            slot = self._in_flight.pop(key)
            self.events.append(f"finish:{slot}")
        return output

    def discard(self, handle: Any) -> None:
        key, _ = handle
        with self._lock:
            self._in_flight.pop(key, None)
            self.discarded += 1
            self.events.append("discard")

    def synchronize(self) -> None:
        self.synchronizations += 1

    def release(self, reason: str) -> None:
        self.releases.append(reason)
        self.events.append(f"release:{reason}")
