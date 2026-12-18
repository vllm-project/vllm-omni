# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device backend contract and eager implementation for image tiles."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Protocol

import torch

from vllm_omni.diffusion.vae_tile_admission import SignatureCost, VaeTileAdmissionError
from vllm_omni.diffusion.vae_tile_runtime import CaptureAuthorization


def packed_signature(tensor: torch.Tensor) -> Hashable:
    strides = tuple(0 if size == 1 else stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))
    return tuple(tensor.shape), strides, tensor.dtype, tensor.device


Forward = Callable[[torch.Tensor], torch.Tensor]


class VaeTileBackend(Protocol):
    enable_graph: bool

    def measure(
        self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization
    ) -> SignatureCost: ...
    def capture(self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization) -> int: ...
    def replay(self, tensor: torch.Tensor) -> torch.Tensor: ...
    def synchronize(self) -> None: ...
    def release(self, reason: str) -> None: ...


class EagerTileBackend:
    enable_graph = False

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)

    def measure(self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization) -> SignatureCost:
        authorization.require_active()
        if self.device.type == "cpu":
            raise VaeTileAdmissionError("CPU memory profiling unavailable")
        api = torch.get_device_module(self.device)
        self.synchronize()
        api.reset_peak_memory_stats(self.device)
        baseline = api.memory_allocated(self.device)
        with torch.inference_mode():
            packed = example.clone()
            output = execute(packed)
            owned = output.clone()
            self.synchronize()
            peak = api.max_memory_allocated(self.device) - baseline
            return SignatureCost(peak, owned.nbytes, packed.nbytes + owned.nbytes)

    def capture(self, example: torch.Tensor, execute: Forward, authorization: CaptureAuthorization) -> int:
        raise NotImplementedError

    def replay(self, tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def synchronize(self) -> None:
        if self.device.type != "cpu":
            torch.accelerator.current_stream(self.device).synchronize()

    def release(self, reason: str) -> None:
        pass
