# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device backend contract and eager implementation for image tiles."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import torch

from vllm_omni.diffusion.vae_tile_admission import SignatureCost, VaeTileAdmissionError
from vllm_omni.diffusion.vae_tile_runtime import CaptureAuthorization
from vllm_omni.platforms import current_omni_platform


def packed_signature(tensor: torch.Tensor) -> tuple:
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
        api = torch.accelerator if self.device.type == "mps" else torch.get_device_module(self.device)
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
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type != "cpu":
            torch.accelerator.current_stream(self.device).synchronize()

    def release(self, reason: str) -> None:
        pass


def create_vae_tile_backend(
    device: torch.device | str,
    *,
    enable_graph: bool = False,
    **kwargs: Any,
) -> VaeTileBackend:
    """Return the platform backend for ``device``, or the serial eager fallback."""
    device = torch.device(device)
    if device.type != current_omni_platform.device_type:
        return EagerTileBackend(device)
    backend_cls = current_omni_platform.get_vae_tile_backend_cls()
    if backend_cls is None:
        return EagerTileBackend(device)
    graph_supported = getattr(backend_cls, "graph_supported", None)
    if enable_graph and graph_supported is not None and not graph_supported():
        enable_graph = False
    return backend_cls(device, enable_graph=enable_graph, **kwargs)
