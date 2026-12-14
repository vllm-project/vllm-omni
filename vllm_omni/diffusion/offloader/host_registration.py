# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Platform-neutral lifecycle for registering existing host mappings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch

from vllm_omni.host_weight_runtime import MappedHostRegion


class HostRegistrationError(RuntimeError):
    """Raised when existing host ranges cannot be registered safely."""


class HostRegistrationBudgetError(HostRegistrationError):
    """Raised before mutation when the complete mapping exceeds its budget."""


class HostRegistrationCleanupError(HostRegistrationError):
    """Raised when registered ranges cannot be released safely."""

    def __init__(self, message: str, *, active_registration: HostRegistration | None = None) -> None:
        super().__init__(message)
        self.active_registration = active_registration


class HostRegistration(Protocol):
    """Transport-owned registration for one process-local host mapping."""

    @property
    def total_bytes(self) -> int: ...

    @property
    def region_count(self) -> int: ...

    def close(self) -> tuple[str, ...]: ...


def register_host_mappings(
    regions: Sequence[MappedHostRegion],
    *,
    device: torch.device,
    max_bytes: int | None,
    allow_writable: bool = False,
) -> HostRegistration:
    """Register ranges with the active platform implementation.

    The ranges are immutable mappings, unless ``allow_writable`` admits
    writable ones for devices that cannot register a read-only mapping.
    """
    if device.type == "cuda":
        from .cuda_host_registration import CudaHostRegistration

        return CudaHostRegistration.create(regions, max_bytes=max_bytes, allow_writable=allow_writable)
    raise HostRegistrationError(f"host-mapping registration is not supported on {device.type}")


def read_only_host_registration_supported(device: torch.device) -> bool:
    """Whether ``device`` can register a host mapping it may not write to."""
    if device.type == "cuda":
        from .cuda_host_registration import read_only_registration_supported

        return read_only_registration_supported()
    return False


__all__ = [
    "HostRegistration",
    "HostRegistrationBudgetError",
    "HostRegistrationCleanupError",
    "HostRegistrationError",
    "read_only_host_registration_supported",
    "register_host_mappings",
]
