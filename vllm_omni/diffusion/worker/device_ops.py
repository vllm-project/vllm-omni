# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker device operations for diffusion workers.

``current_omni_platform`` describes the accelerator of the *process*, but a
stage may execute on a different device (``devices: "cpu"`` for an encode
stage on an accelerator host). Worker and runner code that synchronizes,
frees cache or records events goes through the
:class:`DeviceOps` resolved for the worker, so the CPU path is one class
instead of ``if device.type != "cpu"`` guards at every call site.
"""

from __future__ import annotations

from typing import Any

import torch


def is_cpu_execution(od_config: Any = None, device: torch.device | None = None) -> bool:
    """True when the diffusion worker executes on host CPU."""
    if device is not None and device.type == "cpu":
        return True
    return getattr(od_config, "execution_device", None) == "cpu"


class DeviceOps:
    """Accelerator device operations; delegates to an ``OmniPlatform``."""

    is_cpu = False
    # None keeps the platform's default distributed backend.
    dist_backend: str | None = None

    def __init__(self, platform: Any = None) -> None:
        self._platform_override = platform

    def _platform(self):
        if self._platform_override is not None:
            return self._platform_override
        from vllm_omni.platforms import current_omni_platform

        return current_omni_platform

    def torch_device(self, local_rank: int) -> torch.device:
        return self._platform().get_torch_device(local_rank)

    def set_device(self, device: torch.device) -> None:
        self._platform().set_device(device)

    def current_device_index(self) -> int:
        return self._platform().current_device()

    def synchronize(self) -> None:
        self._platform().synchronize()

    def empty_cache(self) -> None:
        self._platform().empty_cache()

    def record_event(self) -> Any:
        return self._platform().record_device_event()

    def make_side_stream(self, device: torch.device) -> torch.Stream | None:
        # Platforms whose get_torch_device() omits the index (e.g. TPU) use
        # the index that set_device() selected.
        if device.index is None and device.type != "cpu":
            device = torch.device(device.type, torch.accelerator.current_device_index())
        return torch.Stream(device=device)


class CpuDeviceOps(DeviceOps):
    """Host CPU execution: no device state, gloo collectives."""

    is_cpu = True
    dist_backend = "gloo"

    def torch_device(self, local_rank: int) -> torch.device:
        return torch.device("cpu")

    def set_device(self, device: torch.device) -> None:
        return None

    def current_device_index(self) -> int:
        return 0

    def synchronize(self) -> None:
        return None

    def empty_cache(self) -> None:
        return None

    def record_event(self) -> Any:
        return None

    def make_side_stream(self, device: torch.device) -> torch.Stream | None:
        return None


def device_ops_for(od_config: Any = None, device: torch.device | None = None, platform: Any = None) -> DeviceOps:
    """Return the :class:`DeviceOps` for a worker's config/device.

    ``platform`` defaults to ``current_omni_platform`` resolved at call time.
    """
    return CpuDeviceOps() if is_cpu_execution(od_config, device) else DeviceOps(platform)
