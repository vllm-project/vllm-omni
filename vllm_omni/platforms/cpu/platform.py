# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Host-CPU OmniPlatform for ``devices: "cpu"`` stage workers.

Never auto-detected (every host has a CPU); selected with
``VLLM_OMNI_PLATFORM=cpu``, which the diffusion executor sets for the
workers of a CPU stage.
"""

import torch
from vllm.platforms.interface import PlatformEnum

from vllm_omni.platforms.interface import OmniPlatformEnum, UnspecifiedOmniPlatform


class CPUOmniPlatform(UnspecifiedOmniPlatform):
    _omni_enum = OmniPlatformEnum.CPU
    _enum = PlatformEnum.CPU
    dist_backend = "gloo"

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """CPU has no current-device state."""

    @classmethod
    def current_device(cls) -> int:
        return 0

    @classmethod
    def synchronize(cls) -> None:
        """CPU ops are synchronous."""

    @classmethod
    def record_device_event(cls) -> None:
        """CPU ops are synchronous and do not record accelerator events."""
        return None
