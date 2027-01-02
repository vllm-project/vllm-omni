# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Host-CPU OmniPlatform for ``devices: "cpu"`` stage workers.

Never auto-detected (every host has a CPU); selected with
``VLLM_OMNI_PLATFORM=cpu``, which the diffusion executor sets for the
workers of a CPU stage.
"""

import torch
from vllm.platforms.interface import PlatformEnum

from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.platforms.interface import OmniPlatformEnum, UnspecifiedOmniPlatform


class CPUOmniPlatform(UnspecifiedOmniPlatform):
    _omni_enum = OmniPlatformEnum.CPU
    _enum = PlatformEnum.CPU
    device_name = "cpu"
    dist_backend = "gloo"

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        return "vllm_omni.worker.gpu_ar_worker.GPUARWorker"

    @classmethod
    def get_omni_generation_worker_cls(cls) -> str:
        return "vllm_omni.worker.gpu_generation_worker.GPUGenerationWorker"

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = False,
    ) -> str:
        del head_size, allow_trtllm_default
        if selected_backend is not None:
            backend_upper = selected_backend.upper()
            cls.validate_diffusion_attn_backend(backend_upper)
            return DiffusionAttentionBackendEnum[backend_upper].get_path()
        return DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        del device_id
        return "cpu"

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        del device
        return 0.0

    @classmethod
    def reset_peak_memory_stats(cls, device: torch.device | int | None = None) -> None:
        del device

    @classmethod
    def max_memory_reserved(cls, device: torch.device | int | None = None) -> int:
        del device
        return 0

    @classmethod
    def max_memory_allocated(cls, device: torch.device | int | None = None) -> int:
        del device
        return 0

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        return False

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
