# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import functools
from collections.abc import Callable, Sequence

import torch
from vllm.config import VllmConfig
from vllm.config.kernel import IrOpPriorityConfig
from vllm.logger import init_logger
from vllm.platforms.xpu import XPUPlatform

from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum, pause_gc_during_capture
from vllm_omni.platforms.xpu.patch import apply_patches
from vllm_omni.platforms.xpu.utils import supports_xpu_graph

logger = init_logger(__name__)

# First IP-version major of Intel Xe3P; Xe2 (BMG) reports 20.
_XE3P_MIN_IP_MAJOR = 35


@functools.cache
def _is_xe3p_device(device_index: int) -> bool:
    try:
        version = torch.xpu.get_device_capability(device_index).get("version")
    except Exception:  # noqa: BLE001 - no device / old torch: not Xe3P
        return False
    major = str(version or "").split(".", 1)[0]
    return major.isdigit() and int(major) >= _XE3P_MIN_IP_MAJOR


class XPUOmniPlatform(OmniPlatform, XPUPlatform):
    """XPU/Intel GPU implementation of OmniPlatform.

    Inherits all XPU-specific implementations from vLLM's XPUPlatform,
    and adds Omni-specific interfaces from OmniPlatform.
    """

    _omni_enum = OmniPlatformEnum.XPU

    def __init__(self):
        super().__init__()
        apply_patches()

    def is_xe3p(self) -> bool:
        """Whether the current XPU device is Intel Xe3P (e.g. Crescent Island).

        Read from the device's IP version (``torch.xpu.get_device_capability()["version"]``):
        Xe3P reports major >= 35, Xe2 (BMG, e.g. Arc Pro B60/B70) reports 20.x. Cached per
        device index; called lazily (never at import), so no XPU context is created early.
        """
        return _is_xe3p_device(torch.xpu.current_device())

    @classmethod
    def get_vae_tile_backend_cls(cls) -> type:
        from vllm_omni.platforms.xpu.vae_tile_backend import XpuVaeTileBackend

        return XpuVaeTileBackend

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        return "vllm_omni.platforms.xpu.worker.xpu_ar_worker.XPUARWorker"

    @classmethod
    def get_omni_generation_worker_cls(cls) -> str:
        return "vllm_omni.platforms.xpu.worker.xpu_generation_worker.XPUGenerationWorker"

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = False,
    ) -> str:
        # XPU has no TRTLLM backend; arg accepted for signature parity but unused.
        compute_capability = torch.xpu.get_device_capability()
        # Intel Max 1100 and 1550 will not support flash_attn currently
        flash_attn_supported = compute_capability["architecture"] not in [13136561920]

        if selected_backend is not None:
            backend_upper = selected_backend.upper()
            cls.validate_diffusion_attn_backend(backend_upper)
            if backend_upper in ("FLASH_ATTN_HUB", "FLASH_ATTN_3_HUB"):
                logger.warning(
                    "HuggingFace kernels-backed FlashAttention is "
                    "not supported on XPU. Falling back to local "
                    "FLASH_ATTN."
                )
                backend_upper = "FLASH_ATTN"

            backend = DiffusionAttentionBackendEnum[backend_upper]
            logger.debug("Using diffusion attention backend '%s'", backend_upper)
            return backend.get_path()

        if flash_attn_supported:
            logger.debug("Defaulting to diffusion attention backend FLASH_ATTN")
            return DiffusionAttentionBackendEnum.FLASH_ATTN.get_path()

        logger.debug("Defaulting to diffusion attention backend SDPA")
        return DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        return True

    @classmethod
    def get_default_stage_config_path(cls) -> str:
        return "vllm_omni/platforms/xpu/stage_configs"

    @classmethod
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        if local_rank is None:
            return torch.device("xpu")
        return torch.device("xpu", local_rank)

    @classmethod
    def get_device_count(cls) -> int:
        return torch.xpu.device_count()

    @classmethod
    def get_device_version(cls) -> str | None:
        # XPU does not have a version string like CUDA
        return None

    @classmethod
    def synchronize(cls) -> None:
        torch.xpu.synchronize()

    def capture_graph(
        self, capture: Callable[[], None], generators: Sequence[torch.Generator] = ()
    ) -> torch.xpu.XPUGraph | None:
        # torch.xpu.graph has no capture_error_mode. Each graph also gets a
        # private pool: on torch 2.14+xpu, capturing into a shared pool after
        # another graph in it was freed hits an XPUCachingAllocator assert.
        if not supports_xpu_graph():
            return None
        graph = torch.xpu.XPUGraph()
        for generator in generators:
            graph.register_generator_state(generator)
        with pause_gc_during_capture(), torch.xpu.graph(graph):
            capture()
        return graph

    @classmethod
    def is_graph_capturing(cls) -> bool:
        return supports_xpu_graph() and torch.xpu.is_current_stream_capturing()

    @classmethod
    def get_graphed_forward_cls(cls) -> type:
        from vllm_omni.diffusion.xpu_graph import XPUGraphedForward

        return XPUGraphedForward

    @classmethod
    def get_free_memory(cls, device: torch.device | None = None) -> int:
        free, _ = torch.xpu.mem_get_info(device)
        return free

    @classmethod
    def get_device_memory(cls, device: torch.device | None = None) -> tuple[int, int]:
        free, total = torch.xpu.mem_get_info(device)
        return free, total

    @classmethod
    def memory_reserved(cls, device: torch.device | int | None = None) -> int:
        return int(torch.xpu.memory_reserved(device))

    @classmethod
    def get_profiler_cls(cls) -> str:
        """Return XPU-specific profiler that handles XPU events."""
        return "vllm_omni.platforms.xpu.profiler.XPUTorchProfilerWrapper"

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config: VllmConfig) -> IrOpPriorityConfig:
        """Copied from upstream XPUPlatform with inductor-aware logic.

        When inductor is active (compiling) use native as the default;
        otherwise prefer vllm_c where available.
        """
        from vllm.config.compilation import CompilationMode

        cc = vllm_config.compilation_config
        using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
        default = ["native"] if using_inductor else ["vllm_c", "native"]

        # Mirrors upstream XPUPlatform defaults: `gelu_and_mul_sparse` has no XPU
        # provider, so it must not fall back to `default` (which contains
        # `vllm_c`) via IrOpPriorityConfig.with_default.
        return IrOpPriorityConfig.with_default(default, gelu_and_mul_sparse=["native"])
