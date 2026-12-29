# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm.config import VllmConfig
from vllm.config.kernel import IrOpPriorityConfig
from vllm.logger import init_logger
from vllm_sail.platform import PPUPlatform

from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

logger = init_logger(__name__)


class PPUOmniPlatform(PPUPlatform, CudaOmniPlatform):
    """vLLM's PPU runtime with Omni's CUDA-compatible workers and stage defaults."""

    @classmethod
    def is_ppu(cls) -> bool:
        # Omni owns this identity instead of relying on vllm-sail's method via the MRO.
        return True

    @classmethod
    def supports_diffusion_dense_flash_attention(cls) -> bool:
        return cls.has_flash_attn_package()

    @classmethod
    def has_flash_attn_package(cls) -> bool:
        from vllm_omni.diffusion.attention.backends.utils.fa import HAS_FLASH_ATTN

        return HAS_FLASH_ATTN

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = False,
    ) -> str:
        """Select the SDK's FlashAttention 3 or Torch SDPA; other backends are rejected.

        ``head_size`` and ``allow_trtllm_default`` are accepted for signature parity but unused.
        """
        if selected_backend is None:
            selected_backend = "FLASH_ATTN" if cls.has_flash_attn_package() else "TORCH_SDPA"
            logger.debug("Defaulting to diffusion attention backend %s on SAIL PPU", selected_backend)
        backend = selected_backend.upper()
        if backend not in ("FLASH_ATTN", "TORCH_SDPA"):
            raise ValueError(f"{backend} is unavailable on SAIL PPU. Select FLASH_ATTN or TORCH_SDPA.")
        if backend == "FLASH_ATTN" and not cls.has_flash_attn_package():
            raise ImportError("FLASH_ATTN on SAIL PPU requires the SDK's FlashAttention 3 package.")
        cls.validate_diffusion_attn_backend(backend)
        return DiffusionAttentionBackendEnum[backend].get_path()

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config: VllmConfig) -> IrOpPriorityConfig:
        # vllm-sail inherits upstream CUDA defaults, which run `gelu_and_mul_sparse`
        # with Triton; it has no `vllm_c` provider. Other ops use native kernels.
        return IrOpPriorityConfig.with_default(["native"], gelu_and_mul_sparse=["triton", "native"])

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        return False
