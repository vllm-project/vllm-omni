# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from vllm import envs
from vllm.config import VllmConfig
from vllm.config.kernel import IrOpPriorityConfig
from vllm.logger import init_logger
from vllm.platforms.rocm import RocmPlatform

from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum
from vllm_omni.platforms.rocm.patch import apply_patches

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

logger = init_logger(__name__)


class RocmOmniPlatform(OmniPlatform, RocmPlatform):
    """ROCm/AMD GPU implementation of OmniPlatform.

    Inherits all ROCm-specific implementations from vLLM's RocmPlatform,
    and adds Omni-specific interfaces from OmniPlatform.


    NOTE: AR Attention Backend Overriding Logic:
    ------------------------------------------
    Since vLLM v0.19.0, the default attention backend is ROCM_ATTN for ROCm.
    However, the compatibility of ROCM_ATTN with Omni is not guaranteed.
    Therefore, we still use TRITON_ATTN as the default attention backend,
    when the selected_backend is not specified.

    So the behaviour of the attention backend overriding logic currently lives in
    extract_legacy_stage_metadata in `vllm_omni/engine/stage_init_utils.py`

    ```
    if current_omni_platform.is_rocm():
        print(f"engine_args: {str(engine_args)}")
        if engine_args.get("attention_backend") is None:
            from vllm._aiter_ops import rocm_aiter_ops

            if rocm_aiter_ops.is_enabled():
                engine_args["attention_backend"] = "ROCM_AITER_FA"
            # Before vLLM v0.19.0, the default attention backend is TRITON_ATTN for ROCm.
            # Since vLLM v0.19.0, the default attention backend is ROCM_ATTN for ROCm.
            # However, the compatibility of ROCM_ATTN with Omni is not guaranteed.
            # Therefore, we still use TRITON_ATTN as the default attention backend,
            # when the selected_backend is not specified.
            engine_args["attention_backend"] = "TRITON_ATTN"
    ```

    """

    _omni_enum = OmniPlatformEnum.ROCM

    def __init__(self):
        super().__init__()
        apply_patches()

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        return "vllm_omni.worker.gpu_ar_worker.GPUARWorker"

    @classmethod
    def get_omni_generation_worker_cls(cls) -> str:
        return "vllm_omni.worker.gpu_generation_worker.GPUGenerationWorker"

    @classmethod
    def has_flash_attn_package(cls) -> bool:
        from vllm_omni.diffusion.attention.backends.utils.fa import is_flash_attn_installed

        return is_flash_attn_installed()

    @classmethod
    def apply_diffusion_model_patches(cls, model: nn.Module, od_config: "OmniDiffusionConfig") -> None:
        from vllm_omni.platforms.rocm.patch.worker.patch_groupnorm import apply_aiter_groupnorm

        apply_aiter_groupnorm(model, od_config.model_class_name)

    @classmethod
    def init_diffusion_worker_vllm_config(cls, vllm_config: VllmConfig) -> None:
        import os

        # MIOpen's ConvAsmImplicitGemmGTCDynamicFwdXdlopsNHWC solver returns
        # different bf16 conv outputs for identical inputs, so the same seeded
        # SDXL request produces different images on MI300. Disable only this
        # solver before the worker runs its first conv; an explicit user
        # setting wins.
        os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS_NHWC", "0")

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = False,
    ) -> str:
        """Get the diffusion attention backend class path for ROCm platform.

        ROCm supports FLASH_ATTN via the aiter library, and SDPA as fallback.

        Args:
            selected_backend: User-selected backend name (e.g., "FLASH_ATTN",
                "TORCH_SDPA"). If None, uses platform default.
            head_size: Attention head size.
            allow_trtllm_default: Does not support TRTLLM backend;
                arg accepted for signature parity but unused.
        Returns:
            Fully qualified class path of the selected backend.
        """
        from vllm._aiter_ops import is_aiter_found_and_supported
        from vllm.platforms.rocm import on_gfx1250

        # Check if aiter is available for Flash Attention support
        # aiter currently only is supported on gfx942, gfx950 and gfx1250
        # https://github.com/vllm-project/vllm/blob/main/vllm/_aiter_ops.py
        compute_capability = torch.cuda.get_device_capability()
        major, minor = compute_capability
        capability = major * 10 + minor
        aiter_supported = is_aiter_found_and_supported() and (90 < capability < 100 or on_gfx1250())

        if selected_backend is not None:
            backend_upper = selected_backend.upper()
            cls.validate_diffusion_attn_backend(backend_upper)
            if backend_upper in ("FLASH_ATTN_HUB", "FLASH_ATTN_3_HUB"):
                logger.warning(
                    "HuggingFace kernels-backed FlashAttention is "
                    "not supported on ROCm. Falling back to local "
                    "FLASH_ATTN."
                )
                backend_upper = "FLASH_ATTN"

            if (
                backend_upper == "FLASH_ATTN"
                and not aiter_supported
                and os.environ.get("VLLM_OMNI_ROCM_TRITON_FA") == "1"
            ):
                os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
                try:
                    from flash_attn import flash_attn_func as _fa_func  # noqa: F401
                    from flash_attn import (  # noqa: F401
                        flash_attn_varlen_func as _fa_varlen,
                    )
                except Exception as exc:
                    logger.warning(
                        "VLLM_OMNI_ROCM_TRITON_FA=1 was set, but `flash_attn` "
                        "could not be imported (%s). Falling back to TORCH_SDPA.",
                        exc,
                    )
                    return DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()
                return DiffusionAttentionBackendEnum.FLASH_ATTN.get_path()
            if backend_upper == "FLASH_ATTN" and not aiter_supported:
                logger.warning(
                    "Flash Attention requires `aiter` library which is only supported "
                    "on gfx942, gfx950 and gfx1250. Falling back to TORCH_SDPA backend."
                )
                logger.debug("Defaulting to diffusion attention backend SDPA")
                return DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()
            backend = DiffusionAttentionBackendEnum[backend_upper]
            logger.debug("Using diffusion attention backend '%s'", backend_upper)
            return backend.get_path()

        # Choose to enable Flash Attention by default on ROCm
        # whenever possible as it is the fastest backend
        if aiter_supported:
            logger.debug("Defaulting to diffusion attention backend FLASH_ATTN")
            return DiffusionAttentionBackendEnum.FLASH_ATTN.get_path()

        logger.debug("Defaulting to diffusion attention backend SDPA")
        return DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        return True

    @classmethod
    def get_default_stage_config_path(cls) -> str:
        return "vllm_omni/deploy"

    @classmethod
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        if local_rank is None:
            return torch.device("cuda")
        return torch.device("cuda", local_rank)

    @classmethod
    def get_device_count(cls) -> int:
        return torch.accelerator.device_count()

    @classmethod
    def get_device_version(cls) -> str | None:
        if torch.version.hip is not None:
            hip_version = torch.version.hip
            return hip_version.split("-")[0]
        return None

    @classmethod
    def synchronize(cls) -> None:
        torch.accelerator.synchronize()

    @classmethod
    def record_device_event(cls) -> torch.Event | None:
        try:
            event = torch.Event()
            event.record()
            return event
        except Exception:
            logger.warning("Failed to record device event for cross-stream sync")
            return None

    @classmethod
    def get_free_memory(cls, device: torch.device | None = None) -> int:
        free, _ = torch.cuda.mem_get_info(device)
        return free

    @classmethod
    def get_device_memory(cls, device: torch.device | None = None) -> tuple[int, int]:
        free, total = torch.cuda.mem_get_info(device)
        return free, total

    @classmethod
    def memory_reserved(cls, device: torch.device | int | None = None) -> int:
        return int(torch.cuda.memory_reserved(device))

    @classmethod
    def set_device_control_env_var(cls, devices: str | int | None) -> None:
        import os

        visible = "" if devices is None else str(devices)
        os.environ["HIP_VISIBLE_DEVICES"] = visible
        os.environ["CUDA_VISIBLE_DEVICES"] = visible

    @classmethod
    def unset_device_control_env_var(cls) -> None:
        import os

        os.environ.pop("HIP_VISIBLE_DEVICES", None)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config: VllmConfig) -> IrOpPriorityConfig:
        """Copied from upstream RocmPlatform with inductor-aware logic.

        When inductor is active (compiling) use native as the default;
        otherwise prefer vllm_c kernels where available.
        Preserves omni-specific is_custom_op_enabled('rms_norm') check.
        """
        from vllm.config.compilation import CompilationMode
        from vllm.platforms.rocm import on_gfx90a

        # TODO(luka/TJ) use aiter, vllm_c, native by default on ROCm
        cc = vllm_config.compilation_config
        using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
        default = ["native"] if using_inductor else ["vllm_c", "native"]

        # This (mostly) preserves previous CustomOp behavior
        # Necessary on ROCm because it's common that users
        # enable rms_norm to use the aiter kernel.
        # TODO(luka/TJ) remove env vars completely
        # AITER rmsnorm is not built for gfx90a and segfaults (upstream 2622ee21aa).
        # Keep the Omni custom-op gate; do not switch to cudagraph_mode / on_rdna4.
        if (
            cc.is_custom_op_enabled("rms_norm")
            and envs.VLLM_ROCM_USE_AITER
            and envs.VLLM_ROCM_USE_AITER_RMSNORM
            and not on_gfx90a()
        ):
            rms_norm = ["aiter"] + default
        else:
            rms_norm = default

        # Ported from upstream #58838 ([vLLM IR][RoPE] CUDA + ROCm/AITER): the
        # aiter prepend must stay nested inside the `uses_rope_kernel()` gate.
        from vllm._aiter_ops import rocm_aiter_ops

        rotary_embedding_query_only = default
        rotary_embedding = default
        if cc.uses_rope_kernel():
            rotary_embedding_query_only = [
                "vllm_c",
                *(p for p in default if p != "vllm_c"),
            ]
            rotary_embedding = rotary_embedding_query_only
            if rocm_aiter_ops.is_triton_rotary_embed_enabled():
                rotary_embedding = ["aiter", *rotary_embedding]

        # Mirrors upstream RocmPlatform defaults: `gelu_and_mul_sparse` has no
        # ROCm-specific provider, so it must not fall back to `default` (which
        # contains `vllm_c`) via IrOpPriorityConfig.with_default.
        return IrOpPriorityConfig.with_default(
            default,
            rms_norm=rms_norm,
            fused_add_rms_norm=rms_norm,
            gelu_and_mul_sparse=["native"],
            rotary_embedding=rotary_embedding,
            rotary_embedding_query_only=rotary_embedding_query_only,
        )
