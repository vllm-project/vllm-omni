# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Select the Flux3 kernel adapter from runtime configuration and support."""

from __future__ import annotations

from vllm_omni.diffusion.models.flux3.flux3_kernel_adapter import Flux3KernelAdapter, QKNormRopeFn
from vllm_omni.platforms import current_omni_platform


def build_flux3_kernel_adapter(*, qk_norm_rope: QKNormRopeFn) -> Flux3KernelAdapter:
    """Return the Flux3 kernel adapter for the current platform and installed kernels."""
    if current_omni_platform.is_npu():
        from vllm_omni.diffusion.models.flux3.flux3_npu_ops import (
            Flux3AscendKernelAdapter,
            eagle_qkv_qknorm_rope_available,
        )

        if eagle_qkv_qknorm_rope_available():
            return Flux3AscendKernelAdapter(qk_norm_rope)
    return Flux3KernelAdapter(qk_norm_rope)


__all__ = ["build_flux3_kernel_adapter"]
