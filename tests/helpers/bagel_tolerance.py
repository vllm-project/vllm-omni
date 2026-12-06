# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Platform-specific tolerance for BAGEL shared-memory img2img probes."""

PIXEL_TOLERANCE = 10
# Four H100 runs reproduced the same maximum channel delta of 11.
SM90_PIXEL_TOLERANCE = 12
# Three independent MI300X MERGE runs reproduced a maximum channel delta of
# 21 at one img2img probe while the other nine probes and text2img remained
# within their existing bounds. Retain four levels of headroom for ROCm drift.
ROCM_PIXEL_TOLERANCE = 25


def _img2img_pixel_tolerance() -> int:
    """Allow observed per-platform variance without initializing CUDA."""
    from vllm_omni.platforms import current_omni_platform

    if current_omni_platform.is_rocm():
        return ROCM_PIXEL_TOLERANCE
    if current_omni_platform.is_cuda():
        try:
            from vllm.platforms.cuda import NvmlCudaPlatform

            capability = NvmlCudaPlatform.get_device_capability(0)
        except Exception:
            # The default tolerance still applies when NVML is unavailable.
            return PIXEL_TOLERANCE
        if capability is not None and (capability.major, capability.minor) == (9, 0):
            return SM90_PIXEL_TOLERANCE
    return PIXEL_TOLERANCE
