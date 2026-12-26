# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""ROCm architecture gates for validated diffusion AITER kernels."""


def configure_gfx1201_miopen_solvers() -> None:
    import os

    from vllm.platforms.rocm import on_gfx1201

    if on_gfx1201():
        os.environ["MIOPEN_DEBUG_CONV_GEMM"] = "1"
        os.environ["MIOPEN_DEBUG_CONV_DIRECT"] = "1"


def is_aiter_supported_for_diffusion() -> bool:
    from vllm._aiter_ops import (
        is_aiter_found_and_supported,
        is_aiter_found_and_supported_on_rdna,
    )
    from vllm.platforms.rocm import on_gfx1201, on_gfx1250

    configure_gfx1201_miopen_solvers()
    if is_aiter_found_and_supported():
        return True
    return (on_gfx1201() or on_gfx1250()) and is_aiter_found_and_supported_on_rdna()


is_aiter_flash_attn_supported = is_aiter_supported_for_diffusion