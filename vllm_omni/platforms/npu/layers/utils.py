# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from functools import cache

import torch

# Ascend 910B exposes 40 AI vector cores; kernels launch one program per core.
VECTOR_CORES = 40
# Element count a single Triton launch can address with 32-bit offsets.
MAX_LAUNCH_ELEMENTS = 2**31


@cache
def is_910b(device: torch.device) -> bool:
    """Restrict qualified kernels to the 910B device family."""
    return device.type == "npu" and torch.npu.get_device_name(device).startswith("Ascend910B")
