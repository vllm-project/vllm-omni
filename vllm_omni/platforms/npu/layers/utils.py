# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from functools import cache

import torch


@cache
def is_910b(device: torch.device) -> bool:
    """Restrict qualified kernels to the 910B device family."""
    return device.type == "npu" and torch.npu.get_device_name(device).startswith("Ascend910B")
