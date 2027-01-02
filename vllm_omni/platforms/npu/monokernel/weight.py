# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CATLASS zN packing, shared across projections and model families."""

import torch


@torch.no_grad()
def pack_zn(weight: torch.Tensor) -> torch.Tensor:
    """Pack [N,K] to [N/C0,K,C0] without quantizing or changing channel order.

    Each contiguous panel is 32 bytes wide. Keep any per-channel scale
    separately in original output-channel order. CPU packing is useful for
    offline conversions and layout tests.
    """
    if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.int8):
        raise ValueError("expected a BF16 or INT8 [N, K] weight")
    if weight.device.type == "npu":
        import torch_npu

        fmt = int(torch_npu.get_npu_format(weight))
        if fmt == 29:
            weight = torch_npu.npu_format_cast(weight, 2)
        elif fmt != 2:
            raise ValueError("expected plain or FRACTAL_NZ weights")
    n, k = weight.shape
    lanes = 32 // weight.element_size()
    if not n or not k or n % lanes or k % 16:
        raise ValueError(f"zN requires positive N divisible by {lanes} and K divisible by 16")
    return weight.reshape(n // lanes, lanes, k).transpose(1, 2).contiguous()
