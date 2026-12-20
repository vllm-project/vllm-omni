# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from torch import nn


def linear_correction(
    q_feature: torch.Tensor, k_feature: torch.Tensor, v: torch.Tensor, proj_l: nn.Module
) -> torch.Tensor:
    kv = k_feature.transpose(-1, -2) @ v
    denominator = 1e-5 + (q_feature * k_feature.sum(dim=-2, keepdim=True)).sum(dim=-1, keepdim=True)
    linear = (q_feature @ kv) / denominator
    with torch.amp.autocast("npu", dtype=torch.bfloat16):
        return proj_l(linear)
