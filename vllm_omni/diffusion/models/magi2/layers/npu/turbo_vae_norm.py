# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Optional MindIE-SD dispatch for MAGI-2 TurboVAE."""

import torch
import torch.nn as nn

from vllm_omni.platforms.npu import is_a5


def try_rmsnorm_activation(x: torch.Tensor, eps: float, activation: nn.Module | None) -> torch.Tensor | None:
    if not is_a5(x.device):
        return None

    act = {nn.SiLU: "silu", nn.ReLU: "relu"}.get(type(activation))
    if activation is not None and act is None:
        return None

    try:
        from mindiesd import channel_rms_norm_act
    except ImportError:
        return None

    return channel_rms_norm_act(x, eps, act, fused=None)
