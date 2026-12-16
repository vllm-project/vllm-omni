# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Optional MindIE-SD dispatch for MAGI-2 TurboVAE."""

from functools import cache
from types import ModuleType

import torch
import torch.nn as nn


@cache
def _get_mindiesd() -> ModuleType | None:
    try:
        import mindiesd
    except ImportError:
        return None

    if not hasattr(mindiesd, "channel_rms_norm_act") or not hasattr(mindiesd, "is_channel_rms_norm_act_supported"):
        return None
    return mindiesd


def try_rmsnorm_activation(x: torch.Tensor, eps: float, activation: nn.Module | None) -> torch.Tensor | None:
    act = {nn.SiLU: "silu", nn.ReLU: "relu"}.get(type(activation))
    if activation is not None and act is None:
        return None

    sd = _get_mindiesd()
    if sd is None or not sd.is_channel_rms_norm_act_supported(x, eps, act):
        return None
    return sd.channel_rms_norm_act(x, eps, act, fused=True)
