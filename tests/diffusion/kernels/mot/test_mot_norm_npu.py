# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

import vllm_omni.diffusion.layers.custom_op as custom_op
from vllm_omni.diffusion.models.bagel.mot.mot_layernorm import MoTRMSNorm

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _NpuPlatform:
    is_rocm = staticmethod(lambda: False)
    is_cuda = staticmethod(lambda: False)
    is_npu = staticmethod(lambda: True)
    is_xpu = staticmethod(lambda: False)
    is_musa = staticmethod(lambda: False)


def test_mot_rms_norm_npu_und_mode_uses_native(monkeypatch):
    monkeypatch.setattr(
        custom_op,
        "current_omni_platform",
        _NpuPlatform(),
    )

    layer = MoTRMSNorm(hidden_size=8)
    assert layer._forward_method.__func__ is MoTRMSNorm.forward_npu

    x = torch.randn(6, 8)
    expected = layer.forward_native(x)
    actual = layer(x)

    torch.testing.assert_close(actual, expected)
