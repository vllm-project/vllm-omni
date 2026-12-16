# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.turbo_vae import _RMSNorm

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@hardware_test(res={"npu": "A5"})
@pytest.mark.parametrize("channels", [64, 128, 256, 512])
@pytest.mark.parametrize("activation", [None, nn.SiLU(), nn.ReLU()])
@pytest.mark.parametrize("tail", [False, True])
@torch.inference_mode()
def test_turbo_norm_on_ascend(monkeypatch, channels, activation, tail):
    from vllm_omni.diffusion.models.magi2.layers.npu.turbo_vae_norm import _get_mindiesd

    sd = _get_mindiesd()
    if sd is None:
        pytest.skip("MindIE-SD with channel_rms_norm_act is required")

    eps = 1e-6 if activation is None else 1e-8
    torch.manual_seed(77)
    shape = (2, channels, 3, 13, 19) if tail else (1, channels, 2, 8, 16)
    x = torch.randn(shape, dtype=torch.bfloat16, device="npu")
    if tail:
        x = x.transpose(-1, -2)
        x[0].zero_()
        x[1, :, :1].mul_(1e-5)
    monkeypatch.delenv("VLLM_OMNI_MAGI2_TURBO_VAE_TRITON", raising=False)
    with patch.object(sd, "channel_rms_norm_act", wraps=sd.channel_rms_norm_act) as fused:
        reference = _RMSNorm(eps)(x, activation)
        fused.assert_not_called()
        monkeypatch.setenv("VLLM_OMNI_MAGI2_TURBO_VAE_TRITON", "1")
        actual = _RMSNorm(eps)(x, activation)
        act = {nn.SiLU: "silu", nn.ReLU: "relu"}.get(type(activation))
        fused.assert_called_once_with(x, eps, act, fused=True)
    assert actual.dtype == x.dtype and actual.shape == x.shape
    assert torch.isfinite(actual).all()
    if tail:
        assert torch.equal(actual[0], reference[0])
    relative_l2 = (actual.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-12)
    assert relative_l2.item() < 1e-3
    torch.testing.assert_close(actual, reference, rtol=0.02, atol=0.02)


@hardware_test(res={"npu": "A5"})
@torch.inference_mode()
def test_turbo_norm_unsupported_inputs(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_MAGI2_TURBO_VAE_TRITON", "1")
    norm = _RMSNorm()
    for dtype, channels in ((torch.float32, 64), (torch.bfloat16, 48)):
        x = torch.randn(1, channels, 2, 3, 5, dtype=dtype, device="npu")
        expected = (x * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + norm.eps)).to(dtype)
        torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"})
@torch.inference_mode()
def test_turbo_norm_compile_fallback(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.npu.turbo_vae_norm import _get_mindiesd

    sd = _get_mindiesd()
    if sd is None:
        pytest.skip("MindIE-SD with channel_rms_norm_act is required")

    x = torch.randn(1, 64, 2, 3, 5, dtype=torch.bfloat16, device="npu")
    activation = nn.SiLU()
    monkeypatch.delenv("VLLM_OMNI_MAGI2_TURBO_VAE_TRITON", raising=False)
    reference = _RMSNorm()(x, activation)

    monkeypatch.setenv("VLLM_OMNI_MAGI2_TURBO_VAE_TRITON", "1")
    norm = _RMSNorm()
    with patch.object(sd, "channel_rms_norm_act", wraps=sd.channel_rms_norm_act) as fused:
        # Confirm the same input takes the fused path outside graph capture.
        norm(x, activation)
        fused.assert_called_once()
        fused.reset_mock()

        compiled = torch.compile(norm, backend="eager", fullgraph=True)
        actual = compiled(x, activation)
        fused.assert_not_called()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
