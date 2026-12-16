# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.models.magi2.turbo_vae import (
    Magi2TurboVAEDecoder,
    _RMSNorm,
    extract_turbo_decoder_state_dict,
    turbo_unpatchify,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def test_turbo_unpatchify_matches_wan_channel_order():
    # Four patch channels for one output channel. MAGI's order interleaves
    # width before height when reconstructing each 2x2 patch.
    patched = torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1, 1)
    output = turbo_unpatchify(patched, patch_size=2)
    expected = torch.tensor([[[[[0.0, 2.0], [1.0, 3.0]]]]])
    torch.testing.assert_close(output, expected)


def test_extract_turbo_decoder_prefers_ema_and_drops_training_heads():
    decoder_weight = torch.ones(1)
    checkpoint = {
        "state_dict": {"module.decoder.old.weight": torch.zeros(1)},
        "ema_state_dict": {
            "module.decoder.conv_in.conv.weight": decoder_weight,
            "module.aligned_feature_projection_heads.0.weight": torch.empty(1),
        },
    }
    assert extract_turbo_decoder_state_dict(checkpoint) == {"decoder.conv_in.conv.weight": decoder_weight}


def test_turbo_temporal_tiles_preserve_chunk_overlap_contract():
    class RepeatDecoder(nn.Module):
        def forward(self, value: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
            del is_first_chunk
            return value.repeat_interleave(4, dim=2)

    decoder = object.__new__(Magi2TurboVAEDecoder)
    nn.Module.__init__(decoder)
    decoder.z_dim = 1
    decoder.first_chunk_size = 3
    decoder.step_size = 2
    decoder.temporal_compression_ratio = 4
    decoder.decoder = RepeatDecoder()
    decoder.use_tiling = False
    decoder.register_buffer("latent_mean", torch.zeros(1), persistent=False)
    decoder.register_buffer("latent_std", torch.ones(1), persistent=False)

    latent = torch.arange(7, dtype=torch.float32).view(1, 1, 7, 1, 1)
    actual = decoder.decode(latent)
    expected = latent.repeat_interleave(4, dim=2)

    torch.testing.assert_close(actual, expected)

    decoder.latent_mean = torch.zeros(1, device="meta")
    decoder.latent_std = torch.ones(1, device="meta")
    prepared, _ = decoder._prepare_latent(latent)
    assert prepared.device.type == "meta"


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("activation", [None, nn.SiLU(), nn.ReLU()])
def test_turbo_norm_cpu_fallback(monkeypatch, enabled, activation):
    monkeypatch.setenv("VLLM_OMNI_MAGI2_TURBO_VAE_TRITON", enabled)
    eps = 1e-6 if activation is None else 1e-8
    norm = _RMSNorm(eps)
    x = torch.randn(2, 64, 2, 3, 5, dtype=torch.bfloat16).transpose(-1, -2)
    with torch.inference_mode():
        expected = (x * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + eps)).to(x.dtype)
        if activation is not None:
            expected = activation(expected)
        torch.testing.assert_close(norm(x, activation), expected, rtol=0, atol=0)
    assert not norm.state_dict()


@pytest.mark.parametrize("package", [None, ModuleType("mindiesd")])
def test_turbo_norm_missing_mindiesd_api(monkeypatch, package):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    monkeypatch.setitem(sys.modules, "mindiesd", package)
    turbo_vae_norm._get_mindiesd.cache_clear()
    try:
        assert turbo_vae_norm.try_rmsnorm_activation(torch.ones(1), 1e-8, None) is None
    finally:
        turbo_vae_norm._get_mindiesd.cache_clear()


def test_turbo_norm_mindiesd_dispatch(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    sd = Mock()
    monkeypatch.setattr(turbo_vae_norm, "_get_mindiesd", lambda: sd)
    x = torch.ones(1, 64, 1, 1, 1)
    assert turbo_vae_norm.try_rmsnorm_activation(x, 1e-8, nn.GELU()) is None
    sd.is_channel_rms_norm_act_supported.assert_not_called()
    sd.is_channel_rms_norm_act_supported.return_value = False
    assert turbo_vae_norm.try_rmsnorm_activation(x, 1e-8, nn.SiLU()) is None
    sd.is_channel_rms_norm_act_supported.assert_called_once_with(x, 1e-8, "silu")
    sd.channel_rms_norm_act.assert_not_called()

    sd.is_channel_rms_norm_act_supported.return_value = True
    sd.channel_rms_norm_act.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        turbo_vae_norm.try_rmsnorm_activation(x, 1e-6, None)
    sd.channel_rms_norm_act.assert_called_once_with(x, 1e-6, None, fused=True)
