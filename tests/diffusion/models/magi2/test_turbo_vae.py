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
    _WAN22_LATENT_MEAN,
    _WAN22_LATENT_STD,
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
    decoder.register_buffer("latent_inv_std", None, persistent=False)

    latent = torch.arange(7, dtype=torch.float32).view(1, 1, 7, 1, 1)
    actual = decoder.decode(latent)
    expected = latent.repeat_interleave(4, dim=2)

    torch.testing.assert_close(actual, expected)

    decoder.latent_mean = torch.zeros(1, device="meta")
    decoder.latent_std = torch.ones(1, device="meta")
    prepared, _ = decoder._prepare_latent(latent)
    assert prepared.device.type == "meta"


def test_turbo_reference_divides_by_fp32_reciprocal_before_bf16_rounding():
    decoder = object.__new__(Magi2TurboVAEDecoder)
    nn.Module.__init__(decoder)
    decoder.z_dim = 48
    decoder.first_chunk_size = 3
    decoder.step_size = 2
    shape = (1, 48, 1, 1, 1)
    mean = torch.tensor(_WAN22_LATENT_MEAN, dtype=torch.float32)
    std = torch.tensor(_WAN22_LATENT_STD, dtype=torch.float32)
    decoder.register_buffer("latent_mean", mean, persistent=False)
    decoder.register_buffer("latent_std", std, persistent=False)
    decoder.register_buffer("latent_inv_std", None, persistent=False)
    z = torch.arange(-4096, 4096, dtype=torch.float32).div(1024).bfloat16().expand(1, 48, 3, 1, -1)
    plain, _ = decoder._prepare_latent(z)
    assert torch.equal(plain, (z * std.view(shape) + mean.view(shape)).bfloat16())
    decoder.latent_inv_std = 1.0 / std
    actual, _ = decoder._prepare_latent(z)
    assert torch.equal(actual, (z / (1.0 / std).view(shape) + mean.view(shape)).bfloat16())
    assert not torch.equal(actual, plain)


@pytest.mark.parametrize("activation", [None, nn.SiLU(), nn.ReLU()])
def test_turbo_norm_cpu_fallback(activation):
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
    pytest.importorskip("torch_npu")
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    monkeypatch.setattr(turbo_vae_norm, "is_a5", lambda device: True)
    monkeypatch.setitem(sys.modules, "mindiesd", package)
    assert turbo_vae_norm.try_rmsnorm_activation(torch.ones(1), 1e-8, None) is None


@pytest.mark.parametrize(("activation", "name"), [(None, None), (nn.SiLU(), "silu"), (nn.ReLU(), "relu")])
def test_turbo_norm_mindiesd_dispatch(monkeypatch, activation, name):
    pytest.importorskip("torch_npu")
    from vllm_omni.diffusion.models.magi2.layers.npu import turbo_vae_norm

    sd = ModuleType("mindiesd")
    op = Mock()
    monkeypatch.setattr(sd, "channel_rms_norm_act", op, raising=False)
    monkeypatch.setitem(sys.modules, "mindiesd", sd)
    x = torch.ones(1, 512, 2, 8, 16, dtype=torch.bfloat16)
    monkeypatch.setattr(turbo_vae_norm, "is_a5", lambda device: False)
    assert turbo_vae_norm.try_rmsnorm_activation(x, 1e-8, activation) is None
    op.assert_not_called()

    monkeypatch.setattr(turbo_vae_norm, "is_a5", lambda device: True)
    assert turbo_vae_norm.try_rmsnorm_activation(x, 1e-8, nn.GELU()) is None
    op.assert_not_called()
    assert turbo_vae_norm.try_rmsnorm_activation(x, 1e-8, activation) is op.return_value
    op.assert_called_once_with(x, 1e-8, name, fused=None)
    for error in (RuntimeError, ImportError):
        op.side_effect = error("launch failed")
        with pytest.raises(error, match="launch failed"):
            turbo_vae_norm.try_rmsnorm_activation(x, 1e-6, None)
