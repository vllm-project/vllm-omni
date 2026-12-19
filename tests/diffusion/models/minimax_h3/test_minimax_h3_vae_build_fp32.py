# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

THIRD = 1.0 / 3.0


class _Remote(torch.nn.Module):
    built: list[torch.dtype] = []

    def __init__(self):
        super().__init__()
        type(self).built.append(torch.get_default_dtype())
        self.model = torch.nn.Module()
        self.model.decoder = torch.nn.Linear(1, 1)
        self.model.register_buffer("filter", torch.tensor([THIRD]))
        torch.nn.init.constant_(self.model.decoder.weight, THIRD)


@pytest.fixture
def fake_remote(monkeypatch):
    _Remote.built = []
    config = {"latent_channels": 1, "latents_mean": [0.0], "latents_std": [1.0], "sample_rate": 32000}
    monkeypatch.setattr(vae_module, "_load_component_config", lambda _path: dict(config))
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *args: None)
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda _p, _c, *, trust_remote_code: _Remote())
    monkeypatch.setattr(vae_module, "install_h3_vae_optimizations", lambda decoder, device: None)
    monkeypatch.setattr(vae_module, "install_temporal_stream_patches", lambda *args, **kwargs: None)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield _Remote.built
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("cls", [vae_module.MiniMaxH3VideoVAE, vae_module.MiniMaxH3AudioVAE])
def test_vae_build_fp32_keeps_fp32_construction_constants(fake_remote, cls):
    default = cls("unused", device=torch.device("cpu"))
    fp32 = cls("unused", device=torch.device("cpu"), build_fp32=True)
    assert fake_remote == [torch.bfloat16, torch.float32]
    exact = torch.tensor([THIRD], dtype=torch.float32)
    rounded = exact.to(torch.bfloat16).float()
    assert default.remote.model.filter.dtype == fp32.remote.model.filter.dtype == torch.float32
    assert torch.equal(fp32.remote.model.filter, exact)
    assert torch.equal(fp32.remote.model.decoder.weight.reshape(1), exact)
    assert torch.equal(default.remote.model.filter, rounded)
    assert not torch.equal(rounded, exact)


@pytest.mark.parametrize(
    "additional_config,expected",
    [
        (None, False),
        ({}, False),
        ({"minimax_h3_vae_build_fp32": False}, False),
        ({"minimax_h3_vae_build_fp32": True}, True),
    ],
)
def test_vae_build_fp32_is_an_opt_in_boolean(additional_config, expected):
    assert vae_module.resolve_minimax_h3_vae_build_fp32(additional_config) is expected


@pytest.mark.parametrize("value", [1, "true", None])
def test_vae_build_fp32_rejects_non_booleans(value):
    with pytest.raises(ValueError, match="minimax_h3_vae_build_fp32 must be a boolean"):
        vae_module.resolve_minimax_h3_vae_build_fp32({"minimax_h3_vae_build_fp32": value})
