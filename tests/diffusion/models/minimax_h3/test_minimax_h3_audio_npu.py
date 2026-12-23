# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from vllm_omni.diffusion.models.minimax_h3.ops.vae import audio_npu

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("kernel", [3, 7, 11])
@pytest.mark.parametrize("dilation", [3, 5])
@pytest.mark.parametrize("length", [1, 8, 15, 1035])
def test_time_residues_match_dilated_conv1d(kernel, dilation, length):
    rng = torch.Generator().manual_seed(10)
    x = torch.randint(-4, 5, (2, 4, 2 * length), generator=rng).float()[..., ::2]
    weight = torch.randint(-3, 4, (4, 4, kernel), generator=rng).float()
    bias = torch.arange(4).float() if length % 2 else None
    expected = F.conv1d(x, weight, bias, padding=dilation * (kernel // 2), dilation=dilation)
    actual = audio_npu._conv1d_by_residue(x, weight, bias, dilation)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)


class AMPBlock1(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        self.convs1 = nn.ModuleList(
            weight_norm(nn.Conv1d(channels, channels, kernel, dilation=d, padding=d * (kernel // 2))) for d in (1, 3, 5)
        )


class BigVGAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.resblocks = nn.ModuleList(AMPBlock1(512 >> stage, k) for stage in range(7) for k in (3, 7, 11))


@pytest.fixture
def vae():
    with torch.device("meta"):
        decoder = BigVGAN().eval()
    return SimpleNamespace(
        sample_rate=32000, config_dict={"latent_channels": 32}, model=SimpleNamespace(decoder=decoder)
    )


@torch.inference_mode()
def test_native_stereo_shapes_dispatch_only_dilated_residuals(vae, monkeypatch):
    monkeypatch.setattr(audio_npu, "_supported_device", lambda device: True)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: False)
    calls = []
    original = audio_npu._conv1d_by_residue

    def record(x, weight, bias, dilation):
        calls.append((x.shape, weight.size(-1), dilation))
        return original(x, weight, bias, dilation)

    monkeypatch.setattr(audio_npu, "_conv1d_by_residue", record)
    audio_npu.install_npu_audio_vae_fast_ops(vae, torch.device("meta"), {})
    expected: list[tuple[torch.Size, int, int]] = []
    for index, block in enumerate(vae.model.decoder.resblocks):
        stage = index // 3
        length = (1035, 5175, 10350, 20700, 41400, 82800, 165600)[stage]
        x = torch.empty(2, 512 >> stage, length, device="meta")
        for conv in block.convs1:
            y = conv(x)
            assert y.shape == x.shape and y.stride() == x.stride()
        expected.extend((x.shape, (3, 7, 11)[index % 3], d) for d in (3, 5))
    assert calls == expected


@pytest.mark.parametrize("name", ["Ascend910B1", "Ascend910B2", "Ascend910B4", "Ascend910_9392"])
def test_device_selection_requires_a_supported_ascend_model(monkeypatch, name):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda device: name), raising=False)
    assert audio_npu._supported_device(SimpleNamespace(type="npu")) == (name in {"Ascend910B1", "Ascend910B2"})
    assert not audio_npu._supported_device(torch.device("cuda"))


def test_install_requires_supported_device_and_native_decoder(vae, monkeypatch):
    device = torch.device("cpu")
    first = vae.model.decoder.resblocks[0].convs1[1]
    audio_npu.install_npu_audio_vae_fast_ops(vae, device, {})
    assert "_conv_forward" not in vars(first)
    monkeypatch.setattr(audio_npu, "_supported_device", lambda device: True)
    key = audio_npu.AUDIO_VAE_FAST_OPS_CONFIG
    audio_npu.install_npu_audio_vae_fast_ops(vae, device, {key: False})
    assert "_conv_forward" not in vars(first)
    with pytest.raises(ValueError, match=key):
        audio_npu.install_npu_audio_vae_fast_ops(vae, device, {key: "false"})

    class CustomConv(nn.Conv1d):
        def forward(self, input):
            return input + 1

    last = vae.model.decoder.resblocks[-1]
    last.convs1[2] = weight_norm(CustomConv(8, 8, 11, dilation=5, padding=25))
    audio_npu.install_npu_audio_vae_fast_ops(vae, device, {})
    assert "_conv_forward" not in vars(first)
    assert last.convs1[2](torch.zeros(1)).item() == 1


@pytest.fixture
def installed_conv(vae, monkeypatch):
    monkeypatch.setattr(audio_npu, "_supported_device", lambda device: True)
    conv = weight_norm(nn.Conv1d(8, 8, 11, dilation=3, padding=15)).eval()
    vae.model.decoder.resblocks[-1].convs1[1] = conv
    params = dict(conv.named_parameters())
    for _ in range(2):
        audio_npu.install_npu_audio_vae_fast_ops(vae, torch.device("cpu"), {})
    assert dict(conv.named_parameters()) == params
    assert set(conv.state_dict()) == set(params)
    return conv


@torch.inference_mode()
def test_normalized_weight_and_bias_are_read_after_storage_replacement(installed_conv, monkeypatch):
    conv = installed_conv
    x = torch.randn(2, 8, 6400, generator=torch.Generator().manual_seed(1))
    calls = []
    original = audio_npu._conv1d_by_residue

    def record(*args):
        calls.append(args[1])
        return original(*args)

    monkeypatch.setattr(audio_npu, "_conv1d_by_residue", record)
    for scale in (1.0, 2.0):
        conv.parametrizations.weight.original0.fill_(scale)
        conv.bias.fill_(scale)
        expected = F.conv1d(x, conv.weight, conv.bias, padding=15, dilation=3)
        torch.testing.assert_close(conv(input=x), expected, rtol=1e-5, atol=1e-5, check_stride=True)
        conv.to(torch.float64).to(torch.float32)
    assert len(calls) == 2
    torch.testing.assert_close(calls[1], 2 * calls[0])


def test_gradients_late_hooks_and_unsupported_inputs_keep_native_forward(installed_conv, monkeypatch):
    conv = installed_conv
    monkeypatch.setattr(audio_npu, "_conv1d_by_residue", lambda *args: pytest.fail("unexpected fast path"))
    x = torch.ones(2, 8, 6400, requires_grad=True)
    conv(x).sum().backward()
    assert x.grad is not None and all(p.grad is not None for p in conv.parameters())
    with torch.inference_mode():
        expected = F.conv1d(x, conv.weight, conv.bias, padding=15, dilation=3)
        with conv.register_forward_hook(lambda module, inputs, output: output + 1):
            torch.testing.assert_close(conv(x), expected + 1)
        with conv.register_forward_pre_hook(lambda module, inputs: (inputs[0] * 0,)):
            torch.testing.assert_close(conv(x), conv.bias.view(1, -1, 1).expand_as(x))
        torch.testing.assert_close(conv.train()(x), expected)
        conv.eval()
        assert conv(x[..., :-1]).size(-1) == 6399
        assert conv(x[0]).shape == x[0].shape
        with pytest.raises(RuntimeError, match="channels"):
            conv(x[:, :7])
        assert conv.double()(x.double()).dtype == torch.float64
        conv.float()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert conv(x).dtype == torch.bfloat16
        conv.stride = (2,)
        assert conv(x).size(-1) == 3200


@torch.inference_mode()
def test_fast_path_does_not_hide_execution_errors(installed_conv, monkeypatch):
    def fail(*args):
        raise RuntimeError("convolution failed")

    monkeypatch.setattr(audio_npu, "_conv1d_by_residue", fail)
    with pytest.raises(RuntimeError, match="convolution failed"):
        installed_conv(torch.zeros(2, 8, 6400))
