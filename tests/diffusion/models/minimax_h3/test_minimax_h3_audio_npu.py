# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from pathlib import Path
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


@pytest.mark.parametrize("frames", range(5, 210, 17))
def test_all_stereo_lengths_match_native_convolution(frames):
    length = round(frames * 32000 / (24 * 800))
    rng = torch.Generator().manual_seed(frames)
    for stage, factor in enumerate((5, 25, 50, 100, 200, 400, 800)):
        samples = length * factor
        assert (2, 512 >> stage, samples) in audio_npu._INPUT_SHAPES
        x = torch.randint(-4, 5, (2, 1, samples), generator=rng).float()
        for dilation in (3, 5):
            weight = torch.randint(-3, 4, (1, 1, 11), generator=rng).float()
            expected = F.conv1d(x, weight, padding=5 * dilation, dilation=dilation)
            actual = audio_npu._conv1d_by_residue(x, weight, None, dilation)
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
    audio_npu.install_npu_audio_vae_fast_ops(vae, torch.device("meta"), None)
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
    key = audio_npu.AUDIO_VAE_FAST_OPS_CONFIG
    audio_npu.install_npu_audio_vae_fast_ops(vae, device, {key: True})
    assert "_conv_forward" not in vars(first)
    monkeypatch.setattr(audio_npu, "_supported_device", lambda device: True)
    for options in ({key: False}, {key: 0}):
        audio_npu.install_npu_audio_vae_fast_ops(vae, device, options)
        assert "_conv_forward" not in vars(first)
    with pytest.raises(ValueError, match=key):
        audio_npu.install_npu_audio_vae_fast_ops(vae, device, {key: "false"})

    class CustomConv(nn.Conv1d):
        def forward(self, input):
            return input + 1

    last = vae.model.decoder.resblocks[-1]
    last.convs1[2] = weight_norm(CustomConv(8, 8, 11, dilation=5, padding=25))
    messages: list[str] = []
    monkeypatch.setattr(audio_npu.logger, "debug", messages.append)
    audio_npu.install_npu_audio_vae_fast_ops(vae, device, {key: True})
    assert len(messages) == 1 and "native Conv1d" in messages[0]
    assert "_conv_forward" not in vars(first)
    assert last.convs1[2](torch.zeros(1)).item() == 1


@pytest.fixture
def installed_conv(vae, monkeypatch):
    monkeypatch.setattr(audio_npu, "_supported_device", lambda device: True)
    conv = weight_norm(nn.Conv1d(8, 8, 11, dilation=3, padding=15)).eval()
    vae.model.decoder.resblocks[-1].convs1[1] = conv
    params = dict(conv.named_parameters())
    for _ in range(2):
        audio_npu.install_npu_audio_vae_fast_ops(vae, torch.device("cpu"), {audio_npu.AUDIO_VAE_FAST_OPS_CONFIG: 1})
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


def test_pipeline_npu_audio_gate(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3

    model = h3.MiniMaxH3Pipeline.__new__(h3.MiniMaxH3Pipeline)
    nn.Module.__init__(model)
    model.od_config = SimpleNamespace(dtype=torch.bfloat16, lora_path=None, controlnet_model_path=None)
    model.partition = "fl2va"
    model.load_text_encoder = model.load_vae_encoder = True
    model._fixed_startup_lora = model._fasth3 = model._vdn = model._regenerate = None
    model._transformer_checkpoint = model._fasth3_checkpoint = None
    model._base_schedule_by_partition = {"fl2va": None}
    monkeypatch.setattr(h3, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    assert model._supports_npu_audio_decode(None)
    assert not model._supports_npu_audio_decode(object())
    for target, name, value in (
        (model, "partition", "ref2va"),
        (model, "load_text_encoder", False),
        (model, "load_vae_encoder", False),
        (model, "_fixed_startup_lora", object()),
        (model, "_fasth3_checkpoint", object()),
        (model, "_transformer_checkpoint", object()),
        (model, "_base_schedule_by_partition", {"fl2va": object()}),
        (model.od_config, "dtype", torch.float16),
        (model.od_config, "controlnet_model_path", "control"),
        (model.od_config, "lora_path", "adapter"),
        (h3.current_omni_platform, "is_npu", lambda: False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            assert not model._supports_npu_audio_decode(None), name


@pytest.mark.parametrize("mode", ["native_mx", "dequantize"])
def test_offline_audio_checkpoint_skips_residue_install(monkeypatch, vae, mode):
    from vllm_omni.diffusion.models.minimax_h3 import native_mx
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    remote = nn.Module()
    remote.model = nn.Module()
    remote.model.decoder = vae.model.decoder
    monkeypatch.setattr(remote, "to", lambda **kw: remote)
    monkeypatch.setattr(vae_module, "_load_component_config", lambda _: vae.config_dict | {"sample_rate": 32000})
    monkeypatch.setattr(vae_module, "_load_offline_audio_vae", lambda *_: remote)
    monkeypatch.setattr(native_mx, "install_native_mx_vae", lambda *_: None)
    monkeypatch.setattr(audio_npu, "_supported_device", lambda _: True)
    model = vae_module.MiniMaxH3AudioVAE(
        "unused",
        device=SimpleNamespace(type="npu", index=0),
        offline_checkpoint=SimpleNamespace(execution_mode=mode),
        allow_npu_fast_ops=True,
        additional_config={audio_npu.AUDIO_VAE_FAST_OPS_CONFIG: True},
    )
    assert model.model is remote.model
    assert not any("_conv_forward" in vars(m) for m in model.model.decoder.modules())


@pytest.fixture
def fake_audio_decoder(monkeypatch, vae):
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    remote = nn.Module()
    remote.model = nn.Module()
    remote.model.decoder = vae.model.decoder
    for name in ("encoder", "pre_block", "mean_proj"):
        setattr(remote.model, name, nn.Identity())
    monkeypatch.setattr(remote, "to", lambda **kwargs: remote)
    monkeypatch.setattr(
        vae_module, "_load_component_config", lambda path: {"sample_rate": 32000, "latent_channels": 32}
    )
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda *a, **kw: remote)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda _: "Ascend910B2"), raising=False)
    return remote


@pytest.mark.parametrize("disabled", [False, True])
def test_full_pipeline_audio_default_and_opt_out(tmp_path, monkeypatch, fake_audio_decoder, disabled):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3

    model = tmp_path / "FL2VA"
    (model / "transformer").mkdir(parents=True)
    (model / "model_index.json").write_text('{"_minimax_h3":{"partition":"fl2va","tasks":["t2va","fl2va"]}}')
    (model / "transformer" / "config.json").write_text("{}")
    options = {"minimax_h3_npu_lora_expand": False}
    if disabled:
        options[audio_npu.AUDIO_VAE_FAST_OPS_CONFIG] = False
    config = OmniDiffusionConfig(
        model=str(model),
        task_type="fl2va",
        dtype=torch.bfloat16,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
        additional_config=options,
    )
    monkeypatch.setattr(h3, "get_local_device", lambda: SimpleNamespace(type="npu", index=0))
    monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: True)
    for name in ("MiniMaxH3DiTModel", "MiniMaxH3Qwen3VLEncoder", "MiniMaxH3VideoVAE"):
        monkeypatch.setattr(h3, name, lambda *a, **kw: nn.Module())
    for cls in (h3.Qwen2TokenizerFast, h3.Qwen3VLProcessor):
        monkeypatch.setattr(cls, "from_pretrained", lambda *a, **kw: None)
    pipeline = h3.MiniMaxH3Pipeline(od_config=config)
    assert pipeline.audio_vae.remote is fake_audio_decoder
    assert sum("_conv_forward" in vars(m) for m in fake_audio_decoder.modules()) == (0 if disabled else 42)


@pytest.mark.parametrize("case", ["default", "enabled", "disabled", "ref2va", "fp32", "fp16"])
def test_decoder_stage_installs_by_default_when_eligible(monkeypatch, fake_audio_decoder, case):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_decoder as decoder

    remote = fake_audio_decoder

    monkeypatch.setattr(decoder, "get_local_device", lambda: SimpleNamespace(type="npu", index=0))
    partition = "Ref2VA" if case == "ref2va" else "FL2VA"
    monkeypatch.setattr(decoder, "resolve_minimax_h3_decoder_model_path", lambda *a: partition)
    monkeypatch.setattr(decoder, "MiniMaxH3VideoVAE", lambda *a, **kw: nn.Module())
    monkeypatch.setattr(decoder.MiniMaxH3DecoderPipeline, "setup_diffusion_pipeline_profiler", lambda *a, **kw: None)
    options = {} if case == "default" else {audio_npu.AUDIO_VAE_FAST_OPS_CONFIG: case != "disabled"}
    config = SimpleNamespace(
        parallel_config=None,
        pin_cpu_memory=True,
        model="unused",
        revision=None,
        task_type=partition.lower(),
        quantization_config=None,
        dtype=torch.float16 if case == "fp16" else torch.bfloat16,
        controlnet_model_path=None,
        lora_path=None,
        additional_config={**options, "minimax_h3_vae_build_fp32": case == "fp32"},
        trust_remote_code=False,
        vae_stack_tiles=False,
        enable_diffusion_pipeline_profiler=False,
    )
    pipeline = decoder.MiniMaxH3DecoderPipeline(od_config=config)
    assert pipeline.audio_vae.decode_only and not hasattr(remote.model, "encoder")
    patched = sum("_conv_forward" in vars(m) for m in pipeline.audio_vae.model.decoder.modules())
    assert patched == (42 if case in ("default", "enabled") else 0)


@pytest.mark.local_model
def test_local_fl2va_decoder_matches_residual_layout():
    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE

    model = os.environ.get("VLLM_TEST_MINIMAX_H3_FL2VA_MODEL", "")
    if not model:
        pytest.skip("Set VLLM_TEST_MINIMAX_H3_FL2VA_MODEL to a trusted local FL2VA checkpoint")
    path = Path(model)
    if (path / "FL2VA").is_dir():
        path = path / "FL2VA"
    component = path / "audio_vae"
    assert component.is_dir(), component
    vae = MiniMaxH3AudioVAE(
        str(component.resolve()), device=torch.device("cpu"), decode_only=True, trust_remote_code=True
    )
    assert len(audio_npu._residual_convs(vae.model.decoder)) == 42
