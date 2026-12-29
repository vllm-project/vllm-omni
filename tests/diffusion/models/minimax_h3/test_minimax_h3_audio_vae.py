# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import json
from textwrap import dedent

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from vllm_omni.diffusion.config import get_current_diffusion_config_or_none, set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
from vllm_omni.diffusion.models.minimax_h3.ops.vae import audio_fast, dispatch
from vllm_omni.diffusion.models.minimax_h3.ops.vae.audio_fast import (
    AUDIO_VAE_FAST_OPS_CONFIG,
    _extract_lowpass_downsample,
    _extract_polyphase_upsample,
    _extract_snake_beta,
    install_audio_vae_fast_ops,
    resolve_audio_vae_fast_options,
)
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE, _AudioVAEDeterminismContext

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def dac_checkpoint(tmp_path):
    for filename, name, operation in (
        ("dac_activations.py", "snakebeta", "x + 1"),
        ("dac_audio_vae.py", "snake", "x * 2"),
    ):
        (tmp_path / filename).write_text(
            f"import torch\n\n@torch.jit.script\ndef {name}(x):\n    return {operation}\n",
            encoding="utf-8",
        )
    (tmp_path / "minimax_h3_audio_vae.py").write_text(
        dedent("""\
            import yaml
            from torch import nn
            from .dac_activations import snakebeta
            from .dac_audio_vae import snake

            def _load_yaml(path):
                return yaml.safe_load(path.read_text(encoding="utf-8"))

            class DacAudioVAE(nn.Module):
                def __init__(self, *, encoder_rates, decoder_dim, vae_latent_channels, **kwargs):
                    super().__init__()
                    self.encoder = nn.Linear(encoder_rates[0], decoder_dim, bias=False)
                    self.pre_block = nn.Linear(decoder_dim, decoder_dim, bias=False)
                    self.mean_proj = nn.Linear(decoder_dim, vae_latent_channels, bias=False)
                    self.decoder = nn.Identity()
                    self.dec_in_proj = nn.Identity()
                    self.logs_proj = nn.Identity()

            class MiniMaxH3AudioVAE(nn.Module):
                def __init__(self, model=None):
                    super().__init__()
                    self.model = model

                @classmethod
                def from_pretrained(cls, path):
                    model = cls()
                    model.checkpoint_path = path
                    return model

                def forward(self, x):
                    return snake(snakebeta(x))
            """),
        encoding="utf-8",
    )
    config = {"auto_map": {"AutoModel": "minimax_h3_audio_vae.MiniMaxH3AudioVAE"}}
    return tmp_path, config


@pytest.mark.parametrize("script_available", [False, True])
def test_audio_vae_loads_dac_activations_with_optional_torchscript(dac_checkpoint, monkeypatch, script_available):
    scripted = []

    def script(fn):
        scripted.append(fn.__name__)
        return fn

    if script_available:
        monkeypatch.setattr(torch.jit, "script", script, raising=False)
    else:
        monkeypatch.delattr(torch.jit, "script", raising=False)

    checkpoint, config = dac_checkpoint
    model = vae_module._load_remote_component(str(checkpoint), config, trust_remote_code=True)

    torch.testing.assert_close(model(torch.tensor([2.0])), torch.tensor([6.0]))
    assert model.checkpoint_path == str(checkpoint)
    assert scripted == (["snakebeta", "snake"] if script_available else [])
    assert hasattr(torch.jit, "script") is script_available
    for filename in ("dac_activations.py", "dac_audio_vae.py"):
        assert "@torch.jit.script" in (checkpoint / filename).read_text(encoding="utf-8")


def test_audio_vae_encoder_loads_original_checkpoint_without_torchscript(dac_checkpoint, monkeypatch):
    monkeypatch.delattr(torch.jit, "script", raising=False)
    checkpoint, config = dac_checkpoint
    config.update(
        sample_rate=32000,
        latent_channels=1,
        latents_mean=[0.0],
        latents_std=[1.0],
        source_config_path="source/audio.yaml",
        source_metadata_path="source/metadata.json",
        source_safetensors_path="source/model.safetensors",
    )
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (checkpoint / "source").mkdir()
    (checkpoint / config["source_config_path"]).write_text(
        "model_config:\n  decoder_dim: 3\n  vae_latent_channels: 1\n", encoding="utf-8"
    )
    metadata = {
        "encoder_rates": [2],
        "decoder_rates": [2],
        "attn_proj": False,
        "decoder_type": "dac",
        "sample_rate": 32000,
    }
    (checkpoint / config["source_metadata_path"]).write_text(
        json.dumps({"metadata": {"kwargs": metadata}}), encoding="utf-8"
    )
    expected_weights = {
        "encoder.weight": torch.full((3, 2), 2.0),
        "pre_block.weight": torch.full((3, 3), 3.0),
        "mean_proj.weight": torch.full((1, 3), 4.0),
    }
    save_file({**expected_weights, "decoder.weight": torch.ones(1)}, checkpoint / config["source_safetensors_path"])

    vae = MiniMaxH3AudioVAE(str(checkpoint), device=torch.device("cpu"), encode_only=True, trust_remote_code=True)

    torch.testing.assert_close(vae.model.state_dict(), expected_weights)
    assert vae.sample_rate == 32000
    assert not hasattr(vae.model, "decoder")
    assert not hasattr(torch.jit, "script")


def _graph_executor_optimize() -> bool:
    return torch._C._get_graph_executor_optimize()


def _seeded(*shape: int, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)


class _RecordingDecoder:
    def __init__(self) -> None:
        self.optimize_during_decode: list[bool] = []

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        self.optimize_during_decode.append(_graph_executor_optimize())
        return torch.zeros(latent.shape[0], 1, 8)


class _FakeUpSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int = 12) -> None:
        super().__init__()
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.stride = ratio
        self.pad = kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (kernel_size - self.stride) // 2
        self.pad_right = self.pad * self.stride + (kernel_size - self.stride + 1) // 2
        self.register_buffer("filter", _seeded(1, 1, kernel_size, seed=7))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, channels, _ = x.shape
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(
            x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels
        )
        return x[..., self.pad_left : -self.pad_right]


class _FakeLowPassFilter1d(nn.Module):
    def __init__(self, stride: int = 2, kernel_size: int = 12, padding_mode: str = "replicate") -> None:
        super().__init__()
        self.stride = stride
        self.kernel_size = kernel_size
        self.even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(self.even)
        self.pad_right = kernel_size // 2
        self.padding = True
        self.padding_mode = padding_mode
        self.register_buffer("filter", _seeded(1, 1, kernel_size, seed=11))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, channels, _ = x.shape
        if self.padding:
            x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        return F.conv1d(x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)


class _FakeDownSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int = 12, padding_mode: str = "replicate") -> None:
        super().__init__()
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.lowpass = _FakeLowPassFilter1d(stride=ratio, kernel_size=kernel_size, padding_mode=padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lowpass(x)


class SnakeBeta(nn.Module):
    def __init__(self, channels: int, *, logscale: bool = False) -> None:
        super().__init__()
        self.alpha_logscale = logscale
        self.no_div_by_zero = 1e-9
        self.alpha = nn.Parameter(_seeded(channels, seed=19) * 0.5 + (0.0 if logscale else 1.5))
        self.beta = nn.Parameter(_seeded(channels, seed=23) * 0.2 + (0.0 if logscale else 1.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.view(1, -1, 1)
        beta = self.beta.view(1, -1, 1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        return x + (beta + self.no_div_by_zero).reciprocal() * torch.sin(alpha * x).pow(2)


class Activation1d(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        ratio: int = 2,
        kernel_size: int = 12,
        padding_mode: str = "replicate",
        logscale: bool = False,
    ) -> None:
        super().__init__()
        self.act = SnakeBeta(channels, logscale=logscale)
        self.upsample = _FakeUpSample1d(ratio=ratio, kernel_size=kernel_size)
        self.downsample = _FakeDownSample1d(ratio=ratio, kernel_size=kernel_size, padding_mode=padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(x)))


def _cpu_reference_two_pass(act_mod: Activation1d, x: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch execution of the exact index/filter math in the two Triton kernels."""
    up_spec = _extract_polyphase_upsample(act_mod.upsample)
    dn_spec = _extract_lowpass_downsample(act_mod.downsample)
    sn_spec = _extract_snake_beta(act_mod.act)
    assert up_spec is not None and dn_spec is not None and sn_spec is not None
    w_even, w_odd, s_even, s_odd, up_pad = up_spec
    dn_filter, dn_pad_left = dn_spec
    alpha, inv_beta = sn_spec

    batch, channels, length = x.shape
    offs = torch.arange(length, dtype=torch.long)
    acc_e = torch.zeros_like(x)
    acc_o = torch.zeros_like(x)
    for u in range(6):
        ie = (offs + s_even + u - up_pad).clamp(0, length - 1)
        io = (offs + s_odd + u - up_pad).clamp(0, length - 1)
        acc_e = acc_e + x.index_select(2, ie) * w_even[u]
        acc_o = acc_o + x.index_select(2, io) * w_odd[u]

    a = alpha.view(1, channels, 1)
    ib = inv_beta.view(1, channels, 1)
    ye = acc_e + ib * torch.sin(a * acc_e).pow(2)
    yo = acc_o + ib * torch.sin(a * acc_o).pow(2)
    mid = torch.empty((batch, channels, 2 * length), dtype=x.dtype)
    mid[:, :, 0::2] = ye
    mid[:, :, 1::2] = yo

    out = torch.zeros_like(x)
    for u in range(12):
        idx = (2 * offs + u - dn_pad_left).clamp(0, 2 * length - 1)
        out = out + mid.index_select(2, idx) * dn_filter[u]
    return out


def _sm90_only(device: torch.device, expected: int) -> bool:
    return device.type == "cuda" and expected == 90


def test_audio_vae_decode_runs_torchscript_without_executor_optimization():
    vae = MiniMaxH3AudioVAE.__new__(MiniMaxH3AudioVAE)
    nn.Module.__init__(vae)
    vae.config_dict = {"latent_channels": 2, "latents_mean": [0.0, 0.0], "latents_std": [1.0, 1.0]}
    vae.remote = _RecordingDecoder()
    before = _graph_executor_optimize()

    for _ in range(2):
        waveform = vae.decode_latent(torch.zeros(2, 2, 4))

    assert vae.remote.optimize_during_decode == [False, False]
    assert _graph_executor_optimize() == before
    assert tuple(waveform.shape) == (1, 2, 8)
    assert len(vae._stats_cache) == 1


def test_audio_vae_determinism_context_disables_and_restores_executor_optimization():
    before = _graph_executor_optimize()

    with _AudioVAEDeterminismContext():
        assert _graph_executor_optimize() is False

    assert _graph_executor_optimize() == before


@pytest.mark.parametrize("logscale", [False, True])
@pytest.mark.parametrize("length", [1, 7, 32, 65])
def test_polyphase_two_pass_matches_activation1d_reference(logscale: bool, length: int):
    torch.manual_seed(123 + length)
    mod = Activation1d(channels=4, logscale=logscale).eval()
    x = torch.randn(2, 4, length, dtype=torch.float32)

    ref = mod(x)
    two_pass = _cpu_reference_two_pass(mod, x)
    assert ref.shape == two_pass.shape
    torch.testing.assert_close(two_pass, ref, atol=1e-5, rtol=1e-5)


def test_install_audio_vae_fast_ops_folds_weight_norm_and_patches_matching_activations(monkeypatch):
    monkeypatch.setattr(audio_fast, "_supports_cuda_capability", _sm90_only)

    class _Bundle(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_new = nn.utils.parametrizations.weight_norm(nn.Conv1d(4, 4, 3, padding=1))
            self.conv_legacy = nn.utils.weight_norm(nn.Conv1d(4, 4, 3, padding=1))
            self.act_match = Activation1d(4)
            self.act_mismatch = Activation1d(4, ratio=2, kernel_size=12, padding_mode="reflect")

    bundle = _Bundle().eval()
    x = torch.randn(1, 4, 16)
    expected_new = bundle.conv_new(x)
    expected_legacy = bundle.conv_legacy(x)
    expected_act = bundle.act_match(x)

    wn_folded, act_patched = install_audio_vae_fast_ops(bundle, device=torch.device("cuda:0"))
    assert wn_folded == 2
    assert act_patched == 1
    assert not hasattr(bundle.conv_new, "parametrizations")
    assert not hasattr(bundle.conv_legacy, "weight_g")
    assert hasattr(bundle.act_match, "_omni_w_even")
    assert not hasattr(bundle.act_mismatch, "_omni_w_even")

    assert install_audio_vae_fast_ops(bundle, device=torch.device("cuda:0")) == (0, 0)

    torch.testing.assert_close(bundle.conv_new(x), expected_new, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bundle.conv_legacy(x), expected_legacy, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bundle.act_match(x), expected_act, atol=1e-6, rtol=1e-6)


def test_install_audio_vae_fast_ops_only_folds_real_weight_norm(monkeypatch):
    monkeypatch.setattr(audio_fast, "_supports_cuda_capability", _sm90_only)

    class _Bundle(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_parametrized = nn.utils.parametrizations.weight_norm(nn.Conv1d(4, 4, 3, padding=1))
            self.conv_legacy = nn.utils.weight_norm(nn.Conv1d(4, 4, 3, padding=1))
            self.conv_spectral = nn.utils.parametrizations.spectral_norm(nn.Conv1d(4, 4, 3, padding=1))
            self.conv_lookalike = nn.Conv1d(4, 4, 3, padding=1)
            self.conv_lookalike.weight_g = nn.Parameter(torch.ones(4, 1, 1))
            self.conv_lookalike.weight_v = nn.Parameter(torch.ones(4, 4, 3))

    bundle = _Bundle().eval()

    assert install_audio_vae_fast_ops(bundle, device=torch.device("cuda:0")) == (2, 0)
    assert not hasattr(bundle.conv_parametrized, "parametrizations")
    assert not hasattr(bundle.conv_legacy, "weight_g")
    assert hasattr(bundle.conv_spectral, "parametrizations")
    assert hasattr(bundle.conv_lookalike, "weight_g")


def test_install_audio_vae_fast_ops_keeps_the_reference_path_without_an_operator_set():
    class _Bundle(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.utils.parametrizations.weight_norm(nn.Conv1d(4, 4, 3, padding=1))
            self.act = Activation1d(4)

    bundle = _Bundle().eval()

    assert install_audio_vae_fast_ops(bundle, device=torch.device("cpu")) == (0, 0)
    assert hasattr(bundle.conv, "parametrizations")
    assert not hasattr(bundle.act, "_omni_w_even")


def test_audio_vae_operator_table_is_limited_to_sm90(monkeypatch):
    requested: list[int] = []

    def _record(device: torch.device, expected: int) -> bool:
        requested.append(expected)
        return expected == 90

    monkeypatch.setattr(audio_fast, "_supports_cuda_capability", _record)

    assert audio_fast.resolve_audio_vae_operators(torch.device("cuda:0")) is not None
    assert requested == [90]


def test_resolve_audio_vae_fast_options_validation_and_gating(monkeypatch):
    monkeypatch.setattr(audio_fast, "_supports_cuda_capability", _sm90_only)
    cuda = torch.device("cuda:0")

    assert resolve_audio_vae_fast_options(torch.device("cpu"), additional_config={}) is False
    assert resolve_audio_vae_fast_options(cuda, additional_config={}) is True
    assert resolve_audio_vae_fast_options(cuda, additional_config={AUDIO_VAE_FAST_OPS_CONFIG: True}) is True
    assert resolve_audio_vae_fast_options(cuda, additional_config={AUDIO_VAE_FAST_OPS_CONFIG: False}) is False
    assert resolve_audio_vae_fast_options(cuda, additional_config={AUDIO_VAE_FAST_OPS_CONFIG: 1}) is True
    assert resolve_audio_vae_fast_options(cuda, additional_config={AUDIO_VAE_FAST_OPS_CONFIG: 0}) is False

    with pytest.raises(ValueError, match=AUDIO_VAE_FAST_OPS_CONFIG):
        resolve_audio_vae_fast_options(cuda, additional_config={AUDIO_VAE_FAST_OPS_CONFIG: "yes"})


def test_resolve_audio_vae_fast_options_ignores_invalid_values_on_unsupported_devices():
    assert (
        resolve_audio_vae_fast_options(
            torch.device("cpu"),
            additional_config={AUDIO_VAE_FAST_OPS_CONFIG: "yes"},
        )
        is False
    )


def test_audio_vae_installs_fast_ops_before_the_stager_snapshot(monkeypatch):
    """A CPU-staged CUDA decode must move the fast-op buffers with the module."""

    class _Remote(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.act = Activation1d(4)

    remote = _Remote().eval()
    snapshots: list[bool] = []

    class _RecordingStager:
        def __init__(self, module, device, pin_memory=True):
            snapshots.append(hasattr(module.model.act, "_omni_w_even"))

    monkeypatch.setattr(audio_fast, "_supports_cuda_capability", _sm90_only)
    monkeypatch.setattr(vae_module, "_load_component_config", lambda path: {"sample_rate": 16000})
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda *args, **kwargs: remote)
    monkeypatch.setattr(vae_module, "PinnedModuleStager", _RecordingStager)

    MiniMaxH3AudioVAE(
        "unused",
        device=torch.device("cuda"),
        load_device=torch.device("cpu"),
        additional_config={AUDIO_VAE_FAST_OPS_CONFIG: True},
    )

    assert snapshots == [True]
    assert hasattr(remote.model.act, "_omni_w_even")


def test_offload_to_cpu_clears_the_latent_stats_cache():
    vae = MiniMaxH3AudioVAE.__new__(MiniMaxH3AudioVAE)
    nn.Module.__init__(vae)
    vae._stager = None
    vae.remote = nn.Linear(1, 1)
    vae._stats_cache = {(torch.device("cpu"), torch.float32): (torch.zeros(1, 1, 1), torch.ones(1, 1, 1))}
    vae._omni_component_cache = type("_Cache", (), {"release_if_needed": lambda self: None})()

    vae.offload_to_cpu()

    assert vae._stats_cache == {}


class _EchoingDecoder:
    def __init__(self) -> None:
        self.inputs: list[torch.Tensor] = []

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        self.inputs.append(latent.clone())
        return latent[:, :1, :]


def test_resolve_audio_vae_fast_options_reads_the_ambient_diffusion_config(monkeypatch):
    monkeypatch.setattr(audio_fast, "resolve_audio_vae_operators", lambda device: object())
    device = torch.device("cpu")

    assert get_current_diffusion_config_or_none() is None
    assert resolve_audio_vae_fast_options(device) is True

    with set_current_diffusion_config(OmniDiffusionConfig(additional_config={AUDIO_VAE_FAST_OPS_CONFIG: "yes"})):
        with pytest.raises(ValueError, match=AUDIO_VAE_FAST_OPS_CONFIG):
            resolve_audio_vae_fast_options(device)


def test_resolve_audio_vae_fast_options_closes_the_gate_without_triton_or_on_rocm(monkeypatch):
    config = OmniDiffusionConfig(additional_config={AUDIO_VAE_FAST_OPS_CONFIG: "yes"})
    device = torch.device("cuda")

    monkeypatch.setattr(dispatch, "HAS_TRITON", False)
    with set_current_diffusion_config(config):
        assert resolve_audio_vae_fast_options(device) is False

    monkeypatch.setattr(dispatch, "HAS_TRITON", True)
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    with set_current_diffusion_config(config):
        assert resolve_audio_vae_fast_options(device) is False


def test_decode_latent_denormalizes_with_the_cached_latent_stats():
    vae = MiniMaxH3AudioVAE.__new__(MiniMaxH3AudioVAE)
    nn.Module.__init__(vae)
    vae.config_dict = {
        "latent_channels": 3,
        "latents_mean": [0.25, -0.5, 1.5],
        "latents_std": [2.0, 0.5, 4.0],
    }
    vae.remote = _EchoingDecoder()
    latent = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 8

    waveform = vae.decode_latent(latent)

    mean = torch.tensor([0.25, -0.5, 1.5]).view(1, 3, 1)
    std = torch.tensor([2.0, 0.5, 4.0]).view(1, 3, 1)
    expected = latent * std + mean
    assert len(vae.remote.inputs) == 1
    torch.testing.assert_close(vae.remote.inputs[0], expected)
    torch.testing.assert_close(waveform, expected[:, :1, :].permute(1, 0, 2))
    assert waveform.dtype == torch.float32
    assert set(vae._stats_cache) == {(torch.device("cpu"), torch.float32)}

    latent_bfloat16 = latent.to(torch.bfloat16)
    waveform_bfloat16 = vae.decode_latent(latent_bfloat16)

    mean_bfloat16 = torch.tensor([0.25, -0.5, 1.5], dtype=torch.bfloat16).view(1, 3, 1)
    std_bfloat16 = torch.tensor([2.0, 0.5, 4.0], dtype=torch.bfloat16).view(1, 3, 1)
    expected_bfloat16 = latent_bfloat16 * std_bfloat16 + mean_bfloat16
    assert set(vae._stats_cache) == {(torch.device("cpu"), torch.float32), (torch.device("cpu"), torch.bfloat16)}
    torch.testing.assert_close(vae.remote.inputs[1], expected_bfloat16)
    torch.testing.assert_close(waveform_bfloat16, expected_bfloat16[:, :1, :].permute(1, 0, 2).float())
