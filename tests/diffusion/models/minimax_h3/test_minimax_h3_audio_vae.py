# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
from vllm_omni.diffusion.models.minimax_h3.ops.vae import audio_fast
from vllm_omni.diffusion.models.minimax_h3.ops.vae.audio_fast import (
    AUDIO_VAE_CUDAGRAPH_CONFIG,
    AUDIO_VAE_FAST_OPS_CONFIG,
    AudioVAECUDAGraphRunner,
    _extract_lowpass_downsample,
    _extract_polyphase_upsample,
    _extract_snake_beta,
    install_audio_vae_fast_ops,
    resolve_audio_vae_fast_options,
)
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE, _AudioVAEDeterminismContext

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _graph_executor_optimize() -> bool:
    return torch._C._get_graph_executor_optimize()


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
        torch.manual_seed(7)
        filt = torch.randn(1, 1, kernel_size, dtype=torch.float32)
        self.register_buffer("filter", filt)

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
        torch.manual_seed(11)
        filt = torch.randn(1, 1, kernel_size, dtype=torch.float32)
        self.register_buffer("filter", filt)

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
        torch.manual_seed(19)
        self.alpha = nn.Parameter(torch.randn(channels) * 0.5 + (0.0 if logscale else 1.5))
        self.beta = nn.Parameter(torch.randn(channels) * 0.2 + (0.0 if logscale else 1.2))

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
    monkeypatch.setattr(audio_fast, "HAS_TRITON", True)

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

    wn_folded, act_patched = install_audio_vae_fast_ops(bundle)
    assert wn_folded == 2
    assert act_patched == 1
    assert not hasattr(bundle.conv_new, "parametrizations")
    assert not hasattr(bundle.conv_legacy, "weight_g")
    assert hasattr(bundle.act_match, "_omni_w_even")
    assert not hasattr(bundle.act_mismatch, "_omni_w_even")

    # Idempotent on repeat calls.
    assert install_audio_vae_fast_ops(bundle) == (0, 0)

    # Folded convs and CPU fallback for patched Activation1d remain exact.
    torch.testing.assert_close(bundle.conv_new(x), expected_new, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bundle.conv_legacy(x), expected_legacy, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bundle.act_match(x), expected_act, atol=1e-6, rtol=1e-6)


def test_resolve_audio_vae_fast_options_validation_and_gating(monkeypatch):
    monkeypatch.setattr(audio_fast, "HAS_TRITON", True)
    monkeypatch.setattr(torch.version, "hip", None)

    assert resolve_audio_vae_fast_options(torch.device("cpu"), additional_config={}) == (False, False)
    # Both flags are opt-in until real-model GPU parity is proven.
    assert resolve_audio_vae_fast_options(torch.device("cuda:0"), additional_config={}) == (False, False)
    assert resolve_audio_vae_fast_options(
        torch.device("cuda:0"),
        additional_config={AUDIO_VAE_FAST_OPS_CONFIG: True, AUDIO_VAE_CUDAGRAPH_CONFIG: True},
    ) == (True, True)
    assert resolve_audio_vae_fast_options(
        torch.device("cuda:0"),
        additional_config={AUDIO_VAE_FAST_OPS_CONFIG: False, AUDIO_VAE_CUDAGRAPH_CONFIG: True},
    ) == (False, True)

    with pytest.raises(ValueError, match=AUDIO_VAE_FAST_OPS_CONFIG):
        resolve_audio_vae_fast_options(torch.device("cuda:0"), additional_config={AUDIO_VAE_FAST_OPS_CONFIG: "yes"})
    with pytest.raises(ValueError, match=AUDIO_VAE_CUDAGRAPH_CONFIG):
        resolve_audio_vae_fast_options(torch.device("cuda:0"), additional_config={AUDIO_VAE_CUDAGRAPH_CONFIG: 1})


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

    monkeypatch.setattr(audio_fast, "HAS_TRITON", True)
    monkeypatch.setattr(audio_fast, "resolve_audio_vae_fast_options", lambda device, **kwargs: (True, False))
    monkeypatch.setattr(vae_module, "_load_component_config", lambda path: {"sample_rate": 16000})
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda *args, **kwargs: remote)
    monkeypatch.setattr(vae_module, "PinnedModuleStager", _RecordingStager)

    MiniMaxH3AudioVAE("unused", device=torch.device("cuda"), load_device=torch.device("cpu"))

    assert snapshots == [True]
    assert hasattr(remote.model.act, "_omni_w_even")


def test_cudagraph_runner_runs_eager_on_cpu_and_clears_on_offload():
    runner = AudioVAECUDAGraphRunner(max_shapes=2)
    calls = 0

    def _eager(z: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return z + 1.0

    out = runner.run(torch.zeros(1, 2, 4), _eager)
    assert calls == 1
    assert runner.cached_shapes == 0
    torch.testing.assert_close(out, torch.ones(1, 2, 4))

    # Simulate cached entry and verify offload_to_cpu clears it.
    runner._graphs[((1, 2, 4), torch.float32, torch.device("cpu"))] = (None, torch.zeros(1), torch.zeros(1))
    vae = MiniMaxH3AudioVAE.__new__(MiniMaxH3AudioVAE)
    nn.Module.__init__(vae)
    vae._stager = None
    vae._cudagraph_runner = runner
    vae.remote = nn.Linear(1, 1)
    vae._omni_component_cache = type("_Cache", (), {"release_if_needed": lambda self: None})()
    vae.offload_to_cpu()
    assert runner.cached_shapes == 0
