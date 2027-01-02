# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import importlib
import importlib.util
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
    _CausalConv3d,
    _ResNetBlock3d,
    _RMSNorm,
    _temporal_chunk_sizes,
    _TurboDecoder3d,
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


def test_temporal_chunk_sizes_invariants():
    assert _temporal_chunk_sizes(1, 1024, 512) is None
    assert _temporal_chunk_sizes(8, 0, 512) is None
    assert _temporal_chunk_sizes(8, 1024, 0) is None
    assert _temporal_chunk_sizes(8, 1024, 8192) is None
    assert _temporal_chunk_sizes(4, 1024, 512) == [1, 1, 1, 1]
    assert _temporal_chunk_sizes(25, 100, 800) == [7, 6, 6, 6]
    for frames in range(2, 33):
        for max_frames in range(1, frames):
            plan = _temporal_chunk_sizes(frames, 100, max_frames * 100)
            assert plan is not None
            assert sum(plan) == frames
            assert min(plan) >= 1
            assert max(plan) <= max_frames
            assert max(plan) - min(plan) <= 1


@pytest.mark.parametrize("kernel_size", [(3, 3, 3), (3, 1, 1), (5, 3, 3)])
@pytest.mark.parametrize("frames", [2, 3, 5, 13])
def test_causal_conv3d_temporal_chunking_matches_unchunked(monkeypatch, kernel_size, frames):
    torch.manual_seed(0)
    conv = _CausalConv3d(4, 6, kernel_size=kernel_size).eval()
    x = torch.randn(1, 4, frames, 4, 5)
    bytes_per_frame = x.size(0) * x.size(1) * x.size(3) * x.size(4) * x.element_size()

    calls = 0
    orig = conv._forward_temporal_chunks

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(conv, "_forward_temporal_chunks", spy)
    with torch.inference_mode():
        expected = conv(x, max_slice_bytes=0)
        assert calls == 0
        for budget in (1, bytes_per_frame * 2):
            actual = conv(x, max_slice_bytes=budget)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert calls >= 1


def test_causal_conv3d_chunking_skips_grad_compile_pointwise_and_strided(monkeypatch):
    conv_k1 = _CausalConv3d(4, 4, kernel_size=1).eval()
    conv_s2 = _CausalConv3d(4, 4, kernel_size=3, stride=(2, 1, 1)).eval()
    conv_k3 = _CausalConv3d(4, 4, kernel_size=3).eval()
    for mod in (conv_k1, conv_s2, conv_k3):
        monkeypatch.setattr(mod, "_forward_temporal_chunks", Mock(side_effect=AssertionError("unexpected chunking")))

    x = torch.randn(1, 4, 5, 3, 3, requires_grad=True)
    with torch.inference_mode():
        assert conv_k1(x, max_slice_bytes=1).shape == (1, 4, 5, 3, 3)
        assert conv_s2(x, max_slice_bytes=1).shape == (1, 4, 3, 3, 3)
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert conv_k3(x, max_slice_bytes=1).shape == (1, 4, 5, 3, 3)
        monkeypatch.undo()
        monkeypatch.setattr(
            conv_k3, "_forward_temporal_chunks", Mock(side_effect=AssertionError("unexpected chunking"))
        )
    with torch.enable_grad():
        out = conv_k3(x, max_slice_bytes=1)
        out.sum().backward()
        assert x.grad is not None


@pytest.mark.parametrize(("in_ch", "out_ch"), [(4, 4), (4, 6)])
@pytest.mark.parametrize("modified", [False, True])
def test_resnet_block3d_preserves_input_and_supports_autograd(monkeypatch, in_ch, out_ch, modified):
    torch.manual_seed(0)
    block = _ResNetBlock3d(in_ch, out_ch, is_upsampler_modified=modified).eval()
    x = torch.randn(1, in_ch, 4, 3, 3)
    x_orig = x.clone()

    with torch.inference_mode():
        out_inf = block(x)
    assert torch.equal(x, x_orig)

    with torch.inference_mode():
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        out_compile = block(x)
    torch.testing.assert_close(out_compile, out_inf, rtol=0, atol=0)
    monkeypatch.undo()

    x_grad = x_orig.clone().requires_grad_(True)
    with torch.enable_grad():
        out_grad = block(x_grad)
        out_grad.sum().backward()
    torch.testing.assert_close(out_inf, out_grad.detach(), rtol=1e-5, atol=1e-5)
    assert x_grad.grad is not None


def _available_test_devices() -> list[str]:
    devices = ["cpu"]
    if importlib.util.find_spec("torch_npu") is not None:
        importlib.import_module("torch_npu")
    if torch.accelerator.is_available():
        acc = torch.accelerator.current_accelerator()
        if acc is not None:
            devices.append(acc.type)
    return devices


@pytest.mark.parametrize("device_type", _available_test_devices())
def test_turbo_decoder_tile_path_bf16_forced_conv3d_chunking(monkeypatch, device_type):
    torch.manual_seed(0)
    device = torch.device(device_type)
    dtype = torch.bfloat16

    tiny_decoder = (
        _TurboDecoder3d(
            latent_channels=4,
            out_channels=3,
            block_out_channels=(4, 8),
            layers_per_block=(1, 1, 1),
            spatio_temporal_scaling=(False, True),
            spatio_only=(False, False),
            patch_size=2,
            decoder_causal=False,
            use_unpatchify=True,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )

    decoder = object.__new__(Magi2TurboVAEDecoder)
    nn.Module.__init__(decoder)
    decoder.z_dim = 4
    decoder.first_chunk_size = 3
    decoder.step_size = 2
    decoder.temporal_compression_ratio = 2
    decoder.decoder = tiny_decoder
    decoder.use_tiling = False
    decoder.register_buffer("latent_mean", torch.zeros(4, dtype=torch.float32, device=device), persistent=False)
    decoder.register_buffer("latent_std", torch.ones(4, dtype=torch.float32, device=device), persistent=False)
    decoder.register_buffer("latent_inv_std", None, persistent=False)

    latent = torch.randn(1, 4, 5, 4, 4, device=device, dtype=dtype)
    orig_forward = _CausalConv3d.forward
    chunk_calls = 0
    orig_chunk_fn = _CausalConv3d._forward_temporal_chunks

    def spy_chunk(self, x, temporal_pad, chunk_sizes):
        nonlocal chunk_calls
        chunk_calls += 1
        return orig_chunk_fn(self, x, temporal_pad, chunk_sizes)

    monkeypatch.setattr(_CausalConv3d, "_forward_temporal_chunks", spy_chunk)
    with torch.inference_mode():
        monkeypatch.setattr(_CausalConv3d, "forward", lambda self, inp: orig_forward(self, inp, max_slice_bytes=0))
        expected = decoder.decode(latent)
        assert chunk_calls == 0

        monkeypatch.setattr(_CausalConv3d, "forward", lambda self, inp: orig_forward(self, inp, max_slice_bytes=1))
        actual = decoder.decode(latent)
        assert chunk_calls > 0
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("device_type", _available_test_devices())
def test_causal_conv3d_default_dispatch_skips_npu_and_allows_explicit_budget(monkeypatch, device_type):
    from vllm_omni.diffusion.models.magi2 import turbo_vae as turbo_vae_mod

    torch.manual_seed(0)
    device = torch.device(device_type)
    conv = _CausalConv3d(4, 4, kernel_size=3).to(device=device, dtype=torch.bfloat16).eval()
    x = torch.randn(1, 4, 5, 4, 4, device=device, dtype=torch.bfloat16)

    calls = 0
    orig = conv._forward_temporal_chunks

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(turbo_vae_mod, "_CONV3D_MAX_SLICE_BYTES", 1)
    monkeypatch.setattr(conv, "_forward_temporal_chunks", spy)
    with torch.inference_mode():
        unchunked = conv(x, max_slice_bytes=0)
        assert calls == 0

        default_out = conv(x)
        if device_type == "npu":
            assert calls == 0
            assert torch.equal(default_out, unchunked)
        else:
            assert calls == 1
            torch.testing.assert_close(default_out, unchunked, rtol=2e-2, atol=2e-2)

        calls = 0
        explicit_out = conv(x, max_slice_bytes=1)
        assert calls == 1
        torch.testing.assert_close(explicit_out, unchunked, rtol=2e-2, atol=2e-2)
