# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for the MiniMax H3 video VAE encoder fast path.

The checkpoint encoder is remote code, so these tests build small stand-ins
with the same class names, padding and GroupNorm semantics (causal zero frames
in time, reflect or zero padding in space, per-frame GroupNorm) and compare the
fast path against their original forwards. Triton is not used on CPU, so
GroupNorm runs through the exact torch path; the remaining differences are the
channels-last conv summation order and the single-frame tap skip.
"""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
from vllm_omni.diffusion.models.minimax_h3 import vae_encoder_fastpath as fastpath
from vllm_omni.diffusion.models.minimax_h3 import vae_encoder_gn_triton as gn_triton
from vllm_omni.diffusion.models.minimax_h3.vae import _VAE_ENCODE_STACK_TILES, MiniMaxH3VideoVAE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

GROUPS = 4


class SpatialParallelConv3d(nn.Conv3d):
    """Causal conv: spatial pad in ``pad_mode``, then ``2 * padding[0]`` zero frames in front (one frame:
    ``kernel - 1`` zero frames)."""

    def __init__(self, cin, cout, kernel_size, stride=1, padding=0, padding_mode="zeros"):
        super().__init__(cin, cout, kernel_size, stride=stride, padding=padding, padding_mode=padding_mode)
        self.pad_mode = "constant" if padding_mode == "zeros" else padding_mode
        self.pad_mode_t = "constant"
        self.causal = True
        self.spatial_parallel = False

    def _apply_padding(self, x):
        if sum(self.padding) == 0:
            return x
        x = F.pad(x, (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 0, 0), mode=self.pad_mode)
        if x.shape[2] > 1:
            return F.pad(x, (0, 0, 0, 0, self.padding[0] * 2, 0))
        zeros = torch.zeros_like(x[:, :, :1]).expand(-1, -1, self.kernel_size[0] - 1, -1, -1)
        return torch.cat([zeros, x], dim=2)

    def forward(self, x):
        if sum(self.padding) == 0:
            return super().forward(x)
        return F.conv3d(self._apply_padding(x), self.weight, self.bias, self.stride, 0, self.dilation)


class SpatialParallelGroupNorm(nn.GroupNorm):
    spatial_parallel = False


class TemporalIsolatedSpatialParallelGroupNorm(SpatialParallelGroupNorm):
    """GroupNorm statistics per frame."""

    def forward(self, x):
        b, c, d, h, w = x.shape
        y = super().forward(x.permute(0, 2, 1, 3, 4).contiguous().view(b * d, c, 1, h, w))
        return y.view(b, d, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


def _norm(channels, isolated):
    cls = TemporalIsolatedSpatialParallelGroupNorm if isolated else SpatialParallelGroupNorm
    return cls(GROUPS, channels, eps=1e-6)


class ResnetBlock3D(nn.Module):
    use_fused_norm = False

    def __init__(self, cin, cout, padding_mode, isolated):
        super().__init__()
        self.in_channels, self.out_channels = cin, cout
        self.norm1, self.norm2 = _norm(cin, isolated), _norm(cout, isolated)
        self.conv1 = SpatialParallelConv3d(cin, cout, 3, padding=1, padding_mode=padding_mode)
        self.conv2 = SpatialParallelConv3d(cout, cout, 3, padding=1, padding_mode=padding_mode)
        if cin != cout:
            self.nin_shortcut = SpatialParallelConv3d(cin, cout, 1, padding_mode=padding_mode)

    def forward(self, x, zq=None):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class Downsample3D(nn.Module):
    def __init__(self, channels, time_stride, space_stride, padding_mode):
        super().__init__()
        self.space_stride = space_stride
        self.conv = SpatialParallelConv3d(
            channels,
            channels,
            3,
            stride=(time_stride, space_stride, space_stride),
            padding=(1, 0, 0),
            padding_mode=padding_mode,
        )
        self.pad_mode = self.conv.pad_mode

    def forward(self, x):
        if self.space_stride == 2:
            x = F.pad(x, (0, 1, 0, 1, 0, 0), mode=self.pad_mode)
        return self.conv(x)


class EncoderFCN3D(nn.Module):
    """The released layout at reduced width: levels (1, 2, 2, 4) x ch, space x2 x2 x2 x1, time x1 x2 x1 x1."""

    use_fused_norm = False
    gradient_checkpointing = False

    def __init__(self, ch=8, padding_mode="reflect", isolated=True):
        super().__init__()
        mult, space, time = (1, 2, 2, 4), (2, 2, 2, 1), (1, 2, 1, 1)
        widths = [ch * m for m in mult]
        self.num_levels, self.num_res_blocks = len(mult), [2] * len(mult)
        self.conv_in = SpatialParallelConv3d(3, widths[0], 3, padding=1, padding_mode=padding_mode)
        self.down = nn.ModuleList()
        cin = widths[0]
        for i, width in enumerate(widths):
            level = nn.Module()
            level.block = nn.ModuleList(
                [ResnetBlock3D(cin, width, padding_mode, isolated), ResnetBlock3D(width, width, padding_mode, isolated)]
            )
            if space[i] * time[i] > 1:
                level.downsample = Downsample3D(width, time[i], space[i], padding_mode)
            self.down.append(level)
            cin = width
        self.norm_out = _norm(widths[-1], isolated)
        self.conv_out = SpatialParallelConv3d(widths[-1], 8, 3, padding=1, padding_mode=padding_mode)

    def forward(self, x, zq=None):
        h = self.conv_in(x)
        for i in range(self.num_levels):
            for block in self.down[i].block:
                h = block(h)
            if hasattr(self.down[i], "downsample"):
                h = self.down[i].downsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


def _encoder_pair(padding_mode="reflect", isolated=True):
    torch.manual_seed(0)
    ref = EncoderFCN3D(padding_mode=padding_mode, isolated=isolated).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    fast = copy.deepcopy(ref)
    assert fastpath.install_h3_vae_encoder_fastpath(fast)
    return ref, fast


def _rel_err(a, b):
    return ((a.double() - b.double()).abs().max() / a.double().abs().max()).item()


@pytest.mark.parametrize("mode", ["reflect", "zeros"])
@pytest.mark.parametrize("depth", [1, 5])
@pytest.mark.parametrize("extra", [(0, 0, 0, 0), (0, 1, 0, 1)])
def test_padded_input_matches_pad_chain(mode, depth, extra):
    """One-allocation padded buffer == F.pad(extra) followed by the conv's own padding, from any source view."""
    padding = (1, 0, 0) if any(extra) else 1
    conv = SpatialParallelConv3d(4, 4, 3, padding=padding, padding_mode=mode)
    x = torch.randn(2, 4, depth, 7, 9)
    ref = conv._apply_padding(F.pad(x, (*extra, 0, 0), mode=conv.pad_mode))
    time_major = x.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4)
    for src in (x, time_major):
        got = fastpath.build_padded_input(src, conv, extra=extra)
        assert torch.equal(got, ref[:, :, -1:] if depth == 1 else ref)


@pytest.mark.parametrize("padding_mode", ["reflect", "zeros"])
@pytest.mark.parametrize("isolated", [True, False])
@pytest.mark.parametrize("shape", [(1, 3, 9, 32, 48), (1, 3, 1, 32, 32), (3, 3, 1, 32, 32)])
def test_encoder_matches_checkpoint_forward(padding_mode, isolated, shape):
    """FP32: same convs on the same values; only the conv summation order (channels-last, single-frame tap)
    differs, so the outputs agree to FP32 rounding and no call falls back."""
    ref, fast = _encoder_pair(padding_mode, isolated)
    x = torch.randn(shape)
    with torch.inference_mode():
        expected, got = ref(x), fast(x)
    assert got.shape == expected.shape and got.dtype == expected.dtype and got.is_contiguous()
    assert _rel_err(expected, got) < 1e-5
    stats = fast._omni_h3_encoder_fastpath
    assert stats.fast > 0 and stats.fallback == 0


def test_bf16_autocast_close_to_fp32():
    ref, fast = _encoder_pair()
    x = torch.randn(1, 3, 9, 32, 48)
    with torch.inference_mode():
        expected = ref(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got = fast(x)
    assert got.dtype == torch.bfloat16
    cos = F.cosine_similarity(expected.flatten().double(), got.flatten().double(), dim=0).item()
    assert cos > 0.999


def test_conditioned_call_falls_back():
    ref, fast = _encoder_pair()
    block, ref_block = fast.down[0].block[0], ref.down[0].block[0]
    x = torch.randn(1, 8, 5, 16, 16)
    with torch.inference_mode():
        out = block(x, zq=torch.zeros(1))
        assert _rel_err(ref_block(x), out) < 1e-5
    assert fast._omni_h3_encoder_fastpath.fallback == 1


def test_install_rejects_unknown_structure():
    encoder = EncoderFCN3D()
    encoder.use_fused_norm = True
    forward = encoder.forward
    assert not fastpath.install_h3_vae_encoder_fastpath(encoder)
    assert encoder.forward == forward
    assert not hasattr(encoder, "_omni_h3_encoder_fastpath")


def test_triton_groupnorm_support_check():
    norm = SpatialParallelGroupNorm(4, 24)
    assert not gn_triton.supports(torch.randn(1, 24, 1, 4, 4), norm)
    assert not gn_triton.supports(torch.randn(1, 16, 4, 4), SpatialParallelGroupNorm(4, 16))


class _TileModel:
    def __init__(self):
        self.stack_tiling = False
        self.calls: list = []
        self.encoder: nn.Module | None = None

    def _run_tile_tasks(self, tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
        self.calls.append((list(tile_indices), stack_tiling))
        return [forward_fn(tiles[i]) for i in tile_indices]


def _fake_vae(model):
    return SimpleNamespace(model=model, _encoder_fastpath=True, _encode_bf16=False)


def _fake_device_memory(monkeypatch, free, reserved=0, allocated=0):
    memory = SimpleNamespace(
        mem_get_info=lambda device: (free, 1 << 40),
        memory_reserved=lambda device: reserved,
        memory_allocated=lambda device: allocated,
    )
    monkeypatch.setattr(vae_module.torch, "get_device_module", lambda device: memory)


@pytest.mark.parametrize(
    "free, reserved, allocated, expected",
    [
        (1 << 40, 0, 0, _VAE_ENCODE_STACK_TILES),
        (10 * 8 * 8 * vae_module._VAE_ENCODE_STACK_BYTES_PER_PIXEL, 0, 0, 5),
        (0, 6 * 8 * 8 * vae_module._VAE_ENCODE_STACK_BYTES_PER_PIXEL, 0, 3),
        (0, 0, 0, 1),
    ],
)
def test_encode_stack_size_is_bounded_by_free_memory(monkeypatch, free, reserved, allocated, expected):
    _fake_device_memory(monkeypatch, free, reserved, allocated)
    assert vae_module._encode_stack_size(torch.device("xpu"), torch.zeros(1, 3, 1, 8, 8)) == expected


def test_encode_stack_size_without_memory_query_is_one(monkeypatch):
    def no_module(device):
        raise RuntimeError("no device module")

    monkeypatch.setattr(vae_module.torch, "get_device_module", no_module)
    assert vae_module._encode_stack_size(torch.device("xpu"), torch.zeros(1, 3, 1, 8, 8)) == 1


@pytest.mark.parametrize("frames, expected", [(1, "stacked"), (5, "single")])
def test_fast_encode_options_stacks_single_frame_tiles(monkeypatch, frames, expected):
    _fake_device_memory(monkeypatch, 1 << 40)
    model = _TileModel()
    tiles = [torch.zeros(1, 3, frames, 8, 8) for _ in range(2 * _VAE_ENCODE_STACK_TILES + 3)]
    indices = list(range(len(tiles)))
    with MiniMaxH3VideoVAE._fast_encode_options(_fake_vae(model), torch.device("xpu")):
        assert model.stack_tiling
        out = model._run_tile_tasks(tiles, indices, lambda t: t, False)
    assert len(out) == len(tiles)
    if expected == "stacked":
        assert [len(c) for c, _ in model.calls] == [_VAE_ENCODE_STACK_TILES, _VAE_ENCODE_STACK_TILES, 3]
        assert all(stack for _, stack in model.calls)
    else:
        assert model.calls == [(indices, False)]
    assert not model.stack_tiling and "_run_tile_tasks" not in model.__dict__


def test_fast_encode_options_restores_on_error_and_skips_other_devices():
    model = _TileModel()
    with pytest.raises(RuntimeError):
        with MiniMaxH3VideoVAE._fast_encode_options(_fake_vae(model), torch.device("xpu")):
            raise RuntimeError
    assert not model.stack_tiling and "_run_tile_tasks" not in model.__dict__
    with MiniMaxH3VideoVAE._fast_encode_options(_fake_vae(model), torch.device("cpu")):
        assert not model.stack_tiling and "_run_tile_tasks" not in model.__dict__


def _cached_convs(encoder):
    attrs = (fastpath._FP32_SINGLE_ATTR, fastpath._BF16_CACHE_ATTR)
    return [m for m in encoder.modules() if any(a in m.__dict__ for a in attrs)]


@pytest.mark.parametrize("fail", [False, True])
def test_fast_encode_options_releases_cached_weights(fail):
    """Derived conv weights are not parameters/buffers, so offload would not move them: they must be
    dropped when the encode call exits."""
    _, fast = _encoder_pair()
    model = _TileModel()
    model.encoder = fast
    try:
        with MiniMaxH3VideoVAE._fast_encode_options(_fake_vae(model), torch.device("xpu")):
            with torch.inference_mode():
                fast(torch.randn(1, 3, 1, 32, 32))
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    fast(torch.randn(1, 3, 1, 32, 32))
            assert _cached_convs(fast)
            if fail:
                raise RuntimeError
    except RuntimeError:
        assert fail
    assert not _cached_convs(fast)


@pytest.mark.parametrize(
    ("value", "expected"),
    {None: False, "": False, "0": False, " off ": False, "1": True, "true": True, " ON ": True}.items(),
)
def test_encoder_fastpath_env_switch(monkeypatch, value, expected):
    monkeypatch.delenv(vae_module._VAE_ENCODER_FASTPATH_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(vae_module._VAE_ENCODER_FASTPATH_ENV, value)
    assert vae_module._encoder_fastpath_enabled() is expected


def test_encoder_fastpath_env_switch_rejects_unknown_values(monkeypatch):
    monkeypatch.setenv(vae_module._VAE_ENCODER_FASTPATH_ENV, "2")
    with pytest.raises(ValueError, match=vae_module._VAE_ENCODER_FASTPATH_ENV):
        vae_module._encoder_fastpath_enabled()


def _build_video_vae(monkeypatch, device, *, fastpath_env, bf16_env, fastpath_installs):
    remote = nn.Module()
    remote.model = nn.ModuleDict({name: nn.Module() for name in ("encoder", "quant_conv")})
    remote.model._all_gather_tiled_results = Mock()
    config = {"latent_channels": 1, "latents_mean": [0.0], "latents_std": [1.0]}
    monkeypatch.setattr(vae_module, "_load_component_config", lambda _path: config)
    monkeypatch.setattr(vae_module, "_check_trust_remote_code", lambda *_args: None)
    monkeypatch.setattr(vae_module, "_load_video_vae_encoder", lambda _path, _config: remote)
    monkeypatch.setattr(vae_module, "install_h3_vae_optimizations", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(vae_module, "install_temporal_stream_patches", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vae_module.torch.version, "hip", None)
    fusion = Mock(return_value=True)
    fast = Mock(return_value=fastpath_installs)
    monkeypatch.setattr(vae_module, "install_h3_vae_encoder_fusion", fusion)
    monkeypatch.setattr(fastpath, "install_h3_vae_encoder_fastpath", fast)
    monkeypatch.setenv(vae_module._VAE_ENCODER_FASTPATH_ENV, fastpath_env)
    monkeypatch.setenv(vae_module._VAE_ENCODE_BF16_ENV, bf16_env)
    monkeypatch.setenv(vae_module._VAE_ENCODER_FUSION_ENV, "1")
    vae = vae_module.MiniMaxH3VideoVAE("unused", device=device, encode_only=True)
    return vae, fusion, fast


@pytest.mark.parametrize("device", ["cuda", "xpu"])
@pytest.mark.parametrize(
    ("fastpath_env", "fastpath_installs", "uses_fastpath"),
    [("0", True, False), ("1", True, True), ("1", False, False)],
)
def test_video_vae_prefers_the_opt_in_fastpath_over_the_exact_fusion(
    monkeypatch, device, fastpath_env, fastpath_installs, uses_fastpath
):
    vae, fusion, fast = _build_video_vae(
        monkeypatch, torch.device(device), fastpath_env=fastpath_env, bf16_env="1", fastpath_installs=fastpath_installs
    )
    assert fast.called is (fastpath_env == "1")
    assert vae._encoder_fastpath is uses_fastpath
    assert fusion.called is not uses_fastpath
    assert vae._encode_bf16 is uses_fastpath


def test_video_vae_keeps_the_exact_fusion_on_other_devices(monkeypatch):
    vae, fusion, fast = _build_video_vae(
        monkeypatch, torch.device("cpu"), fastpath_env="1", bf16_env="0", fastpath_installs=True
    )
    assert not fast.called and not vae._encoder_fastpath and fusion.called
