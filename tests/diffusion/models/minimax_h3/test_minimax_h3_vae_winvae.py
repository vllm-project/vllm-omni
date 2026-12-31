# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU unit tests for MiniMax-H3 opt-in WinVAE decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from vllm_omni.diffusion.models.minimax_h3.image_vae import resolve_h3_image_winvae_config
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE, _resolve_winvae_config
from vllm_omni.diffusion.models.minimax_h3.winvae import attention as winvae_attention
from vllm_omni.diffusion.models.minimax_h3.winvae.attention import (
    PYTORCH_FALLBACK_BACKEND,
    Win3DAttentionBackend,
    _win3d_clamped_gridreg_tiled_fallback,
    has_accelerated_win3d_attention_backend,
    resolve_win3d_attention_backend,
    win3d_clamped_gridreg_attn_into,
)
from vllm_omni.diffusion.models.minimax_h3.winvae.deblock import deblock_patch_edges_2d
from vllm_omni.diffusion.models.minimax_h3.winvae.decoder import (
    WinVAEConfig,
    _validate_vit3d_decoder_contract,
    _WinVAERunner,
    build_grid_anchors,
    compute_split_halo_grid_2d,
    compute_split_halo_slices,
    install_h3_winvae,
    merge_split_halo_grid_2d,
    merge_split_halo_strips,
    win3d_clamped_gridreg_op,
    win3d_clamped_gridreg_reference,
)
from vllm_omni.diffusion.models.minimax_h3.winvae.image_decoder import (
    _validate_vit2d_decoder_contract,
    _WinVAEImageRunner,
    install_h3_image_winvae,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@dataclass(frozen=True)
class _FakeDecoderConfig:
    patch_size: int = 16
    patch_size_t: int = 4


@dataclass(frozen=True)
class _FakeDiffusionConfig:
    additional_config: dict[str, object]


class _DummyAttention(nn.Module):
    def __init__(self, heads: int = 2, dim_head: int = 64) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        dim = heads * dim_head
        self.to_qkv = nn.Linear(dim, 3 * dim)
        self.to_out = nn.Linear(dim, dim)
        self.norm_q = nn.RMSNorm(dim_head, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(dim_head, elementwise_affine=False)


class _DummyBlock(nn.Module):
    def __init__(self, heads: int = 2, dim_head: int = 64) -> None:
        super().__init__()
        dim = heads * dim_head
        self.norm1 = nn.RMSNorm(dim)
        self.attn = _DummyAttention(heads=heads, dim_head=dim_head)
        self.use_scale = True
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.RMSNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim))
        self.scale2 = nn.Parameter(torch.ones(dim))


class _DummyViT3DDecoder(nn.Module):
    def __init__(self, *, t_causal: bool = False, dim_head: int = 64, num_reg: int = 4) -> None:
        super().__init__()
        heads = 2
        dim = heads * dim_head
        self.config = _FakeDecoderConfig(patch_size=16, patch_size_t=4)
        self.t_causal = t_causal
        self.spatial_parallel = False
        self.num_register_tokens = num_reg
        self.register_tokens = nn.Parameter(torch.zeros(1, num_reg, dim))
        self.x_embedder = nn.Linear(4, dim)
        self.transformer_blocks = nn.ModuleList([_DummyBlock(heads=heads, dim_head=dim_head)])
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, 3 * 4 * 16 * 16)

    def pos_embed(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = ids.shape
        cos = torch.ones(batch_size, seq_len, 1, 48, device=ids.device, dtype=torch.float32)
        sin = torch.zeros(batch_size, seq_len, 1, 48, device=ids.device, dtype=torch.float32)
        return cos, sin


class _DummyKLVAE(nn.Module):
    def __init__(self, *, use_vit_decoder: bool = True, t_causal: bool = False, dim_head: int = 64) -> None:
        super().__init__()
        self.use_vit_decoder = use_vit_decoder
        self.vae_ratio = 16
        self.parallel_tiling = False
        self.post_quant_conv = nn.Conv3d(4, 4, 1)
        self.decoder = _DummyViT3DDecoder(t_causal=t_causal, dim_head=dim_head)
        self.reference_calls = 0

    def tiled_decode(self, z: torch.Tensor) -> torch.Tensor:
        self.reference_calls += 1
        return torch.zeros(1, 3, z.shape[2] * 4, z.shape[3] * 16, z.shape[4] * 16, dtype=z.dtype)


def test_build_grid_anchors_coverage_and_bounds():
    ys, xs, gy, gx = build_grid_anchors(45, 80, grid_stride=16, tile_lat=16)
    assert ys[0] == 0 and ys[-1] == 45 - 16
    assert xs[0] == 0 and xs[-1] == 80 - 16
    assert len(ys) == 3 and len(xs) == 5
    assert gy.shape == (3,) and gx.shape == (5,)
    assert float(gy[0]) == pytest.approx(7.5)
    assert float(gx[-1]) == pytest.approx(71.5)

    ys_s, xs_s, gy_s, gx_s = build_grid_anchors(12, 16, grid_stride=16, tile_lat=16)
    assert ys_s == [0] and xs_s == [0]
    assert float(gy_s[0]) == pytest.approx(5.5)
    assert float(gx_s[0]) == pytest.approx(7.5)


def test_config_validation_and_resolution(monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: None,
    )
    assert _resolve_winvae_config() is None

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: _FakeDiffusionConfig(additional_config={"video_vae_winvae": False}),
    )
    assert _resolve_winvae_config() is None

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: _FakeDiffusionConfig(additional_config={"video_vae_winvae": True}),
    )
    assert _resolve_winvae_config() == WinVAEConfig(grid_stride=12, halo_lat=4, deblock_16px=True)

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: _FakeDiffusionConfig(
            additional_config={
                "video_vae_winvae": True,
                "video_vae_winvae_grid_stride": 8,
                "video_vae_winvae_halo_lat": 8,
                "video_vae_winvae_deblock_16px": False,
            }
        ),
    )
    assert _resolve_winvae_config() == WinVAEConfig(grid_stride=8, halo_lat=8, deblock_16px=False)

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: _FakeDiffusionConfig(additional_config={"video_vae_winvae": "yes"}),
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        _resolve_winvae_config()

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: _FakeDiffusionConfig(additional_config={"video_vae_winvae": True, "video_vae_winvae_halo_lat": True}),
    )
    with pytest.raises(ValueError, match="must be an int"):
        _resolve_winvae_config()

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: _FakeDiffusionConfig(
            additional_config={"video_vae_winvae": True, "video_vae_winvae_deblock_16px": "yes"}
        ),
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        _resolve_winvae_config()

    with pytest.raises(ValueError, match="even integer"):
        WinVAEConfig(halo_lat=3)


def test_contract_validation_and_cpu_installer_rejection():
    valid = _DummyKLVAE()
    assert _validate_vit3d_decoder_contract(valid)
    assert not _validate_vit3d_decoder_contract(_DummyKLVAE(use_vit_decoder=False))
    assert not _validate_vit3d_decoder_contract(_DummyKLVAE(t_causal=True))
    assert not _validate_vit3d_decoder_contract(_DummyKLVAE(dim_head=32))
    assert install_h3_winvae(valid, device=torch.device("cpu")) is False
    assert not getattr(valid, "_omni_h3_winvae_installed", False)


def test_runner_falls_back_on_small_or_cpu_latents():
    klvae = _DummyKLVAE().eval()
    runner = _WinVAERunner(klvae, klvae.tiled_decode, WinVAEConfig())
    z_small = torch.randn(1, 4, 2, 16, 16)
    out = runner.decode(z_small)
    assert klvae.reference_calls == 1
    assert out.shape == (1, 3, 8, 256, 256)


@pytest.mark.parametrize(("h_lat", "w_lat"), [(48, 84), (84, 48), (16, 16)])
def test_exact_anchor_rope_identity(monkeypatch: pytest.MonkeyPatch, h_lat: int, w_lat: int):
    klvae = _DummyKLVAE().eval()
    recorded_ids: list[torch.Tensor] = []
    orig_pos_embed = klvae.decoder.pos_embed

    def _recording_pos_embed(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        recorded_ids.append(ids.detach().clone())
        return orig_pos_embed(ids)

    monkeypatch.setattr(klvae.decoder, "pos_embed", _recording_pos_embed)
    runner = _WinVAERunner(
        klvae,
        klvae.tiled_decode,
        WinVAEConfig(grid_stride=12, window_size=16),
    )
    geom = runner._get_geometry(t_lat=2, h_lat=h_lat, w_lat=w_lat, device=torch.device("cpu"))
    assert len(recorded_ids) == 3
    ids_full, ids_anchor, ids_tile = recorded_ids

    ys, xs, _, _ = build_grid_anchors(h_lat, w_lat, grid_stride=12, tile_lat=16)
    gh, gw = geom["gh"], geom["gw"]
    tile_h, tile_w = min(16, h_lat), min(16, w_lat)
    cy_full = ids_full.reshape(2, h_lat, w_lat, 3)[0, :, 0, 1]
    cx_full = ids_full.reshape(2, h_lat, w_lat, 3)[0, 0, :, 2]
    anchor = ids_anchor.reshape(gh, gw, 3)
    cy_tile = ids_tile.reshape(2, tile_h, tile_w, 3)[0, :, 0, 1]
    cx_tile = ids_tile.reshape(2, tile_h, tile_w, 3)[0, 0, :, 2]

    assert torch.allclose(anchor[..., 0], torch.zeros_like(anchor[..., 0]), atol=1e-7)
    for i, y0 in enumerate(ys):
        assert torch.allclose(cy_full[y0 : y0 + tile_h] - anchor[i, 0, 1], cy_tile, atol=1e-6)
    for j, x0 in enumerate(xs):
        assert torch.allclose(cx_full[x0 : x0 + tile_w] - anchor[0, j, 2], cx_tile, atol=1e-6)


def test_cpu_custom_op_matches_reference():
    torch.manual_seed(0)
    t_lat, h_lat, w_lat, heads, dim = 2, 10, 12, 2, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=8, tile_lat=8)
    gh, gw = len(gy), len(gx)
    qp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    kp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    vp = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32)
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32)

    out_op = win3d_clamped_gridreg_op(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 8, True)
    out_ref = win3d_clamped_gridreg_reference(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy,
        gx,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        win_w=8,
        bilinear=True,
    )
    assert torch.allclose(out_op, out_ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("w_lat", "world_size", "halo_lat"),
    [(80, 2, 4), (80, 2, 8), (120, 2, 8), (81, 2, 4), (84, 4, 4), (120, 4, 8)],
)
def test_split_halo_slices_and_merge_exact_width(w_lat: int, world_size: int, halo_lat: int):
    ratio = 16
    slices, strip_w = compute_split_halo_slices(w_lat, world_size, halo_lat)
    assert len(slices) == world_size
    assert slices[0][0] == 0
    assert slices[-1][1] == w_lat
    for start, end in slices:
        assert end - start == strip_w
    for (_, end_prev), (start_next, _) in zip(slices[:-1], slices[1:]):
        assert end_prev - start_next >= halo_lat

    full = torch.linspace(0.0, 1.0, w_lat * ratio).view(1, 1, 1, 1, w_lat * ratio)
    strips = [full[..., s * ratio : e * ratio].clone() for s, e in slices]

    def _linear_blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        w = torch.arange(extent, dtype=a.dtype) / extent
        shape = [1] * a.ndim
        shape[dim] = extent
        w = w.view(shape)
        return a * (1.0 - w) + b * w

    merged = merge_split_halo_strips(strips, slices, ratio, _linear_blend)
    assert merged.shape == full.shape
    assert torch.allclose(merged, full, atol=1e-5)


@pytest.mark.parametrize(
    ("h_lat", "w_lat", "world_size", "halo_lat", "expected_grid"),
    [
        (48, 84, 2, 4, (1, 2)),
        (84, 48, 2, 4, (2, 1)),
        (48, 84, 4, 4, (2, 2)),
        (84, 48, 4, 4, (2, 2)),
        (48, 84, 8, 4, (2, 4)),
        (84, 48, 8, 4, (4, 2)),
        (36, 64, 8, 4, (2, 4)),
        (45, 80, 8, 4, (2, 4)),
        (68, 120, 8, 4, (2, 4)),
        (48, 84, 8, 8, (2, 4)),
        (36, 64, 8, 8, (2, 4)),
        (48, 84, 6, 4, (2, 3)),
    ],
)
def test_split_halo_grid_2d_selection_and_exact_merge(
    h_lat: int,
    w_lat: int,
    world_size: int,
    halo_lat: int,
    expected_grid: tuple[int, int],
):
    ratio = 16
    grid = compute_split_halo_grid_2d(h_lat, w_lat, world_size, window_size=16, halo_lat=halo_lat)
    assert grid is not None
    ph, pw, h_slices, w_slices = grid
    assert (ph, pw) == expected_grid
    assert ph * pw == world_size
    assert h_slices[0][0] == 0 and h_slices[-1][1] == h_lat
    assert w_slices[0][0] == 0 and w_slices[-1][1] == w_lat

    strip_h = h_slices[0][1] - h_slices[0][0]
    strip_w = w_slices[0][1] - w_slices[0][0]
    assert all(e - s == strip_h for s, e in h_slices)
    assert all(e - s == strip_w for s, e in w_slices)
    if ph > 1:
        assert strip_h >= 16
        assert all(h_slices[i + 2][0] >= h_slices[i][1] for i in range(ph - 2))
    if pw > 1:
        assert strip_w >= 16
        assert all(w_slices[i + 2][0] >= w_slices[i][1] for i in range(pw - 2))

    ry = torch.linspace(0.0, 1.0, h_lat * ratio).view(1, 1, 1, h_lat * ratio, 1)
    rx = torch.linspace(0.0, 2.0, w_lat * ratio).view(1, 1, 1, 1, w_lat * ratio)
    full = (ry + rx).expand(1, 1, 1, h_lat * ratio, w_lat * ratio).contiguous()
    tiles = [
        full[..., hs * ratio : he * ratio, ws * ratio : we * ratio].clone()
        for hs, he in h_slices
        for ws, we in w_slices
    ]

    def _linear_blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        w = torch.arange(extent, dtype=a.dtype) / extent
        shape = [1] * a.ndim
        shape[dim] = extent
        w = w.view(shape)
        return a * (1.0 - w) + b * w

    merged = merge_split_halo_grid_2d(tiles, h_slices, w_slices, ratio, _linear_blend)
    assert merged.shape == full.shape
    assert torch.allclose(merged, full, atol=1e-5)


def test_split_halo_grid_2d_fallback_and_8rank_runner_decode(monkeypatch):
    assert compute_split_halo_grid_2d(32, 32, world_size=8, window_size=16, halo_lat=4) is None

    klvae = _DummyKLVAE().eval()

    def _blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        w = torch.arange(extent, device=a.device, dtype=a.dtype) / extent
        shape = [1] * a.ndim
        shape[dim] = extent
        w = w.view(shape)
        return a * (1.0 - w) + b * w

    monkeypatch.setattr(klvae, "blend", _blend, raising=False)
    runner = _WinVAERunner(klvae, klvae.tiled_decode, WinVAEConfig(halo_lat=4))

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.winvae.decoder.has_accelerated_win3d_attention_backend",
        lambda *_a, **_kw: True,
    )

    for h_lat, w_lat in ((48, 84), (84, 48)):
        z = torch.randn(1, 4, 1, h_lat, w_lat)
        full_y = torch.linspace(0.0, 1.0, h_lat * 16).view(1, 1, 1, h_lat * 16, 1)
        full_x = torch.linspace(0.0, 1.0, w_lat * 16).view(1, 1, 1, 1, w_lat * 16)
        full_expected = (full_y + full_x).expand(1, 3, 4, h_lat * 16, w_lat * 16).contiguous()

        grid = compute_split_halo_grid_2d(h_lat, w_lat, 8, 16, 4)
        assert grid is not None
        _, pw, h_slices, w_slices = grid

        rank_outputs: list[torch.Tensor] = []
        for rank in range(8):
            r, c = divmod(rank, pw)
            hs, he = h_slices[r]
            ws, we = w_slices[c]
            rank_outputs.append(full_expected[..., hs * 16 : he * 16, ws * 16 : we * 16].clone())

        seen_sub_shapes: list[tuple[int, ...]] = []
        monkeypatch.setattr(runner, "_parallel_state", lambda: (3, 8, object()))

        def _fake_decode_chunk(z_sub: torch.Tensor) -> torch.Tensor:
            seen_sub_shapes.append(tuple(z_sub.shape))
            return rank_outputs[3]

        def _fake_all_gather(out_list: list[torch.Tensor], local_tensor: torch.Tensor, group=None) -> None:
            for idx, tensor in enumerate(rank_outputs):
                assert out_list[idx].shape == tensor.shape == local_tensor.shape
                out_list[idx].copy_(tensor)

        monkeypatch.setattr(runner, "_decode_single_chunk", _fake_decode_chunk)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda _g: 8)
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)
        monkeypatch.setattr(torch.distributed, "all_gather", _fake_all_gather)

        out = runner.decode(z)
        assert len(seen_sub_shapes) == 1
        assert out.shape == full_expected.shape
        assert torch.allclose(out, full_expected, atol=1e-5)


@pytest.mark.parametrize("t_lat", [1, 2])
@pytest.mark.parametrize("bilinear", [True, False])
def test_tiled_pytorch_fallback_matches_dense_reference(t_lat: int, bilinear: bool):
    torch.manual_seed(123)
    h_lat, w_lat, heads, dim = 10, 12, 2, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=8, tile_lat=8)
    gh, gw = len(gy), len(gx)
    qp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32) * 0.5
    kp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32) * 0.5
    vp = torch.randn(1, heads, n_p, dim, dtype=torch.float32) * 0.5
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32) * 0.5
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32) * 0.5

    out_tiled = _win3d_clamped_gridreg_tiled_fallback(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy,
        gx,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        win_w=8,
        bilinear=bilinear,
    )
    out_ref = win3d_clamped_gridreg_reference(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy,
        gx,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        win_w=8,
        bilinear=bilinear,
    )
    assert torch.allclose(out_tiled, out_ref, atol=1e-6, rtol=1e-5)


def test_win3d_attention_backend_dispatch_and_default_fallback(monkeypatch):
    cpu = torch.device("cpu")
    assert resolve_win3d_attention_backend(cpu) is PYTORCH_FALLBACK_BACKEND
    assert not has_accelerated_win3d_attention_backend(cpu)

    torch.manual_seed(9)
    t_lat, h_lat, w_lat, heads, dim = 2, 10, 12, 2, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=8, tile_lat=8)
    gh, gw = len(gy), len(gx)
    qp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    kp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    vp = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32)
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32)
    expected = win3d_clamped_gridreg_reference(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy,
        gx,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        win_w=8,
        bilinear=True,
    )

    calls: list[str] = []

    def _declining_fwd(*_args):
        calls.append("declined")
        return None

    declining_backend = Win3DAttentionBackend(
        name="mock_declining_hw",
        supports=lambda dev: dev.type == "cpu",
        forward=_declining_fwd,
        forward_into=None,
        is_accelerated=True,
    )
    monkeypatch.setattr(
        winvae_attention,
        "WIN3D_ATTENTION_BACKENDS",
        (declining_backend, PYTORCH_FALLBACK_BACKEND),
    )
    assert resolve_win3d_attention_backend(cpu) is declining_backend
    assert has_accelerated_win3d_attention_backend(cpu)

    out_bnhd = torch.empty((1, n_p, heads, dim), dtype=torch.float32)
    win3d_clamped_gridreg_attn_into(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy,
        gx,
        out_bnhd,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        win_w=8,
        bilinear=True,
    )
    assert calls == ["declined"]
    assert torch.allclose(out_bnhd, expected.transpose(1, 2), atol=1e-6, rtol=1e-5)

    sentinel = torch.full_like(qp_rot, 3.25)
    custom_backend = Win3DAttentionBackend(
        name="mock_custom_hw",
        supports=lambda dev: dev.type == "cpu",
        forward=lambda *_args: sentinel,
        forward_into=None,
        is_accelerated=True,
    )
    monkeypatch.setattr(
        winvae_attention,
        "WIN3D_ATTENTION_BACKENDS",
        (custom_backend, PYTORCH_FALLBACK_BACKEND),
    )
    out_custom = win3d_clamped_gridreg_op(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 8, True)
    assert torch.equal(out_custom, sentinel)
    out_bnhd.zero_()
    win3d_clamped_gridreg_attn_into(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy,
        gx,
        out_bnhd,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        win_w=8,
        bilinear=True,
    )
    assert torch.equal(out_bnhd, sentinel.transpose(1, 2))


def test_deblock_patch_edges_2d_smooth_step_sharp_edge_and_temporal_independence() -> None:
    """Verify 16px coherent deblocking cancels smooth steps, spares sharp edges, and has zero temporal mixing."""
    h, w = 64, 64
    xs = torch.linspace(80.0, 140.0, w, dtype=torch.float32).view(1, 1, 1, 1, w).expand(1, 3, 2, h, w)
    sawtooth = torch.zeros_like(xs)
    for b in range(16, w, 16):
        sawtooth[..., b - 8 : b] -= 3.0
        sawtooth[..., b : b + 8] += 3.0
    corrupted = xs + sawtooth
    fixed = deblock_patch_edges_2d(corrupted, patch_size=16)

    step_before = (corrupted[..., 16] - corrupted[..., 15] - (corrupted[..., 15] - corrupted[..., 14])).abs().mean()
    step_after = (fixed[..., 16] - fixed[..., 15] - (fixed[..., 15] - fixed[..., 14])).abs().mean()
    assert step_before > 5.0
    assert step_after < 0.8

    sharp = torch.full((1, 3, 2, h, w), 30.0, dtype=torch.float32)
    sharp[..., 16:] = 130.0
    sharp_out = deblock_patch_edges_2d(sharp, patch_size=16)
    assert (sharp_out - sharp).abs().max().item() < 0.05

    video = corrupted.clone()
    video[:, :, 1] = sharp[:, :, 1]
    out_mixed = deblock_patch_edges_2d(video, patch_size=16)
    assert torch.equal(out_mixed[:, :, 0], fixed[:, :, 0])
    assert torch.equal(out_mixed[:, :, 1], sharp_out[:, :, 1])

    inv_std = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)
    scale_255 = tuple(255.0 / s for s in inv_std)
    scale_t = torch.tensor(scale_255, dtype=torch.float32).view(1, 3, 1, 1, 1)
    norm_in = (corrupted / scale_t) - 1.5
    norm_out = deblock_patch_edges_2d(norm_in, patch_size=16, channel_scale_255=scale_255)
    assert torch.allclose((norm_out + 1.5) * scale_t, fixed, atol=1e-4, rtol=1e-5)

    small = torch.randn((1, 3, 2, 16, 16), dtype=torch.float32)
    assert torch.equal(deblock_patch_edges_2d(small, patch_size=16), small)
    assert torch.equal(deblock_patch_edges_2d(corrupted, patch_size=16, strength=0.0), corrupted)


class _DummyImageDecoder(nn.Module):
    def __init__(self, *, dim_head: int = 64, num_reg: int = 4) -> None:
        super().__init__()
        heads = 2
        dim = heads * dim_head
        self.patch_size = 16
        self.register_tokens = nn.Parameter(torch.zeros(1, num_reg, dim))
        self.x_embedder = nn.Linear(4, dim)
        self.transformer_blocks = nn.ModuleList([_DummyBlock(heads=heads, dim_head=dim_head)])
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, 3 * 16 * 16)

    def pos_embed(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = ids.shape
        cos = torch.ones(batch_size, seq_len, 1, 32, device=ids.device, dtype=torch.float32)
        sin = torch.zeros(batch_size, seq_len, 1, 32, device=ids.device, dtype=torch.float32)
        return cos, sin


class _DummyImageVAE(nn.Module):
    def __init__(self, *, dim_head: int = 64) -> None:
        super().__init__()
        self.decoder_tiling = True
        self.post_quant_conv = nn.Conv2d(4, 4, 1)
        self.decoder = _DummyImageDecoder(dim_head=dim_head)
        self.register_buffer("latents_mean", torch.zeros(1, 4, 1, 1, 1))
        self.register_buffer("latents_std", torch.ones(1, 4, 1, 1, 1))
        self.register_buffer("pixel_mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.ones(1, 3, 1, 1))
        self.reference_calls = 0

    @property
    def device(self) -> torch.device:
        return self.post_quant_conv.weight.device

    def prepare_decoder_weights(self, dtype: torch.dtype = torch.bfloat16) -> None:
        del dtype

    def decode_latent(
        self,
        latent: torch.Tensor,
        *,
        group=None,
        use_cuda_graph: bool = False,
    ) -> torch.Tensor:
        del group, use_cuda_graph
        self.reference_calls += 1
        return torch.zeros(1, 3, latent.shape[-2] * 16, latent.shape[-1] * 16, dtype=torch.float32)


def test_image_winvae_config_contract_and_rope_identity(monkeypatch) -> None:
    assert resolve_h3_image_winvae_config({}) is None
    assert resolve_h3_image_winvae_config({"image_vae_winvae": False}) is None
    assert resolve_h3_image_winvae_config({"image_vae_winvae": True}) == WinVAEConfig(
        grid_stride=8, halo_lat=4, deblock_16px=True
    )
    assert resolve_h3_image_winvae_config(
        {
            "image_vae_winvae": True,
            "image_vae_winvae_grid_stride": 12,
            "image_vae_winvae_halo_lat": 6,
            "image_vae_winvae_deblock_16px": False,
        }
    ) == WinVAEConfig(grid_stride=12, halo_lat=6, deblock_16px=False)

    with pytest.raises(ValueError, match="must be a boolean"):
        resolve_h3_image_winvae_config({"image_vae_winvae": "1"})
    with pytest.raises(ValueError, match="must be an int"):
        resolve_h3_image_winvae_config({"image_vae_winvae": True, "image_vae_winvae_grid_stride": True})

    valid = _DummyImageVAE()
    assert _validate_vit2d_decoder_contract(valid)
    assert not _validate_vit2d_decoder_contract(_DummyImageVAE(dim_head=32))
    assert install_h3_image_winvae(valid, device=torch.device("cpu")) is False
    assert not getattr(valid, "_omni_h3_image_winvae_installed", False)

    recorded_ids: list[torch.Tensor] = []
    orig_pos = valid.decoder.pos_embed

    def _rec_pos(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        recorded_ids.append(ids.detach().clone())
        return orig_pos(ids)

    monkeypatch.setattr(valid.decoder, "pos_embed", _rec_pos)
    runner = _WinVAEImageRunner(valid, valid.decode_latent, WinVAEConfig(grid_stride=8, window_size=16))
    geom = runner._get_geometry(h_lat=128, w_lat=128, device=torch.device("cpu"))
    ids_full, ids_anchor, ids_tile = recorded_ids
    ys, xs, _, _ = build_grid_anchors(128, 128, grid_stride=8, tile_lat=16)
    cy_full = ids_full.reshape(128, 128, 2)[:, 0, 0]
    cx_full = ids_full.reshape(128, 128, 2)[0, :, 1]
    anchor = ids_anchor.reshape(geom["gh"], geom["gw"], 2)
    cy_tile = ids_tile.reshape(16, 16, 2)[:, 0, 0]
    cx_tile = ids_tile.reshape(16, 16, 2)[0, :, 1]
    for i, y0 in enumerate(ys):
        assert torch.allclose(cy_full[y0 : y0 + 16] - anchor[i, 0, 0], cy_tile, atol=1e-6)
    for j, x0 in enumerate(xs):
        assert torch.allclose(cx_full[x0 : x0 + 16] - anchor[0, j, 1], cx_tile, atol=1e-6)

    out = runner.decode_latent(torch.randn(1, 4, 1, 16, 16))
    assert valid.reference_calls == 1
    assert out.shape == (1, 3, 256, 256)


def test_cache_eviction_asymmetric_rope_offload_and_image_split_halo_group(monkeypatch) -> None:
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.winvae.decoder.has_accelerated_win3d_attention_backend",
        lambda *_a, **_kw: True,
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.winvae.image_decoder.has_accelerated_win3d_attention_backend",
        lambda *_a, **_kw: True,
    )

    vae_default = _DummyKLVAE()
    assert install_h3_winvae(vae_default, device=torch.device("cpu")) is True
    runner = getattr(vae_default, "_omni_winvae_runner")

    recorded: list[torch.Tensor] = []
    orig_pos = vae_default.decoder.pos_embed

    def _rec_pos(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        recorded.append(ids.detach().clone())
        return orig_pos(ids)

    monkeypatch.setattr(vae_default.decoder, "pos_embed", _rec_pos)
    geom = runner._get_geometry(1, 12, 32, torch.device("cpu"))
    ids_full, ids_anchor, ids_tile = recorded
    cy_full = ids_full.reshape(1, 12, 32, 3)[0, :, 0, 1]
    cx_full = ids_full.reshape(1, 12, 32, 3)[0, 0, :, 2]
    anchor = ids_anchor.reshape(geom["gh"], geom["gw"], 3)
    cy_tile = ids_tile.reshape(1, 12, 16, 3)[0, :, 0, 1]
    cx_tile = ids_tile.reshape(1, 12, 16, 3)[0, 0, :, 2]
    assert torch.allclose(cy_full - anchor[0, 0, 1], cy_tile, atol=1e-6)
    _, xs, _, _ = build_grid_anchors(12, 32, grid_stride=12, tile_lat=16)
    for j, x0 in enumerate(xs):
        assert torch.allclose(cx_full[x0 : x0 + 16] - anchor[0, j, 2], cx_tile, atol=1e-6)

    for step in range(6):
        runner._get_geometry(1, 16 + 2 * step, 24, torch.device("cpu"))
    assert len(runner._geom_cache) <= 4

    class _FakeRemote:
        def __init__(self, model: nn.Module) -> None:
            self.model = model

        def to(self, _dev: object) -> None:
            return None

    wrapper = object.__new__(MiniMaxH3VideoVAE)
    nn.Module.__init__(wrapper)
    wrapper.remote = _FakeRemote(vae_default)
    wrapper._encoder_stager = None
    wrapper._decoder_stager = None
    wrapper._stager = None
    wrapper._omni_component_cache = None
    monkeypatch.setattr(wrapper, "_release_component_cache", lambda: None)
    wrapper._offload_part_to_cpu("decoder")
    assert len(runner._geom_cache) == 0

    img_vae = _DummyImageVAE().eval()
    img_runner = _WinVAEImageRunner(img_vae, img_vae.decode_latent, WinVAEConfig(grid_stride=8, window_size=16))
    for step in range(6):
        img_runner._get_geometry(16 + 2 * step, 24, torch.device("cpu"))
    assert len(img_runner._geom_cache) <= 4
    img_runner.clear_cache()
    assert len(img_runner._geom_cache) == 0

    fake_group = object()
    broadcast_calls: list[int] = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda _g: 2)
    monkeypatch.setattr(dist, "get_rank", lambda _g: 0)
    monkeypatch.setattr(dist, "get_global_rank", lambda _g, src: src)
    monkeypatch.setattr(dist, "broadcast", lambda tensor, src, group: broadcast_calls.append(src))
    monkeypatch.setattr(dist, "all_reduce", lambda *_a, **_kw: None)

    def _fake_decode_frame(raw_2d: torch.Tensor) -> torch.Tensor:
        _, _, h, w = raw_2d.shape
        return torch.full((1, 3, h * 16, w * 16), 0.25, dtype=raw_2d.dtype, device=raw_2d.device)

    monkeypatch.setattr(img_runner, "_decode_single_frame", _fake_decode_frame)

    def _fake_all_gather(gathered: list[torch.Tensor], local: torch.Tensor, group: object) -> None:
        for idx in range(len(gathered)):
            gathered[idx].copy_(local)

    monkeypatch.setattr(dist, "all_gather", _fake_all_gather)
    out_mg = img_runner.decode_latent(torch.randn(1, 4, 1, 24, 48), group=fake_group)
    assert broadcast_calls == [0]
    assert out_mg.shape == (1, 3, 384, 768)
    assert out_mg.min().item() >= 0.0 and out_mg.max().item() <= 1.0


def test_triton_gpu_sm80_gate_and_video_vae_init_winvae_wiring(monkeypatch, caplog) -> None:
    @dataclass(frozen=True)
    class _FakeCap:
        val: int

        def to_int(self) -> int:
            return self.val

    monkeypatch.setattr(winvae_attention, "HAS_TRITON", True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(winvae_attention.current_omni_platform, "is_available", lambda: True)
    monkeypatch.setattr(winvae_attention.current_omni_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(winvae_attention.current_omni_platform, "get_device_capability", lambda _i: _FakeCap(75))
    assert winvae_attention._supports_triton_gpu(torch.device("cuda:0")) is False
    monkeypatch.setattr(winvae_attention.current_omni_platform, "get_device_capability", lambda _i: _FakeCap(80))
    assert winvae_attention._supports_triton_gpu(torch.device("cuda:0")) is True
    monkeypatch.setattr(winvae_attention.current_omni_platform, "get_device_capability", lambda _i: _FakeCap(90))
    assert winvae_attention._supports_triton_gpu(torch.device("cuda:0")) is True

    import vllm_omni.diffusion.models.minimax_h3.vae as vae_mod

    class _StubRemote(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _DummyKLVAE()
            setattr(self.model, "encoder", nn.Identity())
            setattr(self.model, "quant_conv", nn.Identity())

        def eval(self) -> _StubRemote:
            return self

    monkeypatch.setattr(vae_mod, "_load_component_config", lambda _p: {"_class_name": "Stub", "vae_ratio": 16})
    monkeypatch.setattr(vae_mod, "_check_trust_remote_code", lambda *_a, **_kw: None)
    monkeypatch.setattr(vae_mod, "_load_remote_component", lambda *_a, **_kw: _StubRemote())
    monkeypatch.setattr(vae_mod, "install_h3_vae_optimizations", lambda *_a, **_kw: None)
    monkeypatch.setattr(vae_mod, "install_temporal_stream_patches", lambda *_a, **_kw: None)
    monkeypatch.setattr(vae_mod, "resolve_h3_vae_mxfp8", lambda *_a, **_kw: None)
    monkeypatch.setattr(vae_mod, "get_current_diffusion_config_or_none", lambda: None)

    installed_cfgs: list[WinVAEConfig] = []

    def _record_install_winvae(_m: Any, *, device: Any, config: WinVAEConfig) -> bool:
        installed_cfgs.append(config)
        return True

    monkeypatch.setattr(vae_mod, "install_h3_winvae", _record_install_winvae)

    explicit_cfg = WinVAEConfig(grid_stride=8, halo_lat=6, deblock_16px=False)
    MiniMaxH3VideoVAE(
        "/nonexistent",
        device=torch.device("cpu"),
        load_device=torch.device("cpu"),
        decode_only=True,
        trust_remote_code=True,
        winvae_config=explicit_cfg,
    )
    assert installed_cfgs == [explicit_cfg]

    installed_cfgs.clear()
    monkeypatch.setattr(
        vae_mod,
        "get_current_diffusion_config_or_none",
        lambda: _FakeDiffusionConfig(additional_config={"video_vae_winvae": True}),
    )
    MiniMaxH3VideoVAE(
        "/nonexistent",
        device=torch.device("cpu"),
        load_device=torch.device("cpu"),
        decode_only=True,
        trust_remote_code=True,
        winvae_config=None,
    )
    assert installed_cfgs == []

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae_nvfp4.resolve_video_decoder_checkpoint",
        lambda src, _dev: src,
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae_nvfp4.install_nvfp4_video_decoder",
        lambda *_a, **_kw: None,
    )
    with caplog.at_level("WARNING"):
        MiniMaxH3VideoVAE(
            "/nonexistent",
            device=torch.device("cpu"),
            load_device=torch.device("cpu"),
            decode_only=True,
            trust_remote_code=True,
            decoder_source="/fake/nvfp4.safetensors",
            winvae_config=explicit_cfg,
        )
    assert installed_cfgs == []
    assert "Skipping MiniMax-H3 WinVAE decoder" in caplog.text


def test_sm90_triton_backend_cpu_rejection_tile_selection_and_mocked_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from vllm_omni.diffusion.models.minimax_h3.winvae import attention_sm90 as sm90_mod
    from vllm_omni.diffusion.models.minimax_h3.winvae.attention import (
        resolve_win3d_attention_backend,
        win3d_clamped_gridreg_attn,
    )
    from vllm_omni.diffusion.models.minimax_h3.winvae.decoder import resolve_winvae_config

    @dataclass(frozen=True)
    class _FakeCap:
        val: int

        def to_int(self) -> int:
            return self.val

    assert not sm90_mod.supports_cuda_sm90_triton(torch.device("cpu"))
    assert sm90_mod._select_sm90_triton_tile(7) == (7, 3, 3)
    assert sm90_mod._select_sm90_triton_tile(6) == (6, 5, 2)
    assert sm90_mod._select_sm90_triton_tile(5) == (5, 4, 3)
    assert sm90_mod._select_sm90_triton_tile(4) == (4, 4, 4)
    assert sm90_mod._select_sm90_triton_tile(3) == (3, 5, 4)
    assert sm90_mod._select_sm90_triton_tile(2) == (2, 6, 5)
    assert sm90_mod._select_sm90_triton_tile(8) == (8, 2, 4)

    z = torch.randn(1, 2, 16, 64)
    kr = torch.randn(1, 2, 1, 1, 5, 64)
    c = torch.tensor([7.5])
    assert sm90_mod.win3d_sm90_triton_forward(z, z, z, kr, kr, c, c, 2, 4, 2, 16, True) is None
    sm90_mod.clear_sm90_triton_cache()

    monkeypatch.setattr(sm90_mod, "HAS_TRITON", True)
    monkeypatch.setattr(winvae_attention, "HAS_TRITON", True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(sm90_mod.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(sm90_mod.current_omni_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(sm90_mod.current_omni_platform, "is_available", lambda: True)
    monkeypatch.setattr(sm90_mod.current_omni_platform, "get_device_capability", lambda _i: _FakeCap(90))
    cuda0 = torch.device("cuda:0")
    assert resolve_win3d_attention_backend(cuda0).name == "cuda_sm90_triton"
    assert resolve_win3d_attention_backend(cuda0, single_frame=True).name == "triton_generic"

    img_vae = _DummyImageVAE().eval()
    with caplog.at_level("INFO"):
        assert install_h3_image_winvae(img_vae, device=cuda0) is True
    assert "attn_backend=triton_generic" in caplog.text
    assert "attn_backend=cuda_sm90_triton" not in caplog.text

    sm90_calls = 0
    generic_calls = 0

    def _fail_sm90(*_args):
        nonlocal sm90_calls
        sm90_calls += 1
        return None

    def _mock_generic(qp_rot, *_args):
        nonlocal generic_calls
        generic_calls += 1
        return torch.zeros_like(qp_rot)

    monkeypatch.setattr(
        winvae_attention,
        "WIN3D_ATTENTION_BACKENDS",
        (
            Win3DAttentionBackend(
                name="cuda_sm90_triton",
                supports=lambda _d: True,
                forward=_fail_sm90,
                forward_into=None,
                is_accelerated=True,
                supports_single_frame=False,
            ),
            Win3DAttentionBackend(
                name="triton_generic",
                supports=lambda _d: True,
                forward=_mock_generic,
                forward_into=None,
                is_accelerated=True,
                supports_single_frame=True,
            ),
            PYTORCH_FALLBACK_BACKEND,
        ),
    )
    out_single = win3d_clamped_gridreg_attn(
        z,
        z,
        z,
        kr,
        kr,
        c,
        c,
        t_lat=1,
        h_lat=4,
        w_lat=4,
        win_w=4,
        bilinear=True,
    )
    assert out_single.shape == z.shape
    assert sm90_calls == 0
    assert generic_calls == 1
    monkeypatch.undo()

    monkeypatch.setattr(sm90_mod, "HAS_TRITON", True)
    monkeypatch.setattr(winvae_attention, "HAS_TRITON", True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(sm90_mod.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(sm90_mod.current_omni_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(sm90_mod.current_omni_platform, "is_available", lambda: True)
    for cap_val in (89, 100):
        monkeypatch.setattr(sm90_mod.current_omni_platform, "get_device_capability", lambda _i, v=cap_val: _FakeCap(v))
        assert not sm90_mod.supports_cuda_sm90_triton(cuda0)
        assert resolve_win3d_attention_backend(cuda0).name == "pytorch_fallback"
        assert resolve_win3d_attention_backend(cuda0, single_frame=True).name == "pytorch_fallback"
        assert resolve_win3d_attention_backend(cuda0, allow_experimental_devices=True).name == "triton_generic"
        assert install_h3_winvae(_DummyKLVAE().eval(), device=cuda0) is False
        assert install_h3_image_winvae(_DummyImageVAE().eval(), device=cuda0) is False
        assert (
            install_h3_winvae(
                _DummyKLVAE().eval(),
                device=cuda0,
                config=WinVAEConfig(experimental_devices=True),
            )
            is True
        )
        assert (
            install_h3_image_winvae(
                _DummyImageVAE().eval(),
                device=cuda0,
                config=WinVAEConfig(grid_stride=8, experimental_devices=True),
            )
            is True
        )

    monkeypatch.setattr(torch.version, "hip", "6.2")
    assert resolve_win3d_attention_backend(cuda0).name == "pytorch_fallback"
    assert resolve_win3d_attention_backend(cuda0, allow_experimental_devices=True).name == "triton_generic"

    exp_cfg = resolve_winvae_config(
        {"video_vae_winvae": True, "video_vae_winvae_experimental_devices": True},
        key_prefix="video_vae_winvae",
        default_grid_stride=12,
    )
    assert exp_cfg is not None and exp_cfg.experimental_devices is True
    with pytest.raises(ValueError, match="video_vae_winvae_experimental_devices"):
        resolve_winvae_config(
            {"video_vae_winvae": True, "video_vae_winvae_experimental_devices": "yes"},
            key_prefix="video_vae_winvae",
            default_grid_stride=12,
        )


def _two_rank_split_halo_failure_worker(
    rank: int,
    port: int,
    mode: str,
    fail_kind: str,
    result_queue: Any,
) -> None:
    import os
    import time

    from vllm_omni.diffusion.models.minimax_h3.winvae import decoder as decoder_mod
    from vllm_omni.diffusion.models.minimax_h3.winvae import image_decoder as image_decoder_mod

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)

    orig_all_gather = dist.all_gather
    orig_vid_accel = decoder_mod.has_accelerated_win3d_attention_backend
    orig_img_accel = image_decoder_mod.has_accelerated_win3d_attention_backend
    gather_calls = 0

    def _spy_all_gather(*args: Any, **kwargs: Any) -> Any:
        nonlocal gather_calls
        gather_calls += 1
        return orig_all_gather(*args, **kwargs)

    dist.all_gather = _spy_all_gather  # type: ignore[assignment]
    decoder_mod.has_accelerated_win3d_attention_backend = lambda *_a, **_kw: True  # type: ignore[assignment]
    image_decoder_mod.has_accelerated_win3d_attention_backend = lambda *_a, **_kw: True  # type: ignore[assignment]

    exc_type = ""
    exc_msg = ""
    try:
        if mode == "image":
            img_vae = _DummyImageVAE().eval()
            img_vae.tile_error_group = dist.group.WORLD
            runner = _WinVAEImageRunner(
                img_vae,
                img_vae.decode_latent,
                WinVAEConfig(grid_stride=8, window_size=16),
            )

            def _fake_decode_frame(raw_2d: torch.Tensor) -> torch.Tensor:
                if rank == 1:
                    if fail_kind == "oom":
                        raise torch.OutOfMemoryError("rank1 image oom")
                    raise RuntimeError("rank1 image decode boom")
                time.sleep(0.02)
                _, _, h, w = raw_2d.shape
                return torch.full((1, 3, h * 16, w * 16), 0.25, dtype=raw_2d.dtype, device=raw_2d.device)

            runner._decode_single_frame = _fake_decode_frame  # type: ignore[method-assign]
            runner.decode_latent(torch.randn(1, 4, 1, 24, 48), group=dist.group.WORLD)
        else:
            klvae = _DummyKLVAE().eval()
            klvae.parallel_tiling = True
            runner_v = _WinVAERunner(
                klvae,
                klvae.tiled_decode,
                WinVAEConfig(grid_stride=12, window_size=16),
            )
            runner_v._parallel_state = lambda: (rank, 2, dist.group.WORLD)  # type: ignore[method-assign]

            def _fake_decode_chunk(z_slice: torch.Tensor) -> torch.Tensor:
                if rank == 1:
                    if fail_kind == "oom":
                        raise torch.OutOfMemoryError("rank1 video oom")
                    raise RuntimeError("rank1 video decode boom")
                time.sleep(0.02)
                _, _, t, h, w = z_slice.shape
                return torch.full((1, 3, t * 4, h * 16, w * 16), 0.25, dtype=z_slice.dtype, device=z_slice.device)

            runner_v._decode_single_chunk = _fake_decode_chunk  # type: ignore[method-assign]
            runner_v.decode(torch.randn(1, 4, 2, 24, 48))
    except BaseException as exc:
        exc_type = type(exc).__name__
        exc_msg = str(exc)
    finally:
        dist.all_gather = orig_all_gather  # type: ignore[assignment]
        decoder_mod.has_accelerated_win3d_attention_backend = orig_vid_accel  # type: ignore[assignment]
        image_decoder_mod.has_accelerated_win3d_attention_backend = orig_img_accel  # type: ignore[assignment]
        dist.destroy_process_group()

    result_queue.put((rank, exc_type, exc_msg, gather_calls))


@pytest.mark.parametrize("mode", ["image", "video"])
@pytest.mark.parametrize("fail_kind", ["runtime", "oom"])
def test_split_halo_two_rank_failure_sync_avoids_gather_hang(mode: str, fail_kind: str) -> None:
    import multiprocessing as mp
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_two_rank_split_halo_failure_worker,
            args=(rank, port, mode, fail_kind, result_queue),
        )
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert not proc.is_alive(), f"{mode}/{fail_kind} worker timed out waiting on collective"
        assert proc.exitcode == 0

    results = dict((r[0], r[1:]) for r in [result_queue.get(timeout=5) for _ in range(2)])
    expected_exc = "OutOfMemoryError" if fail_kind == "oom" else "RuntimeError"
    for rank in (0, 1):
        exc_type, exc_msg, gather_calls = results[rank]
        assert exc_type == expected_exc
        assert gather_calls == 0
        if rank == 1:
            assert "rank1" in exc_msg
        else:
            assert "another rank" in exc_msg


def test_win3d_clamped_gridreg_op_routes_large_np_to_tiled_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(7)
    t_lat, h_lat, w_lat, heads, dim = 1, 48, 48, 1, 16
    n_p = t_lat * h_lat * w_lat
    assert n_p > winvae_attention._DENSE_REFERENCE_MAX_TOKENS
    q = torch.randn(1, heads, n_p, dim)
    k = torch.randn(1, heads, n_p, dim)
    v = torch.randn(1, heads, n_p, dim)
    kr = torch.randn(1, heads, 4, 4, 5, dim)
    vr = torch.randn(1, heads, 4, 4, 5, dim)
    gy = torch.linspace(4.0, 44.0, 4)
    gx = torch.linspace(4.0, 44.0, 4)

    tiled_calls = 0
    orig_tiled = winvae_attention._win3d_clamped_gridreg_tiled_fallback

    def _spy_tiled(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal tiled_calls
        tiled_calls += 1
        return orig_tiled(*args, **kwargs)

    def _forbid_dense(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise AssertionError("router must not call O(n_p^2) dense reference when n_p > _DENSE_REFERENCE_MAX_TOKENS")

    monkeypatch.setattr(winvae_attention, "_win3d_clamped_gridreg_tiled_fallback", _spy_tiled)
    monkeypatch.setattr(winvae_attention, "win3d_clamped_gridreg_reference", _forbid_dense)

    out = win3d_clamped_gridreg_op(q, k, v, kr, vr, gy, gx, t_lat, h_lat, w_lat, 16, True)
    assert tiled_calls == 1
    assert out.shape == q.shape
    monkeypatch.undo()

    ref = win3d_clamped_gridreg_reference(
        q, k, v, kr, vr, gy, gx, t_lat=t_lat, h_lat=h_lat, w_lat=w_lat, win_w=16, bilinear=True
    )
    assert torch.allclose(out, ref, atol=1e-5)
