# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract tests and Ascend NPU parity tests for MiniMax-H3-Image ViT VAE ops."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import image_vae
from vllm_omni.diffusion.models.minimax_h3.ops.vae import image_vit_npu


def _has_npu_triton() -> bool:
    npu = getattr(torch, "npu", None)
    if npu is None or not getattr(npu, "is_available", lambda: False)():
        return False
    try:
        from vllm.triton_utils import HAS_TRITON

        return bool(HAS_TRITON)
    except Exception:
        return False


def _make_test_vae_config(*, heads: int = 2, dim_head: int = 64, rope_dim_ratio: float = 0.5, num_layers: int = 2):
    return {
        "_class_name": "MiniMaxH3ImageVAE",
        "latent_channels": 24,
        "latents_mean": [0.1] * 24,
        "latents_std": [2.0] * 24,
        "vae_tile_size": 256,
        "vae_tile_overlap_min": 64,
        "vit_decoder_2d": True,
        "vit_decoder_kwargs": {
            "dim_head": dim_head,
            "heads": heads,
            "num_layers": num_layers,
            "rope_dim_ratio": rope_dim_ratio,
            "rope_theta": 100.0,
            "eps": 1e-5,
            "norm_type": "rms_norm",
            "qk_norm_type": "rms_norm",
        },
    }


def _reference_loop_assemble_tiles(rows, y_overlap, x_overlap):
    ny, nx = len(rows), len(rows[0])
    first = rows[0][0]
    th, tw = first.shape[-2:]
    orig = torch.stack([tile for row in rows for tile in row]).view(ny, nx, *first.shape)
    grid = orig.clone()
    for i, raw_oy in enumerate(y_overlap, start=1):
        oy = min(th, raw_oy)
        if oy > 0:
            pos = torch.arange(oy, device=first.device, dtype=first.dtype).view(-1, 1)
            grid[i, :, ..., :oy, :] = orig[i - 1, :, ..., th - oy :, :] * (1 - pos / oy) + orig[i, :, ..., :oy, :] * (
                pos / oy
            )
    for j, raw_ox in enumerate(x_overlap, start=1):
        ox = min(tw, raw_ox)
        if ox > 0:
            pos = torch.arange(ox, device=first.device, dtype=first.dtype)
            grid[:, j, ..., :, :ox] = orig[:, j - 1, ..., :, tw - ox :] * (1 - pos / ox) + grid[:, j, ..., :, :ox] * (
                pos / ox
            )
    cols = torch.cat([grid[i, :, ..., : th - (y_overlap[i] if i < ny - 1 else 0), :] for i in range(ny)], dim=-2)
    return torch.cat([cols[j, ..., :, : tw - (x_overlap[j] if j < nx - 1 else 0)] for j in range(nx)], dim=-1)


@pytest.mark.core_model
@pytest.mark.cpu
def test_wrappers_return_none_on_cpu_and_unsupported_inputs():
    x = torch.randn(2, 8, 1024, dtype=torch.bfloat16)
    w = torch.ones(1024, dtype=torch.float32)
    sc = torch.ones(1024, dtype=torch.bfloat16)
    qkv = torch.randn(2, 8, 16 * 192, dtype=torch.bfloat16)
    cos = torch.ones(8, 32, dtype=torch.bfloat16)
    sin = torch.zeros(8, 32, dtype=torch.bfloat16)

    assert image_vit_npu.triton_vae_fp32_rms_norm(x, w, 1e-5) is None
    assert image_vit_npu.triton_vae_fp32_rms_norm(x.float(), w, 1e-5) is None
    assert image_vit_npu.triton_vae_fp32_rms_norm(torch.randn(2, 8, 999, dtype=torch.bfloat16), None, 1e-5) is None
    assert image_vit_npu.triton_vae_qkv_rmsnorm_2drope_bnsd(qkv, cos, sin, 16, 1e-5) is None
    assert image_vit_npu.triton_vae_res_scale_rmsnorm(x, x, sc, w, 1e-5) is None
    assert image_vit_npu.triton_vae_swiglu(torch.randn(2, 8, 2048, dtype=torch.bfloat16)) is None
    assert image_vit_npu.triton_vae_swiglu(torch.randn(2, 8, 2048, dtype=torch.float32)) is None
    assert image_vit_npu.triton_vae_swiglu(torch.randn(2, 8, 1024, dtype=torch.bfloat16)) is None


@pytest.mark.core_model
@pytest.mark.cpu
def test_installer_rejects_incompatible_decoder_structures():
    vae_rope = image_vae.MiniMaxH3ImageVAE(_make_test_vae_config(rope_dim_ratio=0.25))
    orig_rope = vae_rope.decoder.forward
    assert not image_vit_npu.install_h3_image_vae_npu_ops(vae_rope)
    assert vae_rope.decoder.forward == orig_rope

    vae_hd = image_vae.MiniMaxH3ImageVAE(_make_test_vae_config(dim_head=32, rope_dim_ratio=1.0))
    orig_hd = vae_hd.decoder.forward
    assert not image_vit_npu.install_h3_image_vae_npu_ops(vae_hd)
    assert vae_hd.decoder.forward == orig_hd

    vae_aff = image_vae.MiniMaxH3ImageVAE(_make_test_vae_config())
    vae_aff.decoder.transformer_blocks[0].attn.norm_q.weight = torch.nn.Parameter(torch.ones(64))
    assert not image_vit_npu.install_h3_image_vae_npu_ops(vae_aff)

    vae_eps = image_vae.MiniMaxH3ImageVAE(_make_test_vae_config())
    vae_eps.decoder.transformer_blocks[0].attn.norm_k.eps = 1e-6
    assert not image_vit_npu.install_h3_image_vae_npu_ops(vae_eps)

    vae_empty = image_vae.MiniMaxH3ImageVAE(_make_test_vae_config())
    vae_empty.decoder.transformer_blocks = torch.nn.ModuleList()
    assert not image_vit_npu.install_h3_image_vae_npu_ops(vae_empty)

    assert not image_vit_npu.install_h3_image_vae_npu_ops(SimpleNamespace())


@pytest.mark.core_model
@pytest.mark.cpu
def test_installer_idempotent_and_cpu_fallback_exact():
    torch.manual_seed(7)
    vae = image_vae.MiniMaxH3ImageVAE(_make_test_vae_config(heads=2, dim_head=64, rope_dim_ratio=0.5, num_layers=2))
    vae.eval()
    x = torch.randn(1, 24, 4, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        expected = vae.decoder(x)

    assert image_vit_npu.install_h3_image_vae_npu_ops(vae)
    installed_fwd = vae.decoder.forward
    assert image_vit_npu.install_h3_image_vae_npu_ops(vae)
    assert vae.decoder.forward == installed_fwd

    with torch.no_grad():
        actual_eval = vae.decoder(x)
    assert torch.equal(actual_eval, expected)

    vae.decoder.train()
    with torch.enable_grad():
        actual_train = vae.decoder(x.clone().requires_grad_(True))
    assert actual_train.shape == expected.shape
    assert actual_train.requires_grad


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("tile_shape", "ny", "nx", "oy", "ox"),
    [
        ((1, 3, 1, 32, 32), 3, 4, 8, 8),
        ((1, 3, 1, 32, 24), 4, 3, 8, 6),
        ((1, 3, 32, 32), 3, 3, 8, 8),
    ],
)
def test_uniform_overlap_assemble_tiles_matches_reference(dtype, tile_shape, ny, nx, oy, ox):
    gen = torch.Generator().manual_seed(29)
    rows = [[torch.randn(tile_shape, generator=gen, dtype=dtype) for _ in range(nx)] for _ in range(ny)]
    y_ov = [oy] * (ny - 1)
    x_ov = [ox] * (nx - 1)
    expected = _reference_loop_assemble_tiles(rows, y_ov, x_ov)
    assert torch.equal(image_vae._assemble_tiles(rows, y_ov, x_ov), expected)
    assert torch.equal(image_vae._assemble_tiles(rows, y_ov, x_ov, vectorize=True), expected)


@pytest.mark.npu
@pytest.mark.skipif(not _has_npu_triton(), reason="requires Ascend NPU and Triton")
@pytest.mark.parametrize(
    ("shape", "has_weight"),
    [
        ((32, 261, 1024), True),
        ((1, 17, 1024), True),
        ((32, 261, 64), False),
    ],
)
def test_triton_vae_fp32_rms_norm_matches_reference_npu(shape, has_weight):
    device = torch.device("npu:0")
    torch.manual_seed(11)
    x = torch.randn(shape, device=device, dtype=torch.bfloat16)
    d = shape[-1]
    eps = 1e-5
    w = torch.randn(d, device=device, dtype=torch.float32) if has_weight else None
    norm = torch.nn.RMSNorm(d, eps=eps, elementwise_affine=has_weight, device=device, dtype=torch.float32)
    if has_weight:
        with torch.no_grad():
            norm.weight.copy_(w)
    with torch.inference_mode():
        expected = image_vae._fp32_norm(norm, x)
        actual = image_vit_npu.triton_vae_fp32_rms_norm(x, w, eps)
    assert actual is not None
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.npu
@pytest.mark.skipif(not _has_npu_triton(), reason="requires Ascend NPU and Triton")
@pytest.mark.parametrize(
    ("batch", "seq", "heads"),
    [
        (32, 261, 16),
        (1, 17, 16),
        (3, 33, 16),
    ],
)
def test_triton_vae_qkv_rmsnorm_2drope_bnsd_matches_reference_npu(batch, seq, heads):
    device = torch.device("npu:0")
    torch.manual_seed(19)
    eps = 1e-5
    qkv = torch.randn(batch, seq, heads * 192, device=device, dtype=torch.bfloat16)
    angles = torch.randn(1, seq, 1, 16, device=device, dtype=torch.float32).repeat(1, 1, 1, 2)
    cos = angles.cos().to(torch.bfloat16)
    sin = angles.sin().to(torch.bfloat16)
    cos_2d = cos.reshape(-1, 32).contiguous()
    sin_2d = sin.reshape(-1, 32).contiguous()
    norm_q = torch.nn.RMSNorm(64, eps=eps, elementwise_affine=False, device=device)
    norm_k = torch.nn.RMSNorm(64, eps=eps, elementwise_affine=False, device=device)

    with torch.inference_mode():
        q_ref, k_ref, v_ref = torch.chunk(qkv.view(batch, seq, heads, 192), 3, dim=-1)
        q_ref = image_vae._apply_rope(image_vae._fp32_norm(norm_q, q_ref), cos, sin).transpose(1, 2)
        k_ref = image_vae._apply_rope(image_vae._fp32_norm(norm_k, k_ref), cos, sin).transpose(1, 2)
        v_ref = v_ref.transpose(1, 2)
        actual = image_vit_npu.triton_vae_qkv_rmsnorm_2drope_bnsd(qkv, cos_2d, sin_2d, heads, eps)

    assert actual is not None
    q_act, k_act, v_act = actual
    assert q_act.is_contiguous() and k_act.is_contiguous() and v_act.is_contiguous()
    assert torch.equal(q_act, q_ref)
    assert torch.equal(k_act, k_ref)
    assert torch.equal(v_act, v_ref)


@pytest.mark.npu
@pytest.mark.skipif(not _has_npu_triton(), reason="requires Ascend NPU and Triton")
@pytest.mark.parametrize(("batch", "seq", "dim"), [(32, 261, 1024), (1, 17, 1024)])
def test_triton_vae_res_scale_rmsnorm_matches_reference_npu(batch, seq, dim):
    device = torch.device("npu:0")
    torch.manual_seed(23)
    eps = 1e-5
    x = torch.randn(batch, seq, dim, device=device, dtype=torch.bfloat16)
    branch = torch.randn(batch, seq, dim, device=device, dtype=torch.bfloat16)
    scale = torch.randn(dim, device=device, dtype=torch.bfloat16)
    w_f32 = torch.randn(dim, device=device, dtype=torch.float32)
    norm = torch.nn.RMSNorm(dim, eps=eps, elementwise_affine=True, device=device, dtype=torch.float32)
    with torch.no_grad():
        norm.weight.copy_(w_f32)
    with torch.inference_mode():
        x_ref = x + branch * scale
        n_ref = image_vae._fp32_norm(norm, x_ref)
        actual = image_vit_npu.triton_vae_res_scale_rmsnorm(x, branch, scale, w_f32, eps)
    assert actual is not None
    x_act, n_act = actual
    assert torch.equal(x_act, x_ref)
    assert torch.equal(n_act, n_ref)


@pytest.mark.npu
@pytest.mark.skipif(not _has_npu_triton(), reason="requires Ascend NPU and Triton")
@pytest.mark.parametrize(("batch", "seq", "last_dim"), [(32, 261, 8192), (1, 17, 8192)])
def test_triton_vae_swiglu_matches_reference_npu(batch, seq, last_dim):
    import torch.nn.functional as F

    device = torch.device("npu:0")
    torch.manual_seed(37)
    gate_up = torch.randn(batch, seq, last_dim, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        g, u = gate_up.chunk(2, dim=-1)
        expected = F.silu(g).mul_(u)
        actual = image_vit_npu.triton_vae_swiglu(gate_up)
    assert actual is not None
    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.npu
@pytest.mark.skipif(not _has_npu_triton(), reason="requires Ascend NPU and Triton")
def test_installed_image_vit_decoder_matches_reference_and_npugraph_npu():
    from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

    device = torch.device("npu:0")
    torch.manual_seed(31)
    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)

    vae = image_vae.MiniMaxH3ImageVAE(_make_test_vae_config(heads=16, dim_head=64, rope_dim_ratio=0.5, num_layers=2))
    vae.eval().to(device)
    vae.prepare_decoder_weights(torch.bfloat16)
    with torch.no_grad():
        for blk in vae.decoder.transformer_blocks:
            blk.scale1.fill_(0.25)
            blk.scale2.fill_(0.25)

    x = torch.randn(2, 24, 16, 16, device=device, dtype=torch.bfloat16)
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
        ref = vae.decoder(x).clone()

    assert image_vit_npu.install_h3_image_vae_npu_ops(vae)
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
        fused_eager = vae.decoder(x).clone()
    torch.testing.assert_close(fused_eager, ref, rtol=0, atol=0)

    if NPUExactGraphRunner.is_supported():
        runner = NPUExactGraphRunner(max_graphs=4, component_name="test_h3_vit_vae")
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
            _ = runner.run("decode", (x,), (), lambda inp: (vae.decoder(inp),))[0]
            fused_graph = runner.run("decode", (x,), (), lambda inp: (vae.decoder(inp),))[0]
        torch.testing.assert_close(fused_graph, fused_eager, rtol=0, atol=0)
        torch.testing.assert_close(fused_graph, ref, rtol=0, atol=0)

    with torch.no_grad():
        vae.decoder.transformer_blocks[0].norm1.weight.mul_(2.0)
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
        after_mut = vae.decoder(x).clone()
    assert not torch.equal(after_mut, fused_eager)


@pytest.mark.npu
@pytest.mark.skipif(not _has_npu_triton(), reason="requires Ascend NPU and Triton")
def test_installed_decoder_fallback_matches_reference_when_triton_declines_npu(monkeypatch):
    device = torch.device("npu:0")
    torch.manual_seed(43)
    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)

    vae = image_vae.MiniMaxH3ImageVAE(_make_test_vae_config(heads=16, dim_head=64, rope_dim_ratio=0.5, num_layers=2))
    vae.eval().to(device)
    vae.prepare_decoder_weights(torch.bfloat16)
    with torch.no_grad():
        for blk in vae.decoder.transformer_blocks:
            blk.scale1.fill_(0.25)
            blk.scale2.fill_(0.25)

    x = torch.randn(2, 24, 16, 16, device=device, dtype=torch.bfloat16)
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
        ref = vae.decoder(x).clone()

    assert image_vit_npu.install_h3_image_vae_npu_ops(vae)
    monkeypatch.setattr(image_vit_npu, "triton_vae_swiglu", lambda _gu: None)
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
        swiglu_fallback = vae.decoder(x).clone()
    torch.testing.assert_close(swiglu_fallback, ref, rtol=0, atol=0)

    monkeypatch.setattr(image_vit_npu, "triton_vae_fp32_rms_norm", lambda *_args, **_kw: None)
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
        full_fallback = vae.decoder(x).clone()
    torch.testing.assert_close(full_fallback, ref, rtol=0, atol=0)
