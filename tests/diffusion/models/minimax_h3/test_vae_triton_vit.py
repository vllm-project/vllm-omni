# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for MiniMax-H3-Image VAE 3-point fusion fallbacks and bit-exact tile blend."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3 import image_vae
from vllm_omni.diffusion.models.minimax_h3.vae_triton_vit import (
    assemble_tiles_uniform_bit_exact,
    fused_vae_qk_norm_rope,
    fused_vae_scaled_res_rmsnorm,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_tiny_vit_decoder() -> image_vae._ViT2dDecoder:
    cfg = {
        "heads": 8,
        "dim_head": 64,
        "num_layers": 3,
        "rope_dim_ratio": 0.5,
        "rope_theta": 100.0,
        "eps": 1e-5,
        "num_register_tokens": 4,
    }
    decoder = image_vae._ViT2dDecoder(cfg, in_channels=4).eval().to(torch.bfloat16)
    decoder.pos_embed.restore_fp32_inv_freq()
    with torch.no_grad():
        for blk in decoder.transformer_blocks:
            blk.scale1.copy_(torch.randn_like(blk.scale1) * 0.1)
            blk.scale2.copy_(torch.randn_like(blk.scale2) * 0.1)
    return decoder


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("bsz", "seq", "heads", "dh", "rot"), [(2, 16, 16, 64, 32), (1, 9, 8, 64, 32)])
def test_fused_vae_qk_norm_rope_matches_eager(dtype: torch.dtype, bsz: int, seq: int, heads: int, dh: int, rot: int):
    torch.manual_seed(42)
    eps = 1e-5
    qkv = torch.randn(bsz, seq, heads, 3 * dh, dtype=dtype)
    angles = torch.randn(1, seq, 1, rot, dtype=torch.float32)
    cos = torch.cos(angles).to(dtype)
    sin = torch.sin(angles).to(dtype)

    q_got, k_got, v_got = fused_vae_qk_norm_rope(qkv, cos, sin, eps=eps)

    q_ref, k_ref, v_ref = torch.chunk(qkv, 3, dim=-1)
    norm_q = nn.RMSNorm(dh, eps=eps, elementwise_affine=False)
    norm_k = nn.RMSNorm(dh, eps=eps, elementwise_affine=False)
    q_exp = image_vae._apply_rope(image_vae._fp32_norm(norm_q, q_ref), cos, sin)
    k_exp = image_vae._apply_rope(image_vae._fp32_norm(norm_k, k_ref), cos, sin)

    assert torch.equal(v_got, v_ref)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(q_got, q_exp, rtol=tol, atol=tol)
    torch.testing.assert_close(k_got, k_exp, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_vae_scaled_res_rmsnorm_matches_eager(dtype: torch.dtype):
    torch.manual_seed(11)
    eps = 1e-5
    x = torch.randn(2, 12, 1024, dtype=dtype)
    branch = torch.randn(2, 12, 1024, dtype=dtype)
    scale = torch.randn(1024, dtype=dtype)
    norm = nn.RMSNorm(1024, eps=eps, elementwise_affine=True)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(1024))

    x_got, norm_got = fused_vae_scaled_res_rmsnorm(x, branch, scale, norm.weight.to(dtype), eps=eps)

    x_exp = (x.float() + branch.float() * scale.float()).to(dtype)
    norm_exp = image_vae._fp32_norm(norm, x_exp)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(x_got, x_exp, rtol=tol, atol=tol)
    torch.testing.assert_close(norm_got, norm_exp, rtol=tol, atol=tol)


def test_fused_ops_handle_empty_batch_safely():
    qkv = torch.empty((0, 4, 16, 192), dtype=torch.bfloat16)
    cos = torch.empty((1, 4, 1, 32), dtype=torch.bfloat16)
    sin = torch.empty((1, 4, 1, 32), dtype=torch.bfloat16)
    q, k, v = fused_vae_qk_norm_rope(qkv, cos, sin, eps=1e-5)
    assert q.shape == (0, 4, 16, 64) and k.shape == (0, 4, 16, 64) and v.shape == (0, 4, 16, 64)

    x = torch.empty((0, 4, 1024), dtype=torch.bfloat16)
    scale = torch.ones(1024, dtype=torch.bfloat16)
    weight = torch.ones(1024, dtype=torch.bfloat16)
    x_out, norm_out = fused_vae_scaled_res_rmsnorm(x, x, scale, weight, eps=1e-5)
    assert x_out.shape == (0, 4, 1024) and norm_out.shape == (0, 4, 1024)


def test_vit_decoder_triton_3pt_loop_matches_eager_bfloat16():
    torch.manual_seed(123)
    decoder = _make_tiny_vit_decoder()
    hidden = torch.randn(2, 20, 512, dtype=torch.bfloat16)
    ids = image_vae._token_ids_2d(4, 4, hidden.device, torch.float32)
    ids = torch.cat([ids, ids.new_zeros(1, 4, 2)], dim=1)
    cos, sin = decoder.pos_embed(ids)
    rope = (cos.to(torch.bfloat16), sin.to(torch.bfloat16))

    with torch.inference_mode():
        eager = hidden.clone()
        for blk in decoder.transformer_blocks:
            eager = blk(eager, rope)
        fused = decoder._forward_blocks_triton_3pt(hidden, rope)

    cos_sim = torch.nn.functional.cosine_similarity(eager.float().flatten(), fused.float().flatten(), dim=0)
    assert cos_sim.item() > 0.9999
    torch.testing.assert_close(fused, eager, rtol=5e-2, atol=5e-2)


class _FakeAcceleratorTensor(torch.Tensor):
    @property
    def device(self):
        return torch.device("cuda:0")


def test_can_use_triton_3pt_guards_env_dtype_grad_triton_and_hooks(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(3)
    decoder = _make_tiny_vit_decoder()
    hidden_bf16 = torch.randn(1, 20, 512, dtype=torch.bfloat16).as_subclass(_FakeAcceleratorTensor)
    hidden_fp32 = torch.randn(1, 20, 512, dtype=torch.float32).as_subclass(_FakeAcceleratorTensor)
    rope_bf16 = (torch.ones(1, 20, 1, 32, dtype=torch.bfloat16), torch.zeros(1, 20, 1, 32, dtype=torch.bfloat16))

    monkeypatch.setattr(image_vae, "HAS_TRITON", True)
    monkeypatch.delenv("VLLM_OMNI_VAE_TRITON_3PT", raising=False)
    with torch.inference_mode():
        assert decoder._can_use_triton_3pt(hidden_bf16, rope_bf16) is False

        monkeypatch.setenv("VLLM_OMNI_VAE_TRITON_3PT", "1")
        assert decoder._can_use_triton_3pt(hidden_bf16, rope_bf16) is True
        assert decoder._can_use_triton_3pt(hidden_fp32, rope_bf16) is False
        assert decoder._can_use_triton_3pt(torch.randn(1, 20, 512, dtype=torch.bfloat16), rope_bf16) is False
        hidden_bad_dim = torch.randn(1, 20, 256, dtype=torch.bfloat16).as_subclass(_FakeAcceleratorTensor)
        hidden_empty = torch.randn(0, 20, 512, dtype=torch.bfloat16).as_subclass(_FakeAcceleratorTensor)
        rope_bad_rot = (torch.ones(1, 20, 1, 16, dtype=torch.bfloat16), torch.zeros(1, 20, 1, 16, dtype=torch.bfloat16))
        assert decoder._can_use_triton_3pt(hidden_bad_dim, rope_bf16) is False
        assert decoder._can_use_triton_3pt(hidden_empty, rope_bf16) is False
        assert decoder._can_use_triton_3pt(hidden_bf16, rope_bad_rot) is False

        monkeypatch.setattr(decoder.transformer_blocks[0].attn, "dim_head", 32)
        assert decoder._can_use_triton_3pt(hidden_bf16, rope_bf16) is False
        monkeypatch.setattr(decoder.transformer_blocks[0].attn, "dim_head", 64)

    with torch.enable_grad():
        assert decoder._can_use_triton_3pt(hidden_bf16, rope_bf16) is False

    with torch.inference_mode():
        monkeypatch.setattr(image_vae, "HAS_TRITON", False)
        assert decoder._can_use_triton_3pt(hidden_bf16, rope_bf16) is False

        monkeypatch.setattr(image_vae, "HAS_TRITON", True)
        handle = decoder.transformer_blocks[0].norm2.register_forward_hook(lambda mod, inp, out: out)
        try:
            assert decoder._can_use_triton_3pt(hidden_bf16, rope_bf16) is False
        finally:
            handle.remove()

        handle_pre = decoder.transformer_blocks[0].attn.register_forward_pre_hook(lambda mod, inp: inp)
        try:
            assert decoder._can_use_triton_3pt(hidden_bf16, rope_bf16) is False
        finally:
            handle_pre.remove()

        assert decoder._can_use_triton_3pt(hidden_bf16, rope_bf16) is True


def test_vit_decoder_forward_routes_to_triton_3pt_when_eligible(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(17)
    decoder = _make_tiny_vit_decoder()
    x = torch.randn(1, 4, 4, 4, dtype=torch.bfloat16)
    calls = []
    original = decoder._forward_blocks_triton_3pt

    def tracked(hidden: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        calls.append(hidden.shape)
        return original(hidden, rope)

    monkeypatch.setattr(decoder, "_forward_blocks_triton_3pt", tracked)
    with torch.inference_mode():
        out_eager = decoder(x)
        assert calls == []

        monkeypatch.setattr(decoder, "_can_use_triton_3pt", lambda hidden, rope: True)
        out_fused = decoder(x)
        assert calls == [torch.Size([1, 21, 512])]
        torch.testing.assert_close(out_fused, out_eager, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("r_cnt", "c_cnt", "tile_h", "tile_w", "ov_h", "ov_w"),
    [
        (2, 2, 32, 32, 8, 8),
        (3, 4, 32, 48, 8, 16),
        (21, 21, 32, 32, 8, 8),
    ],
)
def test_assemble_tiles_uniform_bit_exact_matches_loop(
    dtype: torch.dtype,
    r_cnt: int,
    c_cnt: int,
    tile_h: int,
    tile_w: int,
    ov_h: int,
    ov_w: int,
):
    torch.manual_seed(99)
    tiles_rc = torch.randn(r_cnt, c_cnt, 3, tile_h, tile_w, dtype=dtype)
    tiles_rc_before = tiles_rc.clone()
    rows = [[tiles_rc[i, j].unsqueeze(0).unsqueeze(2) for j in range(c_cnt)] for i in range(r_cnt)]
    y_ov = [ov_h] * (r_cnt - 1)
    x_ov = [ov_w] * (c_cnt - 1)

    expected = image_vae._assemble_tiles_loop(rows, y_ov, x_ov)
    got_via_assemble = image_vae._assemble_tiles(rows, y_ov, x_ov)
    got_direct = assemble_tiles_uniform_bit_exact(tiles_rc, overlap_h=ov_h, overlap_w=ov_w).unsqueeze(2)

    assert torch.equal(tiles_rc, tiles_rc_before)
    assert torch.equal(got_via_assemble, expected)
    assert torch.equal(got_direct, expected)


def test_assemble_tiles_nonuniform_and_edge_cases_fall_back_safely():
    torch.manual_seed(5)
    rows = [[torch.randn(1, 3, 1, 32, 32) for _ in range(2)] for _ in range(3)]
    exp_nonuniform = image_vae._assemble_tiles_loop(rows, [8, 16], [8])
    got_nonuniform = image_vae._assemble_tiles(rows, [8, 16], [8])
    assert torch.equal(got_nonuniform, exp_nonuniform)

    single_row = [[torch.randn(1, 3, 1, 32, 32) for _ in range(3)]]
    assert image_vae._assemble_tiles(single_row, [], [8, 8]).shape == (1, 3, 1, 32, 80)

    batch2 = [[torch.randn(2, 3, 1, 32, 32) for _ in range(2)] for _ in range(2)]
    assert image_vae._assemble_tiles(batch2, [8], [8]).shape == (2, 3, 1, 56, 56)

    with pytest.raises(ValueError, match="Overlaps"):
        assemble_tiles_uniform_bit_exact(torch.randn(2, 2, 3, 32, 32), overlap_h=32, overlap_w=8)
