# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for opt-in Ascend Triton 2D-ViT fusion kernels on MiniMax-H3-Image VAE."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import image_vae
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu.models import minimax_h3_vae_kernels as vae_k

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


class FakeNpuTensor(torch.Tensor):
    @property
    def device(self):
        return SimpleNamespace(type="npu", index=0)


def _tiny_decoder(num_layers: int = 2) -> image_vae._ViT2dDecoder:
    cfg = {
        "heads": 16,
        "dim_head": 64,
        "eps": 1e-5,
        "rope_dim_ratio": 0.5,
        "rope_theta": 10000.0,
        "num_register_tokens": 4,
        "num_layers": num_layers,
    }
    dec = image_vae._ViT2dDecoder(cfg, in_channels=16, out_channels=3)
    with torch.no_grad():
        for blk in dec.transformer_blocks:
            blk.scale1.uniform_(-0.2, 0.2)
            blk.scale2.uniform_(-0.2, 0.2)
    return dec


def _pipeline(decoder: image_vae._ViT2dDecoder) -> MiniMaxH3ImagePipeline:
    model = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(model)
    model.vae = SimpleNamespace(decoder=decoder)
    return model


def _cfg(**additional) -> OmniDiffusionConfig:
    return OmniDiffusionConfig(additional_config=additional)


@pytest.mark.cpu
def test_default_off_leaves_vae_decoder_untouched():
    dec = _tiny_decoder()
    model = _pipeline(dec)
    vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg())
    assert not getattr(dec, "_npu_vit_fused_installed", False)


@pytest.mark.parametrize(
    "additional,match",
    [
        ({"npu_vae_vit_fused": "true"}, "npu_vae_vit_fused must be a bool"),
        ({"npu_vae_vit_num_progs": 0}, "npu_vae_vit_num_progs must be a positive int"),
        ({"npu_vae_vit_num_progs": True}, "npu_vae_vit_num_progs must be a positive int"),
    ],
)
@pytest.mark.cpu
def test_invalid_vae_vit_config_rejected(additional, match):
    dec = _tiny_decoder()
    model = _pipeline(dec)
    with pytest.raises(ValueError, match=match):
        vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg(**additional))
    assert not getattr(dec, "_npu_vit_fused_installed", False)


@pytest.mark.cpu
def test_triton_guards_return_none_on_cpu_or_invalid_shapes():
    qkv = torch.randn(2, 8, 3072, dtype=torch.bfloat16)
    cos = torch.randn(1, 8, 1, 32, dtype=torch.bfloat16)
    sin = torch.randn(1, 8, 1, 32, dtype=torch.bfloat16)
    assert vae_k.triton_vae_qkv_norm_rope_bnsd(qkv, cos, sin, heads=16, eps=1e-5) is None

    res = torch.randn(2, 8, 1024, dtype=torch.bfloat16)
    br = torch.randn(2, 8, 1024, dtype=torch.bfloat16)
    sc = torch.randn(1024, dtype=torch.bfloat16)
    nw = torch.ones(1024, dtype=torch.bfloat16)
    assert vae_k.triton_vae_scale_add_rmsnorm(res, br, sc, nw, eps=1e-5) is None


@pytest.mark.cpu
def test_fused_vit_block_loop_wiring_matches_native_decoder(monkeypatch):
    torch.manual_seed(7)
    dec_ref = _tiny_decoder(num_layers=2).to(torch.bfloat16)
    dec_ref.pos_embed.restore_fp32_inv_freq()
    dec_fused = copy.deepcopy(dec_ref)

    calls = {"scale_add_norm": 0}

    def fake_scale_add_rmsnorm(residual, branch, scale, norm_weight, eps, *, num_progs=40):
        calls["scale_add_norm"] += 1
        upd_bf = (residual.float() + branch.float() * scale.float()).to(torch.bfloat16)
        upd = upd_bf.float()
        rstd = torch.rsqrt((upd * upd).mean(dim=-1, keepdim=True) + eps)
        norm_out = (upd * rstd * norm_weight.float()).to(torch.bfloat16)
        return upd_bf, norm_out

    monkeypatch.setattr(vae_k, "triton_vae_scale_add_rmsnorm", fake_scale_add_rmsnorm)

    hidden = torch.randn(2, 9, 1024, dtype=torch.bfloat16)
    ids = image_vae._token_ids_2d(2, 2, hidden.device, torch.float32)
    ids = torch.cat([ids, torch.zeros(1, 5, 2, dtype=torch.float32)], dim=1)
    cos, sin = dec_ref.pos_embed(ids)
    rope = (cos.to(torch.bfloat16), sin.to(torch.bfloat16))

    with torch.no_grad():
        ref_out = hidden
        for blk in dec_ref.transformer_blocks:
            ref_out = blk(ref_out, rope)
        fused_out = vae_k._run_fused_vit_blocks(dec_fused.transformer_blocks, hidden, rope, image_vae._fp32_norm)

    assert fused_out is not None
    # 2 layers => 2*2 - 1 = 3 inter-sublayer fused scale-add-RMSNorm invocations.
    assert calls["scale_add_norm"] == 3
    assert torch.allclose(fused_out.float(), ref_out.float(), atol=5e-2, rtol=2e-2)


@pytest.mark.cpu
def test_install_is_idempotent_and_cpu_forward_falls_back_cleanly(monkeypatch):
    monkeypatch.setattr(vae_k, "HAS_TRITON", True)
    dec = _tiny_decoder(num_layers=1)
    blk = dec.transformer_blocks[0]
    original = (dec._run_blocks, blk.attn.forward, blk.ff.forward)
    model = _pipeline(dec)
    vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg(npu_vae_vit_fused=True, npu_vae_vit_num_progs=40))
    assert getattr(dec, "_npu_vit_fused_installed", False)
    first_runner = dec._block_runner
    assert first_runner is not None
    vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg(npu_vae_vit_fused=True, npu_vae_vit_num_progs=40))
    assert dec._block_runner is first_runner
    assert (dec._run_blocks, blk.attn.forward, blk.ff.forward) == original
    z = torch.randn(1, 16, 2, 2)
    with torch.no_grad():
        out = dec(z)
    assert out.shape == (1, 3, 32, 32)


@pytest.mark.cpu
def test_install_respects_existing_block_runner(monkeypatch):
    monkeypatch.setattr(vae_k, "HAS_TRITON", True)
    decoder = _tiny_decoder(num_layers=1)

    def other_runner(blocks, hidden, rope):
        return hidden

    decoder._block_runner = other_runner
    vae_k.apply_minimax_h3_image_vae_kernels(_pipeline(decoder), _cfg(npu_vae_vit_fused=True))
    assert decoder._block_runner is other_runner
    assert decoder.transformer_blocks[0].attn._qkv_bnsd is None
    assert decoder.transformer_blocks[0].ff._swiglu is None


@pytest.mark.cpu
def test_swiglu_runtime_error_falls_back_without_recomputing_w1(monkeypatch):
    import sys
    from types import ModuleType

    monkeypatch.setattr(vae_k, "HAS_TRITON", False)
    dec = _tiny_decoder(num_layers=1).to(torch.bfloat16)
    model = _pipeline(dec)
    vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg(npu_vae_vit_fused=True))
    ff = dec.transformer_blocks[0].ff

    w1_calls = [0]
    orig_w1 = ff.w1.forward

    def counted_w1(x):
        w1_calls[0] += 1
        return orig_w1(x)

    monkeypatch.setattr(ff.w1, "forward", counted_w1)
    fake_npu = ModuleType("torch_npu")

    attempts = []

    def boom_swiglu(t, dim=-1):
        attempts.append(dim)
        raise RuntimeError("aclnn swiglu rejected shape")

    monkeypatch.setattr(fake_npu, "npu_swiglu", boom_swiglu, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)

    x_cpu = torch.randn(1, 4, 1024, dtype=torch.bfloat16)
    with torch.no_grad():
        gate, up = orig_w1(x_cpu).chunk(2, dim=-1)
        expected = ff.w2(torch.nn.functional.silu(gate) * up)
        got = ff(x_cpu.as_subclass(FakeNpuTensor))

    assert attempts == [-1]
    assert w1_calls[0] == 1, "w1 must not be recomputed when npu_swiglu falls back"
    assert torch.allclose(got.float(), expected.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.cpu
def test_installed_decoder_matches_native_decoder_via_run_blocks_hook():
    torch.manual_seed(11)
    dec_ref = _tiny_decoder(num_layers=2)
    dec_fused = copy.deepcopy(dec_ref)
    vae_k.apply_minimax_h3_image_vae_kernels(_pipeline(dec_fused), _cfg(npu_vae_vit_fused=True))
    z = torch.randn(1, 16, 2, 2)
    with torch.no_grad():
        out_ref = dec_ref(z)
        out_fused = dec_fused(z)
    assert torch.equal(out_fused, out_ref)


@pytest.mark.cpu
@pytest.mark.parametrize("has_triton", [False, True], ids=["unavailable", "declined"])
@torch.no_grad()
def test_attention_fallback_projects_once(monkeypatch, has_triton):
    monkeypatch.setattr(vae_k, "HAS_TRITON", has_triton)
    decoder = _tiny_decoder(num_layers=1).bfloat16()
    attn = decoder.transformer_blocks[0].attn
    x = torch.randn(2, 9, 1024, dtype=torch.bfloat16)
    rope = torch.randn(1, 9, 1, 64, dtype=x.dtype).chunk(2, dim=-1)
    expected = attn(x, rope)
    vae_k.apply_minimax_h3_image_vae_kernels(_pipeline(decoder), _cfg(npu_vae_vit_fused=True))
    projections = []
    attempts = []

    def decline(packed, *args, **kwargs):
        attempts.append(packed)
        return None

    if has_triton:
        monkeypatch.setattr(vae_k, "triton_vae_qkv_norm_rope_bnsd", decline)
    attn.to_qkv.register_forward_hook(lambda mod, inputs, output: projections.append(output))
    actual = attn(x.as_subclass(FakeNpuTensor), rope)
    assert torch.equal(actual, expected)
    assert len(projections) == 1
    if has_triton:
        assert len(attempts) == 1 and attempts[0] is projections[0]


@pytest.mark.cpu
@torch.no_grad()
def test_installed_attention_consumes_bnsd_and_restores_token_order(monkeypatch):
    monkeypatch.setattr(vae_k, "HAS_TRITON", True)
    decoder = _tiny_decoder(num_layers=1).bfloat16()
    vae_k.apply_minimax_h3_image_vae_kernels(_pipeline(decoder), _cfg(npu_vae_vit_fused=True, npu_vae_vit_num_progs=7))
    attn = decoder.transformer_blocks[0].attn
    x = torch.randn(2, 9, 1024, dtype=torch.bfloat16)
    expected_qkv = attn.to_qkv(x)
    cos, sin = torch.randn(1, 9, 1, 64, dtype=x.dtype).chunk(2, dim=-1)
    values = torch.randn(2, 16, 9, 64, dtype=x.dtype)
    q = torch.randn_like(values)
    k = torch.randn_like(values)
    expected = attn.to_out(torch.nn.functional.scaled_dot_product_attention(q, k, values).transpose(1, 2).reshape_as(x))
    calls = []

    def fake_qkv(packed, c, s, heads, eps, *, num_progs):
        calls.append((heads, eps, num_progs))
        assert torch.equal(packed, expected_qkv)
        assert c.is_contiguous() and s.is_contiguous()
        assert torch.equal(c, cos) and torch.equal(s, sin)
        return q, k, values

    monkeypatch.setattr(vae_k, "triton_vae_qkv_norm_rope_bnsd", fake_qkv)
    actual = attn(x.as_subclass(FakeNpuTensor), (cos, sin))
    assert calls == [(16, attn.norm_q.eps, 7)]
    assert torch.equal(actual, expected)


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU")
@torch.no_grad()
def test_vae_triton_kernels_on_a3():
    torch.manual_seed(7)
    decoder = _tiny_decoder(num_layers=1).to(device="npu", dtype=torch.bfloat16)
    decoder.pos_embed.restore_fp32_inv_freq()
    block = decoder.transformer_blocks[0]
    block.norm2.weight.uniform_(0.5, 1.5)
    hidden = torch.randn(2, 261, 1024, device="npu", dtype=torch.bfloat16)
    ids = image_vae._token_ids_2d(16, 16, hidden.device, torch.float32)
    ids = torch.cat((ids, ids.new_zeros(1, 5, 2)), dim=1)
    cos, sin = (t.bfloat16().contiguous() for t in decoder.pos_embed(ids))
    qkv = block.attn.to_qkv(hidden)
    outputs = vae_k.triton_vae_qkv_norm_rope_bnsd(qkv, cos, sin, 16, block.attn.norm_q.eps)
    assert outputs is not None, "the A3 test must launch the QKV kernel"
    q, k, v = outputs
    q_ref, k_ref, v_ref = qkv.view(2, 261, 16, 192).chunk(3, dim=-1)
    for actual, raw, norm in ((q, q_ref, block.attn.norm_q), (k, k_ref, block.attn.norm_k)):
        expected = image_vae._apply_rope(image_vae._fp32_norm(norm, raw), cos, sin).transpose(1, 2)
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=1e-2)
    torch.testing.assert_close(v, v_ref.transpose(1, 2), atol=0, rtol=0)

    branch = torch.randn_like(hidden)
    pair = vae_k.triton_vae_scale_add_rmsnorm(hidden, branch, block.scale1, block.norm2.weight, block.norm2.eps)
    assert pair is not None, "the A3 test must launch the scale-add kernel"
    updated, normalized = pair
    expected_residual = (hidden.float() + branch.float() * block.scale1.float()).bfloat16()
    torch.testing.assert_close(updated, expected_residual, atol=0, rtol=0)
    torch.testing.assert_close(normalized, image_vae._fp32_norm(block.norm2, expected_residual), atol=2e-2, rtol=1e-2)
