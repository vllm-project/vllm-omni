# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for opt-in Ascend Triton 2D-ViT fusion kernels on MiniMax-H3-Image VAE."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import image_vae
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from vllm_omni.platforms.npu.models import minimax_h3_vae_kernels as vae_k

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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
def test_invalid_vae_vit_config_rejected(additional, match):
    dec = _tiny_decoder()
    model = _pipeline(dec)
    with pytest.raises(ValueError, match=match):
        vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg(**additional))
    assert not getattr(dec, "_npu_vit_fused_installed", False)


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


def test_fused_vit_block_loop_and_kernel_math_match_native_decoder(monkeypatch):
    torch.manual_seed(7)
    dec_ref = _tiny_decoder(num_layers=2).to(torch.bfloat16)
    dec_ref.pos_embed.restore_fp32_inv_freq()
    dec_fused = copy.deepcopy(dec_ref)

    # Exact mathematical reference mirroring _vae_scale_add_rmsnorm_kernel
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

    # Also verify exact 2D-RoPE split-norm arithmetic of _vae_qkv_bnsd_persist_kernel vs _Attention.
    blk0 = dec_ref.transformer_blocks[0]
    with torch.no_grad():
        qkv = blk0.attn.to_qkv(hidden)
        qkv_v = qkv.view(2, 9, 16, 192)
        q_ref, k_ref, v_ref = torch.chunk(qkv_v, 3, dim=-1)
        q_ref = image_vae._apply_rope(image_vae._fp32_norm(blk0.attn.norm_q, q_ref), *rope).transpose(1, 2)
        k_ref = image_vae._apply_rope(image_vae._fp32_norm(blk0.attn.norm_k, k_ref), *rope).transpose(1, 2)
        v_ref = v_ref.transpose(1, 2)

        c0, c1 = rope[0][0, :, 0, :16].float(), rope[0][0, :, 0, 16:].float()
        s0, s1 = rope[1][0, :, 0, :16].float(), rope[1][0, :, 0, 16:].float()
        qf = qkv_v[..., :64].float()
        qrstd = torch.rsqrt((qf * qf).mean(dim=-1, keepdim=True) + float(blk0.attn.norm_q.eps))
        qn = qf * qrstd
        q_kern = torch.cat(
            [
                (qn[..., :16] * c0[None, :, None, :] - qn[..., 16:32] * s0[None, :, None, :]).to(torch.bfloat16),
                (qn[..., 16:32] * c1[None, :, None, :] + qn[..., :16] * s1[None, :, None, :]).to(torch.bfloat16),
                qn[..., 32:].to(torch.bfloat16),
            ],
            dim=-1,
        ).transpose(1, 2)
    assert torch.allclose(q_kern.float(), q_ref.float(), atol=3e-2, rtol=1e-2)
    assert torch.equal(qkv_v[..., 128:].transpose(1, 2), v_ref)


def test_install_is_idempotent_and_cpu_forward_falls_back_cleanly():
    dec = _tiny_decoder(num_layers=1)
    model = _pipeline(dec)
    vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg(npu_vae_vit_fused=True, npu_vae_vit_num_progs=40))
    assert getattr(dec, "_npu_vit_fused_installed", False)
    first_run_blocks = dec._run_blocks
    vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg(npu_vae_vit_fused=True, npu_vae_vit_num_progs=40))
    assert dec._run_blocks == first_run_blocks
    z = torch.randn(1, 16, 2, 2)
    with torch.no_grad():
        out = dec(z)
    assert out.shape == (1, 3, 32, 32)


def test_swiglu_runtime_error_falls_back_without_recomputing_w1(monkeypatch):
    import sys
    from types import ModuleType

    dec = _tiny_decoder(num_layers=1).to(torch.bfloat16)
    model = _pipeline(dec)
    vae_k.apply_minimax_h3_image_vae_kernels(model, _cfg(npu_vae_vit_fused=True))
    ff = dec.transformer_blocks[0].ff

    class _FakeNpuTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu", index=0)

    w1_calls = [0]
    orig_w1 = ff.w1.forward

    def counted_w1(x):
        w1_calls[0] += 1
        return orig_w1(x)

    monkeypatch.setattr(ff.w1, "forward", counted_w1)
    fake_npu = ModuleType("torch_npu")

    def boom_swiglu(t, dim=-1):
        raise RuntimeError("aclnn swiglu rejected shape")

    fake_npu.npu_swiglu = boom_swiglu
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)

    x_cpu = torch.randn(1, 4, 1024, dtype=torch.bfloat16)
    with torch.no_grad():
        gate, up = orig_w1(x_cpu).chunk(2, dim=-1)
        expected = ff.w2(torch.nn.functional.silu(gate) * up)
        got = ff(x_cpu.as_subclass(_FakeNpuTensor))

    assert w1_calls[0] == 1, "w1 must not be recomputed when npu_swiglu falls back"
    assert torch.allclose(got.float(), expected.float(), atol=1e-3, rtol=1e-3)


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
