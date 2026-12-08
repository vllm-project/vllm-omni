# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device tests exercising persistent Triton 3-point ViT VAE kernels on CUDA and Ascend NPU."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3 import image_vae, vae_triton_vit
from vllm_omni.diffusion.models.minimax_h3.vae_triton_vit import (
    fused_vae_qk_norm_rope,
    fused_vae_scaled_res_rmsnorm,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _device() -> torch.device:
    if not HAS_TRITON:
        pytest.skip("Triton is not installed")
    device_type = current_omni_platform.device_type
    if device_type == "cuda" and torch.version.hip is not None:
        pytest.skip("ROCm is not targeted by MiniMax-H3 Triton 3-point VAE kernels")
    if device_type not in ("cuda", "npu"):
        pytest.skip(f"Unsupported accelerator device_type={device_type!r}")
    return torch.device(f"{device_type}:0")


def _wrap_kernel_counter(monkeypatch: pytest.MonkeyPatch, attr: str) -> list[int]:
    orig = getattr(vae_triton_vit, attr)
    count = [0]

    class _CountingKernel:
        def __getitem__(self, grid):
            launcher = orig[grid]

            def _launch(*args, **kwargs):
                count[0] += 1
                return launcher(*args, **kwargs)

            return _launch

    monkeypatch.setattr(vae_triton_vit, attr, _CountingKernel())
    return count


@hardware_test(res={"cuda": "L4", "npu": "A3"}, num_cards=1)
def test_triton_vae_kernels_match_eager_on_device(monkeypatch: pytest.MonkeyPatch):
    device = _device()
    qk_launches = _wrap_kernel_counter(monkeypatch, "_vae_qk_norm_rope32_persistent_kernel")
    res_launches = _wrap_kernel_counter(monkeypatch, "_vae_scaled_res_rmsnorm_persistent_kernel")
    torch.manual_seed(42)
    eps = 1e-5
    bsz, seq, heads, dh, rot = 2, 261, 16, 64, 32
    qkv = torch.randn(bsz, seq, heads, 3 * dh, device=device, dtype=torch.bfloat16)
    angles = torch.randn(1, seq, 1, rot, device=device, dtype=torch.float32)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)

    with torch.inference_mode():
        q_got, k_got, v_got = fused_vae_qk_norm_rope(qkv, cos, sin, eps=eps)
    assert qk_launches[0] == 1

    q_ref, k_ref, v_ref = torch.chunk(qkv, 3, dim=-1)
    norm_q = nn.RMSNorm(dh, eps=eps, elementwise_affine=False).to(device)
    norm_k = nn.RMSNorm(dh, eps=eps, elementwise_affine=False).to(device)
    q_exp = image_vae._apply_rope(image_vae._fp32_norm(norm_q, q_ref), cos, sin)
    k_exp = image_vae._apply_rope(image_vae._fp32_norm(norm_k, k_ref), cos, sin)

    assert torch.equal(v_got, v_ref)
    assert torch.nn.functional.cosine_similarity(q_got.float().flatten(), q_exp.float().flatten(), dim=0) > 0.9999
    assert torch.nn.functional.cosine_similarity(k_got.float().flatten(), k_exp.float().flatten(), dim=0) > 0.9999
    torch.testing.assert_close(q_got, q_exp, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_got, k_exp, rtol=2e-2, atol=2e-2)

    x = torch.randn(bsz, seq, heads * dh, device=device, dtype=torch.bfloat16)
    branch = torch.randn(bsz, seq, heads * dh, device=device, dtype=torch.bfloat16)
    scale = torch.randn(heads * dh, device=device, dtype=torch.bfloat16)
    norm = nn.RMSNorm(heads * dh, eps=eps, elementwise_affine=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(heads * dh, device=device, dtype=torch.bfloat16).float())

    with torch.inference_mode():
        x_got, norm_got = fused_vae_scaled_res_rmsnorm(x, branch, scale, norm.weight.to(torch.bfloat16), eps=eps)
    assert res_launches[0] == 1
    x_exp = (x.float() + branch.float() * scale.float()).to(torch.bfloat16)
    norm_exp = image_vae._fp32_norm(norm, x_exp)

    assert torch.nn.functional.cosine_similarity(x_got.float().flatten(), x_exp.float().flatten(), dim=0) > 0.9999
    assert torch.nn.functional.cosine_similarity(norm_got.float().flatten(), norm_exp.float().flatten(), dim=0) > 0.9999
    torch.testing.assert_close(x_got, x_exp, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(norm_got, norm_exp, rtol=2e-2, atol=2e-2)


@hardware_test(res={"cuda": "L4", "npu": "A3"}, num_cards=1)
def test_vit_decoder_triton_3pt_end_to_end_on_device(monkeypatch: pytest.MonkeyPatch):
    device = _device()
    torch.manual_seed(7)
    cfg = {
        "heads": 16,
        "dim_head": 64,
        "num_layers": 2,
        "rope_dim_ratio": 0.5,
        "rope_theta": 100.0,
        "eps": 1e-5,
        "num_register_tokens": 4,
    }
    decoder = image_vae._ViT2dDecoder(cfg, in_channels=16).eval().to(device=device, dtype=torch.bfloat16)
    decoder.pos_embed.restore_fp32_inv_freq()
    with torch.no_grad():
        for blk in decoder.transformer_blocks:
            blk.scale1.copy_(torch.randn_like(blk.scale1) * 0.1)
            blk.scale2.copy_(torch.randn_like(blk.scale2) * 0.1)
    latents = torch.randn(1, 16, 16, 16, device=device, dtype=torch.bfloat16)

    qk_launches = _wrap_kernel_counter(monkeypatch, "_vae_qk_norm_rope32_persistent_kernel")
    res_launches = _wrap_kernel_counter(monkeypatch, "_vae_scaled_res_rmsnorm_persistent_kernel")

    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        monkeypatch.setenv("VLLM_OMNI_VAE_TRITON_3PT", "0")
        eager_out = decoder(latents)
        assert qk_launches[0] == 0 and res_launches[0] == 0
        monkeypatch.setenv("VLLM_OMNI_VAE_TRITON_3PT", "1")
        triton_out = decoder(latents)
        assert qk_launches[0] == 2 and res_launches[0] == 3

    assert (
        torch.nn.functional.cosine_similarity(triton_out.float().flatten(), eager_out.float().flatten(), dim=0) > 0.999
    )
    torch.testing.assert_close(triton_out, eager_out, rtol=5e-2, atol=5e-2)
