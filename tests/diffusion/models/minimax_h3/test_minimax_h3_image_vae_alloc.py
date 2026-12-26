# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bit-exact parity and allocation regression tests for MiniMax-H3-Image VAE decoding."""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_omni.diffusion.models.minimax_h3 import image_vae

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _tiny_vae_config(*, num_layers: int = 2, num_register_tokens: int = 4) -> dict:
    return {
        "_class_name": "MiniMaxH3ImageVAE",
        "latent_channels": 8,
        "latents_mean": [0.1] * 8,
        "latents_std": [2.0] * 8,
        "vae_tile_size": 32,
        "vae_tile_overlap_min": 16,
        "vit_decoder_2d": True,
        "vit_decoder_kwargs": {
            "dim_head": 16,
            "heads": 2,
            "num_layers": num_layers,
            "num_register_tokens": num_register_tokens,
            "rope_dim_ratio": 0.5,
            "rope_theta": 100.0,
            "norm_type": "rms_norm",
            "qk_norm_type": "rms_norm",
        },
    }


class _ElementwiseOutOfPlaceCounter(TorchDispatchMode):
    """Count out-of-place ``aten.mul.Tensor`` / ``aten.add.Tensor`` allocations of a target shape."""

    def __init__(self, target_shape: tuple[int, ...]) -> None:
        super().__init__()
        self.target_shape = target_shape
        self.count = 0
        self.bytes = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.add.Tensor):
            if isinstance(out, torch.Tensor) and tuple(out.shape) == self.target_shape:
                self.count += 1
                self.bytes += out.numel() * out.element_size()
        return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_transformer_block_scaled_residual_reuses_branch_and_matches_reference(dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    block = image_vae._TransformerBlock(heads=2, dim_head=16, eps=1e-5).eval().to(dtype)
    with torch.no_grad():
        block.scale1.copy_(torch.randn_like(block.scale1))
        block.scale2.copy_(torch.randn_like(block.scale2))

    x = torch.randn(1, 11, 32, dtype=dtype)
    x_orig = x.clone()
    cos = torch.randn(1, 11, 1, 8, dtype=dtype)
    sin = torch.randn(1, 11, 1, 8, dtype=dtype)
    rope = (cos, sin)

    with torch.inference_mode():
        # Reference out-of-place arithmetic.
        ref = x + block.attn(image_vae._fp32_norm(block.norm1, x), rope) * block.scale1
        ref = ref + block.ff(image_vae._fp32_norm(block.norm2, ref)) * block.scale2

        with _ElementwiseOutOfPlaceCounter(tuple(x.shape)) as counter:
            actual = block(x, rope)

    assert torch.equal(x, x_orig)
    assert actual.shape == ref.shape
    assert actual.dtype == ref.dtype
    assert actual.device == ref.device
    assert torch.equal(actual, ref)
    assert counter.count == 0


def test_transformer_block_scaled_residual_fallbacks() -> None:
    torch.manual_seed(2)
    block = image_vae._TransformerBlock(heads=2, dim_head=16, eps=1e-5)
    with torch.no_grad():
        block.scale1.copy_(torch.randn_like(block.scale1))
        block.scale2.copy_(torch.randn_like(block.scale2))

    cos = torch.randn(1, 6, 1, 8)
    sin = torch.randn(1, 6, 1, 8)
    rope = (cos, sin)

    # 1. Grad-enabled fallback preserves autograd without in-place mutation errors.
    x_grad = torch.randn(1, 6, 32, requires_grad=True)
    out_grad = block(x_grad, rope)
    out_grad.sum().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()

    # 2. Mixed-dtype fallback preserves PyTorch type promotion.
    x_fp32 = torch.randn(1, 6, 32, dtype=torch.float32)
    branch_bf16 = torch.randn(1, 6, 32, dtype=torch.bfloat16)
    scale_bf16 = torch.randn(32, dtype=torch.bfloat16)
    with torch.inference_mode():
        actual_mixed = block._scaled_residual(x_fp32, branch_bf16, scale_bf16)
        expected_mixed = x_fp32 + branch_bf16 * scale_bf16
    assert actual_mixed.dtype == torch.float32
    assert torch.equal(actual_mixed, expected_mixed)

    # 3. Aliased branch fallback never mutates caller's x.
    x_alias = torch.randn(1, 6, 32, dtype=torch.float32)
    x_alias_orig = x_alias.clone()
    scale_fp32 = torch.randn(32, dtype=torch.float32)
    with torch.inference_mode():
        actual_alias = block._scaled_residual(x_alias, x_alias, scale_fp32)
        expected_alias = x_alias_orig + x_alias_orig * scale_fp32
    assert torch.equal(x_alias, x_alias_orig)
    assert torch.equal(actual_alias, expected_alias)

    # 4. Non-contiguous / broadcast branch fallback never mutates shared storage.
    base_branch = torch.randn(1, 1, 32, dtype=torch.float32)
    base_branch_orig = base_branch.clone()
    expanded_branch = base_branch.expand(1, 6, 32)
    with torch.inference_mode():
        actual_non_contig = block._scaled_residual(x_alias, expanded_branch, scale_fp32)
        expected_non_contig = x_alias_orig + expanded_branch * scale_fp32
    assert torch.equal(base_branch, base_branch_orig)
    assert torch.equal(actual_non_contig, expected_non_contig)


@pytest.mark.parametrize("tiling", [False, True])
def test_decode_latent_denorm_in_place_and_matches_reference(tiling: bool) -> None:
    torch.manual_seed(3)
    with torch.device("cpu"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config(num_layers=2)).eval()
    vae.decoder_tiling = tiling
    vae.prepare_decoder_weights(torch.bfloat16)

    latent = torch.randn(1, 8, 1, 3, 4, dtype=torch.float32)
    latent_orig = latent.clone()
    expected_image_shape = (1, 3, 48, 64)

    # Capture the exact pre-denorm decoded tensor to build a bit-exact reference.
    with torch.inference_mode():
        raw = latent.to(device=vae.device, dtype=torch.float32)
        raw = raw * vae.latents_std.to(raw.device) + vae.latents_mean.to(raw.device)
        with torch.autocast(device_type=raw.device.type, dtype=torch.bfloat16):
            pre_denorm = (
                vae._tiled(raw, vae._decode_tile, latent_in=True, group=None, tile_batch_size=1)
                if tiling
                else vae._decode_tile(raw)
            ).squeeze(2)
            ref_pixels = pre_denorm * vae.pixel_std.to(pre_denorm.dtype) + vae.pixel_mean.to(pre_denorm.dtype)
        expected = ref_pixels.float().clamp_(0, 1)

    with _ElementwiseOutOfPlaceCounter(expected_image_shape) as counter:
        actual = vae.decode_latent(latent)

    assert torch.equal(latent, latent_orig)
    assert actual.shape == expected_image_shape
    assert actual.dtype == torch.float32
    assert actual.device == latent.device
    assert torch.equal(actual, expected)
    # Denormalization must not allocate out-of-place [B, 3, H, W] mul/add temporaries.
    assert counter.count == 0


def test_decode_latent_denorm_handles_non_contiguous_decoded_view(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(4)
    with torch.device("cpu"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config(num_layers=1)).eval()
    vae.decoder_tiling = False

    base = torch.randn(1, 3, 1, 1, 1, dtype=torch.bfloat16)
    base_orig = base.clone()
    expanded = base.expand(1, 3, 1, 32, 32)
    monkeypatch.setattr(vae, "_decode_tile", lambda _z: expanded)

    latent = torch.zeros(1, 8, 1, 2, 2, dtype=torch.float32)
    actual = vae.decode_latent(latent)
    expected = (
        (expanded.squeeze(2) * vae.pixel_std.to(torch.bfloat16) + vae.pixel_mean.to(torch.bfloat16))
        .float()
        .clamp_(0, 1)
    )

    assert torch.equal(base, base_orig)
    assert actual.shape == (1, 3, 32, 32)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
