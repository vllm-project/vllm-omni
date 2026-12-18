# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PImageOSSVAE decodes like the Diffusers reference and loads only the decoder tensors."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
    AutoencoderKLMiniMaxH3,
    MiniMaxH3VideoViTDecoder3d,
)
from safetensors.torch import save_file
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.models.p_image_oss import vae as vae_module
from vllm_omni.diffusion.models.p_image_oss.vae import PImageOSSVAE

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_FULL_CONFIG = {
    "latent_channels": 24,
    "out_channels": 3,
    "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],
    "decoder_num_layers": 36,
    "decoder_num_attention_heads": 32,
    "decoder_attention_head_dim": 64,
    "decoder_num_register_tokens": 4,
    "decoder_ffn_mult": 4,
    "decoder_rope_theta": 100.0,
    "decoder_rope_dim_ratio": 0.75,
    "decoder_norm_eps": 1e-5,
    "latents_mean": [0.0] * 24,
    "latents_std": [1.0] * 24,
}
_TINY_CONFIG = {
    **_FULL_CONFIG,
    "decoder_num_layers": 2,
    "decoder_num_attention_heads": 2,
    "decoder_attention_head_dim": 8,
    "latents_mean": torch.linspace(-1.0, 1.0, 24).tolist(),
    "latents_std": torch.linspace(0.5, 3.0, 24).tolist(),
}

# vae/diffusion_pytorch_model.safetensors of PrunaAI/P-Image-OSS: the 585
# decoder-side tensors (all BF16). The 118 encoder.* and quant_conv.* tensors
# are not loaded.
_TOP_LEVEL = {
    "post_quant_conv.weight": (24, 24, 1, 1, 1),
    "post_quant_conv.bias": (24,),
    "decoder.proj_in.weight": (2048, 24),
    "decoder.proj_in.bias": (2048,),
    "decoder.register_tokens": (1, 4, 2048),
    "decoder.norm_out.weight": (2048,),
    "decoder.norm_out.bias": (2048,),
    "decoder.proj_out.weight": (768, 2048),
    "decoder.proj_out.bias": (768,),
}
_BLOCK = {
    "attn.to_q.weight": (2048, 2048),
    "attn.to_q.bias": (2048,),
    "attn.to_k.weight": (2048, 2048),
    "attn.to_k.bias": (2048,),
    "attn.to_v.weight": (2048, 2048),
    "attn.to_v.bias": (2048,),
    "attn.to_out.0.weight": (2048, 2048),
    "attn.to_out.0.bias": (2048,),
    "ff.net.0.proj.weight": (16384, 2048),
    "ff.net.0.proj.bias": (16384,),
    "ff.net.2.weight": (2048, 8192),
    "ff.net.2.bias": (2048,),
    "norm1.weight": (2048,),
    "norm2.weight": (2048,),
    "scale1": (2048,),
    "scale2": (2048,),
}
_NUM_BLOCKS = 36


def _randomize(module: torch.nn.Module) -> None:
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.1)


def _tiny_vae() -> PImageOSSVAE:
    with set_default_torch_dtype(torch.float32):
        vae = PImageOSSVAE(_TINY_CONFIG)
    _randomize(vae)
    return vae.eval()


def _reference_decode(vae: PImageOSSVAE, latents: torch.Tensor) -> torch.Tensor:
    """Diffusers P-Image-OSS decode: the decoder step's (de)normalization around
    AutoencoderKLPImageOSS._decode_clip, whose tiling is AutoencoderKLMiniMaxH3's."""
    tiling = SimpleNamespace(spatial_compression_ratio=16)
    tiling._blend = lambda a, b, extent, dim: AutoencoderKLMiniMaxH3._blend(tiling, a, b, extent, dim)
    z = latents * vae.latents_std + vae.latents_mean
    z = z.to(vae.post_quant_conv.weight.dtype)
    y_idx, y_len, y_overlap = AutoencoderKLMiniMaxH3._split_tiles(tiling, z.shape[-2] * 16, 256, 64)
    x_idx, x_len, x_overlap = AutoencoderKLMiniMaxH3._split_tiles(tiling, z.shape[-1] * 16, 256, 64)
    assert len(y_idx) > 1 and len(x_idx) > 1, "the latent must span several tiles"
    rows = [
        [
            vae.decoder(vae.post_quant_conv(z[..., i // 16 : i // 16 + h // 16, j // 16 : j // 16 + w // 16]))
            for j, w in zip(x_idx, x_len)
        ]
        for i, h in zip(y_idx, y_len)
    ]
    image = AutoencoderKLMiniMaxH3._stitch_tiles(tiling, rows, y_overlap, x_overlap)[:, :, 0]
    return (image.float() * vae.pixel_std + vae.pixel_mean).clamp(0, 1)


def test_decoder_is_h3_video_decoder_but_for_the_frame_position(monkeypatch: pytest.MonkeyPatch) -> None:
    decoder = _tiny_vae().decoder
    h3 = MiniMaxH3VideoViTDecoder3d(
        in_channels=24, out_channels=3, patch_size=16, patch_size_t=1, num_layers=2,
        num_attention_heads=2, attention_head_dim=8,
    )  # fmt: skip
    h3.load_state_dict(decoder.state_dict())
    latents = torch.randn(2, 24, 1, 3, 5, generator=torch.Generator().manual_seed(1))

    with torch.no_grad():
        expected = h3(latents)
        actual = decoder(latents)
        # The one-frame grid of the H3 decoder puts the frame at 0.
        monkeypatch.setattr(vae_module, "FRAME_POSITION", 0.0)
        at_h3_position = decoder(latents)

    torch.testing.assert_close(at_h3_position, expected, rtol=0, atol=0)
    # RoPE is relative, so the frame offset only moves patches against the
    # register tokens at position 0: a small but real change.
    assert (actual - expected).abs().max() > 1e-5


def test_decode_matches_reference_tiled_decode() -> None:
    vae = _tiny_vae()
    latents = torch.randn(2, 24, 1, 20, 24, generator=torch.Generator().manual_seed(2))

    with torch.no_grad():
        expected = _reference_decode(vae, latents)
    actual = vae.decode(latents)

    assert actual.shape == (2, 3, 320, 384)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


def test_bf16_build_keeps_reference_float32_parts() -> None:
    with set_default_torch_dtype(torch.bfloat16):
        vae = PImageOSSVAE(_TINY_CONFIG)

    fp32 = {"decoder.proj_out.weight", "decoder.proj_out.bias"}
    for name, param in vae.named_parameters():
        assert param.dtype == (torch.float32 if name in fp32 else torch.bfloat16), name
    # RoPE frequencies, latent statistics and pixel statistics are float32 buffers.
    for name, buffer in vae.named_buffers():
        assert buffer.dtype == torch.float32, name

    pixels = vae.decode(torch.randn(1, 24, 1, 2, 3))
    assert pixels.dtype == torch.float32
    assert pixels.shape == (1, 3, 32, 48)


def test_state_dict_matches_checkpoint_decoder_tensors() -> None:
    expected = dict(_TOP_LEVEL)
    for index in range(_NUM_BLOCKS):
        expected.update({f"decoder.transformer_blocks.{index}.{name}": shape for name, shape in _BLOCK.items()})
    with torch.device("meta"):
        vae = PImageOSSVAE(_FULL_CONFIG)

    actual = {name: tuple(tensor.shape) for name, tensor in vae.state_dict().items()}
    assert len(expected) == 585
    assert actual == expected


def test_from_pretrained_skips_encoder_and_rejects_missing_tensors(tmp_path) -> None:
    source = _tiny_vae()
    state = {name: tensor.to(torch.bfloat16) for name, tensor in source.state_dict().items()}
    extra = {"encoder.conv_in.weight": torch.zeros(4), "quant_conv.weight": torch.zeros(4)}
    (tmp_path / "config.json").write_text(json.dumps(_TINY_CONFIG))
    save_file({**state, **extra}, str(tmp_path / "diffusion_pytorch_model.safetensors"))

    with set_default_torch_dtype(torch.bfloat16):
        loaded = PImageOSSVAE.from_pretrained(tmp_path)
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor.float(), state[name].float(), rtol=0, atol=0, msg=name)

    del state["decoder.norm_out.weight"]
    save_file({**state, **extra}, str(tmp_path / "diffusion_pytorch_model.safetensors"))
    with pytest.raises(RuntimeError, match="decoder.norm_out.weight"):
        PImageOSSVAE.from_pretrained(tmp_path)
