# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA-graph tile decode of the MiniMax-H3-Image VAE keeps the eager output."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE, _split_tiles

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1),
]


def test_graph_tile_decode_is_bitwise_eager():
    config = {
        "_class_name": "MiniMaxH3ImageVAE",
        "latent_channels": 24,
        "latents_mean": [0.1] * 24,
        "latents_std": [2.0] * 24,
        "vae_tile_size": 64,
        "vae_tile_overlap_min": 16,
        "vit_decoder_2d": True,
        "vit_decoder_kwargs": {"dim_head": 64, "heads": 4, "num_layers": 2, "rope_dim_ratio": 0.5, "rope_theta": 100.0},
    }
    torch.manual_seed(0)
    vae = MiniMaxH3ImageVAE(config).cuda().eval()
    for parameter in vae.decoder.parameters():
        parameter.data.normal_(0, 0.02)
    latent = torch.randn(1, 24, 1, 10, 14, device="cuda")
    eager = vae.decode_latent(latent)
    graphed = vae.decode_latent(latent, use_cuda_graph=True)
    again = vae.decode_latent(latent, use_cuda_graph=True)
    assert torch.equal(eager, graphed)
    assert torch.equal(graphed, again)
    # One tile shape, replayed over parallel stream replicas (one on ROCm).
    assert len(vae._decode_graphs.entries) == 1
    replicas = len(next(iter(vae._decode_graphs.entries.values())))
    assert replicas == 1 if torch.version.hip else replicas > 1


def test_concurrent_graph_replicas_match_eager_at_release_width():
    """Parallel replica replay must not share a capture stream's cuBLAS workspace.

    The toy decoder above is too small to exercise the workspace; at the release
    decoder width, replicas captured on one shared side stream race when map()
    replays them concurrently and return corrupted tiles.
    """
    if torch.version.hip:
        pytest.skip("ROCm replays one graph replica")
    config = {
        "_class_name": "MiniMaxH3ImageVAE",
        "latent_channels": 24,
        "latents_mean": [0.1] * 24,
        "latents_std": [2.0] * 24,
        "vae_tile_size": 256,
        "vae_tile_overlap_min": 64,
        "vit_decoder_2d": True,
        "vit_decoder_kwargs": {
            "dim_head": 64,
            "heads": 16,
            "num_layers": 4,
            "ffn_activation_fn": "silu",
            "ffn_use_gated": True,
            "norm_affine": True,
            "norm_type": "rms_norm",
            "qk_norm_affine": False,
            "qk_norm_type": "rms_norm",
            "rope_dim_ratio": 0.5,
            "rope_theta": 100.0,
        },
    }
    torch.manual_seed(0)
    vae = MiniMaxH3ImageVAE(config).cuda().eval()
    for parameter in vae.decoder.parameters():
        parameter.data.normal_(0, 0.02)
    # 1024x1024 pixels: more 256px tiles than graph replicas, so replays overlap.
    latent = torch.randn(1, 24, 1, 64, 64, device="cuda")
    with torch.inference_mode():
        eager = vae.decode_latent(latent)
        replays = [vae.decode_latent(latent, use_cuda_graph=True) for _ in range(4)]
    assert len(next(iter(vae._decode_graphs.entries.values()))) > 1
    for replay in replays:
        assert torch.equal(replay, eager)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batched_tile_decode_matches_single_tile_and_bypasses_graphs(dtype):
    config = {
        "_class_name": "MiniMaxH3ImageVAE",
        "latent_channels": 24,
        "latents_mean": [0.1] * 24,
        "latents_std": [2.0] * 24,
        "vae_tile_size": 64,
        "vae_tile_overlap_min": 16,
        "vit_decoder_2d": True,
        "vit_decoder_kwargs": {"dim_head": 64, "heads": 4, "num_layers": 2, "rope_dim_ratio": 0.5, "rope_theta": 100.0},
    }
    torch.manual_seed(0)
    vae = MiniMaxH3ImageVAE(config).cuda().eval()
    for parameter in vae.decoder.parameters():
        parameter.data.normal_(0, 0.02)
    if dtype is torch.bfloat16:
        vae.prepare_decoder_weights(torch.bfloat16)

    latent = torch.randn(1, 24, 1, 10, 14, device="cuda")
    # 160x224 pixels with 64px tiles / 16px min overlap produces multiple tiles with an uneven final batch at size 4.
    num_tiles = len(_split_tiles(10 * 16, 64, 16)[0]) * len(_split_tiles(14 * 16, 64, 16)[0])
    batch_size = 4
    assert num_tiles > batch_size and num_tiles % batch_size != 0

    with torch.no_grad():
        vae.decode_tile_batch_size = 1
        ref = vae.decode_latent(latent)
        vae.decode_tile_batch_size = batch_size
        batched = vae.decode_latent(latent, use_cuda_graph=True)

    # Batched decoding bypasses single-tile CUDA graph capture.
    assert vae._decode_graphs is None
    assert batched.shape == ref.shape and batched.dtype == ref.dtype
    if dtype is torch.float32:
        torch.testing.assert_close(batched, ref, rtol=1e-4, atol=1e-4)
    else:
        torch.testing.assert_close(batched, ref, rtol=2e-2, atol=3e-2)
        assert (batched - ref).abs().mean().item() < 3e-3
