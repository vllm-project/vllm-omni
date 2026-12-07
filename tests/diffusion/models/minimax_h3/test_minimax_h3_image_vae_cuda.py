# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA paths of the MiniMax-H3-Image VAE: the encoder and the CUDA-graph tile decode.

The encoder tests run the paths of a CUDA host: by default every reference tile
is encoded alone through 2-D single-frame convolutions, and with the pipeline's
``minimax_h3_image_vae_encoder_batch`` option the tiles are encoded in batches.
The CPU tests in ``test_minimax_h3_image.py`` exercise the same paths with the
platform switch forced.
"""

import pytest
import torch
from PIL import Image

from tests.diffusion.models.minimax_h3.test_minimax_h3_image import _tiny_vae_config
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3 import image_vae
from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1),
]


def _vae_and_image():
    with torch.device("cuda"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    pixels = (torch.rand(96, 128, 3) * 255).to(torch.uint8).numpy()
    return vae, Image.fromarray(pixels)


def _tile_count(vae, height, width):
    rows = len(image_vae._split_tiles(height, vae.tile_size, vae.tile_overlap_min)[0])
    columns = len(image_vae._split_tiles(width, vae.tile_size, vae.tile_overlap_min)[0])
    return rows * columns


def _record_forwards(monkeypatch, vae):
    """Collect the input shape of every encoder forward and whether the convolutions run 2-D."""
    forwards = []
    handle = vae.encoder.register_forward_pre_hook(lambda module, args: forwards.append(tuple(args[0].shape)))
    calls = []
    original = image_vae._CausalConv3d._forward_single_frame

    def recording(self, value):
        calls.append(1)
        return original(self, value)

    monkeypatch.setattr(image_vae._CausalConv3d, "_forward_single_frame", recording)
    return forwards, calls, handle


def _released_path(monkeypatch, vae):
    """The path of the earlier CUDA code: the 3-D convolution of one frame, one tile per forward."""
    monkeypatch.setattr(image_vae, "_uses_single_frame_conv2d", lambda: False)
    vae.encoder_tile_batch = False


def test_cuda_encodes_one_2d_tile_per_forward_by_default(monkeypatch):
    vae, image = _vae_and_image()
    tiles = _tile_count(vae, *image.size)
    assert image_vae._uses_single_frame_conv2d()
    assert vae.encoder_tile_batch is None and vae._tile_encoder() == vae._encode_moments
    forwards, calls, handle = _record_forwards(monkeypatch, vae)

    vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))

    handle.remove()
    convolutions = sum(isinstance(module, image_vae._CausalConv3d) for module in vae.encoder.modules())
    assert forwards == [(1, 3, 1, vae.tile_size, vae.tile_size)] * tiles
    assert len(calls) == tiles * convolutions


def test_cuda_batches_the_tiles_in_2d_forwards_on_request(monkeypatch):
    vae, image = _vae_and_image()
    tiles = _tile_count(vae, *image.size)
    batch = image_vae._ENCODER_TILE_BATCH
    assert tiles == 35 and tiles > 2 * batch
    vae.encoder_tile_batch = True
    assert isinstance(vae._tile_encoder(), image_vae._BatchedEncoder)
    forwards, calls, handle = _record_forwards(monkeypatch, vae)

    vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))

    handle.remove()
    tile_shape = (vae.tile_size, vae.tile_size)
    assert forwards == [(batch, 3, 1, *tile_shape), (batch, 3, 1, *tile_shape), (tiles % batch, 3, 1, *tile_shape)]
    convolutions = sum(isinstance(module, image_vae._CausalConv3d) for module in vae.encoder.modules())
    assert len(calls) == -(-tiles // batch) * convolutions


def test_cuda_encoder_matches_the_released_path_without_tf32(monkeypatch):
    vae, image = _vae_and_image()

    def encode():
        return vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))

    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    _released_path(monkeypatch, vae)
    released = encode()

    for batched in (False, True):
        monkeypatch.setattr(image_vae, "_uses_single_frame_conv2d", lambda: True)
        vae.encoder_tile_batch = batched
        torch.testing.assert_close(encode(), released, rtol=1e-3, atol=1e-5)


def test_cuda_default_encoder_keeps_the_released_latents_within_convolution_rounding(monkeypatch):
    vae, image = _vae_and_image()

    def encode():
        return vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))

    default = encode()
    _released_path(monkeypatch, vae)
    released = encode()

    difference = (default - released).pow(2).mean().sqrt()
    assert float(difference / released.pow(2).mean().sqrt()) < 1e-2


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
