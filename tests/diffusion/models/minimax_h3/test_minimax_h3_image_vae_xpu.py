# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""XPU tile batching keeps eager pixels and per-tile to_out / w2 projection shapes."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE, _run_tiles

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"xpu": "B60"}, num_cards=1)]


def _require_xpu():
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU required")


def test_singleton_tail_reuses_xpu_tile_view():
    _require_xpu()
    tiles = list(torch.randn(2, 24, 1, 16, 48, device="xpu:0").split(16, dim=-1))
    inputs = []

    def decode(batch, *, linear_batch_size):
        inputs.append((batch, linear_batch_size))
        return batch

    _run_tiles(tiles, decode, None, tile_batch_size=2)
    assert [(batch.shape[0], size) for batch, size in inputs] == [(4, 2), (2, 2)]
    assert inputs[-1][0] is tiles[-1]


@pytest.mark.parametrize("image_batch", [1, 2])
@pytest.mark.parametrize("tile_batch", [2, 4, 8])
@torch.inference_mode()
def test_batched_decode_matches_single_tile(image_batch, tile_batch):
    _require_xpu()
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
            "num_layers": 2,
            "rope_dim_ratio": 0.5,
            "rope_theta": 100.0,
        },
    }
    torch.manual_seed(42)
    vae = MiniMaxH3ImageVAE(config).eval().to("xpu:0")
    for parameter in vae.decoder.parameters():
        parameter.normal_(0, 0.02)
    # Nine tiles across: 16 latent columns plus eight strides of 12.
    # Every batch size exercises a full batch and a one-tile tail.
    latent = torch.randn(image_batch, 24, 1, 16, 112).to("xpu:0")
    reference = vae.decode_latent(latent)
    block = vae.decoder.transformer_blocks[0]
    batches: dict[str, list[int]] = {"to_qkv": [], "to_out": [], "w1": [], "w2": []}
    linears = {"to_qkv": block.attn.to_qkv, "to_out": block.attn.to_out, "w1": block.ff.w1, "w2": block.ff.w2}
    hooks = [
        linear.register_forward_pre_hook(lambda module, args, name=name: batches[name].append(args[0].shape[0]))
        for name, linear in linears.items()
    ]
    vae.decode_tile_batch_size = tile_batch
    try:
        actual = vae.decode_latent(latent, use_cuda_graph=True)
    finally:
        for hook in hooks:
            hook.remove()
    torch.xpu.synchronize()
    assert vae._decode_graphs is None
    batched_calls = [image_batch * tile_batch] * (8 // tile_batch) + [image_batch]
    assert batches["to_qkv"] == batches["w1"] == batched_calls
    assert batches["to_out"] == batches["w2"] == [image_batch] * 9
    assert torch.isfinite(actual).all()
    assert torch.equal(reference, actual)
