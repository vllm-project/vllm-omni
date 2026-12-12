# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE
from vllm_omni.diffusion.models.minimax_h3.vae_encode_tiling import active_tile_batch, reference_video_tile_batching
from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderMediaInput
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import encode_media

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_failed_reference_encode_preserves_native_edit_and_reference_retry():
    observed = []

    class Checkpoint(nn.Module):
        tile_size = 256
        tile_overlap_min = 64

        def encode_videos(self, frames, *, use_fp16_latent):
            observed.append((self.tile_size, self.tile_overlap_min))
            if len(observed) == 1:
                raise RuntimeError("checkpoint encode failed")
            return [torch.zeros(1, 24, 1, 2, 2)]

    vae = MiniMaxH3VideoVAE.__new__(MiniMaxH3VideoVAE)
    nn.Module.__init__(vae)
    vae.model = Checkpoint()
    vae.register_parameter("weight", nn.Parameter(torch.zeros(1)))
    vae.config_dict = {"latent_channels": 24, "latents_mean": [0] * 24, "latents_std": [1] * 24}
    vae.encode_tile_geometry = (288, 16)
    vae.encode_tile_batch_size = 4

    frames = torch.zeros(5, 32, 32, 3, dtype=torch.uint8)
    media = MiniMaxH3EncoderMediaInput(
        task="ref2va", height=32, width=32, num_frames=5, latent_t=1, audio_t=1, videos=(frames,)
    )
    with reference_video_tile_batching(2):
        outer_batch = active_tile_batch.get()
        with pytest.raises(RuntimeError, match="checkpoint encode failed"):
            encode_media(media, video_vae=vae, audio_vae=None, emit_conditioning=False)
        assert active_tile_batch.get() is outer_batch
    assert (vae.model.tile_size, vae.model.tile_overlap_min) == (256, 64)

    edit = replace(media, task="t2va", videos=(), video_edit=frames)
    encode_media(edit, video_vae=vae, audio_vae=None, emit_conditioning=False)
    encode_media(media, video_vae=vae, audio_vae=None, emit_conditioning=False)
    assert observed == [(288, 16), (256, 64), (288, 16)]
