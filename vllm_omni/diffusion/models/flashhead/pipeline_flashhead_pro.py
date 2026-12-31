# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FlashHead Pro with the original Wan 2.1 VAE and 28-frame output chunks."""

from pathlib import Path

import torch
from diffusers import AutoencoderKLWan
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.flashhead.conditioning import FPS, SAMPLE_RATE
from vllm_omni.diffusion.models.flashhead.pipeline_flashhead import (
    FlashHeadLitePipeline,
    get_flashhead_pre_process_func,
)
from vllm_omni.transformers_utils.repo_utils import hf_api

__all__ = ["FlashHeadProPipeline", "get_flashhead_pre_process_func"]


class FlashHeadProPipeline(FlashHeadLitePipeline):
    transformer_folder = "Model_Pro"
    spatial_stride = 16
    motion_frames = 5
    num_latent_frames = 9
    chunk_samples = 28 * SAMPLE_RATE // FPS

    def _load_vae(self, od_config: OmniDiffusionConfig) -> AutoencoderKLWan:
        model = od_config.model
        filename = "VAE_Wan/Wan2.1_VAE.pth"
        path = (
            Path(model) / filename
            if Path(model).is_dir()
            else hf_api().hf_hub_download(model, filename, revision=od_config.revision)
        )
        weights = torch.load(path, map_location="cpu", weights_only=True)
        with torch.device("meta"):
            vae = AutoencoderKLWan()
        vae.load_state_dict(convert_wan_vae_to_diffusers(weights), strict=True, assign=True)
        # The Wan checkpoint stores normalization statistics in its config.
        vae.latents_mean = torch.tensor(vae.config.latents_mean, device=self.device, dtype=od_config.dtype)
        vae.inv_std = 1.0 / torch.tensor(vae.config.latents_std, device=self.device, dtype=od_config.dtype)
        return vae.to(dtype=od_config.dtype)

    def _encode(self, frames: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        # Wan uses the posterior mean for both the reference and motion history.
        z = self.vae.encode(frames).latent_dist.mode()
        return (z - self.vae.latents_mean.view(1, -1, 1, 1, 1)) * self.vae.inv_std.view(1, -1, 1, 1, 1)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        latents = z / self.vae.inv_std.view(1, -1, 1, 1, 1) + self.vae.latents_mean.view(1, -1, 1, 1, 1)
        return self.vae.decode(latents).sample
