# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A tiny random Kandinsky ImageSR bundle in the published layout, for CPU and smoke tests."""

import json
from pathlib import Path
from typing import Any

import torch
from diffusers import AutoencoderKL
from safetensors.torch import save

from tests.diffusion.models.kandinsky_image_sr_omni.checkpoint_layout import BAKED_26, checkpoint_layout

TINY_TRANSFORMER_CONFIG: dict[str, Any] = {
    "_class_name": "KandinskyImageSRBakedTransformer3DModel",
    "in_visual_dim": 16,
    "out_visual_dim": 16,
    "time_dim": 16,
    "patch_size": [1, 2, 2],
    "model_dim": 32,
    "ff_dim": 64,
    "num_visual_blocks": 2,
    "axes_dims": [4, 6, 6],
    "baked_latent_size": 8,
    "baked_timesteps": list(BAKED_26),
    "visual_cond": False,
    "attention_type": "regular",
    "baked_visual_modulation": True,
}

TINY_MODEL_INDEX: dict[str, Any] = {
    "_class_name": "KandinskyImageSRPipeline",
    "_diffusers_version": "0.41.0",
    "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKL"],
    "upscale_factors": [1, 2, 4],
    "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244},
    "tile_size": 64,
    "overlap": 0.25,
    "text_sequence_length": 4,
    "scale_factor": [1.0, 1.0, 1.0],
}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with open(path, "x") as handle:
        json.dump(data, handle, indent=2)


def write_tiny_bundle(
    dst: Path,
    *,
    baked_visual_modulation: bool,
    seed: int = 0,
    model_index_overrides: dict[str, Any] | None = None,
) -> Path:
    """Write a random tiny bundle into the new folder ``dst`` and return it.

    The transformer has every tensor of ``checkpoint_layout`` drawn from N(0, 0.02) in its published dtype; the VAE
    is a 4-level ``AutoencoderKL`` (8x down-sampling, 16 latent channels), so a 64-pixel tile maps to the 8x8 baked
    latent. Existing paths are never overwritten.
    """
    dst.mkdir(parents=True)
    (dst / "transformer").mkdir()
    transformer_config = {**TINY_TRANSFORMER_CONFIG, "baked_visual_modulation": baked_visual_modulation}
    _write_json(dst / "transformer" / "config.json", transformer_config)
    generator = torch.Generator().manual_seed(seed)
    tensors = {
        name: (0.02 * torch.randn(shape, generator=generator)).to(dtype)
        for name, (shape, dtype) in checkpoint_layout(transformer_config).items()
    }
    with open(dst / "transformer" / "diffusion_pytorch_model.safetensors", "xb") as handle:
        handle.write(save(tensors))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(8, 8, 8, 8),
            layers_per_block=1,
            latent_channels=16,
            norm_num_groups=4,
            sample_size=64,
            scaling_factor=0.3611,
            shift_factor=0.1159,
            use_quant_conv=False,
            use_post_quant_conv=False,
        )
    vae.save_pretrained(dst / "vae")
    _write_json(dst / "model_index.json", {**TINY_MODEL_INDEX, **(model_index_overrides or {})})
    return dst
