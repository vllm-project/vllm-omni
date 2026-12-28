# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load the official Realization checkpoint VAEs, preserving duplex decode precision."""

from pathlib import Path

import torch

from vllm_omni.diffusion.models.minimax_h3.vae import (
    _load_component_config,
    _load_remote_component,
)


def load_codec(kind, root, *, trust_remote_code):
    # Use the official loader without its FP16/uint8 whole-video transforms:
    # duplex uses BF16 temporal decoding and owns the 17-frame output clock.
    path = str(Path(root) / f"{kind}_vae")
    config = _load_component_config(path)
    if kind == "audio":
        from diffusers import AutoencoderKLMiniMaxH3Audio

        with torch.device("cpu"):
            model = AutoencoderKLMiniMaxH3Audio.from_pretrained(path)
    else:
        model = _load_remote_component(path, config, trust_remote_code=trust_remote_code).model
    for name in ("latents_mean", "latents_std"):
        buffer_name = f"duo_{name}" if kind == "audio" else name
        model.register_buffer(buffer_name, torch.tensor(config[name], dtype=torch.float32), persistent=False)
    model = model.float().eval().requires_grad_(False)
    if kind == "video":
        model.parallel_tiling = False
    return model


def cache_bf16_decoder_weights(model):
    """Keep the same rounded linears that BF16 autocast recreates per block."""
    from vllm_omni.diffusion.models.minimax_h3.ops.vae import _decoder_block_linears

    for linear in _decoder_block_linears(model.decoder):
        linear.to(dtype=torch.bfloat16)
