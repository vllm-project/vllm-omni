# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Facts about the published Kandinsky ImageSR 2.0 checkpoint used by several tests."""

import math
from collections.abc import Mapping
from typing import Any

import torch

BAKED_26 = (
    0.005,
    0.01,
    0.015,
    0.02,
    0.025,
    0.035,
    0.05,
    0.07,
    0.086,
    0.1,
    0.118,
    0.134,
    0.15,
    0.17,
    0.18,
    0.1885,
    0.207,
    0.21,
    0.2255,
    0.244,
    0.27,
    0.278,
    0.3,
    0.312,
    0.346,
    0.38,
)

REAL_TRANSFORMER_CONFIG: dict[str, Any] = {
    "_class_name": "KandinskyImageSRBakedTransformer3DModel",
    "in_visual_dim": 16,
    "out_visual_dim": 16,
    "time_dim": 512,
    "patch_size": [1, 2, 2],
    "model_dim": 2560,
    "ff_dim": 10240,
    "num_visual_blocks": 50,
    "axes_dims": [32, 48, 48],
    "visual_cond": False,
    "attention_type": "regular",
    "baked_timesteps": list(BAKED_26),
    "baked_latent_size": 128,
    "baked_visual_modulation": True,
}


def checkpoint_layout(config: Mapping[str, Any]) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return every checkpoint tensor name with its shape and stored dtype for a transformer config.

    The baked-modulation scheme stores a BF16 ``visual_modulation_table`` per block (707 tensors for the real
    config); the older module scheme stores an F32 ``visual_modulation.out_layer`` instead (757 tensors).
    """
    model_dim, time_dim, ff_dim = config["model_dim"], config["time_dim"], config["ff_dim"]
    num_timesteps = len(config["baked_timesteps"])
    head_dim = sum(config["axes_dims"])
    patch = math.prod(config["patch_size"])
    bf16, f32 = torch.bfloat16, torch.float32
    layout: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "time_embed_table": ((num_timesteps, time_dim), f32),
        "visual_embeddings.in_layer.weight": ((model_dim, patch * config["in_visual_dim"]), bf16),
        "visual_embeddings.in_layer.bias": ((model_dim,), bf16),
        "out_layer.modulation.out_layer.weight": ((2 * model_dim, time_dim), f32),
        "out_layer.modulation.out_layer.bias": ((2 * model_dim,), f32),
        "out_layer.out_layer.weight": ((patch * config["out_visual_dim"], model_dim), bf16),
        "out_layer.out_layer.bias": ((patch * config["out_visual_dim"],), bf16),
    }
    for index in range(config["num_visual_blocks"]):
        block = f"visual_transformer_blocks.{index}."
        layout[block + "xattn_bias_table"] = ((num_timesteps, model_dim), f32)
        if config.get("baked_visual_modulation", False):
            layout[block + "visual_modulation_table"] = ((num_timesteps, 6 * model_dim), bf16)
        else:
            layout[block + "visual_modulation.out_layer.weight"] = ((9 * model_dim, time_dim), f32)
            layout[block + "visual_modulation.out_layer.bias"] = ((9 * model_dim,), f32)
        for projection in ("to_query", "to_key", "to_value", "out_layer"):
            layout[block + f"self_attention.{projection}.weight"] = ((model_dim, model_dim), bf16)
            layout[block + f"self_attention.{projection}.bias"] = ((model_dim,), bf16)
        layout[block + "self_attention.query_norm.weight"] = ((head_dim,), bf16)
        layout[block + "self_attention.key_norm.weight"] = ((head_dim,), bf16)
        layout[block + "feed_forward.in_layer.weight"] = ((ff_dim, model_dim), bf16)
        layout[block + "feed_forward.out_layer.weight"] = ((model_dim, ff_dim), bf16)
    return layout
