# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Read the DiT config of a native ComfyUI-layout H3 file from its header."""

from collections.abc import Mapping
from typing import Any

from safetensors import safe_open

BASE_MODEL = "MiniMaxAI/MiniMax-H3"
BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"


def base_source(custom_pipeline_args: Mapping[str, Any] | None) -> tuple[str, str | None]:
    """Return the repository and revision that supply a single file's shared components.

    ``base_model`` (a Hub ID or a local tree containing ``FL2VA/``) defaults to
    the official release. ``base_revision`` defaults to the pinned release
    revision only when that default repository is used.
    """
    custom_args = custom_pipeline_args or {}
    model = custom_args.get("base_model", BASE_MODEL)
    revision = custom_args.get("base_revision")
    return model, BASE_REVISION if revision is None and model == BASE_MODEL else revision


def transformer_config(path: str) -> dict[str, Any]:
    """Derive the DiT config from tensor names and shapes; reject quantized files."""
    with safe_open(path, framework="pt") as checkpoint:
        shapes = {}
        for name in checkpoint.keys():
            tensor = checkpoint.get_slice(name)
            if (dtype := tensor.get_dtype()) not in {"BF16", "F16", "F32"}:
                raise ValueError(
                    f"MiniMax-H3 single-file loading supports only BF16/FP16/FP32 tensors; got {dtype} for {name}"
                )
            shapes[name] = tensor.get_shape()
    if "adaln_t_table" not in shapes:
        raise ValueError("MiniMax-H3 single-file loading needs the compressed AdaLN layout (adaln_t_table)")
    grid, width = shapes["adaln_t_table"]
    hidden_size, video_patch_dim = shapes["video_patch_proj.weight"]
    head_dim = shapes["blocks.0.attn.q_norm.weight"][0]
    return {
        "num_layers": len({name.split(".")[1] for name in shapes if name.startswith("blocks.")}),
        "token_refiner_num_layers": len(
            {name.split(".")[2] for name in shapes if name.startswith("token_refiner.blocks.")}
        ),
        "hidden_size": hidden_size,
        "num_attention_heads": shapes["blocks.0.attn.qkv_proj.weight"][0] // (3 * head_dim),
        "attention_head_dim": head_dim,
        "ffn_hidden_size": shapes["blocks.0.mlp.fc2.weight"][1],
        "latents_dim": video_patch_dim // 4,
        "audio_latents_dim": shapes["audio_patch_proj.weight"][1],
        "text_dim": shapes["condition_proj.weight"][1],
        "time_embed_dim": width,
        "adaln_curve_grid": grid,
        "adaln_out_features": 18 * hidden_size,
        "final_adaln_out_features": 2 * hidden_size,
        "rope_inv_freq_len": shapes["rope.inv_freq"][0],
    }
