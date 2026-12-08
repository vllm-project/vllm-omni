# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tencent's serialized PixelUMM FP8 decoder format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from safetensors import safe_open

if TYPE_CHECKING:
    from .decoder import PixelUMMArchitecture

BLOCK_SIZE = 128


def validate_fp8_checkpoint(path: Path, arch: PixelUMMArchitecture) -> None:
    """Check the manifest, tensor dtypes, and block geometry before allocating model weights."""
    h, intermediate = arch.hidden_size, arch.intermediate_size
    q = arch.num_heads * arch.head_dim
    projections = {
        "attn.q_proj": (q, h),
        "attn.o_proj": (h, q),
        "mlp.gate_proj": (intermediate, h),
        "mlp.up_proj": (intermediate, h),
        "mlp.down_proj": (h, intermediate),
    }
    expected = {
        f"decoder.layers.{i}.{name}": shape for i in range(arch.num_layers) for name, shape in projections.items()
    }
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        required = {
            "format": "pixelumm_fp8_bf16_single_v1",
            "block_size": str(BLOCK_SIZE),
            "weight_dtype": "float8_e4m3fn",
            "scale_dtype": "float32",
            "quantized_layers": str(len(expected)),
        }
        if any(metadata.get(key) != value for key, value in required.items()):
            raise ValueError("Unsupported PixelUMM FP8 checkpoint metadata")
        manifest = json.loads(metadata.get("quantized_source_keys", "[]"))
        source_keys = {name + ".weight" for name in expected}
        if (
            not isinstance(manifest, list)
            or len(manifest) != len(source_keys)
            or not all(isinstance(key, str) for key in manifest)
            or set(manifest) != source_keys
        ):
            raise ValueError("Incomplete or incompatible PixelUMM FP8 layer manifest")

        specs = {
            f"decoder.layers.{i}.attn.{kv}_proj.weight": ("BF16", (arch.num_kv_heads * arch.head_dim, h))
            for i in range(arch.num_layers)
            for kv in ("k", "v")
        }
        for name, (rows, cols) in expected.items():
            if rows % BLOCK_SIZE or cols % BLOCK_SIZE:
                raise ValueError(f"PixelUMM FP8 projection is not block aligned: {name}")
            specs[name + ".fp8_weight"] = ("F8_E4M3", (rows, cols))
            specs[name + ".fp8_scale"] = ("F32", (rows // BLOCK_SIZE, cols // BLOCK_SIZE))

        keys = set(checkpoint.keys())
        for key, (dtype, shape) in specs.items():
            if key not in keys:
                raise ValueError(f"Missing PixelUMM FP8 checkpoint tensor: {key}")
            tensor = checkpoint.get_slice(key)
            if tensor.get_dtype() != dtype or tuple(tensor.get_shape()) != shape:
                raise ValueError(f"Invalid PixelUMM FP8 dtype or shape: {key}")
        for key in keys - specs.keys():
            if key.startswith("encoder."):
                continue
            if (
                not key.startswith("decoder.")
                or key.endswith((".fp8_scale", ".fp8_weight"))
                or key in source_keys
                or checkpoint.get_slice(key).get_dtype() != "BF16"
            ):
                raise ValueError(f"Unexpected PixelUMM FP8 checkpoint tensor: {key}")
