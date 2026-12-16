# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 Comfy-Org INT8 ConvRot component files."""

import json
from pathlib import Path

from safetensors import safe_open

from vllm_omni.quantization.convrot_config import SerializedConvRotInt8Config


def comfy_encoder_name(name: str) -> str:
    if name.startswith("visual."):
        return "model." + name
    if name.startswith("model."):
        return "model.language_model." + name.removeprefix("model.")
    return name


def read_comfy_config(path: Path, *, encoder: bool) -> SerializedConvRotInt8Config:
    """Read small metadata tensors without materializing the weight matrices."""
    from .encoder import MiniMaxH3Qwen3VLEncoder

    if not path.is_file() or path.suffix != ".safetensors" or any(c in path.name for c in "*?[]"):
        raise ValueError(f"Expected a single local Comfy .safetensors file, got {path}")
    modules: dict[str, int] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if not encoder and "blocks.0.adaln_proj.linear.weight" not in keys:
            raise ValueError("Expected unpruned H3 DiT with AdaLN projections")
        for key in keys:
            if not key.endswith(".comfy_quant"):
                continue
            prefix = key.removesuffix(".comfy_quant")
            marker = f.get_slice(key)
            if marker.get_dtype() != "U8" or len(marker.get_shape()) != 1 or marker.get_shape()[0] > 4096:
                raise ValueError(f"Invalid Comfy metadata for {prefix}")
            metadata = json.loads(bytes(f.get_tensor(key).tolist()))
            if not isinstance(metadata, dict) or not {prefix + ".weight", prefix + ".weight_scale"} <= keys:
                raise ValueError(f"Incomplete Comfy INT8 layer {prefix}")
            group = metadata.get("convrot_groupsize")
            if metadata.get("format") != "int8_tensorwise" or metadata.get("convrot") is not True:
                raise ValueError(f"Expected INT8 ConvRot for {prefix}")
            weight = f.get_slice(prefix + ".weight")
            scale = f.get_slice(prefix + ".weight_scale")
            rows, width = weight.get_shape()
            if weight.get_dtype() != "I8" or scale.get_dtype() != "F32" or scale.get_shape() != [rows, 1]:
                raise ValueError(f"Expected INT8 weights with per-row FP32 scales for {prefix}")
            if not isinstance(group, int) or group not in (64, 256) or width % group:
                raise ValueError(f"Invalid H3 ConvRot group size for {prefix}")
            if encoder:
                if not prefix.startswith("model.layers."):
                    raise ValueError(f"Expected a Comfy Qwen3-VL text layer, got {prefix}")
                mapped = MiniMaxH3Qwen3VLEncoder._map_weight_name(comfy_encoder_name(prefix + ".weight"))
                if mapped is None:
                    raise ValueError(f"Unknown Comfy encoder layer {prefix}")
                prefix = "text_encoder." + mapped[0].removesuffix(".weight")
            if modules.setdefault(prefix, group) != group:
                raise ValueError(f"Inconsistent ConvRot groups in fused module {prefix}")
        if not encoder and "blocks.0.adaln_proj.linear" not in modules:
            raise ValueError("Expected quantized AdaLN in the unpruned H3 DiT")
        if not modules:
            raise ValueError(f"No Comfy INT8 ConvRot layers in {path}")
        for key in keys:
            if key.endswith(".weight") and f.get_slice(key).get_dtype() == "I8":
                if key.removesuffix(".weight") + ".comfy_quant" not in keys:
                    raise ValueError(f"Missing Comfy metadata for {key}")
    return SerializedConvRotInt8Config(modules)
