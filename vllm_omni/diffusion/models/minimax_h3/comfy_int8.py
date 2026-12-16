# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 Comfy-Org INT8 ConvRot component files."""

import json
from pathlib import Path

from safetensors import safe_open

from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.quantization.convrot_config import SerializedConvRotInt8Config

MAX_METADATA_BYTES = 4096
H3_ROTATION_GROUPS = (64, 256)


def read_comfy_config(path: Path, *, is_encoder: bool) -> SerializedConvRotInt8Config:
    """Read small metadata tensors without materializing the weight matrices."""
    if not path.is_file() or path.suffix != ".safetensors" or any(c in path.name for c in "*?[]"):
        raise ValueError(f"Expected a single local Comfy .safetensors file, got {path}")
    modules: dict[str, int] = {}
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        for key in keys:
            if key.endswith(".weight") and checkpoint.get_slice(key).get_dtype() == "I8":
                if key.removesuffix(".weight") + ".comfy_quant" not in keys:
                    raise ValueError(f"Missing Comfy metadata for {key}")
            if not key.endswith(".comfy_quant"):
                continue
            prefix = key.removesuffix(".comfy_quant")
            marker = checkpoint.get_slice(key)
            shape = marker.get_shape()
            if marker.get_dtype() != "U8" or len(shape) != 1 or shape[0] > MAX_METADATA_BYTES:
                raise ValueError(f"Invalid Comfy metadata for {prefix}")
            metadata = json.loads(bytes(checkpoint.get_tensor(key).tolist()))
            if not isinstance(metadata, dict) or not {prefix + ".weight", prefix + ".weight_scale"} <= keys:
                raise ValueError(f"Incomplete Comfy INT8 layer {prefix}")
            group = metadata.get("convrot_groupsize")
            if metadata.get("format") != "int8_tensorwise" or metadata.get("convrot") is not True:
                raise ValueError(f"Expected INT8 ConvRot for {prefix}")
            weight = checkpoint.get_slice(prefix + ".weight")
            scale = checkpoint.get_slice(prefix + ".weight_scale")
            rows, width = weight.get_shape()
            if weight.get_dtype() != "I8" or scale.get_dtype() != "F32" or scale.get_shape() != [rows, 1]:
                raise ValueError(f"Expected INT8 weights with per-row FP32 scales for {prefix}")
            if not isinstance(group, int) or group not in H3_ROTATION_GROUPS or width % group:
                raise ValueError(f"Invalid H3 ConvRot group size for {prefix}")
            if is_encoder:
                if not prefix.startswith("model.layers."):
                    raise ValueError(f"Expected a Comfy Qwen3-VL text layer, got {prefix}")
                mapped = MiniMaxH3Qwen3VLEncoder.map_weight_name(prefix + ".weight", is_comfy=True)
                if mapped is None:
                    raise ValueError(f"Unknown Comfy encoder layer {prefix}")
                prefix = "text_encoder." + mapped[0].removesuffix(".weight")
            if modules.setdefault(prefix, group) != group:
                raise ValueError(f"Inconsistent ConvRot groups in fused module {prefix}")
        if not is_encoder and "blocks.0.adaln_proj.linear" not in modules:
            raise ValueError("Expected quantized AdaLN in the unpruned H3 DiT")
        if not modules:
            raise ValueError(f"No Comfy INT8 ConvRot layers in {path}")
    return SerializedConvRotInt8Config(modules)
