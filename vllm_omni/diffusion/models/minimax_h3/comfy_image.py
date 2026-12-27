# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ComfyUI MiniMax-H3-Image projections backed by CPU-mapped checkpoint tensors."""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from vllm import _custom_ops as ops

from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.quantization.convrot_config import regular_hadamard, rotate

ROTATION_SIZE = 256
GROUP_SIZE = 16
Int8Shard = tuple[torch.Tensor, torch.Tensor]
W4A8Shard = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class Curve(nn.Module):
    """Interpolate the checkpoint's post-activation AdaLN coordinates."""

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("table", table.float())

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        pos = t.float().clamp(0, 1) * (len(self.table) - 1)
        left = pos.long().clamp_max(len(self.table) - 2)
        return torch.lerp(self.table[left], self.table[left + 1], (pos - left).unsqueeze(-1))


@lru_cache(maxsize=4)
def rotation(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return regular_hadamard(ROTATION_SIZE).to(device=device, dtype=dtype)


def unpack(packed: torch.Tensor, relative: torch.Tensor, book: torch.Tensor) -> torch.Tensor:
    """Decode low nibble first and restore the grouped INT8 grid."""
    codes = torch.stack((packed & 15, (packed >> 4) & 15), -1).reshape(*relative.shape, GROUP_SIZE)
    values = book[codes.int()] * relative.float().unsqueeze(-1)
    return values.flatten(1).round_().clamp_(-127, 127).to(torch.int8)


class ComfyMethod:
    """Stage a projection at a time, preserving the encoder's fused shard order."""

    def __init__(self, shards: list[Int8Shard | W4A8Shard]) -> None:
        self.shards = shards

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        flat = rotate(x.reshape(-1, x.size(-1)), rotation(x.device, x.dtype)).float()
        scale = flat.abs().amax(1, keepdim=True).clamp_min_(1e-12) / 127
        q = (flat / scale).round().clamp_(-127, 127).to(torch.int8)
        outputs = []
        for shard in self.shards:
            weight = shard[0].to(x.device)
            channel = shard[1].to(x.device)
            if len(shard) == 4:
                weight = unpack(weight, shard[2].to(x.device), shard[3].to(x.device))
            if x.device.type == "cuda":
                y = ops.cutlass_scaled_mm(q, weight.t(), scale, channel, x.dtype, None)
            elif x.device.type == "npu":
                import torch_npu

                y = torch_npu.npu_quant_matmul(
                    q, weight.t(), channel, pertoken_scale=scale.flatten(), output_dtype=x.dtype
                )
            else:
                y = (nn.functional.linear(q.float(), weight.float()) * scale * channel).to(x.dtype)
            outputs.append(y)
        projected = outputs[0] if len(outputs) == 1 else torch.cat(outputs, -1)
        projected = projected.reshape(*x.shape[:-1], -1)
        return projected if bias is None else projected + bias


def bind(
    module: nn.Module, reader: safe_open, sources: list[str], dit: bool = False, *, expand_scales: bool = False
) -> None:
    """Replace the empty dense parameter with mapped quantized weights before device placement."""
    rows, cols = module.weight.shape
    shards: list[Int8Shard | W4A8Shard] = []
    for source in sources:
        spec = json.loads(bytes(reader.get_tensor(f"{source}.comfy_quant").tolist()))
        weight = reader.get_tensor(f"{source}.weight")
        if weight.dtype != torch.int8 or weight.ndim != 2 or cols % ROTATION_SIZE:
            raise ValueError(f"Invalid Comfy projection {source} for ConvRot group size {ROTATION_SIZE}")
        if dit:
            channel = reader.get_tensor(f"{source}.weight_s_channel")
            relative = reader.get_tensor(f"{source}.weight_s_rel")
            book = reader.get_tensor(f"{source}.weight_codebook")
            if (
                spec.get("format") != "asym_w4a8_int8"
                or weight.size(1) * 2 != cols
                or relative.shape != (weight.size(0), cols // GROUP_SIZE)
                or relative.dtype != torch.float8_e4m3fn
                or book.shape != (16,)
                or book.dtype != torch.float32
            ):
                raise ValueError(f"Invalid Comfy W4A8 projection {source}")
            if expand_scales:
                relative = relative.float()
            shards.append((weight, channel, relative, book))
        else:
            channel = reader.get_tensor(f"{source}.weight_scale").flatten()
            if (
                spec != {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": ROTATION_SIZE}
                or weight.size(1) != cols
            ):
                raise ValueError(f"Invalid Comfy INT8 ConvRot projection {source}")
            shards.append((weight, channel))
        if channel.dtype != torch.float32 or channel.shape != (weight.size(0),):
            raise ValueError(f"Invalid Comfy channel scales for {source}")
    if sum(shard[0].size(0) for shard in shards) != rows:
        raise ValueError(f"Incompatible Comfy output rows for {sources}")
    module.weight = None
    module.quant_method = ComfyMethod(shards)


def expand_pdd_heads(tensor: torch.Tensor, steps: int) -> torch.Tensor:
    rows = tensor.float().unflatten(0, (steps, -1))
    return torch.cat((rows[:1], rows[:1] + rows[1:]))


def install(
    dit: MiniMaxH3DiTModel, encoder: MiniMaxH3Qwen3VLEncoder, root: Path, device: torch.device, steps: int
) -> None:
    with safe_open(root / "transformer/model.safetensors", framework="pt", device="cpu") as reader:
        table = reader.get_tensor("adaln_t_table")
        if table.ndim != 2 or table.size(0) < 2 or table.size(1) != dit.arch.time_embed_dim:
            raise ValueError("Comfy AdaLN table must have at least two rows of width time_embed_dim")
        dit.time_embedder = Curve(table)
        for block in [*dit.blocks, dit.final_layer]:
            block.adaln_proj.curve_input = True
        for i in range(len(dit.blocks)):
            for part in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                path = f"blocks.{i}.{part}"
                bind(dit.get_submodule(path), reader, [path], dit=True, expand_scales=device.type == "npu")
        heads = {
            f"video_out.{k}": expand_pdd_heads(reader.get_tensor(f"final_layer.video_out.{k}"), steps)
            for k in ("weight", "bias")
        }
        dit.to(device)
        dit.final_layer.check_fused_pdd_heads(heads)
        dit.final_layer.set_fused_pdd_heads(heads)
    with safe_open(root / "text_encoder/model.safetensors", framework="pt", device="cpu") as reader:
        for i, layer in enumerate(encoder.text_model.layers):
            for name, parts in (
                ("self_attn.qkv_proj", ["q_proj", "k_proj", "v_proj"]),
                ("self_attn.o_proj", ["o_proj"]),
                ("mlp.gate_up_proj", ["gate_proj", "up_proj"]),
                ("mlp.down_proj", ["down_proj"]),
            ):
                prefix = f"model.layers.{i}." + name.split(".")[0] + "."
                bind(layer.get_submodule(name), reader, [prefix + p for p in parts])


def remaining(root: Path, component: str, steps: int) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield only the dense tensors consumed by the standard component loaders."""
    with safe_open(root / component / "model.safetensors", framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        for key in sorted(keys):
            if key.startswith("final_layer.video_out."):
                yield key, reader.get_tensor(key).unflatten(0, (steps, -1))[0]
                continue
            if key == "adaln_t_table" or ".comfy_attention." in key:
                continue
            if key.rsplit(".", 1)[0] + ".comfy_quant" in keys:
                continue
            if component == "text_encoder":
                name = (
                    "model." + key if key.startswith("visual.") else key.replace("model.", "model.language_model.", 1)
                )
            else:
                name = key
            yield name, reader.get_tensor(key)
