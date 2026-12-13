# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Comfy-Org pruned FL2VA checkpoint layout."""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

TABLE_SHAPE = (1025, 8)
FP8 = torch.float8_e4m3fn


class ComfyTimeTable(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.empty(TABLE_SHAPE, dtype=torch.float32), requires_grad=False)

    def forward(self, time: Tensor) -> Tensor:
        last = self.table.shape[0] - 1
        position = time.float().clamp(0, 1) * last
        lower = position.long()
        upper = (lower + 1).clamp_max(last)
        return torch.lerp(self.table[lower], self.table[upper], (position - lower).unsqueeze(-1))


class ComfyAdaLN(nn.Linear):
    """The pruned table already encodes the time MLP activation."""

    def __init__(self, out_features: int) -> None:
        super().__init__(TABLE_SHAPE[1], out_features, dtype=torch.float32)

    def forward(self, embedding: Tensor) -> Tensor:
        return super().forward(embedding.float()).to(torch.bfloat16)


class ComfyFP8Checkpoint:
    def __init__(self, path: Path, base: Path) -> None:
        if not path.is_file() or path.suffix != ".safetensors":
            raise ValueError("minimax_h3_comfy_fp8_path must point to a local .safetensors file")
        self.path = path
        with safe_open(path, framework="pt") as checkpoint:
            if (
                "adaln_t_table" not in checkpoint.keys()
                or tuple(checkpoint.get_slice("adaln_t_table").get_shape()) != TABLE_SHAPE
            ):
                raise ValueError("Expected a pruned Comfy FL2VA checkpoint with a 1025 x 8 adaln_t_table")

        index = json.loads((base / "model.safetensors.index.json").read_text())
        with safe_open(base / index["weight_map"]["rope.inv_freq"], framework="pt") as shard:
            self.rope = shard.get_tensor("rope.inv_freq")

    def adapt(self, weights: Iterable[tuple[str, Tensor]]) -> Iterator[tuple[str, Tensor]]:
        yield "rope.inv_freq", self.rope
        with safe_open(self.path, framework="pt") as checkpoint:
            for name, tensor in weights:
                if name.endswith(".comfy_quant"):
                    continue
                if name == "adaln_t_table":
                    yield "time_embedder.table", tensor
                elif name.startswith("blocks.") and name.endswith(".mlp.fc2.weight_scale"):
                    continue
                elif name.startswith("blocks.") and name.endswith(".mlp.fc2.weight"):
                    if tensor.dtype != FP8:
                        raise ValueError(f"Expected E4M3 FP8 for {name}, got {tensor.dtype}")
                    scale = checkpoint.get_tensor(f"{name}_scale")
                    yield name, (tensor.float() * scale).to(torch.bfloat16)
                elif name.endswith((".weight_scale", ".input_scale")):
                    module, _, scale_name = name.rpartition(".")
                    yield f"{module}.comfy_{scale_name}", tensor.reshape(1)
                elif name.startswith("blocks.") and name.endswith(
                    (".attn.qkv_proj.weight", ".attn.out_proj.weight", ".mlp.fc1.weight")
                ):
                    if tensor.dtype != FP8:
                        raise ValueError(f"Expected E4M3 FP8 for {name}, got {tensor.dtype}")
                    yield name, tensor.view(torch.uint8)
                else:
                    yield name, tensor
