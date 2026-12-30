# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepack the released MAGI-2 BF16 checkpoint for single-GPU streaming.

Run on a Blackwell GPU with FlashInfer's multi_head_latent_moe installed.

    python -m vllm_omni.diffusion.models.magi2.pack_nvfp4 /models/MAGI-2 /ssd/packed

The source can also be the base/ directory. Only routed experts are quantized.
Keep the original checkpoint for the text encoder, codecs and other components.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .configuration import Magi2Config
from .layers.cuda.flashinfer_moe import require_flashinfer
from .layers.cuda.nvfp4_stream import PAIR_LAYOUT, expert_metadata

_CONFIG = Magi2Config()
_INDEX = "model.safetensors.index.json"
_STATS = "audio_latent_stats.safetensors"


def _expert_header(pairs: int) -> bytes:
    """Place all FP32 bounds before the page-aligned expert matrices."""
    header: dict[str, object] = {"__metadata__": expert_metadata()}
    offset = 0
    for parts in ((4,), (0, 1, 2, 3)):
        for pair in range(pairs):
            for part in parts:
                shape, dtype, tag = PAIR_LAYOUT[part]
                end = offset + math.prod(shape) * dtype.itemsize
                header[f"{pair}.{part}"] = {"dtype": tag, "shape": shape, "data_offsets": [offset, end]}
                offset = end
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-(8 + len(data) + pairs * 4) % 4096)
    return struct.pack("<Q", len(data)) + data


def _pack_layer(shard: safe_open, prefix: str, path: Path, device: torch.device, prepare: Callable) -> None:
    moe = _CONFIG.moe
    pairs = moe.num_heads // 2
    rows = 2 * moe.num_experts
    dim = _CONFIG.moe_width // moe.num_heads
    inter = moe.expert_intermediate_size
    gate_up = shard.get_slice(prefix + "W_gate_up")
    down = shard.get_slice(prefix + "W_down")
    router = shard.get_slice(prefix + "router.weight")
    for source, shape, dtype in (
        (gate_up, [pairs * rows, 2 * inter, dim], "BF16"),
        (down, [pairs * rows, dim, inter], "BF16"),
        (router, [pairs * rows, dim], "F32"),
        (shard.get_slice(prefix + "router.expert_bias"), [pairs * rows], "F32"),
    ):
        if source.get_shape() != shape or source.get_dtype() != dtype:
            raise ValueError(f"Expected MAGI-2 {dtype} {shape} in {prefix}")

    with path.open("xb") as out:
        out.write(_expert_header(pairs))
        bounds_start = out.tell()
        out.seek(bounds_start + pairs * 4)
        bounds = []
        for pair in range(pairs):
            span = slice(pair * rows, (pair + 1) * rows)
            gate, up = gate_up[span].to(device).chunk(2, dim=1)
            proj = down[span].to(device)
            route = router[span].view(2, moe.num_experts, dim).to(device)
            tensors = prepare(gate.mT, up.mT, proj.mT, route, quantization="nvfp4").experts
            for tensor, (packed_shape, packed_dtype, _) in zip(tensors, PAIR_LAYOUT, strict=True):
                if tensor.shape != packed_shape or tensor.dtype != packed_dtype:
                    raise ValueError(f"Unexpected FlashInfer NVFP4 layout in {prefix}pair {pair}")
            bound = tensors[-1].item()
            if not 0 <= bound < math.inf:
                raise ValueError(f"Invalid FlashInfer NVFP4 bound in {prefix}pair {pair}")
            bounds.append(bound)
            for matrix in tensors[:-1]:
                out.write(memoryview(matrix.contiguous().cpu().view(torch.uint8).numpy()).cast("B"))
            del tensors, gate, up, proj
        out.seek(bounds_start)
        out.write(struct.pack(f"<{pairs}f", *bounds))


@torch.inference_mode()
def pack_checkpoint(source: Path, dest: Path, *, device: torch.device) -> None:
    """Publish dense/ and experts/ together after all layers pack successfully."""
    if not (source / _INDEX).is_file():
        source = source / "base"
    index = json.loads((source / _INDEX).read_text())
    weights = index["weight_map"]
    for name in set(weights.values()):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid MAGI-2 shard name {name!r}")

    layers: dict[str, list[tuple[int, str]]] = defaultdict(list)
    dense_map = weights.copy()
    for layer in _CONFIG.moe.layers:
        prefix = f"block.layers.{layer}.mlp.moe_mlp."
        name = weights.get(prefix + "router.weight")
        if not name or any(weights.get(prefix + key) != name for key in ("W_gate_up", "W_down", "router.expert_bias")):
            raise ValueError(f"Expected the released BF16 MAGI-2 expert and router shard for layer {layer}")
        layers[name].append((layer, prefix))
        del dense_map[prefix + "W_gate_up"], dense_map[prefix + "W_down"]

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise FileExistsError(f"Refusing to overwrite a nonempty or invalid MAGI-2 cache destination: {dest}")
    prepare, _ = require_flashinfer()
    with TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as staging:
        root = Path(staging)
        dense = root / "dense"
        experts = root / "experts"
        dense.mkdir()
        experts.mkdir()
        shutil.copyfile(source / _STATS, dense / _STATS)
        for name in sorted(set(weights.values())):
            with safe_open(source / name, framework="pt") as shard:
                tensors = {key: shard.get_tensor(key) for key, file in dense_map.items() if file == name}
                save_file(tensors, dense / name, metadata=shard.metadata())
                del tensors
                for layer, prefix in layers[name]:
                    _pack_layer(shard, prefix, experts / f"layer-{layer:02}.safetensors", device, prepare)
                    print(f"Packed MAGI-2 NVFP4 layer {layer:02}", flush=True)
        (dense / _INDEX).write_text(json.dumps({"weight_map": dense_map}))
        root.rename(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Released MAGI-2 model root or base/ directory")
    parser.add_argument("dest", type=Path, help="Output directory for dense/ and experts/")
    parser.add_argument("--device", default="cuda", type=torch.device, help="Blackwell CUDA device (default cuda)")
    args = parser.parse_args()
    pack_checkpoint(args.source, args.dest, device=args.device)


if __name__ == "__main__":
    main()
