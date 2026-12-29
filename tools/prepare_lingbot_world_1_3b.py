# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

from safetensors import safe_open

_INDEX = "diffusion_pytorch_model.safetensors.index.json"


def prepare_checkpoint(dit: Path, shared: Path, output: Path) -> None:
    """Link the native 1.3B DiT and shared 14B Diffusers assets into a new model directory."""
    dit = dit.resolve(strict=True)
    shared = shared.resolve(strict=True)
    model_index = shared / "model_index.json"
    if json.loads(model_index.read_text())["_class_name"] != "LingBotWorldCausalDMDPipeline":
        raise ValueError(f"Expected a LingBot World causal-fast Diffusers checkpoint at {shared}")
    components = ("scheduler", "text_encoder", "tokenizer", "vae")
    for name in components:
        if not (shared / name).is_dir():
            raise FileNotFoundError(shared / name)

    template = shared / "transformer"
    config = json.loads((template / "config.json").read_text())
    config.update(num_layers=30, num_attention_heads=12, ffn_dim=8960)
    reference = json.loads((template / _INDEX).read_text())["weight_map"]
    expected = {
        key for key in reference if not key.startswith("blocks.") or int(key.split(".")[1]) < config["num_layers"]
    }
    index = dit / "model.safetensors.index.json"
    weights = json.loads(index.read_text())["weight_map"]
    if not weights or weights.keys() != expected:
        raise ValueError(f"Unexpected 1.3B tensor names in {index}: {sorted(weights.keys() ^ expected)}")
    shards = sorted(set(weights.values()))
    for name in shards:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard filename: {name!r}")
        with safe_open(dit / name, framework="np") as shard:
            if set(shard.keys()) != {key for key, filename in weights.items() if filename == name}:
                raise ValueError(f"Tensor names in {name} do not match {index}")
            if weights["patch_embedding.weight"] == name:
                shape = shard.get_slice("patch_embedding.weight").get_shape()
                if shape != [1536, 36, 1, 2, 2]:
                    raise ValueError(f"Expected the 1.3B patch embedding in {name}, got shape {shape}")

    with ExitStack() as rollback:
        output.mkdir(parents=True)
        rollback.callback(shutil.rmtree, output)
        for name in components:
            (output / name).symlink_to(shared / name, target_is_directory=True)
        transformer = output / "transformer"
        transformer.mkdir()
        (transformer / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (transformer / _INDEX).symlink_to(index)
        for name in shards:
            (transformer / name).symlink_to(dit / name)
        (output / "model_index.json").symlink_to(model_index)
        rollback.pop_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=prepare_checkpoint.__doc__)
    parser.add_argument("--dit", type=Path, required=True, help="Native LingBot World 1.3B causal-fast directory")
    parser.add_argument("--shared", type=Path, required=True, help="LingBot World 14B causal-fast Diffusers directory")
    parser.add_argument("--output", type=Path, required=True, help="New local Diffusers directory to create")
    args = parser.parse_args()
    prepare_checkpoint(args.dit, args.shared, args.output)
