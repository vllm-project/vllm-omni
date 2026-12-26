# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the SherryOmni backbone layout before allocating native model state."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from safetensors import safe_open

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def acoustic_key(name: str) -> str | None:
    """Map original FastConformer and SherryOmni weights; exclude ASR decoder and CTC."""
    if name.startswith("project."):
        return "projector." + name
    if name.startswith("deltas."):
        _, index, suffix = name.split(".", 2)
        layer, proj = divmod(int(index), 4)
        if not 0 <= layer < 48 or suffix not in {"a.weight", "b.weight"}:
            raise ValueError(f"Unexpected acoustic adapter {name}")
        return f"encoder.layers.{layer}.self_attn.{PROJECTIONS[proj]}.{suffix}"
    if not name.startswith("encoder."):
        return None
    for src, dst in (
        ("pre_encode.conv.", "subsampler.layers."),
        ("pre_encode.out.", "subsampler.linear."),
        ("final_norm.", "out_norm."),
        (".conv.batch_norm.", ".conv.norm."),
    ):
        name = name.replace(src, dst)
    for src, dst in zip(("q", "k", "v", "out"), PROJECTIONS, strict=True):
        name = name.replace(f".self_attn.linear_{src}.", f".self_attn.{dst}.base.")
    return name


def validate_thinker(shapes: Mapping[str, Sequence[int]]) -> None:
    expected = {"lm_head.weight": (248320, 2048), "model.embed_tokens.weight": (248320, 2048)}
    for i in range(40):
        prefix = f"model.layers.{i}.mlp.experts."
        expected[prefix + "gate_up_proj"] = (256, 1024, 2048)
        expected[prefix + "down_proj"] = (256, 2048, 512)
    for i in range(128):
        expected[f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"] = (1250028, 128)
    for name, shape in expected.items():
        if tuple(shapes.get(name, ())) != shape:
            raise ValueError(f"Expected shape {shape} for {name}, got {shapes.get(name)}")


def inspect_thinker(root: Path) -> dict[str, str]:
    """Read only Safetensors headers, retaining the native PLE shard names."""
    shapes = {}
    files = {}
    for path in sorted(root.glob("*.safetensors")):
        with safe_open(path, framework="pt") as shard:
            for name in shard.keys():
                if name in shapes:
                    raise ValueError(f"Duplicate thinker weight: {name}")
                tensor = shard.get_slice(name)
                shapes[name] = tensor.get_shape()
                files[name] = path.name
    validate_thinker(shapes)
    return files
