# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/weights.py).
"""Load Vidu S3 transformer and video VAE checkpoints from a local snapshot."""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import regex as re
import torch
from safetensors import safe_open
from torch import nn


def compile_parameter_name_mapping(rules: dict[str, str]):
    """Compile regex rename rules into a single ``re.sub`` chain."""

    compiled = [(re.compile(pattern), replacement) for pattern, replacement in rules.items()]

    def map_key(key: str) -> str:
        for pattern, replacement in compiled:
            if pattern.search(key):
                key = pattern.sub(replacement, key, count=1)
        return key

    return map_key


def load_vidu_s3_vae_weights(teacher: Path, student: Path) -> dict[str, torch.Tensor]:
    """Map the released Wan2.2 encoder and LightVAE EMA decoder onto AutoencoderKLWan."""
    map_key = compile_parameter_name_mapping(
        {
            r"^conv1\.": "quant_conv.",
            r"^conv2\.": "post_quant_conv.",
            r"^(encoder|decoder)\.conv1\.": r"\1.conv_in.",
            r"^(encoder|decoder)\.head\.0\.": r"\1.norm_out.",
            r"^(encoder|decoder)\.head\.2\.": r"\1.conv_out.",
            r"^(encoder|decoder)\.middle\.0\.": r"\1.mid_block.resnets.0.",
            r"^(encoder|decoder)\.middle\.1\.": r"\1.mid_block.attentions.0.",
            r"^(encoder|decoder)\.middle\.2\.": r"\1.mid_block.resnets.1.",
            r"^encoder\.downsamples\.(\d+)\.downsamples\.\d+\.(resample|time_conv)\.": r"encoder.down_blocks.\1.downsampler.\2.",  # noqa: E501
            r"^decoder\.upsamples\.(\d+)\.upsamples\.\d+\.(resample|time_conv)\.": r"decoder.up_blocks.\1.upsampler.\2.",  # noqa: E501
            r"^encoder\.downsamples\.(\d+)\.downsamples\.(\d+)\.": r"encoder.down_blocks.\1.resnets.\2.",
            r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.": r"decoder.up_blocks.\1.resnets.\2.",
            r"^(.*\.resnets\.\d+)\.shortcut\.": r"\1.conv_shortcut.",
            r"^(.*\.resnets\.\d+)\.residual\.0\.": r"\1.norm1.",
            r"^(.*\.resnets\.\d+)\.residual\.2\.": r"\1.conv1.",
            r"^(.*\.resnets\.\d+)\.residual\.3\.": r"\1.norm2.",
            r"^(.*\.resnets\.\d+)\.residual\.6\.": r"\1.conv2.",
        }
    )
    state = torch.load(teacher, weights_only=True, map_location="cpu", mmap=True)
    weights = {}
    with safe_open(student, framework="pt") as checkpoint:
        for key, tensor in state.items():
            name = map_key(key)
            if name == key or name in weights:
                raise ValueError(f"Unexpected or duplicate Vidu S3 VAE key: {key}")
            if key.startswith(("decoder.", "conv2.")):
                tensor = checkpoint.get_tensor("model_ema." + ("ae.student." + key).replace(".", ""))
            weights[name] = tensor
    return weights


def partition_folder(root: Path, model_variant: str) -> Path:
    tasks = ("avatar", "editing")
    variants = ("mini", "pro")
    choices = [f"{task}-{variant}" for task in tasks for variant in variants]
    if model_variant not in choices:
        raise ValueError(f"--model-variant must be one of {', '.join(choices)}")

    task, variant = model_variant.split("-")
    index_path = root / "model_index.json"
    if not index_path.is_file():
        # No model index on disk: derive a conventional path from the variant.
        # Lazy callers should still have called validate() before loading.
        return Path(model_variant)

    index = json.loads(index_path.read_text())
    if index.get("_class_name") != "ViduS3Pipeline":
        raise ValueError(f"{root}: expected a ViduS3Pipeline model index")

    partition = index.get("models", {}).get(model_variant)
    if not isinstance(partition, dict) or (partition.get("task"), partition.get("variant")) != (task, variant):
        raise ValueError(f"{root}: missing or mismatched {model_variant} partition")
    subfolder = partition.get("subfolder")
    if not isinstance(subfolder, str) or not subfolder:
        raise ValueError(f"Missing subfolder for {model_variant}")
    folder = Path(subfolder)
    if folder.is_absolute() or ".." in folder.parts:
        raise ValueError(f"Invalid Vidu S3 model subfolder: {subfolder!r}")
    return folder


def export_shards(directory: Path, manifest: dict) -> list[str]:
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"{directory}: empty or invalid export shard list")
    for name in shards:
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"{directory}: invalid shard filename {name!r}")
    return shards


def validate_export(directory: Path, task: str, kind: str, precision: str | None = None) -> None:
    manifest = json.loads((directory / "export_manifest.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    if precision is None:
        precision = "w4a8" if kind == "pro" else "int8"
    if (
        manifest.get("task") != task
        or manifest.get("kind") != kind
        or config.get("task") != task
        or any(
            metadata.get("precision", metadata.get("gemm_backend")) != precision
            or metadata.get("gemm_backend", precision) != precision
            for metadata in (config, manifest)
        )
    ):
        raise ValueError(f"{directory}: expected {task} {kind} {precision} weights")

    shards = export_shards(directory, manifest)
    for name in shards:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)

    index_path = directory / "model.safetensors.index.json"
    if shards == ["model.safetensors"] and not index_path.exists():
        return
    weight_map = json.loads(index_path.read_text()).get("weight_map")
    if not isinstance(weight_map, dict) or set(weight_map.values()) != set(shards):
        raise ValueError(f"{index_path}: weight map disagrees with export shard list")


@dataclass(frozen=True)
class ViduS3Checkpoint:
    task: str
    variant: str
    backbone: Path
    refiner: Path
    backbone_precision: str | None = None
    refiner_precision: str = "int8"

    @classmethod
    def from_snapshot(
        cls,
        root: Path,
        model_variant: str,
        *,
        backbone: Path | None = None,
        refiner: Path | None = None,
        backbone_precision: str | None = None,
        refiner_precision: str = "int8",
        validate: bool = True,
    ) -> ViduS3Checkpoint:
        """Resolve the checkpoint layout for *model_variant*.

        With ``validate=False`` only ``model_index.json`` is read, allowing
        the pipeline to be constructed without checkpoint files present
        (tensor-file validation then happens at load time).
        """
        folder = partition_folder(root, model_variant)
        task, variant = model_variant.split("-")
        quantized_precision = "w4a8" if variant == "pro" else "int8"
        if backbone_precision is None:
            backbone_precision = quantized_precision
        if backbone_precision not in (quantized_precision, "bf16"):
            raise ValueError(f"{variant} backbone_precision must be {quantized_precision!r} or 'bf16'")
        if refiner_precision not in ("int8", "bf16"):
            raise ValueError("refiner_precision must be 'int8' or 'bf16'")
        backbone = backbone or root / folder / "backbone" / ("bf16" if backbone_precision == "bf16" else "quantized")
        refiner = refiner or root / "refiner" / task / ("bf16" if refiner_precision == "bf16" else "quantized")
        checkpoint = cls(task, variant, backbone, refiner, backbone_precision, refiner_precision)
        if validate:
            checkpoint.validate()
        return checkpoint

    def validate(self) -> None:
        """Check the backbone/refiner export manifests and shard files."""
        validate_export(self.backbone, self.task, self.variant, self.backbone_precision)
        validate_export(self.refiner, self.task, "refiner", self.refiner_precision)


def resolve_checkpoint(path, subfolder=None):
    root = Path(path) / (subfolder or "")
    index = root / "model.safetensors.index.json"
    return (
        json.loads((root / "config.json").read_text()),
        index if index.is_file() else root / "model.safetensors",
    )


@torch.no_grad()
def load_weights(
    model: nn.Module,
    path: Path,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    unused_checkpoint_keys: Collection[str] = (),
) -> None:
    """Pass each validated, rank-local checkpoint tensor to its destination."""
    expected = model.state_dict(keep_vars=True)
    num_checkpoint_weights = len(expected)
    rank_keys = set()
    merged_rank_keys = set()
    dense_slices = {}
    expert_slices = {}
    merged_expert_weights = {}
    for prefix, module in model.named_modules():
        expert_merge = getattr(module, "checkpoint_expert_merge", None)
        if expert_merge is not None:
            merged_expert_weights[f"{prefix}.weight"] = expert_merge
        for key, layout in getattr(module, "checkpoint_slices", {}).items():
            dense_slices[f"{prefix}.{key}"] = layout
        expert_slice = getattr(module, "checkpoint_expert_slice", None)
        if expert_slice is not None:
            first, total = expert_slice
            for key in module[0].state_dict():
                names = tuple(f"{prefix}.{part}.{key}" for part in range(tp_size))
                shared = key == "linear_fc1.inv_smooth"
                expert_slices[f"{prefix}.{key}"] = (names, first, total, shared)
        partition = getattr(module, "tp_partition", None)
        if partition is not None:
            keys = (
                f"{prefix}.{name}"
                for name in module.state_dict()
                if not (partition == "column" and name == "inv_smooth")
            )
            if getattr(module, "checkpoint_merge_tp", False):
                merged_rank_keys.update(keys)
            else:
                rank_keys.update(keys)
    if path.name.endswith(".safetensors.index.json"):
        weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        shards = {}
        for name, filename in weight_map.items():
            if Path(filename).name != filename:
                raise ValueError(f"Invalid shard filename: {filename!r}")
            shards.setdefault(path.parent / filename, []).append(name)
    else:
        shards = {path: None}
    state = {}
    for filename, names in shards.items():
        with safe_open(str(filename), framework="pt", device="cpu") as source:
            if names is not None and set(source.keys()) != set(names):
                raise ValueError(f"{filename}: shard keys do not match the HF index")
            for name in source.keys() if names is None else names:
                if name in expert_slices:
                    destinations, first, total, shared = expert_slices[name]
                    target = expected[destinations[0]]
                    last = first + target.shape[0]
                    view = source.get_slice(name)
                    full_shape = (total, *target.shape[1:])
                    stored_shape = full_shape if shared else (tp_size, *full_shape)
                    if tuple(view.get_shape()) != stored_shape:
                        raise ValueError(f"{name}: expected stored shape {stored_shape}, got {tuple(view.get_shape())}")
                    for shard, destination in enumerate(destinations):
                        value = view[first:last] if shared else view[shard, first:last]
                        if value.dtype != target.dtype:
                            raise ValueError(f"{name}: expected {target.dtype}, got {value.dtype}")
                        expected.pop(destination)
                        state[destination] = value
                    continue
                if name not in expected:
                    if name in unused_checkpoint_keys:
                        continue
                    raise ValueError(f"Unexpected weight: {name}")
                target = expected.pop(name)
                view = source.get_slice(name)
                shape = tuple(view.get_shape())
                stored_shape = (tp_size, *target.shape) if name in rank_keys else tuple(target.shape)
                if name in merged_rank_keys:
                    stored_shape = (tp_size, target.shape[0] // tp_size, *target.shape[1:])
                if name in merged_expert_weights:
                    first, total, axis = merged_expert_weights[name]
                    part_shape = list(target.shape)
                    part_shape[0] = total
                    part_shape[axis] //= tp_size
                    stored_shape = (tp_size, *part_shape)
                if name in dense_slices:
                    axis, segments, full_width, start = dense_slices[name]
                    stored_shape = list(target.shape)
                    stored_shape[axis] = full_width * segments
                    stored_shape = tuple(stored_shape)
                if shape != stored_shape:
                    raise ValueError(f"{name}: expected stored shape {stored_shape}, got {shape}")
                if name in rank_keys:
                    value = view[tp_rank]
                elif name in merged_expert_weights:
                    last = first + target.shape[0]
                    value = torch.cat([view[part, first:last] for part in range(tp_size)], dim=axis)
                elif name in merged_rank_keys:
                    value = source.get_tensor(name).reshape(target.shape)
                elif name in dense_slices:
                    axis, segments, full_width, start = dense_slices[name]
                    local = target.shape[axis] // segments
                    pieces = []
                    for segment in range(segments):
                        offset = segment * full_width + start
                        selection = [slice(None)] * len(shape)
                        selection[axis] = slice(offset, offset + local)
                        pieces.append(view[tuple(selection)])
                    value = torch.cat(pieces, dim=axis) if segments > 1 else pieces[0].contiguous()
                else:
                    value = source.get_tensor(name)
                if value.dtype != target.dtype:
                    raise ValueError(f"{name}: expected {target.dtype}, got {value.dtype}")
                loader = getattr(target, "weight_loader", None)
                if loader is None:
                    state[name] = value
                else:
                    loader(target, value)
    if expected:
        raise ValueError(f"Missing checkpoint weights: {sorted(expected)}")
    # Custom loaders already installed their final weights and derived scales.
    # Every required input was checked against the original checkpoint schema.
    model.load_state_dict(state, strict=len(state) == num_checkpoint_weights, assign=True)
