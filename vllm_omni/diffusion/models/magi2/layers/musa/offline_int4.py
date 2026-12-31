# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decode packed INT4 weights into the MAGI-2 execution layout."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open

from vllm_omni.diffusion.component_staging import BackingKind, OffloadPlan, execution_offload_facts

from ...modeling import CHECKPOINT_INDEX_FILE, EXPERT_WEIGHT_NAMES

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

_GROUP_SIZE = 128
_TILE_ELEMENTS = 4 * 1024 * 1024
_PARTS = ("weight_packed", "weight_scale", "weight_shape")


def validate_offline_int4(od_config: OmniDiffusionConfig) -> None:
    if (
        od_config.parallel_config.tensor_parallel_size != 1
        or od_config.dtype != torch.bfloat16
        or od_config.quantization_config is not None
        or not execution_offload_facts(od_config).layerwise
    ):
        raise ValueError("MAGI-2 INT4 requires TP1 DiT offload with BF16 and no online quantization")


@dataclass
class Magi2Int4Checkpoint:
    """Map packed values, scales and shapes to logical MAGI-2 weights."""

    weight_map: dict[str, str]
    packed_names: set[str]
    dense_keys: tuple[str, ...]

    @staticmethod
    def offload_plan(plan: OffloadPlan) -> OffloadPlan:
        if plan.mmap_cache_bytes:
            raise ValueError("magi2_dlo_cache_gib requires mmap weights and cannot cache packed MAGI-2 INT4")
        return replace(plan, component_backing={**plan.component_backing, "transformer": BackingKind.PINNED})

    @classmethod
    def from_directory(cls, root: Path) -> Magi2Int4Checkpoint | None:
        config_path = root / "config.json"
        embedded = json.loads(config_path.read_text()).get("quantization_config") if config_path.is_file() else None
        sidecar = root / "quantization_config.json"
        standalone = json.loads(sidecar.read_text()) if sidecar.is_file() else None
        if embedded and standalone and embedded != standalone:
            raise ValueError("Conflicting MAGI-2 quantization configurations")
        config = embedded or standalone
        if not config:
            return None
        targets = _validate_quantization_config(config)
        files = json.loads((root / CHECKPOINT_INDEX_FILE).read_text())["weight_map"]
        root = root.resolve()
        shards = {}
        dense_keys = []
        for key, filename in files.items():
            if key.endswith((".weight_zero_point", ".weight_g_idx", ".qweight")):
                raise ValueError(f"Unsupported MAGI-2 quantization parameter: {key}")
            if key.endswith((".weight_scale", ".weight_shape")):
                if key.rsplit(".", 1)[0] + ".weight_packed" not in files:
                    raise ValueError(f"Orphan MAGI-2 quantization parameter: {key}")
            if not key.endswith(".weight_packed"):
                continue
            prefix = key.removesuffix(".weight_packed")
            name = prefix if prefix.rpartition(".")[2] in EXPERT_WEIGHT_NAMES else prefix + ".weight"
            if name in files or any(files.get(prefix + ext) != filename for ext in (".weight_scale", ".weight_shape")):
                raise ValueError(f"Expected one packed MAGI-2 weight and its metadata in the same shard for {name}")
            shard = (root / filename).resolve()
            if not shard.is_relative_to(root):
                raise ValueError(f"MAGI-2 INT4 shard outside checkpoint: {filename}")
            shards[name] = filename
            if name.endswith(".weight"):
                dense_keys.extend(f"{prefix}.{part}" for part in _PARTS)
        if not shards:
            raise ValueError("MAGI-2 pack-quantized checkpoint has no packed weights")
        modules = {name.removesuffix(".weight") for name in shards}
        if targets not in ({"Linear"}, modules) or modules.intersection(config.get("ignore") or ()):
            raise ValueError("MAGI-2 INT4 targets must match the packed checkpoint modules")
        return cls(files | shards, set(shards), tuple(dense_keys))

    def dense_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], targets: dict[str, torch.Tensor]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        if unexpected := self.packed_names - targets.keys():
            raise ValueError(f"Unexpected MAGI-2 packed targets: {sorted(unexpected)[:5]}")
        pending: dict[str, dict[str, torch.Tensor]] = {}
        for raw_name, tensor in weights:
            key = raw_name.removeprefix("transformer.")
            prefix, _, part = key.rpartition(".")
            name = prefix + ".weight"
            if key in self.packed_names:
                raise ValueError(f"duplicate MAGI-2 checkpoint weight {key!r}")
            if part not in _PARTS or name not in self.packed_names:
                yield raw_name, tensor
                continue
            fields = pending.setdefault(name, {})
            if part in fields:
                raise ValueError(f"duplicate MAGI-2 checkpoint weight {key!r}")
            fields[part] = tensor
            if len(fields) == len(_PARTS):
                del pending[name]
                packed = fields["weight_packed"]
                target = targets[name]
                if packed.ndim != target.ndim or packed.size(0) > target.size(0):
                    raise ValueError(f"Invalid MAGI-2 INT4 layout for {name}")
                rows = packed.size(0) if name.endswith(".moe_mlp.router.weight") else target.size(0)
                decoded = target.new_empty(rows, *target.shape[1:])
                self._load_rows(name, decoded, packed, fields["weight_scale"], fields["weight_shape"], rows)
                yield name, decoded
                del decoded, packed, fields
        if pending:
            raise ValueError(f"Incomplete MAGI-2 INT4 weights: {sorted(pending)[:5]}")

    def load_expert(
        self, handle: safe_open, name: str, target: torch.Tensor, first: int, last: int, total: int
    ) -> None:
        packed = handle.get_slice(name + ".weight_packed")
        scales = handle.get_slice(name + ".weight_scale")
        if packed.get_shape()[:1] != [total] or scales.get_shape()[:1] != [total]:
            raise ValueError(f"Invalid MAGI-2 INT4 global expert rows for {name}")
        original = handle.get_tensor(name + ".weight_shape")
        self._load_rows(name, target, packed[first:last], scales[first:last], original, total)

    @staticmethod
    @torch.no_grad()
    def _load_rows(
        name: str, target: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, original: torch.Tensor, total: int
    ) -> None:
        """Decode just the assigned rows, with bounded scratch space even for 3D expert banks."""
        from compressed_tensors.compressors import unpack_from_int32

        count = packed.size(0)
        shape = (count, *target.shape[1:])
        width = shape[-1]
        if (
            target.ndim not in (2, 3)
            or target.dtype != (torch.float32 if name.endswith(".moe_mlp.router.weight") else torch.bfloat16)
            or target.device.type != "cpu"
            or not target.is_contiguous()
            or count > target.shape[0]
            or (name.endswith(".weight") and count != total)
            or width % _GROUP_SIZE
            or packed.dtype != torch.int32
            or scales.dtype != torch.bfloat16
            or packed.shape != (*shape[:-1], width // 8)
            or scales.shape != (*shape[:-1], width // _GROUP_SIZE)
        ):
            raise ValueError(f"Invalid MAGI-2 INT4 layout for {name}")
        if original.dtype not in (torch.int32, torch.int64) or original.tolist() != [total, *shape[1:]]:
            raise ValueError(f"Invalid MAGI-2 weight_shape for {name}")
        rows = max(1, _TILE_ELEMENTS // target.shape[1:].numel())
        for start in range(0, count, rows):
            end = min(start + rows, count)
            dest = target[start:end]
            scale = scales[start:end]
            codes = unpack_from_int32(packed[start:end], 4, dest.shape)
            grouped = codes.unflatten(-1, (-1, _GROUP_SIZE))
            torch.mul(grouped, scale.to(dest.dtype).unsqueeze(-1), out=dest.view(grouped.shape))
        target[count:].zero_()


def _validate_quantization_config(config: dict) -> set[str]:
    from compressed_tensors.quantization import DEFAULT_QUANTIZATION_METHOD, QuantizationScheme

    groups = list(config.get("config_groups", {}).values())
    if (
        config.get("quant_method") != DEFAULT_QUANTIZATION_METHOD
        or config.get("format") != "pack-quantized"
        or len(groups) != 1
    ):
        raise ValueError("MAGI-2 INT4 requires one pack-quantized configuration group")
    group = QuantizationScheme.model_validate(groups[0])
    weights = group.weights
    if (
        group.format not in (None, "pack-quantized")
        or group.input_activations is not None
        or group.output_activations is not None
        or weights is None
        or weights.num_bits != 4
        or weights.type != "int"
        or weights.strategy != "group"
        or weights.group_size != _GROUP_SIZE
        or not weights.symmetric
        or weights.dynamic
        or weights.actorder
    ):
        raise ValueError("MAGI-2 requires symmetric W4A16 G128 without permutation or zero points")
    return set(group.targets)
