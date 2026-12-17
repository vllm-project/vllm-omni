# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Choose the Cosmos3 QKV projection layout before allocating TP weights."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable
from copy import copy
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import torch
from safetensors import safe_open
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4Config,
    ModelOptQuantConfigBase,
)

from vllm_omni.quantization.component_config import resolve_component_quant_config

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig

logger = init_logger(__name__)

QKVFusionPolicy = Literal["off", "auto", "requantize"]
QKVLayout = Literal["split", "packed"]
_QKV = ("to_q", "to_k", "to_v")
_CHECKPOINT_PROJECTIONS = {*_QKV, "add_q_proj", "add_k_proj", "add_v_proj"}


@dataclass(frozen=True)
class NPUPackedQKV:
    """A per-projection override. None for config means dense, not 'inherit'."""

    config: QuantizationConfig | None
    eagle: Callable | None


QKVSpec = QKVLayout | NPUPackedQKV


def _online_npu_qkv(
    leaf: QuantizationConfig, names: list[str], packed: str, eagle: Callable | None, *, allow_mx: bool
) -> tuple[QKVSpec, str]:
    from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped

    from vllm_omni.quantization.int8_config import DiffusionInt8Config
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    # Only these online methods consume ordinary floating-point Q/K/V shards.
    if type(leaf) is DiffusionInt8Config:
        if leaf.is_checkpoint_int8_serialized or leaf.activation_scheme != "dynamic":
            return "split", "not online dynamic INT8"
    elif type(leaf) is DiffusionMXFP8Config:
        if leaf.is_checkpoint_mxfp8_serialized or not allow_mx:
            return "split", "online MXFP8 unavailable"
    else:
        return "split", "unsupported NPU recipe"

    def ignored(name: str) -> bool:
        options = {}
        if hasattr(leaf, "ignored_layers_match_mode"):
            options["match_mode"] = leaf.ignored_layers_match_mode
        return is_layer_skipped(prefix=name, ignored_layers=leaf.ignored_layers, fused_mapping={}, **options)

    # Preserve the precision of all three original projections, even for a
    # rule that only matches the synthetic packed name.
    skips = [ignored(name) for name in names]
    if all(skips):
        return NPUPackedQKV(None, eagle), "all QKV excluded"
    if any(skips) or ignored(packed):
        return "split", "incompatible QKV exclusions"

    local = copy(leaf)
    local.ignored_layers = list(leaf.ignored_layers)
    local.packed_modules_mapping = {**(leaf.packed_modules_mapping or {}), "to_qkv": list(_QKV)}
    return NPUPackedQKV(local, eagle), type(leaf).__name__


def read_qkv_scales(files: Iterable[str], remap: Callable[[str], str | None]) -> dict[str, float]:
    """Read scalar QKV scales from the transformer's resolved safetensors shards."""
    scales: dict[str, float] = {}
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                parts = name.rsplit(".", 2)
                if len(parts) != 3 or parts[1] not in _CHECKPOINT_PROJECTIONS:
                    continue
                if parts[2] not in ("weight_scale", "weight_scale_2", "input_scale"):
                    continue
                view = shard.get_slice(name)
                if view.get_dtype() == "F32" and math.prod(view.get_shape()) == 1:
                    target = remap(name) or name
                    scales[target.removeprefix("transformer.")] = shard.get_tensor(name).item()
    return scales


def parse_qkv_fusion_policy(od_config: OmniDiffusionConfig) -> QKVFusionPolicy:
    policy = (getattr(od_config, "additional_config", None) or {}).get("cosmos3_qkv_fusion", "off")
    if policy not in ("off", "auto", "requantize"):
        raise ValueError("cosmos3_qkv_fusion must be one of 'off', 'auto', or 'requantize'")
    return policy


def _quant_recipe(config: ModelOptQuantConfigBase, prefix: str) -> tuple[bool, str | None]:
    if config.is_layer_excluded(prefix):
        return True, None
    if isinstance(config, ModelOptMixedPrecisionConfig):
        return False, config._resolve_quant_algo(prefix)
    return False, config.quant_method


class Cosmos3QKVLayoutResolver:
    """One resolver per transformer load, shared by both pathways."""

    def __init__(
        self,
        policy: QKVFusionPolicy,
        dtype: torch.dtype,
        read_scales: Callable[[], dict[str, float]],
        *,
        npu_device: str | None = None,
        eagle: Callable | None = None,
    ):
        self.npu_device = npu_device
        self.eagle = eagle
        self.policy = policy
        self.dtype = dtype
        self._read_scales = read_scales
        self.counts: Counter[tuple[str, str, str]] = Counter()

    @cached_property
    def scales(self) -> dict[str, float]:
        return self._read_scales()

    def __call__(self, prefix: str, quant_config: QuantizationConfig | None) -> QKVSpec:
        prefix = prefix.removeprefix("transformer.")
        mode, reason = self._choose(prefix, quant_config)
        layout = "packed" if isinstance(mode, NPUPackedQKV) else mode
        self.counts[(prefix.partition(".")[0], layout, reason)] += 1
        return mode

    def report(self) -> None:
        logger.info(
            "Cosmos3 QKV fusion policy=%s: %s",
            self.policy,
            ", ".join(
                f"{path} {mode} ({reason})={count}" for (path, mode, reason), count in sorted(self.counts.items())
            ),
        )

    def _choose(self, prefix: str, quant_config: QuantizationConfig | None) -> tuple[QKVSpec, str]:
        if self.policy == "off":
            return "split", "disabled"
        dense: tuple[QKVLayout, str] = (
            ("packed", "BF16") if self.dtype == torch.bfloat16 else ("split", "other dense dtype")
        )
        names = [f"{prefix}.{part}" for part in _QKV]
        packed = f"{prefix}.to_qkv"
        leaf = resolve_component_quant_config(quant_config, packed)
        if any(resolve_component_quant_config(quant_config, name) is not leaf for name in names):
            return "split", "different component configurations"
        # Keep upstream ModelOpt and non-NPU decisions independent of Eagle.
        if (
            self.npu_device in ("A2", "A3", "A5")
            and self.dtype == torch.bfloat16
            and not isinstance(leaf, ModelOptQuantConfigBase)
        ):
            if leaf is None:
                return NPUPackedQKV(None, self.eagle), "BF16"
            return _online_npu_qkv(leaf, names, packed, self.eagle, allow_mx=self.npu_device == "A5")
        if leaf is None:
            return dense
        if not isinstance(leaf, (ModelOptMixedPrecisionConfig, ModelOptFp8Config, ModelOptNvFp4Config)):
            return "split", "unsupported quantization"
        recipes = {_quant_recipe(leaf, name) for name in names}
        if len(recipes) != 1:
            return "split", "different quantization recipes or exclusions"
        recipe = recipes.pop()
        algo = recipe[1]
        if algo not in (None, "FP8", "NVFP4"):
            return "split", "unsupported quantization"

        # The same leaf will select the quantization method on the packed module.
        leaf.packed_modules_mapping["to_qkv"] = list(_QKV)
        try:
            packed_recipe = _quant_recipe(leaf, packed)
        except ValueError:
            # ModelOpt rejects fused exclusions when exact and wildcard shard
            # rules disagree in its packed-name lookup.
            return "split", "incompatible packed quantization rules"
        if packed_recipe != recipe:
            return "split", "different packed recipe"
        if algo is None:
            return dense

        inputs = [self.scales.get(f"{name}.input_scale", math.nan) for name in names]
        weight_suffix = "weight_scale" if algo == "FP8" else "weight_scale_2"
        weights = [self.scales.get(f"{name}.{weight_suffix}", math.nan) for name in names]
        if not all(math.isfinite(scale) and scale > 0 for scale in inputs + weights):
            return "split", "missing or invalid scalar scales"
        if len(set(inputs)) != 1:
            return "split", "different input scales"
        if len(set(weights)) == 1:
            return "packed", "matching scales"
        if self.policy == "requantize":
            return "packed", "requantized weight scales"
        return "split", "different weight scales"


@torch.no_grad()
def prepare_qkv_scales(layer: torch.nn.Module, prefix: str, *, requantize: bool) -> None:
    """Validate loaded Q/K/V scales before ModelOpt processes the fused projection."""
    nvfp4 = hasattr(layer, "weight_scale_2")
    weight_name = "weight_scale_2" if nvfp4 else "weight_scale"
    global_scales = getattr(layer, weight_name)
    input_scales = layer.input_scale
    for name, scales in (("input_scale", input_scales), (weight_name, global_scales)):
        if scales.shape != (3,) or not (torch.isfinite(scales) & (scales > 0)).all():
            raise ValueError(f"{prefix}.{name} requires three positive finite QKV scales")
    if not (input_scales == input_scales[0]).all():
        raise ValueError(f"{prefix} requires identical QKV input scales")
    if (global_scales == global_scales[0]).all():
        return
    if not requantize:
        raise ValueError(f"{prefix}.{weight_name} differs across QKV shards and requires explicit requantization")
    if not nvfp4:
        # ModelOpt's native FP8 post-load hook requantizes tensorwise weights.
        return

    # Preserve E2M1 weight bytes by rounding only the E4M3 block scales to
    # the largest global scale before the native kernel swizzles them.
    block_scales = layer.weight_scale
    if block_scales.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{prefix} requires row-major E4M3 block scales before native NVFP4 packing")
    shared = global_scales.max()
    for rows, old in zip(block_scales.split(layer.output_partition_sizes), global_scales, strict=True):
        if old != shared:
            original = rows.float()
            rebased = (original * (old / shared)).to(rows.dtype)
            if ((original != 0) & (rebased.float() == 0)).any():
                raise ValueError(f"{prefix} NVFP4 block scales underflowed during QKV requantization; use auto or off")
            rows.copy_(rebased)
    global_scales.fill_(shared)
