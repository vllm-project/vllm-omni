# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Qwen-Image-2.1 checkpoint layouts for distilled and runtime LoRA adapters."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import TYPE_CHECKING

import regex as re
import torch
import yaml
from safetensors import safe_open

from vllm_omni.diffusion.lora.loader import QwenImageLoraLoaderMixin

if TYPE_CHECKING:
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.lora_weights import LoRALayerWeights
    from vllm.lora.peft_helper import PEFTHelper
    from vllm.lora.request import LoRARequest


def _training_config(path: Path) -> PEFTHelper:
    """Read the AI Toolkit recipe accompanying an author's local adapter file."""
    from vllm.lora.peft_helper import PEFTHelper

    try:
        with path.open() as f:
            recipe = yaml.safe_load(f)
        (process,) = recipe["config"]["process"]
        network = process["network"]
        rank, alpha = network["linear"], network["linear_alpha"]
        if process["model"]["arch"] != "qwen_image_2" or network["type"] != "lora":
            raise ValueError("expected a Qwen image LoRA recipe")
        if network.keys() - {"type", "linear", "linear_alpha"}:
            raise ValueError("expected plain linear LoRA network options")
        if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not math.isfinite(alpha):
            raise ValueError("invalid linear rank or alpha")
    except FileNotFoundError as exc:
        raise ValueError(
            f"Missing LoRA rank and alpha: provide adapter_config.json or the author's {path.name}"
        ) from exc
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Qwen-Image-2.1 LoRA training config {path}: {exc}") from exc
    # The recipe does not declare PEFT target_modules. Bind every supplied pair.
    return PEFTHelper.from_dict({"r": rank, "lora_alpha": alpha, "target_modules": ".*"})


def _module_name(source: str) -> str:
    relative = source.removeprefix("diffusion_model.").removeprefix("transformer.")
    if relative.endswith(".attn.to_out.0"):
        relative = relative.removesuffix(".0")
    return "transformer." + relative


def _base_projection(transformer: torch.nn.Module, path: str) -> torch.nn.Module:
    layer = transformer.get_submodule(path)
    # The manager may have wrapped this projection for a previously loaded adapter.
    return getattr(layer, "base_layer", layer)


def _projection_rows(
    transformer: torch.nn.Module,
    name: str,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    rank: int | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """Resolve and split checkpoint factors in global coordinates, before TP sharding."""
    relative = name.removeprefix("transformer.")
    parent, _, suffix = relative.rpartition(".")
    input_sizes: tuple[int, ...]
    widths: tuple[int, ...]
    if name.endswith(".img_mlp.gate_up"):
        targets = [parent + ".gate_layer", parent + ".proj"]
        gate, up = (_base_projection(transformer, path) for path in targets)
        input_sizes = (gate.input_size, up.input_size)
        widths = (gate.output_size, up.output_size)
    elif suffix in ("to_q", "to_k", "to_v") and parent.endswith(".attn"):
        qkv = _base_projection(transformer, parent + ".to_qkv")
        heads = qkv.total_num_heads if suffix == "to_q" else qkv.total_num_kv_heads
        input_sizes = (qkv.input_size,)
        widths = (heads * (qkv.v_head_size if suffix == "to_v" else qkv.head_size),)
        targets = [relative]
    else:
        layer = _base_projection(transformer, relative)
        input_sizes, widths = (layer.input_size,), (layer.output_size,)
        targets = [relative]

    if a is None or b is None:
        raise ValueError(f"{name} requires both lora_A and lora_B weights")
    if (
        a.ndim != 2
        or a.shape[0] == 0
        or (rank is not None and a.shape[0] != rank)
        or any(a.shape[1] != size for size in input_sizes)
        or b.shape != (sum(widths), a.shape[0])
    ):
        raise ValueError(f"Invalid {name} LoRA shapes: A={tuple(a.shape)}, B={tuple(b.shape)}")
    if len(targets) == 1:
        return [(name, b)]
    return [(f"transformer.{target}", rows) for target, rows in zip(targets, b.split(widths), strict=True)]


class QwenImage21LoraLoaderMixin(QwenImageLoraLoaderMixin):
    def _prepare_lora_state_dict(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        state_dict = super()._prepare_lora_state_dict(state_dict)
        suffix = ".img_mlp.gate_up."
        packed_names = {key.partition(suffix)[0] + ".img_mlp.gate_up" for key in state_dict if suffix in key}
        for name in sorted(packed_names):
            a_key, b_key = f"{name}.lora_A.weight", f"{name}.lora_B.weight"
            a, b = state_dict.get(a_key), state_dict.get(b_key)
            try:
                projections = _projection_rows(self.transformer, name, a, b)
            except AttributeError:
                # Distill allows partial matches and reports unknown targets in the shared loader.
                continue
            for target, rows in projections:
                split_a, split_b = f"{target}.lora_A.weight", f"{target}.lora_B.weight"
                if split_a in state_dict or split_b in state_dict:
                    raise ValueError(f"Conflicting fused and split LoRA weights for {target}")
                state_dict[split_a], state_dict[split_b] = state_dict[a_key], rows
            del state_dict[a_key], state_dict[b_key]
        return state_dict

    def _load_diffusion_lora_adapter(
        self, *, lora_request: LoRARequest, lora_path: str | Path, dtype: torch.dtype
    ) -> tuple[LoRAModel, PEFTHelper] | None:
        from vllm.lora.lora_model import LoRAModel
        from vllm.lora.peft_helper import PEFTHelper

        from vllm_omni.lora.binding import build_target_module_matcher
        from vllm_omni.lora.manager import LoRAManager

        path = Path(lora_path)
        peft_directory = path.is_dir()
        weights_file = path / "adapter_model.safetensors" if peft_directory else path
        if weights_file.suffix != ".safetensors" or not weights_file.is_file():
            if not peft_directory or (path / "adapter_config.json").is_file() or not (path / "config.yaml").is_file():
                return None
            candidates = [p for p in path.glob("*.safetensors") if p.is_file()]
            if not candidates:
                return None
            if len(candidates) > 1:
                raise ValueError(f"Multiple .safetensors files in {path}. Pass the desired LoRA file path explicitly.")
            weights_file = candidates[0]
            peft_directory = False
        with safe_open(weights_file, framework="pt", device="cpu") as checkpoint:
            keys = checkpoint.keys()
            if peft_directory and not any(
                ".img_mlp.gate_up." in k
                or ".attn.to_out.0." in k
                or k.removeprefix("base_model.model.").startswith("diffusion_model.")
                for k in keys
            ):
                return None  # Let the shared manager load ordinary PEFT directories.
            config_dir = weights_file.parent
            if peft_directory or (config_dir / "adapter_config.json").is_file():
                helper = PEFTHelper.from_local_dir(str(config_dir), max_position_embeddings=None)
            else:
                helper = _training_config(config_dir / "config.yaml")
            configured_rank = max([helper.r, *getattr(helper, "rank_pattern", {}).values()])
            helper.validate_legal(LoRAManager._lora_config(LoRAManager._get_smallest_valid_max_rank(configured_rank)))
            if helper.modules_to_save:
                raise ValueError("Qwen-Image-2.1 checkpoint conversion supports LoRA A/B weights only")
            if not keys or any(not k.endswith((".lora_A.weight", ".lora_B.weight")) for k in keys):
                raise ValueError("Expected Qwen-Image-2.1 LoRA A/B weight pairs")
            if len({k.removeprefix("base_model.model.") for k in keys}) != len(keys):
                raise ValueError("Conflicting LoRA tensor names after removing the PEFT checkpoint prefix")
            model = LoRAModel.from_lora_tensors(
                lora_request.lora_int_id, {k: checkpoint.get_tensor(k) for k in keys}, helper, device="cpu", dtype=dtype
            )

        # Resolve PEFT alpha patterns on the original names. The manager folds scaling into B once.
        matches, _ = build_target_module_matcher(helper.target_modules)
        normalized: dict[str, LoRALayerWeights] = {}
        for source, weights in model.loras.items():
            name = _module_name(source)
            selected = matches(source) or matches(name)
            if name.endswith((".attn.to_q", ".attn.to_k", ".attn.to_v")):
                selected = selected or matches(name.rpartition(".")[0] + ".to_qkv")
            try:
                projections = _projection_rows(self.transformer, name, weights.lora_a, weights.lora_b, weights.rank)
            except AttributeError as exc:
                raise ValueError(f"Unbound Qwen-Image-2.1 LoRA target: {name}") from exc
            for target, rows in projections:
                if not (selected or matches(target)):
                    raise ValueError(f"{source} ({target}) is excluded by PEFT target_modules")
                if target in normalized:
                    raise ValueError(f"Conflicting LoRA weights for {target}")
                entry = copy.copy(weights)
                entry.module_name, entry.lora_b = target, rows
                normalized[target] = entry
        model.loras = normalized
        # Each factor has its original rank and scaling. Size runtime buffers for the largest one.
        model.rank = helper.r = max((weights.rank for weights in normalized.values()), default=helper.r)
        # The manager tests both physical layer names and logical Q/K/V names.
        helper.target_modules = "^(?:" + "|".join(re.escape(s) for s in normalized) + ")$"
        return model, helper
