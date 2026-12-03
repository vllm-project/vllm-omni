# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load FLUX 3 LoRA adapters into the native Flux3 transformer.

Two single-file layouts are accepted:

- raw (BFL) names, e.g. ``diffusion_model.content_mode_blocks.image.0.q_proj``;
- diffusers names, e.g. ``transformer.mode_blocks.image.0.attn.to_q``, as
  written by diffusers' ``train_dreambooth_lora_flux3_klein.py``.

Diffusers names are renamed to raw names with the inverse of diffusers'
``_convert_non_diffusers_flux3_lora_to_diffusers``. The pipeline's
``lora_weights_mapper`` then places Q/K/V under the runtime ``qkv`` module.
``mlp_in`` keeps its fused gate/up pair: the runtime wraps it as one slice.
Anything else (PEFT directories, other models) returns ``None`` so the shared
manager keeps handling it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import regex as re
import torch
from safetensors import safe_open
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights
from vllm.lora.peft_helper import PEFTHelper
from vllm.model_executor.models.utils import WeightsMapper

from vllm_omni.lora.request import LoRARequest

_KEY = re.compile(
    r"(?P<module>.+?)\.(?P<kind>lora_A|lora_B|lora_down|lora_up)(?:\.default)?\.weight"
    r"|(?P<alpha_module>.+?)\.alpha"
)
_KIND = {"lora_A": "A", "lora_down": "A", "lora_B": "B", "lora_up": "B"}
_PREFIXES = ("base_model.model.", "model.diffusion_model.", "diffusion_model.", "dit.", "transformer.")

_DIFFUSERS_BLOCK_PREFIXES = {
    "mode_blocks.": "content_mode_blocks.",
    "single_transformer_blocks.": "single_blocks.",
}
_DIFFUSERS_PROJECTIONS = {
    ".attn.to_q": ".q_proj",
    ".attn.to_k": ".k_proj",
    ".attn.to_v": ".v_proj",
    ".attn.to_out.0": ".attn_out",
    ".ff.linear_in": ".mlp_in",
    ".ff.linear_out": ".mlp_out",
}

_RAW_TARGET = re.compile(
    r"(?:(?:late_)?content_mode_blocks\.[a-z_]+\.\d+|(?:late_)?txt_mode_blocks\.\d+|single_blocks\.\d+)"
    r"\.(?:q_proj|k_proj|v_proj|attn_out|mlp_in|mlp_out)"
)


def load_flux3_raw_lora(
    *,
    lora_request: LoRARequest,
    lora_path: str | Path,
    dtype: torch.dtype,
    weights_mapper: WeightsMapper | None = None,
) -> tuple[LoRAModel, PEFTHelper] | None:
    """Load a single-file Flux3 LoRA, or return ``None`` if it is not one."""
    path = _select_file(Path(lora_path))
    if path is None:
        return None

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = list(checkpoint.keys())
        targets = {key: _target_of(key) for key in keys}
        if not any(target is not None and _RAW_TARGET.fullmatch(target[0]) for target in targets.values()):
            return None
        alpha_by_rank = _declared_alpha(checkpoint.metadata() or {})
        grouped: dict[str, dict[str, torch.Tensor]] = {}
        for key, target in targets.items():
            if target is None:
                raise ValueError(f"Unsupported Flux3 LoRA tensor: {key}")
            name, kind = target
            if not _RAW_TARGET.fullmatch(name):
                raise ValueError(f"Flux3 LoRA target is not a Flux3 projection: {key}")
            parts = grouped.setdefault(name, {})
            if kind in parts:
                raise ValueError(f"Duplicate Flux3 LoRA weight for {name}: {key}")
            parts[kind] = checkpoint.get_tensor(key)

    loras: dict[str, LoRALayerWeights] = {}
    for name, parts in grouped.items():
        weights = _layer_weights(_runtime_name(name, weights_mapper), parts, alpha_by_rank, dtype)
        if weights.module_name in loras:
            raise ValueError(f"Two Flux3 LoRA targets map to {weights.module_name}")
        loras[weights.module_name] = weights

    rank = max(weights.rank for weights in loras.values())
    helper = PEFTHelper.from_dict({"r": rank, "lora_alpha": rank, "target_modules": sorted(loras)})
    return LoRAModel(lora_request.lora_int_id, rank, loras), helper


def _select_file(path: Path) -> Path | None:
    if path.is_dir():
        if (path / "adapter_config.json").is_file():
            return None
        candidates = sorted(path.glob("*.safetensors"))
        if not candidates:
            return None
        if len(candidates) != 1:
            raise ValueError(f"Multiple Flux3 LoRA files in {path}; select one .safetensors file.")
        path = candidates[0]
    if path.suffix != ".safetensors" or not path.is_file():
        return None
    return path


def _target_of(key: str) -> tuple[str, str] | None:
    match = _KEY.fullmatch(key)
    if match is None:
        return None
    if match["alpha_module"] is not None:
        return _raw_name(match["alpha_module"]), "alpha"
    return _raw_name(match["module"]), _KIND[match["kind"]]


def _raw_name(module: str) -> str:
    for prefix in _PREFIXES:
        module = module.removeprefix(prefix)
    for diffusers_prefix, raw_prefix in _DIFFUSERS_BLOCK_PREFIXES.items():
        if module.startswith(diffusers_prefix):
            module = raw_prefix + module.removeprefix(diffusers_prefix)
            break
    for diffusers_suffix, raw_suffix in _DIFFUSERS_PROJECTIONS.items():
        if module.endswith(diffusers_suffix):
            module = module.removesuffix(diffusers_suffix) + raw_suffix
            break
    return module


def _runtime_name(name: str, weights_mapper: WeightsMapper | None) -> str:
    if weights_mapper is None:
        return name
    suffix = ".lora_A.weight"
    mapped = weights_mapper.map_name(name + suffix)
    if mapped is None or not mapped.endswith(suffix):
        raise ValueError(f"Flux3 LoRA weights mapper dropped {name}")
    return mapped.removesuffix(suffix)


def _declared_alpha(metadata: dict[str, str]) -> dict[str, float]:
    """Read ``r``/``lora_alpha`` from a diffusers ``lora_adapter_metadata`` header."""
    raw = metadata.get("lora_adapter_metadata")
    if not raw:
        return {}
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Flux3 LoRA has invalid lora_adapter_metadata") from error
    if not isinstance(config, dict):
        return {}
    config = {key.removeprefix("transformer."): value for key, value in config.items()}
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("Flux3 LoRA rank_pattern/alpha_pattern is not supported")
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if rank is None or alpha is None:
        return {}
    return {str(int(rank)): float(alpha)}


def _layer_weights(
    name: str,
    parts: dict[str, torch.Tensor],
    alpha_by_rank: dict[str, float],
    dtype: torch.dtype,
) -> LoRALayerWeights:
    if "A" not in parts or "B" not in parts:
        raise ValueError(f"Flux3 LoRA requires both A and B weights for {name}")
    a, b = parts["A"], parts["B"]
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] < 1 or b.shape[1] != a.shape[0]:
        raise ValueError(f"Flux3 LoRA shape mismatch for {name}: A={tuple(a.shape)}, B={tuple(b.shape)}")
    rank = a.shape[0]
    alpha_tensor = parts.get("alpha")
    if alpha_tensor is not None:
        if alpha_tensor.numel() != 1:
            raise ValueError(f"Flux3 LoRA alpha must be scalar for {name}")
        alpha = float(alpha_tensor.item())
    else:
        alpha = alpha_by_rank.get(str(rank), float(rank))
    if not math.isfinite(alpha):
        raise ValueError(f"Flux3 LoRA alpha must be finite for {name}")
    return LoRALayerWeights(name, rank, alpha, a.to(dtype=dtype), b.to(dtype=dtype), scaling=alpha / rank)
