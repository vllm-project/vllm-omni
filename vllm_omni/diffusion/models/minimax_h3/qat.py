# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""H3 integration for native checkpoints using the shared MXFP4 methods."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.offloader.config import ResolvedOffload


@dataclass(frozen=True)
class H3TransformerCheckpoint:
    path: Path
    config: dict[str, Any]
    release: dict[str, Any]


def resolve_h3_transformer_checkpoint(
    path: str | None,
    *,
    partition: str,
    modular: bool,
    runtime_lora: bool,
    base_config: dict[str, Any],
) -> H3TransformerCheckpoint | None:
    """Use a merged native transformer while retaining official components.

    The adjacent partition index belongs to the delivered transformer, so its
    distilled schedule cannot silently inherit the official 50-step defaults.
    """
    if path is None:
        return None
    if modular or partition not in {"fl2va", "ref2va"}:
        raise ValueError("transformer_checkpoint requires a single native H3 partition; set task_type explicitly")
    if runtime_lora:
        raise ValueError("transformer_checkpoint contains merged adapters; remove runtime LoRA options")
    if not isinstance(path, str) or not path:
        raise ValueError("transformer_checkpoint must be a local transformer directory")
    root = Path(path).expanduser().resolve()
    config_path, index_path = root / "config.json", root.parent / "model_index.json"
    if not config_path.is_file() or not index_path.is_file() or not any(root.glob("*.safetensors")):
        raise ValueError(
            "transformer_checkpoint requires config.json, safetensors weights and the adjacent parent model_index.json"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    release = index.get("_minimax_h3") if isinstance(index, dict) else None
    if not isinstance(config, dict) or not isinstance(release, dict):
        raise ValueError("transformer_checkpoint requires object config and _minimax_h3 release metadata")
    from .minimax_h3_blocks import MiniMaxH3DiTArchConfig

    if MiniMaxH3DiTArchConfig.from_mapping(config) != MiniMaxH3DiTArchConfig.from_mapping(base_config) or float(
        config.get("rope_theta", 10000.0)
    ) != float(base_config.get("rope_theta", 10000.0)):
        raise ValueError("transformer_checkpoint architecture must match the selected official H3 model")
    tasks = release.get("tasks")
    allowed_tasks = {"ref2va"} if partition == "ref2va" else {"t2va", "fl2va"}
    if (
        str(release.get("partition", "")).lower() != partition
        or not isinstance(tasks, list)
        or not tasks
        or not all(isinstance(task, str) and task.lower() in allowed_tasks for task in tasks)
    ):
        raise ValueError("transformer_checkpoint release partition/tasks do not match the selected H3 partition")
    from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule

    if DMD2SigmaSchedule.from_metadata(release) is None:
        raise ValueError("transformer_checkpoint must declare its distilled base_schedule")
    shifts = release.get("sigma_shift_scales")
    if not isinstance(shifts, dict) or any(
        type(shifts.get(key)) not in (int, float) or not math.isfinite(shifts[key]) or shifts[key] <= 0
        for key in ("video", "audio")
    ):
        raise ValueError("transformer_checkpoint must declare finite positive video/audio sigma_shift_scales")
    return H3TransformerCheckpoint(root, config, release)


def is_serialized_mxfp4(config: "QuantizationConfig | None") -> bool:
    if config is None:
        return False
    return (config.get_name() == "mxfp4" and bool(getattr(config, "is_checkpoint_mxfp4_serialized", False))) or (
        config.get_name() == "mxfp4_dualscale" and bool(getattr(config, "is_checkpoint_serialized", False))
    )


def h3_quantization_lora_error(config: "QuantizationConfig | None") -> str | None:
    """Return the offline-merge requirement for an H3 quantization policy."""
    if is_serialized_mxfp4(config):
        return (
            "MiniMax-H3 serialized MXFP4 requires LoRA to be merged before quantization export; "
            "remove runtime LoRA options"
        )
    if config is not None:
        if config.get_name() == "serialized_convrot_int8":
            from .lora_fold_int8 import _fold_mode

            if _fold_mode() == "off":
                return (
                    "MiniMax-H3 serialized INT8-ConvRot checkpoint does not support runtime LoRA; "
                    "remove runtime LoRA options or enable LORA folding (U24_LORA_FOLD=sr)"
                )
        if config.get_name() == "mxfp4_fake":
            return "MiniMax-H3 fake quantization requires LoRA to be merged before loading"
        if config.get_name() == "mxfp4" and getattr(config, "mxfp4_recipe", None) == "mxfp4_c7":
            return "native C7 requires LoRA to be merged before loading"
    return None


def read_transformer_quant_metadata(transformer_path: Path) -> dict[str, Any] | str | None:
    """Read runtime quantization metadata from the partition's transformer config."""
    config_path = transformer_path / "config.json"
    if not config_path.is_file():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in MiniMax-H3 transformer config: {config_path}")
    return config.get("quantization_config")


def validate_h3_transformer_offload(config: "QuantizationConfig | None", offload: "ResolvedOffload") -> None:
    from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, OffloadStrategy

    if (
        config is not None
        and config.get_name() == "mxfp4"
        and getattr(config, "mxfp4_recipe", None) == "mxfp4_c7"
        and offload.offloads(DIT_COMPONENT)
        and offload.strategy
        in (OffloadStrategy.LAYER_WISE, OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE)
    ):
        raise ValueError(
            "MiniMax-H3 native C7 does not support transformer layerwise, distributed layerwise or submodule offload; "
            "disable DiT offload or select text_encoder-only offload"
        )


def resolve_h3_transformer_quant_config(
    config: "QuantizationConfig | None",
    disk_config: dict[str, Any] | str | None,
    *,
    diffusers_weights: bool,
    runtime_lora: bool,
    require_dense: bool = False,
) -> "QuantizationConfig | None":
    """Resolve transformer storage metadata without changing other components.

    This initial serialized MX path consumes native H3 tensor names and the
    shared methods' numeric-FP4/scale layouts. It never dequantizes and
    requantizes an exported checkpoint or guesses its training recipe.
    """
    from vllm_omni.quantization.factory import resolve_quant_config_from_disk

    if require_dense and disk_config:
        raise ValueError("H3 control requires dense weights; checkpoint quantization is not supported")

    lora_error = h3_quantization_lora_error(config)
    if runtime_lora and lora_error is not None:
        raise ValueError(lora_error)

    ignored_layers = None
    if isinstance(disk_config, dict) and ("ignored_layers" in disk_config or "modules_to_not_convert" in disk_config):
        ignored_layers = disk_config.get("ignored_layers") or disk_config.get("modules_to_not_convert") or []

    if config is not None and config.get_name() == "mxfp4_fake":
        if isinstance(disk_config, str) and disk_config not in {"mxfp4", "mxfp4_fake"}:
            raise ValueError("MiniMax-H3 fake quantization requires a floating MXFP4 QAT checkpoint")
        if isinstance(disk_config, dict):
            if disk_config.get("is_checkpoint_mxfp4_serialized") or disk_config.get("is_checkpoint_serialized"):
                raise ValueError("MiniMax-H3 fake quantization requires floating weights, not a serialized checkpoint")
            method = disk_config.get("quant_method")
            if method not in (None, "mxfp4", "mxfp4_fake"):
                raise ValueError("MiniMax-H3 fake quantization requires a floating MXFP4 QAT checkpoint")
            if ignored_layers is not None and ignored_layers != config.ignored_layers:
                raise ValueError("mxfp4_fake ignored_layers must explicitly match the checkpoint policy")
        return config

    if config is not None and config.get_name() == "mxfp4" and getattr(config, "mxfp4_recipe", None) == "mxfp4_c7":
        if isinstance(disk_config, dict):
            if disk_config.get("is_checkpoint_mxfp4_serialized") or disk_config.get("is_checkpoint_serialized"):
                raise ValueError("native C7 requires floating checkpoint weights")
            if disk_config.get("quant_method") not in (None, "mxfp4", "mxfp4_fake"):
                raise ValueError("native C7 requires a floating MXFP4 QAT checkpoint")
            if disk_config.get("mxfp4_recipe", config.mxfp4_recipe) != config.mxfp4_recipe:
                raise ValueError("native C7 mxfp4_recipe must match the checkpoint policy")
            if ignored_layers is not None and ignored_layers != config.ignored_layers:
                raise ValueError("native C7 ignored_layers must match the checkpoint policy")
        elif disk_config not in (None, "mxfp4", "mxfp4_fake"):
            raise ValueError("native C7 requires a floating MXFP4 QAT checkpoint")
        return config

    if isinstance(disk_config, dict) and (
        disk_config.get("quant_scheme") == "mxfp4_c7" or disk_config.get("use_torch_fake_quant")
    ):
        if (
            "mxfp4_recipe" in disk_config
            or disk_config.get("is_checkpoint_mxfp4_serialized")
            or disk_config.get("is_checkpoint_serialized")
        ):
            raise ValueError(
                "MiniMax-H3 checkpoint mixes training metadata with an explicit runtime quantization policy"
            )
        if config is None:
            return None
        raise ValueError(
            "MiniMax-H3 training fake-quant metadata is not a runtime MXFP4 contract; "
            "provide the matched quantization recipe/config instead of assuming mxfp4_c7 equals OCP or UOS"
        )
    disk_method = disk_config.get("quant_method") if isinstance(disk_config, dict) else disk_config
    resolved = (
        resolve_quant_config_from_disk(config, disk_config) if disk_method in {"mxfp4", "mxfp4_dualscale"} else config
    )
    if is_serialized_mxfp4(resolved):
        if diffusers_weights:
            raise ValueError(
                "MiniMax-H3 serialized MXFP4 requires native H3 tensor names and grouped-by-head QKV; "
                "export a native checkpoint before loading Diffusers QAT weights"
            )
    lora_error = h3_quantization_lora_error(resolved)
    if runtime_lora and lora_error is not None:
        raise ValueError(lora_error)
    return resolved
