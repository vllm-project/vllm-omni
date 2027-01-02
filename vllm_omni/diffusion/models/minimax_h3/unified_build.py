# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native H3 configuration factories and explicit checkpoint ownership."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights, inspect_checkpoint
from vllm_omni.diffusion.weight_management.components import (
    ComponentDecl,
    ShardGroupSpec,
    declare_components,
    layer_unit_groups,
    using_unified_weights,
)
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.model_executor.models.minimax_h3.checkpoint import resolve_minimax_h3_partition

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from .latent_upscaler import MiniMaxH3LatentUpscaler


def encoder_uses_allgather(config: OmniDiffusionConfig) -> bool:
    """H3 names its encoder after its role, so both selectors use the same key."""
    return "text_encoder" in layer_unit_groups(config, allgather=True)


def vision_rotary_device(config: OmniDiffusionConfig, device: torch.device) -> torch.device:
    """Match legacy H3 initialization placement without accessing the device."""
    from vllm_omni.diffusion.weight_management.policy import cached_policy

    from .vae_mxfp8 import supports_h3_vae_mxfp8_cpu_load

    quant = config.quantization_config
    if quant is None and config.parallel_config.use_hsdp:
        return torch.device("cpu")
    if cached_policy(config) is None:
        return device
    offline = getattr(quant, "data_type", None) == "mx_fp" or getattr(quant, "is_checkpoint_quantized", False)
    if quant is None or offline or supports_h3_vae_mxfp8_cpu_load(quant, device):
        return torch.device("cpu")
    return device


def validate_native_profile(config: OmniDiffusionConfig, *, decoder: bool = False) -> None:
    """Reject optional tensor-reading profiles before native construction starts."""
    if not using_unified_weights():
        return
    additional = config.additional_config or {}
    unsupported = [
        key
        for key in (
            "minimax_h3_file_backed_offload",
            "offline_quantization",
            "minimax_h3_adaln_cache_path",
            "minimax_h3_ref_adaln_cache_path",
            "video_vae_decoder",
            "lightvae_decoder_path",
        )
        if additional.get(key)
    ]
    quant_config = getattr(config, "quantization_config", None)
    if quant_config is not None:
        from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

        from vllm_omni.quantization.component_config import ComponentQuantizationConfig

        if not isinstance(quant_config, (OnlineQuantizationConfig, ComponentQuantizationConfig)):
            unsupported.append("quantization_config (requires registered online output layouts)")
    lora_path = getattr(config, "lora_path", None)
    if lora_path and (decoder or getattr(config, "lora_backend", "peft") != "peft"):
        from .fasth3 import (
            _is_fasth3_release,
            _resolve_adapter_file,
            _resolve_dit_attention_backend,
            _safetensors_metadata,
        )
        from .vdnh3 import _checkpoint_dir, _vdn_spec

        paths = [lora_path] if isinstance(lora_path, str) else list(lora_path)
        accepted = len(paths) == 1 and not decoder
        vdn_backend = _resolve_dit_attention_backend(config) == "VDNH3_ATTN"
        for path in paths:
            root = _checkpoint_dir(path, from_hub=vdn_backend) or Path(path)
            vdn = _vdn_spec(root) is not None
            file = None if vdn else _resolve_adapter_file(path)
            accepted = accepted and (vdn or file is not None and _is_fasth3_release(_safetensors_metadata(file)))
        if not accepted:
            unsupported.append(
                "lora_path (requires a released FastH3 or VDN fusion-only artifact on the generation pipeline)"
            )
    for key in ("controlnet_model_path", "kv_offload_config"):
        if getattr(config, key, None):
            unsupported.append(key)
    if getattr(config, "cache_backend", None) not in (None, "none"):
        unsupported.append("cache_backend")
    if not decoder:
        cache = config.cache_config or {}
        offload = (
            cache.get("minimax_h3_adaln_offload", False)
            if isinstance(cache, Mapping)
            else getattr(cache, "minimax_h3_adaln_offload", False)
        )
        if offload:
            unsupported.append("minimax_h3_adaln_offload")
        if resolve_minimax_h3_partition(str(config.model), config.task_type, auto_partition="combined") != "fl2va":
            unsupported.append("task_type (select fl2va)")
    if unsupported:
        raise ConstructionError("native H3 unified does not support: " + ", ".join(unsupported))


def _native_tensors(module: nn.Module) -> dict[str, torch.Tensor]:
    """Select parameters and checkpointed buffers without derived RoPE caches."""
    tensors = dict(module.named_parameters())
    persistent = module.state_dict().keys()
    tensors.update((name, tensor) for name, tensor in module.named_buffers() if name in persistent)
    return tensors


def write_native_vae(
    module: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    load_dtypes: Mapping[str, torch.dtype] | None = None,
) -> set[str]:
    """Copy every dense native VAE or resizer tensor exactly once.

    Args:
        module: Constructed native VAE or resizer subtree receiving checkpoint tensors.
        weights: Named source tensors using canonical destination names or released
            ``weight_g``/``weight_v`` names for parametrized convolution weights.
        load_dtypes: Original checkpoint layout and rounding dtypes, captured
            before folding audio convolutions and converting to FP32.

    Returns:
        The canonical destination names written into ``module``.

    Raises:
        ValueError: A destination is missing, duplicated or unexpected.
    """
    tensors = _native_tensors(module)
    source_layout = load_dtypes if load_dtypes is not None else tensors
    expected = set(source_layout)
    written: set[str] = set()
    pending: dict[str, torch.Tensor] = {}
    for name, tensor in weights:
        suffix = name.rsplit(".", 1)[-1]
        if name not in source_layout and suffix in ("weight_g", "weight_v"):
            original = "original0" if suffix == "weight_g" else "original1"
            mapped = name.removesuffix(suffix) + f"parametrizations.weight.{original}"
            if mapped in source_layout:
                name = mapped
        if name not in expected:
            raise ValueError(f"unexpected or duplicate native H3 VAE weight {name!r}")
        expected.remove(name)
        if load_dtypes is not None:
            tensor = tensor.to(dtype=load_dtypes[name])
        if name not in tensors:
            prefix, _, index = name.rpartition("parametrizations.weight.original")
            target = prefix + "weight"
            if index not in ("0", "1") or target not in tensors:
                raise ValueError(f"unexpected native H3 VAE weight {name!r}")
            conv = module.get_submodule(prefix.rstrip("."))
            g_shape, v_shape, dim = conv._omni_weight_norm
            if tensor.shape != (g_shape if index == "0" else v_shape):
                raise ValueError(f"invalid native H3 weight norm shape for {name!r}")
            other = pending.pop(target, None)
            if other is None:
                pending[target] = tensor
                continue
            g, v = (tensor, other) if index == "0" else (other, tensor)
            weight = tensors[target]
            tensor = v if weight.is_meta else torch._weight_norm(v.to(weight), g.to(weight), dim)
            name = target
        elif name.endswith(("act.alpha", "act.beta")):
            prefix = name.removesuffix(f"act.{suffix}")
            inverse = suffix == "beta"
            target = prefix + ("_omni_sn_inv_beta" if inverse else "_omni_sn_alpha")
            if target in tensors:
                from .ops.vae.audio_fast import _snake_coefficient

                coefficient = tensors[target]
                value = tensor.view(-1)
                if not coefficient.is_meta:
                    act = module.get_submodule(prefix + "act")
                    value = _snake_coefficient(act, tensor.to(coefficient), inverse=inverse)
                default_weight_loader(coefficient, value)
                written.add(target)
        default_weight_loader(tensors[name], tensor)
        written.add(name)
    if expected:
        raise ValueError(f"missing native H3 VAE weights: {sorted(expected)}")
    if missing := tensors.keys() - written:
        raise ValueError(f"missing native H3 VAE weights: {sorted(missing)}")
    return written


def _vae_writer(model: nn.Module) -> partial[set[str]]:
    """Preserve pre-conversion rounding even when the final storage dtype changes."""
    return partial(write_native_vae, load_dtypes={key: t.dtype for key, t in _native_tensors(model).items()})


_VIDEO_PARTS = {"encoder": ("encoder", "quant_conv"), "decoder": ("post_quant_conv", "decoder")}


def build_video_vae(component_path: str, config: dict[str, Any], *, encode_only: bool, decode_only: bool) -> nn.Module:
    """Construct the checkpoint's exact native video tree from JSON only."""
    from .vae import _build_video_model, _remove_modules

    dtype = torch.float32 if encode_only else torch.get_default_dtype()
    wrapper, model = _build_video_model(component_path, config, dtype=dtype)
    if encode_only:
        _remove_modules(model, _VIDEO_PARTS["decoder"])
    elif decode_only:
        _remove_modules(model, _VIDEO_PARTS["encoder"])
    for name in (*_VIDEO_PARTS["encoder"], *_VIDEO_PARTS["decoder"]):
        child = getattr(model, name, None)
        if child is None:
            continue
        declare_weights(
            child,
            sources=WeightSource(
                str(Path(component_path) / config["source_path"]),
                files=(config["source_safetensors_path"],),
                include=(f"{name}.*",),
                strip_prefix=f"{name}.",
            ),
            writer=_vae_writer(child),
        )
    return wrapper(model.eval())


def build_audio_vae(component_path: str, config: dict[str, Any], *, encode_only: bool, decode_only: bool) -> nn.Module:
    """Construct DAC/BigVGAN from YAML and metadata without its eager state reader."""
    from .vae import _build_audio_model, _remove_modules

    dtype = torch.float32 if encode_only else torch.get_default_dtype()
    wrapper, model = _build_audio_model(component_path, config, dtype=dtype)
    if encode_only:
        _remove_modules(model, ("decoder", "dec_in_proj", "logs_proj"))
    elif decode_only:
        _remove_modules(model, ("encoder", "pre_block", "mean_proj"))
    declare_weights(
        model,
        sources=WeightSource(
            component_path,
            files=(config["source_safetensors_path"],),
            include=tuple(f"{name}.*" for name, _ in model.named_children()),
        ),
        writer=_vae_writer(model),
    )
    return wrapper(model.eval())


def build_latent_upscaler(
    path: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    latents_mean: Sequence[float],
    latents_std: Sequence[float],
    chunk_frames: int = 0,
    resident: bool = False,
) -> MiniMaxH3LatentUpscaler:
    """Infer the released resizer from immutable headers and defer all weight copies."""
    from .latent_upscaler import (
        MiniMaxH3LatentResizer3D,
        MiniMaxH3LatentUpscaler,
        _resolve_checkpoint_file,
        detect_minimax_h3_upscaler_arch,
    )

    file = _resolve_checkpoint_file(path)
    metadata = inspect_checkpoint(str(file))
    nested_key = "model" if "model" in metadata.mapping_keys else None
    if nested_key is not None:
        metadata = inspect_checkpoint(str(file), format=metadata.format, nested_key=nested_key)
    prefix = "upscaler." if any(name.startswith("upscaler.") for name in metadata.tensors) else ""
    headers = {
        name.removeprefix(prefix): torch.empty(header.shape, dtype=header.dtype, device="meta")
        for name, header in metadata.tensors.items()
        if not prefix or name.startswith(prefix)
    }
    arch = detect_minimax_h3_upscaler_arch(headers)
    with torch.device("meta"):
        resizer = MiniMaxH3LatentResizer3D(arch)
    model = MiniMaxH3LatentUpscaler(
        resizer,
        device=device,
        dtype=dtype,
        latents_mean=latents_mean,
        latents_std=latents_std,
        chunk_frames=chunk_frames,
        resident=resident,
    )
    declare_weights(
        resizer,
        sources=WeightSource(
            str(file),
            format=metadata.format,
            nested_key=nested_key,
            include=(f"{prefix}*",) if prefix else (),
            strip_prefix=prefix,
        ),
        writer=write_native_vae,
    )
    return model


def declare_native_components(pipeline: nn.Module) -> None:
    """Declare native DiT, Qwen, video/audio VAE and optional resizer ownership."""
    if not using_unified_weights():
        return
    declarations = []
    if getattr(pipeline, "transformer", None) is not None:
        declarations.append(
            ComponentDecl(
                "transformer",
                "dit",
                "transformer",
                repeated_blocks=("blocks",),
                unit_groups={"adaln": ("blocks.*.adaln_proj.linear", "final_layer.adaln_proj.linear")},
            )
        )
    encoder = getattr(pipeline, "text_encoder", None)
    if encoder is not None:
        group = encoder.encoder_group
        declarations.append(
            ComponentDecl(
                "text_encoder",
                "text_encoder",
                "text_encoder",
                repeated_blocks=("vision.blocks", "text_model.layers") if encoder.is_loaded else None,
                shard_group=ShardGroupSpec("h3_text_encoder", group.world_size, group.rank_in_group)
                if encoder.is_loaded
                else None,
            )
        )
    video = getattr(pipeline, "video_vae", None)
    if video is not None:
        for part, names in _VIDEO_PARTS.items():
            roots = tuple(f"video_vae.remote.model.{name}" for name in names if hasattr(video.model, name))
            if roots:
                declarations.append(ComponentDecl(f"video_vae_{part}", "vae", roots))
    if getattr(pipeline, "audio_vae", None) is not None:
        declarations.append(ComponentDecl("audio_vae", "vae", "audio_vae"))
    if getattr(pipeline, "latent_upscaler", None) is not None:
        declarations.append(ComponentDecl("latent_upscaler", "other", "latent_upscaler.resizer"))
    declare_components(pipeline, declarations)
