# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Iterable
from math import gcd
from pathlib import Path

import torch
from torch import nn

from vllm_omni.diffusion.models.lance.unified_build import write_native_weights

_W13_SCRATCH_BYTES = 16 << 20


def _defer_weight_norm(decoder: nn.Module) -> None:
    from torch.nn.utils.weight_norm import WeightNorm

    for layer in list(decoder.modules()):
        for hook in tuple(layer._forward_pre_hooks.values()):
            if isinstance(hook, WeightNorm):
                nn.utils.remove_weight_norm(layer, name=hook.name)
                nn.utils.parametrizations.weight_norm(layer, name=hook.name, dim=hook.dim)


def declare_audio_decoder(decoder: nn.Module, path: Path) -> None:
    from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights

    from .audio_decoder import _CHECKPOINT_PREFIX

    _defer_weight_norm(decoder)
    declare_weights(
        decoder,
        sources=WeightSource(str(path), include=(_CHECKPOINT_PREFIX + "*",)),
        writer=_write_audio,
    )


def _write_audio(module: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
    from .audio_decoder import convert_stable_audio_decoder_state_dict

    selected = {}
    for key, value in weights:
        if key in selected:
            raise ValueError(f"duplicate Stable Audio decoder key {key!r}")
        selected[key] = value
    return write_native_weights(module, convert_stable_audio_decoder_state_dict(selected).items())


def declare_turbo_decoder(module: nn.Module, path: Path) -> None:
    from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights, inspect_checkpoint

    metadata = inspect_checkpoint(str(path), format="torch")
    nested = next((key for key in ("ema_state_dict", "state_dict") if key in metadata.mapping_keys), None)
    declare_weights(
        module,
        sources=WeightSource(str(path), format="torch", nested_key=nested, include=("decoder.*", "module.decoder.*")),
        writer=_write_turbo,
    )


def _write_turbo(module: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
    return write_native_weights(module, ((name.removeprefix("module."), value) for name, value in weights))


def build_text_model(path: str, dtype: torch.dtype, *, local_files_only: bool) -> nn.Module:
    from transformers import Qwen3_5TextModel

    from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights

    config = Qwen3_5TextModel.config_class.from_pretrained(path, local_files_only=local_files_only)
    model = Qwen3_5TextModel._from_config(config, dtype=dtype)
    prefix = "model.language_model."
    declare_weights(model, sources=WeightSource(path, include=(prefix + "*",), strip_prefix=prefix), writer=_write_text)
    return model


def _write_text(module: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
    targets = dict(module.named_parameters())

    def local_weights():
        for name, value in weights:
            part = getattr(targets.get(name), "checkpoint_slice", None)
            yield name, value if part is None else value[part]

    return write_native_weights(module, local_weights())


def declare_magi2_components(pipeline: nn.Module) -> None:
    from vllm_omni.diffusion.distributed.parallel_state import get_text_encoder_tp_group
    from vllm_omni.diffusion.weight_management.components import ComponentDecl, ShardGroupSpec, declare_components

    from .parallel import get_magi2_ep_group, get_magi2_tp_group

    tp = get_magi2_tp_group()
    ep = get_magi2_ep_group()
    moe_shard = None
    if tp.world_size == 1 and ep.world_size > 1:
        moe_shard = ShardGroupSpec("magi2_moe_heads", ep.world_size, ep.rank)
    declarations = [
        ComponentDecl(
            "transformer",
            "dit",
            "transformer",
            repeated_blocks=("block.layers",),
            shard_group=moe_shard,
        ),
    ]
    if not isinstance(pipeline.text_encoder.module, nn.Identity):
        shard = None
        if pipeline._text_encoder_tp > 1:
            group = get_text_encoder_tp_group(pipeline._text_encoder_tp)
            size = group.world_size // gcd(group.world_size, tp.world_size)
            if size > 1:
                rank = (pipeline._parallel_group.rank // tp.world_size) % size
                shard = ShardGroupSpec("magi2_text_encoder", size, rank)
        declarations.append(
            ComponentDecl(
                "text_encoder",
                "text_encoder",
                "text_encoder",
                repeated_blocks=("module.text_model.layers",),
                shard_group=shard,
            )
        )
    for name in ("image_vae", "video_decoder", "audio_decoder"):
        if not isinstance(getattr(pipeline, name).module, nn.Identity):
            path = "video_decoder.module" if name == "video_decoder" else name
            declarations.append(ComponentDecl(name, "vae", path))
    declare_components(pipeline, declarations)


@torch.no_grad()
def _write_w13(moe: nn.Module, gate: torch.Tensor, up: torch.Tensor) -> None:
    target = moe.W13
    local = moe.local_flatten_num_experts
    if gate.shape != up.shape or gate.ndim != 3 or gate.shape[1:] != (moe.d_head, moe.d_expert):
        raise ValueError(f"invalid MAGI-2 gate/up shapes: {gate.shape}, {up.shape}")
    if gate.shape[0] not in (local, moe.num_heads * moe.num_experts):
        raise ValueError(f"invalid MAGI-2 gate/up expert count: {gate.shape[0]}")
    if target.shape != (local, 2 * moe.d_expert, moe.d_head):
        raise ValueError(f"invalid MAGI-2 W13 shape: {target.shape}")
    gate, up = moe.ep_slice(gate), moe.ep_slice(up)
    per_expert = target[0].numel() * target.element_size()
    chunk = min(local, max(1, _W13_SCRATCH_BYTES // per_expert))
    scratch = torch.empty((chunk, *target.shape[1:]), device="meta" if target.is_meta else "cpu", dtype=target.dtype)
    for start in range(0, local, chunk):
        end = min(start + chunk, local)
        packed = scratch[: end - start]
        packed[:, 0::2].copy_(gate[start:end].transpose(1, 2))
        packed[:, 1::2].copy_(up[start:end].transpose(1, 2))
        target[start:end].copy_(packed)


def prepare_dit_weights(
    transformer: nn.Module, weights: Iterable[tuple[str, torch.Tensor]], *, use_ema: bool
) -> tuple[Iterable[tuple[str, torch.Tensor]], set[str]]:
    from .layers import Magi2MultiHeadMoE

    values: dict[str, torch.Tensor] = {}
    for raw, value in weights:
        name = raw.removeprefix("transformer.")
        if name in values:
            raise ValueError(f"duplicate MAGI-2 checkpoint key {name!r}")
        values[name] = value
    written = set()
    for path, module in transformer.named_modules():
        if not isinstance(module, Magi2MultiHeadMoE):
            continue
        if use_ema:
            bias = f"{path}.router.expert_bias"
            if bias + "_ema" in values:
                values[bias] = values[bias + "_ema"]
        if not hasattr(module, "W13"):
            continue
        gate, up, destination = (f"{path}.{key}" for key in ("W_gate", "W_up", "W13"))
        if gate not in values or up not in values or destination in values:
            raise ValueError(f"expected exactly one gate/up pair for {destination}")
        _write_w13(module, values.pop(gate), values.pop(up))
        written.add(destination)
    return values.items(), written
