# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 component ownership for unified weight management."""

import torch
from torch import nn

from vllm_omni.diffusion.distributed.text_encoder_tp import WeightGatherLinear
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import (
    ComponentDecl,
    ShardGroupSpec,
    declare_components,
    layer_unit_groups,
)

from .parallel import get_magi2_ep_group


def declare_text_weights(model: nn.Module, path: str, unused: tuple[str, ...]) -> ShardGroupSpec | None:
    """Gathered text projections use output rows, including for their biases."""
    shard = None
    rows = {}
    for name, layer in model.named_modules():
        if isinstance(layer, WeightGatherLinear):
            group = layer.tp_group
            current = ShardGroupSpec("magi2_text_tp", group.world_size, group.rank_in_group)
            if shard is not None and current != shard:
                raise ValueError("MAGI-2 text projections must use one TP group")
            shard = current
            for leaf, _ in layer.named_parameters(recurse=False):
                rows[f"{name}.{leaf}"] = shard
    declare_weights(
        model,
        sources=WeightSource(path, exclude=unused),
        rules="transformers.Qwen3_5Model",
        row_shards=rows,
    )
    return shard


def _moe_shard(transformer: nn.Module) -> ShardGroupSpec | None:
    group = transformer.layout.sp
    return ShardGroupSpec("magi2_moe_heads", group.world_size, group.rank) if group.world_size > 1 else None


def declare_base_transformer(pipeline: nn.Module, subfolder: str) -> bool:
    """Use exact copies for the released BF16 layout. Other layouts need the native writer."""
    from .modeling import CHECKPOINT_INDEX_FILE, Magi2Transformer
    from .pipeline import Magi2VideoPipeline

    model = pipeline.transformer
    if (
        type(pipeline) is not Magi2VideoPipeline
        or type(model) is not Magi2Transformer
        or pipeline._moe_precision is not None
        or model.int4_checkpoint is not None
        or model.layout.tp.world_size != 1
        or model.config.moe.num_heads % model.layout.sp.world_size
        or getattr(pipeline.load_weights, "__func__", None) is not Magi2VideoPipeline.load_weights
        or getattr(model.load_weights, "__func__", None) is not Magi2Transformer.load_weights
        or getattr(model._checkpoint_tensor, "__func__", None) is not Magi2Transformer._checkpoint_tensor
        or getattr(model._copy_checked, "__func__", None) is not Magi2Transformer._copy_checked
    ):
        return False
    for tensor in model.state_dict(keep_vars=True).values():
        if (
            tensor.dtype not in (torch.bfloat16, torch.float32)
            or getattr(tensor, "weight_loader", None) is not None
            or getattr(tensor, "checkpoint_weight_transform", None) is not None
        ):
            return False

    shard = _moe_shard(model)
    declare_weights(
        model,
        sources=WeightSource(pipeline.checkpoint_root, subfolder=subfolder, index_file=CHECKPOINT_INDEX_FILE),
        writer="standard",
        row_shards={name: shard for name in model.expert_weight_names()} if shard is not None else {},
        strict_dtype=True,
    )
    return True


def declare_base_components(pipeline: nn.Module, *, text_shard: ShardGroupSpec | None = None) -> None:
    """The released DiT partitions MoE heads across the full sequence group, even with TP."""
    shard = _moe_shard(pipeline.transformer)
    if layer_unit_groups(pipeline.od_config, allgather=True):
        roots = tuple(f"transformer.block.layers.{index}.mlp" for index in pipeline.transformer.config.moe.layers)
        dit = [
            ComponentDecl(
                "transformer",
                "dit",
                "transformer",
                repeated_blocks=(),
                unit_groups={"dense": ("block.layers.*.attention", "block.layers.*.mlp")},
            ),
            ComponentDecl("moe", "dit", roots, repeated_blocks=(), shard_group=shard, unit_groups={"banks": ("",)}),
        ]
    else:
        dit = [ComponentDecl("transformer", "dit", "transformer", repeated_blocks=("block.layers",), shard_group=shard)]
    declare_components(
        pipeline,
        [
            *dit,
            ComponentDecl(
                "text_encoder",
                "text_encoder",
                "text_encoder",
                repeated_blocks=("module.model.language_model.layers",),
                shard_group=text_shard,
            ),
            ComponentDecl("image_vae", "vae", "image_vae"),
            ComponentDecl("video_decoder", "vae", "video_decoder"),
            ComponentDecl("audio_vae", "vae", "audio_vae"),
        ],
    )


def declare_native_components(pipeline: nn.Module) -> None:
    """Keep distinct MoE-head slices out of the same host sharing cohort."""
    group = get_magi2_ep_group()
    shard_group = None
    if group.world_size > 1 and not group.replicated_sequence:
        shard_group = ShardGroupSpec("magi2_moe_heads", group.world_size, group.rank)
    declare_components(
        pipeline,
        [
            ComponentDecl(
                "transformer",
                "dit",
                "transformer",
                repeated_blocks=("block.layers",),
                shard_group=shard_group,
            ),
            ComponentDecl(
                "text_encoder", "text_encoder", "text_encoder", repeated_blocks=("module.text_model.layers",)
            ),
            ComponentDecl("image_vae", "vae", "image_vae"),
            ComponentDecl("video_decoder", "vae", "video_decoder.module"),
            ComponentDecl("audio_decoder", "vae", "audio_decoder"),
        ],
    )
