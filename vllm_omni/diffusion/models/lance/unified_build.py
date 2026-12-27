# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Iterable, Mapping
from functools import partial

import torch
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader, sharded_weight_loader


def write_native_weights(
    module: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    load_dtypes: Mapping[str, torch.dtype] | None = None,
) -> set[str]:
    targets = module.state_dict(keep_vars=True)
    written: set[str] = set()
    for name, value in weights:
        suffix = name.rsplit(".", 1)[-1]
        if name not in targets and suffix in ("weight_g", "weight_v"):
            original = "original0" if suffix == "weight_g" else "original1"
            name = name.removesuffix(suffix) + f"parametrizations.weight.{original}"
        if name not in targets or name in written:
            raise ValueError(f"unexpected or duplicate native weight {name!r}")
        if load_dtypes is not None:
            value = value.to(dtype=load_dtypes[name])
        default_weight_loader(targets[name], value)
        written.add(name)
    if missing := targets.keys() - written:
        raise ValueError(f"missing native weights: {sorted(missing)[:8]}")
    return written


def declare_wan_vae(model: nn.Module, path: str) -> None:
    from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights

    load_dtypes = {name: tensor.dtype for name, tensor in model.state_dict().items()}
    declare_weights(
        model,
        sources=WeightSource(path, format="torch"),
        writer=partial(write_native_weights, load_dtypes=load_dtypes),
    )


def declare_lance_components(pipeline: nn.Module) -> None:
    from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components

    embedding = pipeline.language_model.model.embed_tokens
    if embedding.shard_indices.num_org_elements == embedding.num_embeddings_per_partition:
        embedding.weight.weight_loader = sharded_weight_loader(0)
    declarations = [
        ComponentDecl("transformer", "dit", "bagel.language_model"),
        ComponentDecl("bagel", "other", "bagel"),
        ComponentDecl("vae", "vae", "vae"),
    ]
    if pipeline.vit_model is not None:
        declarations.append(ComponentDecl("vit_model", "image_encoder", "bagel.vit_model"))
    declare_components(pipeline, declarations)


def restore_rotary_buffers(pipeline: nn.Module) -> None:
    text = pipeline.language_model.model
    sources = [(text.rotary_emb, text.config)]
    if pipeline.vit_model is not None:
        vision = pipeline.vit_model.vision_model
        sources.append((vision.rotary_pos_emb, vision.config))
    with torch.device(pipeline.device):
        for rotary, config in sources:
            reference = type(rotary)(config)
            for name, buffer in rotary.named_buffers():
                buffer.copy_(reference.get_buffer(name))


def resolve_vision_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> Iterable[tuple[str, torch.Tensor]]:
    vision: dict[str, torch.Tensor] = {}
    for name, value in weights:
        if not name.startswith("bagel.vit_model."):
            yield name, value
            continue
        suffix = name.removeprefix("bagel.vit_model.")
        target = "vit_model.vision_model." + suffix.removeprefix("vision_model.")
        if suffix.startswith("vision_model."):
            vision[target] = value
        else:
            vision.setdefault(target, value)
    yield from vision.items()
