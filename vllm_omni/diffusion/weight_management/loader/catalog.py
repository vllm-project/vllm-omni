# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Resolve component declarations before catalog assembly."""

from __future__ import annotations

from collections.abc import Sequence
from operator import attrgetter

from torch import nn

from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery

from ..components import (
    _DECLARATIONS,
    ComponentDecl,
    Role,
)

_FALLBACK_DIT_ATTRS = ("transformer", "transformer_2", "dit", "sr_dit", "language_model", "transformer_blocks", "model")
_FALLBACK_ENCODER_ATTRS = (
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "image_encoder",
    "vision_encoder",
    "mllm",
)
_FALLBACK_VAE_ATTRS = ("vae", "audio_vae", "sound_tokenizer")
_IMAGE_ENCODERS = frozenset(
    ("image_encoder", "vision_encoder", "vision_model", "gen_image_condition_refiner", "conditioning")
)


def _resolve(root: nn.Module, path: str) -> object:
    """Resolve a dotted attribute path, including ordinary objects; return None if missing."""
    try:
        return attrgetter(path)(root) if path else root
    except AttributeError:
        return None


def _infer(pipeline: nn.Module) -> tuple[ComponentDecl, ...]:
    """Return declarations in legacy discovery attribute order, without typed fields.

    Skip missing/non-module attributes and duplicate module objects within a role
    group; encoder roles follow the last path segment."""
    groups: tuple[tuple[Sequence[str], Role], ...]
    if isinstance(pipeline, SupportsComponentDiscovery):
        groups = (
            (pipeline._dit_modules, "dit"),
            (pipeline._encoder_modules, "text_encoder"),
            (pipeline._vae_modules, "vae"),
            (pipeline._resident_modules, "other"),
        )
    else:
        groups = ((_FALLBACK_DIT_ATTRS, "dit"), (_FALLBACK_ENCODER_ATTRS, "text_encoder"), (_FALLBACK_VAE_ATTRS, "vae"))
    declarations = []
    for paths, default_role in groups:
        seen: set[int] = set()
        for path in paths:
            module = _resolve(pipeline, path)
            if not isinstance(module, nn.Module) or id(module) in seen:
                continue
            seen.add(id(module))
            role: Role = default_role
            if role == "text_encoder":
                last = path.rsplit(".", 1)[-1]
                if last in _IMAGE_ENCODERS:
                    role = "image_encoder"
                elif last == "vae":
                    role = "vae"
            declarations.append(ComponentDecl(path, role, path))
    return tuple(declarations)


def _declarations(pipeline: nn.Module) -> tuple[ComponentDecl, ...]:
    declared = _DECLARATIONS.get(pipeline)
    return _infer(pipeline) if declared is None else declared
