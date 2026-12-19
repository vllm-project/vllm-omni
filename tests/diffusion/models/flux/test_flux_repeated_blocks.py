# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FLUX.1 lists both its double- and single-stream blocks for regional compile."""

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.models.flux.flux_transformer import FluxTransformer2DModel

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_repeated_blocks_list_both_block_types():
    assert FluxTransformer2DModel._repeated_blocks == ["FluxTransformerBlock", "FluxSingleTransformerBlock"]


def test_regionally_compile_matches_both_block_types_by_class(monkeypatch):
    """Match both FLUX block types by class name alone, without _layerwise_offload_blocks_attrs.

    Uses stand-in blocks with the real class names because building the real
    FLUX blocks needs an accelerator platform.
    """
    double = type("FluxTransformerBlock", (nn.Identity,), {})
    single = type("FluxSingleTransformerBlock", (nn.Identity,), {})
    model = nn.Module()
    model._repeated_blocks = FluxTransformer2DModel._repeated_blocks
    model.transformer_blocks = nn.ModuleList([double()])
    model.single_transformer_blocks = nn.ModuleList([single(), single()])
    compiled = []

    def fake_compile(fn, *args, **kwargs):
        compiled.append(type(fn.__self__).__name__)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    regionally_compile(model, dynamic=False)
    assert compiled == ["FluxTransformerBlock", "FluxSingleTransformerBlock", "FluxSingleTransformerBlock"]


def test_repeated_blocks_names_resolve_to_real_classes():
    import vllm_omni.diffusion.models.flux.flux_transformer as ft

    for name in FluxTransformer2DModel._repeated_blocks:
        assert hasattr(ft, name), f"_repeated_blocks entry {name!r} does not match a class in flux_transformer"
