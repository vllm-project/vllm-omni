# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import weakref

import pytest
from torch import nn

from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.loader.catalog import _declarations

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_explicit_empty_declarations_replace_discovery_once():
    model = nn.Module()
    model.transformer = nn.Linear(2, 2)
    assert _declarations(model) == (ComponentDecl("transformer", "dit", "transformer"),)
    declare_components(model, [])
    assert _declarations(model) == ()
    with pytest.raises(ConstructionError, match="only once"):
        declare_components(model, [])
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None


def test_discovery_deduplicates_aliases_and_preserves_role_order():
    model = nn.Module()
    model.transformer = model.dit = nn.Linear(2, 2)
    model.text_encoder = nn.Linear(2, 2)
    model.vae = nn.Linear(2, 2)
    assert [(decl.path, decl.role) for decl in _declarations(model)] == [
        ("transformer", "dit"),
        ("text_encoder", "text_encoder"),
        ("vae", "vae"),
    ]


@pytest.mark.parametrize(
    "name,role", [("vision_model", "image_encoder"), ("vae", "vae"), ("audio_encoder", "text_encoder")]
)
def test_declared_encoder_paths_use_the_last_segment(name, role):
    model = nn.Module()
    model.box = nn.Module()
    setattr(model.box, name, nn.Linear(2, 2))
    model._dit_modules = []
    model._encoder_modules = [f"box.{name}"]
    model._vae_modules = []
    model._resident_modules = []
    assert _declarations(model) == (ComponentDecl(f"box.{name}", role, f"box.{name}"),)
