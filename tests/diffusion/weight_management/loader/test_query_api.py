# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import weakref
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.weight_management import components as queries
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import LifecycleError
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def model_with_catalog():
    model = nn.Module()
    model.box = nn.Module()
    model.box.dit = nn.Linear(2, 2, device="meta")
    model.alias = model.box.dit
    model.other_dit = nn.Linear(2, 2, device="meta")
    model.encoder = nn.Linear(2, 2, device="meta")
    model.encoder_alias = model.encoder
    model.empty = nn.Identity()
    model._lora_components = ("encoder_alias", "alias", "empty", "missing")
    declare_components(
        model,
        (
            ComponentDecl("z", "dit", ("box.dit", "alias"), repeated_blocks=()),
            ComponentDecl("a", "dit", "other_dit"),
            ComponentDecl("encoder", "text_encoder", "encoder"),
            ComponentDecl("empty", "dit", "empty"),
        ),
    )
    return model, build_catalog(model)


def forbidden():
    pytest.fail("unified queries must not evaluate legacy expressions")


def test_queries_keep_declaration_order_canonical_aliases_and_tensorless_ranks(unified):
    model, catalog = model_with_catalog()
    assert tuple(catalog.entries) == ("a", "encoder", "z")
    assert queries.component_paths(model, "dit", legacy=forbidden) == ("box.dit", "other_dit")
    assert queries.component_paths(model, "vae", legacy=forbidden) == ()
    assert queries.lora_target_paths(model, legacy=forbidden) == ("box.dit", "other_dit", "encoder")
    assert queries.repeated_block_paths(model, "z", legacy=forbidden) == ()
    with pytest.raises(LifecycleError, match="not been planned"):
        queries.repeated_block_paths(model, "a", legacy=forbidden)
    catalog.set_discovered_blocks("a", ("layers",))
    assert queries.repeated_block_paths(model, "a", legacy=forbidden) == ("layers",)


def test_legacy_queries_evaluate_original_callbacks_without_a_catalog():
    model = nn.Module()
    assert not queries.using_unified_weights()
    for query in (
        lambda callback: queries.component_paths(model, "dit", legacy=callback),
        lambda callback: queries.lora_target_paths(model, legacy=callback),
        lambda callback: queries.repeated_block_paths(model, "missing", legacy=callback),
    ):
        original = Mock(return_value=["b", "a", "b"])
        assert query(original) == ("b", "a", "b")
        original.assert_called_once_with()
    original = Mock(return_value=False)
    assert queries.fully_resident(model, "missing", legacy=original) is False
    original.assert_called_once_with()
    build_catalog(model)
    with pytest.raises(LifecycleError, match="legacy"):
        queries.catalog(model)


def test_residency_and_generation_have_one_catalog_owner_and_weak_lifetime(unified):
    model, catalog = model_with_catalog()
    before = set(vars(model))
    assert queries.weight_generation(model) == 0
    with pytest.raises(LifecycleError, match="not been committed"):
        queries.fully_resident(model, "z", legacy=forbidden)
    catalog.entries["z"].hsdp_managed = True
    catalog.set_fully_resident("z", False)
    catalog.set_fully_resident("a", True)
    assert queries.fully_resident(model, "z", legacy=forbidden) is False
    assert queries.fully_resident(model, "a", legacy=forbidden) is True
    assert queries.weight_generation(model) == 0
    queries.bump_weight_generation(model)
    queries.bump_weight_generation(model)
    assert queries.weight_generation(model) == 2
    replacement, _ = model_with_catalog()
    assert queries.weight_generation(replacement) == 0
    assert set(vars(model)) == before
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None
    with pytest.raises(LifecycleError, match="no live pipeline"):
        queries.pipeline_of(catalog)


def test_execution_device_uses_distributed_resolver(monkeypatch):
    from vllm_omni.diffusion.distributed import utils

    resolver = Mock(return_value=torch.device("cpu"))
    monkeypatch.setattr(utils, "get_local_device", resolver)
    assert queries.execution_device() == torch.device("cpu")
    resolver.assert_called_once_with()


def test_explicit_lora_wrapper_spanning_multiple_owners(unified):
    model = nn.Module()
    model.bagel = nn.Module()
    model.bagel.dit = nn.Linear(2, 2, device="meta")
    model.bagel.connector = nn.Linear(2, 2, device="meta")
    model._lora_components = ("bagel", "bagel", "bag")
    declare_components(
        model,
        [
            ComponentDecl("dit", "dit", "bagel.dit"),
            ComponentDecl("connector", "other", "bagel.connector"),
        ],
    )
    build_catalog(model).require_complete()
    assert queries.lora_target_paths(model, legacy=forbidden) == ("bagel.dit", "bagel")
