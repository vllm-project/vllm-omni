# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import weakref
from types import SimpleNamespace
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


@pytest.mark.parametrize("use_unified", [False, True])
def test_cachedit_discovery_keeps_legacy_filters_and_uses_catalog(use_unified, request):
    from vllm_omni.diffusion.cache.cachedit.backend import _dit_module_names

    model, _ = model_with_catalog()
    model._dit_modules = ("missing", "alias", 123, "empty")
    if use_unified:
        request.getfixturevalue("unified")
    assert _dit_module_names(model) == (("box.dit", "other_dit") if use_unified else ("alias", "empty"))
    if not use_unified:
        model._dit_modules = "invalid"
        model.transformer = nn.Identity()
        assert _dit_module_names(model) == ("transformer",)


@pytest.mark.parametrize("use_unified", [False, True])
def test_concrete_lora_manager_discovery_and_ar_merged_targets(use_unified, request):
    from vllm_omni.lora.manager import DiffusionLoRAManager

    model, _ = model_with_catalog()
    model._dit_modules = ("alias",)
    manager = object.__new__(DiffusionLoRAManager)
    manager.pipeline = model
    manager._merged_spec = None
    if use_unified:
        request.getfixturevalue("unified")
    expected = ("box.dit", "other_dit", "encoder") if use_unified else ("alias", "encoder_alias", "empty")
    assert tuple(name for name, _ in manager._iter_lora_components()) == expected
    if not use_unified:
        manager._merged_spec = SimpleNamespace(components=("", "encoder", "missing"))
        assert list(manager._iter_lora_components()) == [("", model), ("encoder", model.encoder)]


@pytest.fixture
def vae_registry(monkeypatch):
    from vllm_omni.diffusion import registry

    for name in (
        "_apply_sequence_parallel_if_enabled",
        "_apply_mixfusion_if_enabled",
        "_apply_vae_fast_paths_if_enabled",
    ):
        monkeypatch.setattr(registry, name, Mock())
    monkeypatch.setattr(registry, "current_omni_platform", SimpleNamespace(apply_diffusion_model_patches=Mock()))
    return registry


@pytest.mark.parametrize("use_unified", [False, True])
def test_registry_applies_vae_settings_to_selected_roots(use_unified, request, vae_registry):
    model = nn.Module()
    for name in ("vae", "nested"):
        vae = nn.Linear(2, 2, device="meta")
        vae.use_slicing = False
        vae.use_tiling = False
        setattr(model, name, vae)
    model.empty = nn.Identity()
    model.empty.use_slicing = False
    declare_components(model, [ComponentDecl(name, "vae", name) for name in ("nested", "vae", "empty")])
    build_catalog(model)
    if use_unified:
        request.getfixturevalue("unified")
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(vae_patch_parallel_size=1, vae_parallel_mode="tile"),
        vae_use_slicing=True,
        vae_use_tiling=True,
    )
    vae_registry._configure_model(model, config)
    assert model.vae.use_slicing and model.vae.use_tiling
    assert model.nested.use_slicing is use_unified
    assert model.nested.use_tiling is use_unified
    assert not model.empty.use_slicing


@pytest.mark.parametrize("use_unified", [False, True])
def test_sequence_parallel_discovers_legacy_or_catalog_targets(use_unified, request, monkeypatch):
    from vllm_omni.diffusion import registry

    model, _ = model_with_catalog()
    model._dit_modules = ("alias",)
    if use_unified:
        request.getfixturevalue("unified")
    install = Mock()
    monkeypatch.setattr(registry, "apply_sequence_parallel", install)
    monkeypatch.setattr(registry, "get_sp_plan_from_model", lambda module: {"plan": module})
    context = SimpleNamespace()
    monkeypatch.setattr(registry, "get_forward_context", lambda: context)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(sequence_parallel_size=2, ulysses_degree=2, ring_degree=1, allgather_degree=1)
    )
    registry._apply_sequence_parallel_if_enabled(model, config)
    assert [call.args[0] for call in install.call_args_list] == (
        [model.box.dit, model.other_dit] if use_unified else [model.alias]
    )
    assert context.sp_plan_hooks_applied


def test_native_loader_applies_registry_settings_to_declared_vae(unified, tmp_path, monkeypatch, vae_registry):
    from tests.diffusion.weight_management.loader.test_reader import context_for
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader

    ctx = context_for(tmp_path)
    ctx.od_config.model_class_name = "QueryTestPipeline"
    ctx.od_config.parallel_config = SimpleNamespace(vae_patch_parallel_size=1, vae_parallel_mode="tile")
    ctx.od_config.vae_use_slicing = True
    ctx.od_config.vae_use_tiling = True

    def construct(**kwargs):
        model = nn.Module()
        model.decoder = nn.Linear(2, 2)
        model.decoder.use_slicing = False
        model.decoder.use_tiling = False
        declare_components(model, (ComponentDecl("decoder", "vae", "decoder"),))
        return model

    monkeypatch.setattr(vae_registry.DiffusionModelRegistry, "_try_load_model_cls", lambda name: construct)
    monkeypatch.setattr(vae_registry, "_prepare_diffusion_quant_config", Mock())
    loader = UnifiedLoader(ctx)
    try:
        model, _ = loader.build_structure()
        assert model.decoder.use_slicing and model.decoder.use_tiling
    finally:
        loader.close()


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
