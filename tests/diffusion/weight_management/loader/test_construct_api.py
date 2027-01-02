# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-facing construction dispatch keeps legacy calls and declaration ownership."""

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightSource, build_component, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, TransientNeed, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.catalog import ComponentFacts
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import StructureFacts, UnifiedLoader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class TinyPipeline(nn.Module):
    def __init__(self, od_config):
        super().__init__()
        self.transformer = nn.Linear(2, 2)
        self.box = SimpleNamespace(data=nn.Module())
        self.box.data.register_buffer("scale", torch.empty(2, device="meta"), persistent=False)
        declare_components(
            self, [ComponentDecl("dit", "dit", "transformer"), ComponentDecl("data", "other", "box.data")]
        )
        declare_weights(self.transformer, sources=WeightSource("checkpoint"))
        declare_weights(self.box.data, sources=BufferSource("scale", "checkpoint", "buffer.pt", format="torch"))


class DerivedPipeline(TinyPipeline):
    def __init__(self, od_config):
        super().__init__(od_config)
        self.cache = {"mean": self.transformer.weight.mean()}


class NestedPipeline(TinyPipeline):
    def __init__(self, od_config):
        super().__init__(od_config)
        inner = self.transformer.inner = nn.Linear(2, 2, dtype=torch.bfloat16)
        self.transformer.alias = inner
        ordered = [WeightSource("first"), WeightSource("last")]
        declare_weights(inner, sources=ordered, writer=self.writer)
        ordered.clear()

    @staticmethod
    def writer(module, values):
        pytest.fail("constructor executed writer")


class DeferredPipeline(nn.Module):
    def __init__(self, od_config):
        super().__init__()


class TensorlessRankPipeline(DeferredPipeline):
    def __init__(self, od_config):
        super().__init__(od_config)
        declare_components(self, [])


def custom_loader(pipeline):
    ctx = replace(
        make_startup_context(), load_format="custom_pipeline", custom_pipeline_name=f"{__name__}.{pipeline.__name__}"
    )
    return closing(UnifiedLoader(ctx))


def test_nested_declarations_own_aliases_and_preserve_writer_inputs(unified):
    with custom_loader(NestedPipeline) as loader:
        model, catalog = loader.build_structure()
        catalog.require_complete()
        declaration = loader.context.declarations[id(model.transformer.inner)]
        assert declaration.sources == (WeightSource("first"), WeightSource("last"))
        assert declaration.stage_dtype == torch.bfloat16 and declaration.writer is model.writer
        tensors = {tensor.name: tensor for tensor in catalog.entries["dit"].tensors}
        assert tensors["transformer.weight"].source == "declared:transformer"
        assert tensors["transformer.inner.weight"].source == "declared:transformer.inner"
        assert tensors["transformer.inner.weight"].aliases == ("transformer.alias.weight",)
        (buffer,) = catalog.entries["data"].tensors
        assert buffer.kind == "data" and buffer.source == "declared:box.data"


def test_postchecks_reject_derived_meta_and_restore_globals(unified):
    original = torch.load
    with custom_loader(DerivedPipeline) as loader:
        with pytest.raises(ConstructionError, match="cache.*mean"):
            loader.build_structure()
        assert torch.load is original


@pytest.mark.parametrize("pipeline", [DeferredPipeline, TensorlessRankPipeline])
def test_tensorless_rank_loader_accepts_empty_catalogs(unified, pipeline):
    with custom_loader(pipeline) as loader:
        _, catalog = loader.build_structure()
        assert not catalog.entries
        catalog.require_complete()


def test_final_dtype_facts_preserve_objects_and_catalog_layout(monkeypatch, unified):
    seen = []

    def facts(model):
        seen.append(model.transformer.weight)
        model.transformer.alias = model.transformer.weight
        return StructureFacts(final_dtypes={"transformer.weight": torch.float64})

    with custom_loader(TinyPipeline) as loader:
        monkeypatch.setattr(loader, "_structure_facts", facts)
        model, catalog = loader.build_structure()
        assert model.transformer.weight is seen[0] is model.transformer.alias
        tensor = next(tensor for tensor in catalog.entries["dit"].tensors if tensor.name == "transformer.weight")
        assert tensor.dtype == torch.float64 and tensor.aliases == ("transformer.alias",)
        assert model.transformer.weight.is_meta


def test_catalog_accepts_producer_facts_and_only_exact_overlay_exemptions(monkeypatch, unified):
    def facts(model):
        return StructureFacts(
            overlay_tensors=(model.cache["mean"],),
            components={"dit": ComponentFacts(("test.Rule:1",), True, False, ("transformer.weight",))},
            write_transient=TransientNeed(16, 32),
        )

    with custom_loader(DerivedPipeline) as loader:
        monkeypatch.setattr(loader, "_structure_facts", facts)
        _, catalog = loader.build_structure()
        entry = catalog.entries["dit"]
        assert entry.rule_tables == ("test.Rule:1",) and entry.hsdp_managed
        assert not entry.shapes_final and entry.finalize_replaced == ("transformer.weight",)
        assert catalog.write_transient == TransientNeed(16, 32)
    with custom_loader(DerivedPipeline) as loader:
        monkeypatch.setattr(
            loader, "_structure_facts", lambda model: StructureFacts(overlay_tensors=(torch.empty((), device="meta"),))
        )
        with pytest.raises(ConstructionError, match="cache.*mean"):
            loader.build_structure()


def test_default_loader_reuses_registry_constructor(monkeypatch, tmp_path, unified):
    from vllm_omni.diffusion import registry
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    config = OmniDiffusionConfig(
        model=str(tmp_path), model_class_name="TinyPipeline", weight_backend="unified", enforce_eager=True
    )
    monkeypatch.setattr(registry.DiffusionModelRegistry, "_try_load_model_cls", lambda name: TinyPipeline)
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config))
    try:
        model, catalog = loader.build_structure()
        assert isinstance(model, TinyPipeline)
        catalog.require_complete()
    finally:
        loader.close()


@pytest.mark.parametrize(
    "fields",
    [
        {"location": ""},
        {"location": "x", "format": "pickle"},
        {"location": "x", "weights_only": 1},
        {"location": "x", "format": "torch", "weights_only": False},
        {"location": "x", "nested_key": "model"},
        {"location": "x", "add_prefix": None},
        {"location": "x", "files": ["x"]},
        {"location": "x", "include": ("",)},
    ],
)
def test_source_boundary_rejects_malformed_fields(fields):
    with pytest.raises(ConstructionError):
        WeightSource(**fields)


def test_custom_loader_builds_real_structure_and_keeps_traps_until_close(unified):
    with custom_loader(TinyPipeline) as loader:
        model, catalog = loader.build_structure()
        catalog.require_complete()
        assert catalog.declaration_order == ("dit", "data")
        assert model.transformer.weight.is_meta
        assert catalog.entries["data"].tensors[0].kind == "data"
        with pytest.raises(ConstructionError, match="checkpoint read"):
            torch.load("must-not-be-opened.pt")
        with pytest.raises(ConstructionError, match="checkpoint read"):
            loader.preflight(catalog, None)
        assert loader.ctx.memory_pools.events == []


def test_factory_dispatch_and_declarations_have_constructor_lifetime():
    calls = []
    assert build_component(legacy=lambda: calls.append("legacy"), unified=lambda: calls.append("unified")) is None
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        with pytest.raises(LifecycleError):
            build_component(legacy=lambda: None, unified=lambda: None)
        with StructureContext() as context:
            model = build_component(legacy=lambda: None, unified=lambda: nn.Linear(1, 1))
            declare_weights(model, sources=WeightSource("checkpoint"))
            assert context.declarations[id(model)].sources == (WeightSource("checkpoint"),)
            with pytest.raises(ConstructionError, match="duplicate"):
                declare_weights(model, sources=WeightSource("other"))
            context.seal()
            with pytest.raises(LifecycleError):
                declare_weights(model, sources=BufferSource("scale", "checkpoint", "scale.pt", format="torch"))
        assert calls == ["legacy"]
        assert context.declarations == {}
    finally:
        clear_process_weight_backend(owner=owner)


@pytest.mark.parametrize(
    "sources,writer,error",
    [
        (None, None, "sources"),
        ((), None, "sources"),
        (["bad"], None, "sources"),
        ({WeightSource("unordered")}, None, "sources"),
        (WeightSource("checkpoint"), 3, "writer"),
    ],
)
def test_invalid_declarations_leave_no_partial_state(unified, sources, writer, error):
    with StructureContext() as context:
        with pytest.raises(ConstructionError, match=error):
            declare_weights(nn.Module(), sources=sources, writer=writer)
        assert not context.declarations


@pytest.mark.parametrize("case", ["missing", "persistent", "real", "duplicate", "alias"])
def test_buffer_requires_unique_nonpersistent_meta_target(case, unified, monkeypatch):
    def construct():
        pipeline = nn.Module()
        pipeline.transformer = module = nn.Linear(2, 2)
        if case != "missing":
            scale = torch.empty(2, device="cpu" if case == "real" else "meta")
            module.register_buffer("scale", scale, persistent=case == "persistent")
            if case == "alias":
                module.register_buffer("alias", scale)
        source = BufferSource("scale", "location", "weights.safetensors")
        declare_weights(module, sources=[source, source] if case == "duplicate" else source)
        return pipeline

    with closing(UnifiedLoader(make_startup_context())) as loader:
        monkeypatch.setattr(loader, "_construct", construct)
        with pytest.raises(ConstructionError, match="buffer"):
            loader.build_structure()


@pytest.mark.parametrize("detached", [False, True])
def test_incomparable_owners_and_detached_declarations_fail(unified, monkeypatch, detached):
    def construct():
        pipeline = nn.Module()
        pipeline.a, pipeline.b = nn.Module(), nn.Module()
        pipeline.a.shared = pipeline.b.shared = nn.Linear(2, 2)
        declare_weights(pipeline.a, sources=WeightSource("a"))
        declare_weights(pipeline.b, sources=WeightSource("b"))
        if detached:
            del pipeline.b
        return pipeline

    with closing(UnifiedLoader(make_startup_context())) as loader:
        monkeypatch.setattr(loader, "_construct", construct)
        with pytest.raises(ConstructionError, match="absent" if detached else "multiple declared source owners"):
            loader.build_structure()
