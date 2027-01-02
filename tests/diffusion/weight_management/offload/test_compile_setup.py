# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import commit, manifest_for, prepare, record_compiles, topology
from vllm_omni.diffusion import compile as compilation
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import CommitError, LifecycleError
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.startup import ResourceLedger

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def compile_context(**overrides):
    options = dict(diffusion_compile_dynamic=True, diffusion_compile_granularity="regional", diffusion_use_graph=False)
    options.update(overrides)
    return replace(make_startup_context(compile_enabled=True), od_config=SimpleNamespace(**options))


def test_commit_failure_after_registration_clears_on_abort(compile_backend, resident, monkeypatch):
    tx = prepare(resident)

    def fail():
        raise ValueError("ledger transfer failed")

    monkeypatch.setattr(tx._ledger, "transfer", fail)
    with pytest.raises(CommitError):
        tx.commit(manifest_for(resident.model, resident.catalog))
    assert compilation._component_residency
    tx.abort()
    assert not compilation._component_residency


def test_pipeline_compile_warmup_runs_in_actual_runtime_contexts(compile_backend, resident):
    r = resident
    runtime = commit(r)
    seen = []

    def setup():
        runtime._require_execution("body", "body")
        assert torch.is_inference_mode_enabled()
        assert r.catalog.entries["body"].fully_resident is True
        seen.append(r.model.body(torch.ones(1, 3)).shape)

    r.model.setup_compile = setup
    try:
        r.offloader.setup_compile(r.model, r.catalog, runtime)
        assert seen == [torch.Size((1, 2))]
        assert runtime._execution_thread is None
    finally:
        runtime.close()


@pytest.mark.parametrize("granularity", ["regional", "full"])
def test_generic_setup_continues_components_and_reverts_entire_failed_component(
    compile_backend, monkeypatch, caplog, granularity
):
    from vllm_omni.diffusion.weight_management.offload.compile_setup import register_residency

    model = nn.Module()
    for name in ("a", "a2", "b", "encoder"):
        root = nn.Module()
        root.layers = nn.ModuleList([nn.Linear(2, 2)])
        setattr(model, name, root)
    empty = nn.Linear(2, 2)
    empty.register_parameter("weight", None)
    empty.register_parameter("bias", None)
    model.a.layers.append(empty)
    model.b.inductor_compile_options = {"emulate_precision_casts": True}
    for root in (model.a, model.a2, model.b):
        root._repeated_blocks = ["WrongLegacyClass"]
    declare_components(
        model,
        (
            ComponentDecl("a", "dit", ("a", "a2"), repeated_blocks=("layers",)),
            ComponentDecl("b", "dit", "b", repeated_blocks=("layers",)),
            ComponentDecl("encoder", "text_encoder", "encoder"),
        ),
    )
    catalog = build_catalog(model)
    UnifiedOffloader(compile_context()).plan(catalog, topology(), None)
    for name in catalog.entries:
        catalog.set_fully_resident(name, True)
    ledger = ResourceLedger()
    register_residency(catalog, ledger)
    calls = []

    def compile_fn(fn, **kwargs):
        calls.append((fn, kwargs))
        if len(calls) == 2:
            raise ValueError("bad component a")
        return lambda *args, **kw: fn(*args, **kw)

    monkeypatch.setattr(compilation.torch, "compile", compile_fn)
    ctx = compile_context(diffusion_compile_granularity=granularity)
    try:
        UnifiedOffloader(ctx).setup_compile(model, catalog, None)
        assert len(calls) == 3
        assert calls[-1][1]["options"] == {"emulate_precision_casts": True}
        assert "options" not in calls[0][1]
        assert all(call[1]["dynamic"] is True for call in calls)
        assert "component a failed" in caplog.text
        if granularity == "regional":
            assert "forward" not in vars(model.a.layers[0])
            assert "forward" not in vars(model.a2.layers[0])
            assert "forward" in vars(model.b.layers[0])
            assert "forward" not in vars(model.encoder.layers[0])
        else:
            assert "_compiled_call_impl" not in vars(model.a)
            assert "_compiled_call_impl" not in vars(model.a2)
            assert model.b._compiled_call_impl is not None
            assert model.encoder._compiled_call_impl is None
    finally:
        ledger.close()


@pytest.mark.parametrize("graph_source", ["root", "config"])
def test_generic_setup_uses_catalog_and_disables_stacked_graph_options(
    compile_backend, resident, monkeypatch, graph_source
):
    r = resident
    r.catalog.entries["body"].decl = replace(r.catalog.entries["body"].decl, repeated_blocks=("",))
    runtime = commit(r)
    r.model.body.enable_cuda_graph_decode = graph_source == "root"
    r.offloader.ctx = compile_context(diffusion_use_graph=graph_source == "config")
    calls = record_compiles(monkeypatch)
    try:
        r.offloader.setup_compile(r.model, r.catalog, runtime)
        assert [fn for fn, _ in calls] == [layer.forward for layer in r.model.body]
        assert all(
            kwargs == {"dynamic": True, "options": {"triton.cudagraphs": False, "triton.cudagraph_trees": False}}
            for _, kwargs in calls
        )
    finally:
        runtime.close()
    with pytest.raises(LifecycleError, match="committed.*residency"):
        compilation.compile_module_forward(r.model.body[0])


def test_unified_no_target_warning_does_not_read_legacy_discovery(compile_backend, resident, monkeypatch, caplog):
    r = resident
    runtime = commit(r)
    r.model.body._repeated_blocks = ["Linear"]
    r.offloader.ctx = compile_context()
    calls = record_compiles(monkeypatch)
    try:
        r.offloader.setup_compile(r.model, r.catalog, runtime)
        assert calls == []
        assert "no catalog repeated blocks" in caplog.text
    finally:
        runtime.close()


def test_pipeline_root_repeated_blocks_use_unprefixed_catalog_names(compile_backend):
    from vllm_omni.diffusion.weight_management.offload.compile_setup import register_residency

    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    declare_components(model, (ComponentDecl("dit", "dit", "", repeated_blocks=("",)),))
    catalog = build_catalog(model)
    UnifiedOffloader(compile_context()).plan(catalog, topology(), None)
    catalog.set_fully_resident("dit", True)
    ledger = ResourceLedger()
    try:
        register_residency(catalog, ledger)
        assert tuple(reference() for reference in compilation._component_residency[model].blocks) == tuple(model)
    finally:
        ledger.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_real_startup_compiles_after_commit_only_when_enabled(compile_backend, resident_inputs, enabled):
    from tests.diffusion.weight_management.fakes import run_startup
    from tests.diffusion.weight_management.offload.conftest import RuntimeFactory

    r = resident_inputs
    r.ctx = replace(r.ctx, compile_enabled=enabled)
    r.offloader.ctx = r.ctx
    calls = []

    def setup():
        assert r.catalog.entries["body"].fully_resident is True
        assert compilation._component_residency[r.model.body].fully_resident is True
        assert torch.is_inference_mode_enabled()
        calls.append(r.model.body(torch.ones(1, 3)).shape)

    r.model.setup_compile = setup
    handle = run_startup(r.ctx, factory=RuntimeFactory(r))
    try:
        assert calls == ([torch.Size((1, 2))] if enabled else [])
    finally:
        handle.close()
    assert not compilation._component_residency


def test_compile_only_blocks_leave_offload_units_unchanged(compile_backend, resident, monkeypatch):
    r = resident
    root = r.model.body
    root._omni_compile_only_blocks = (root[1],)
    runtime = commit(r)
    r.offloader.ctx = compile_context()
    calls = record_compiles(monkeypatch)
    try:
        r.offloader.setup_compile(r.model, r.catalog, runtime)
        assert [fn for fn, _ in calls] == [root[1].forward]
        assert not r.catalog.entries["body"].decl.repeated_blocks
    finally:
        runtime.close()
