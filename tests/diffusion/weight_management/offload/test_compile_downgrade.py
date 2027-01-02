# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy
import gc
import inspect
import logging
import weakref

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload.conftest import record_compiles
from vllm_omni.diffusion import compile as compilation
from vllm_omni.diffusion.hooks import HookRegistry, ModelHook
from vllm_omni.diffusion.weight_management.errors import LifecycleError
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("helper", ["module", "regional", "callable"])
def test_precommit_compile_rejected_but_lazy_wrapper_construction_is_allowed(compile_backend, monkeypatch, helper):
    calls = record_compiles(monkeypatch)
    module = nn.Linear(2, 2)
    if helper == "callable":
        invoke = compilation.compile_callable(module.forward, reads=(module,))
        assert calls == []
        with pytest.raises(LifecycleError, match="committed.*residency"):
            invoke(torch.ones(1, 2))
        compilation.register_component_residency(module, component="dit", fully_resident=True, blocks=(module,))
        invoke(torch.ones(1, 2))
        invoke(torch.ones(1, 2))
        assert len(calls) == 1
    else:
        with pytest.raises(LifecycleError, match="committed.*residency"):
            if helper == "module":
                compilation.compile_module_forward(module)
            else:
                compilation.regionally_compile(module)
        assert calls == []


@pytest.mark.parametrize(
    "reads,kwargs,original",
    [
        ("root", {"mode": "reduce-overhead"}, "reduce-overhead"),
        ("child", {"mode": "max-autotune"}, "max-autotune"),
        ("ancestor", {"options": {"triton.cudagraphs": True, "other": 7}}, "default"),
        ("both", {"options": {"triton.cudagraph_trees": True}}, "default"),
    ],
)
def test_nonresident_ancestry_downgrade_preserves_user_kwargs_and_logs(
    compile_backend, caplog, kwargs, original, reads
):
    parent = nn.Module()
    parent.resident = nn.Sequential(nn.Linear(2, 2))
    parent.streaming = nn.Sequential(nn.Linear(2, 2))
    compilation.register_component_residency(parent.resident, component="encoder", fully_resident=True, blocks=())
    compilation.register_component_residency(parent.streaming, component="dit", fully_resident=False, blocks=())
    requested = {
        "root": (parent.streaming,),
        "child": (parent.streaming[0],),
        "ancestor": (parent,),
        "both": (parent.resident, parent.streaming),
    }[reads]
    kwargs = {**kwargs, "dynamic": True, "fullgraph": False}
    before = copy.deepcopy(kwargs)
    with caplog.at_level(logging.INFO):
        resolved, source = compilation.resolve_compile_mode(requested, kwargs)
    assert kwargs == before
    assert resolved.get("mode", "default") == "default"
    assert resolved["options"]["triton.cudagraphs"] is False
    assert resolved["options"]["triton.cudagraph_trees"] is False
    assert resolved["dynamic"] is True and resolved["fullgraph"] is False
    if "other" in kwargs.get("options", {}):
        assert resolved["options"]["other"] == 7
    assert source == original
    records = [record.message for record in caplog.records if "downgraded_from=" in record.message]
    assert len(records) == 1
    assert f"fully_resident component=dit value=false compile_mode=default downgraded_from={original}" in records[0]


@pytest.mark.parametrize("related", [True, False])
def test_resident_or_unmatched_reads_preserve_modes(compile_backend, related):
    root, other = nn.Linear(2, 2), nn.Linear(2, 2)
    compilation.register_component_residency(root, component="dit", fully_resident=related, blocks=())
    kwargs = {"mode": "reduce-overhead", "dynamic": False}
    assert compilation.resolve_compile_mode((root if related else other,), kwargs) == (kwargs, None)


def test_residency_table_retains_neither_root_nor_block(compile_backend):
    root = nn.Sequential(nn.Linear(2, 2))
    weak_root, weak_block = weakref.ref(root), weakref.ref(root[0])
    compilation.register_component_residency(root, component="dit", fully_resident=True, blocks=(root, root[0]))
    del root
    gc.collect()
    assert weak_root() is weak_block() is None
    assert not compilation._component_residency


def test_unified_regional_uses_only_recorded_subtree_blocks_and_updates_hooks(compile_backend, monkeypatch):
    parent = nn.Module()
    parent.left = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    parent.right = nn.ModuleList([nn.Linear(2, 2)])
    compilation.register_component_residency(
        parent, component="dit", fully_resident=False, blocks=(*parent.left, *parent.right)
    )
    hook = ModelHook()
    registry = HookRegistry.get_or_create(parent.left[0])
    registry.register_hook("compute", hook)
    dispatcher = parent.left[0].forward
    original = parent.left[0]._omni_original_forward
    calls = []

    def compile_fn(fn, **kwargs):
        calls.append((fn, kwargs))
        return lambda *args, **kw: fn(*args, **kw)

    monkeypatch.setattr(compilation.torch, "compile", compile_fn)
    compilation.regionally_compile(parent.left, mode="max-autotune")
    assert len(calls) == 2 and calls[0][0] is original
    assert parent.left[0].forward is dispatcher
    assert hook.fn_ref.original_forward is parent.left[0]._omni_original_forward
    assert all(call[1]["options"]["triton.cudagraphs"] is False for call in calls)
    assert "forward" not in vars(parent.right[0])


def test_unified_regional_setup_failure_is_atomic(compile_backend, monkeypatch):
    root = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    compilation.register_component_residency(root, component="dit", fully_resident=True, blocks=tuple(root))
    calls = []

    def compile_fn(fn, **kwargs):
        calls.append(fn)
        if len(calls) == 2:
            raise ValueError("compile rejected")
        return fn

    monkeypatch.setattr(compilation.torch, "compile", compile_fn)
    with pytest.raises(ValueError, match="compile rejected"):
        compilation.regionally_compile(root)
    assert all("forward" not in vars(block) for block in root)


@pytest.mark.parametrize("helper", ["module", "regional", "callable"])
def test_real_cpu_eager_backend_keeps_hooks_outside_graph_and_runs_downgraded_kwargs(compile_backend, helper):
    block = nn.Linear(2, 2)
    compilation.register_component_residency(block, component="dit", fully_resident=False, blocks=(block,))
    events = []

    class Hook(ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            events.append("pre")
            return args, kwargs

        def post_forward(self, module, output):
            events.append("post")
            return output

    hook = Hook()
    HookRegistry.get_or_create(block).register_hook("scope", hook)
    original, dispatcher = block._omni_original_forward, block.forward
    value = torch.ones(1, 2)
    expected = original(value)
    kwargs = {"backend": "eager", "mode": "reduce-overhead"}
    if helper == "module":
        compilation.compile_module_forward(block, **kwargs)
        actual = block(value)
    elif helper == "regional":
        compilation.regionally_compile(block, **kwargs)
        actual = block(value)
    else:
        call = compilation.compile_callable(original, reads=(block,), **kwargs)
        assert torch.allclose(call(value), expected)
        assert events == []
        actual = block(value)
    assert torch.allclose(actual, expected)
    assert block.forward is dispatcher
    assert events == ["pre", "post"]
    assert tuple(inspect.signature(block.forward).parameters) == ("input",)


def test_legacy_new_helpers_compile_immediately_without_residency(monkeypatch):
    calls = record_compiles(monkeypatch)
    block = nn.Linear(2, 2)
    original = block.forward
    fn = compilation.compile_callable(original, reads=(block,), mode="reduce-overhead")
    assert fn is original and calls == [(original, {"mode": "reduce-overhead"})]
    compilation.compile_module_forward(block, dynamic=True)
    assert len(calls) == 2 and calls[1][1] == {"dynamic": True}


def test_unified_lazy_wrapper_still_rejects_uncommitted_invocation_after_owner_abort(compile_backend, monkeypatch):
    calls = record_compiles(monkeypatch)
    module = nn.Linear(2, 2)
    invoke = compilation.compile_callable(module.forward, reads=(module,))
    clear_process_weight_backend(owner=compile_backend)
    with pytest.raises(LifecycleError, match="committed.*residency"):
        invoke(torch.ones(1, 2))
    assert calls == []
