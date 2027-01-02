# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Actual module use/yield hooks under one serialized inference scope."""

from dataclasses import replace
from threading import Thread
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload import test_module_transaction as tx_cases
from tests.diffusion.weight_management.offload.conftest import manifest_for, registered_catalog, topology
from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import RuntimeFault
from vllm_omni.diffusion.weight_management.offload import runtime as runtime_module
from vllm_omni.diffusion.weight_management.offload import transaction

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def module_runtime(monkeypatch):
    """Commit real CPU tensor sources and reserve accelerator telemetry for doubles."""
    model = nn.Module()
    model.text = nn.Sequential(nn.Linear(3, 2, bias=False), nn.Linear(2, 2, bias=False))
    model.image = nn.Linear(3, 2, bias=False)
    model.dit = nn.Linear(2, 3, bias=False)
    model.audio = nn.Linear(3, 2, bias=False)
    model.vae = nn.Linear(3, 3, bias=False)
    declare_components(
        model,
        tuple(
            ComponentDecl(name, role, name)
            for name, role in (
                ("text", "text_encoder"),
                ("image", "image_encoder"),
                ("dit", "dit"),
                ("audio", "audio_encoder"),
                ("vae", "vae"),
            )
        ),
    )
    case = tx_cases.module_case(model)
    case.plan.bind_groups({})
    events = []
    platform = SimpleNamespace(
        empty_cache=lambda: events.append("empty"),
        get_free_memory=lambda device: 100_000,
        is_graph_capturing=lambda: False,
        synchronize=lambda: events.append("sync"),
    )
    monkeypatch.setattr(transaction, "current_omni_platform", platform)
    monkeypatch.setattr(runtime_module, "current_omni_platform", platform)
    case.events = events
    case.platform = platform
    case.storage = tx_cases.Storage(case.plan, model)
    tx = transaction.prepare_resident(case.ctx, model, case.plan, case.storage)
    manifest, case.values = tx_cases.write_and_seal(case, tx)
    case.runtime = tx.commit(manifest)
    events.clear()
    yield case
    case.runtime.close()


def trace_transfers(case, monkeypatch):
    """Record actual allocation transitions without replacing the byte-copy implementation."""
    transfer = case.runtime._transfer
    load, release = transfer.load, transfer.release

    def traced_load(unit_id):
        if not transfer.resident(unit_id):
            case.events.append(f"load:{unit_id}")
        return load(unit_id)

    def traced_release(unit_id):
        if transfer.resident(unit_id):
            case.events.append(f"release:{unit_id}")
        return release(unit_id)

    monkeypatch.setattr(transfer, "load", traced_load)
    monkeypatch.setattr(transfer, "release", traced_release)


def test_real_forward_loads_once_and_yields_before_incoming_allocation(module_runtime, monkeypatch):
    """Nested tensor-owner hooks preserve a single component allocation per use."""
    case = module_runtime
    trace_transfers(case, monkeypatch)
    with case.runtime.execution(), case.runtime.grad_mode():
        first = case.model.text(torch.ones(1, 3))
        middle = case.model.dit(first)
        actual = case.model.text(middle)
        expected = torch.ones(1, 3)
        for name in ("text.0.weight", "text.1.weight", "dit.weight", "text.0.weight", "text.1.weight"):
            expected = torch.nn.functional.linear(expected, case.values[name])
        assert torch.equal(actual, expected) and torch.is_inference_mode_enabled()
    assert case.events == [
        "load:text/module",
        "release:text/module",
        "empty",
        "load:dit/module",
        "release:dit/module",
        "empty",
        "load:text/module",
    ]
    assert case.model.dit.weight.numel() == 0


def test_owned_hooks_reject_calls_outside_execution_but_unselected_vae_is_hook_free(module_runtime):
    """Only selected Unit and trigger paths require the execution scope."""
    case = module_runtime
    with pytest.raises(RuntimeFault, match="execution"):
        case.model.text(torch.ones(1, 3))
    with pytest.raises(RuntimeFault, match="execution"):
        case.model.audio(torch.ones(1, 3))
    assert getattr(case.model.vae, "_hook_registry", None) is None
    assert case.model.vae(torch.ones(1, 3)).shape == (1, 3)


def test_encoders_coexist_and_hook_only_audio_yields_dit(module_runtime):
    """Role transitions do not invent a VAE evictor or evict peer encoders."""
    case = module_runtime
    assert case.plan.device_demand.service_use_bytes == 512
    assert case.plan.device_demand.resident_bytes == case.model.audio.weight.nbytes + case.model.vae.weight.nbytes
    with case.runtime.execution(), case.runtime.grad_mode():
        case.model.text(torch.ones(1, 3))
        case.model.image(torch.ones(1, 3))
        assert case.model.text[0].weight.numel() and case.model.image.weight.numel()
        case.model.dit(torch.ones(1, 2))
        assert case.model.text[0].weight.numel() == case.model.image.weight.numel() == 0
        case.model.vae(torch.ones(1, 3))
        assert case.model.dit.weight.numel()
        case.model.audio(torch.ones(1, 3))
        assert case.model.dit.weight.numel() == 0 and case.model.audio.weight.numel()


def test_caught_nested_forward_failure_unwinds_depth_and_keeps_cache_override(module_runtime):
    """A child error caught by pipeline code cannot strand an active Unit depth."""
    case = module_runtime
    failure = ValueError("cached forward failed")

    class CacheHook(ModelHook):
        """Exercise composition with an existing replacement forward."""

        fail = True

        def new_forward(self, module, *args, **kwargs):
            assert module.weight.numel() > 0
            if self.fail:
                self.fail = False
                raise failure
            return self.fn_ref.original_forward(*args, **kwargs)

    cache = CacheHook()
    registry = HookRegistry.get_or_create(case.model.text[0])
    registry.register_hook("cache", cache)
    with case.runtime.execution(), case.runtime.grad_mode():
        with pytest.raises(ValueError) as caught:
            case.model.text(torch.ones(1, 3))
        assert caught.value is failure
        case.model.dit(torch.ones(1, 2))
        case.model.text(torch.ones(1, 3))
    case.runtime.close()
    assert registry.get_hook("cache") is cache
    assert registry.get_hook("_weight_offload_use") is None


def test_nested_cross_component_use_rejects_yielding_executing_unit(module_runtime):
    """A caller cannot be evicted while its nested forward still uses its weights."""
    case = module_runtime

    class NestedHook(ModelHook):
        """Attempt another component inside an active encoder Unit."""

        def new_forward(self, module, *args, **kwargs):
            with pytest.raises(RuntimeFault, match="text.*dit|dit.*text"):
                case.model.dit(torch.ones(1, 2))
            assert case.model.dit.weight.numel() == 0
            return self.fn_ref.original_forward(*args, **kwargs)

    registry = HookRegistry.get_or_create(case.model.text[0])
    registry.register_hook("nested", NestedHook())
    with case.runtime.execution(), case.runtime.grad_mode():
        case.model.text(torch.ones(1, 3))
        case.model.dit(torch.ones(1, 2))


def test_uncaught_forward_failure_yields_local_units_and_allows_later_execution(module_runtime):
    """Recovery retains sealed sources and propagates the exact original error."""
    case = module_runtime
    failure = ValueError("pipeline failed")
    with pytest.raises(ValueError) as caught:
        with case.runtime.execution(), case.runtime.grad_mode():
            case.model.text(torch.ones(1, 3))
            raise failure
    assert caught.value is failure and case.storage.close_count == 0
    assert case.model.text[0].weight.numel() == case.model.dit.weight.numel() == 0
    with case.runtime.execution(), case.runtime.grad_mode():
        assert case.model.text(torch.ones(1, 3)).shape == (1, 2)


def test_sleep_yields_units_and_wake_reloads_identical_host_bytes(module_runtime):
    """Sleep keeps only permanent allocations and wakes with unchanged source content."""
    case = module_runtime
    with case.runtime.execution(), case.runtime.grad_mode():
        case.model.text(torch.ones(1, 3))
    case.runtime.before_sleep()
    assert case.model.text[0].weight.numel() == 0 and case.model.vae.weight.numel() > 0
    with pytest.raises(RuntimeFault, match="asleep"):
        with case.runtime.execution():
            pass
    case.runtime.after_wake()
    with case.runtime.execution(), case.runtime.grad_mode():
        case.model.text(torch.ones(1, 3))
        assert torch.equal(case.model.text[0].weight, case.values["text.0.weight"])


def test_reentrant_concurrent_and_other_thread_module_calls_fail(module_runtime):
    """A process-wide active boolean cannot authorize another thread's direct forward."""
    case = module_runtime
    errors = []

    def competing_thread():
        try:
            with case.runtime.execution():
                pass
        except RuntimeFault:
            errors.append("scope")
        try:
            case.model.text(torch.ones(1, 3))
        except RuntimeFault:
            errors.append("forward")

    with case.runtime.execution(), case.runtime.grad_mode():
        with pytest.raises(RuntimeFault):
            with case.runtime.execution():
                pass
        thread = Thread(target=competing_thread)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        case.model.text(torch.ones(1, 3))
        with pytest.raises(RuntimeFault):
            case.runtime.close()
        with pytest.raises(RuntimeFault):
            case.runtime.before_sleep()
    assert errors == ["scope", "forward"]


def test_capture_rejected_before_unit_load_or_trigger_yield(module_runtime):
    """Captured execution cannot allocate a Unit or free an existing one."""
    case = module_runtime
    case.platform.is_graph_capturing = lambda: True
    with case.runtime.execution(), case.runtime.grad_mode():
        with pytest.raises(RuntimeFault, match="captur"):
            case.model.text(torch.ones(1, 3))
        assert case.model.text[0].weight.numel() == 0
        case.platform.is_graph_capturing = lambda: False
        case.model.dit(torch.ones(1, 2))
        case.platform.is_graph_capturing = lambda: True
        with pytest.raises(RuntimeFault, match="captur"):
            case.model.audio(torch.ones(1, 3))
        assert case.model.dit.weight.numel() > 0
    case.platform.is_graph_capturing = lambda: False


def test_resident_hsdp_grad_mode_retains_tensor_version_counters(resident):
    """Switching runner grad-mode ownership must preserve existing HSDP no-grad semantics."""
    case = resident
    entry = replace(case.catalog.entries["body"], hsdp_managed=True)
    catalog = registered_catalog(case.model, {"body": entry}, ("body",))
    plan = case.offloader.plan(catalog, topology(fs=4), None)
    plan.bind_groups({})
    tx = case.offloader.prepare_materialization(case.model, plan, case.storage)
    runtime = tx.commit(manifest_for(case.model, catalog))
    with runtime.execution(), runtime.grad_mode():
        assert not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        assert torch.ones(1)._version == 0
    runtime.close()


def test_recovery_attempts_every_component_and_preserves_forward_error(module_runtime):
    """An allocator-cache cleanup failure cannot replace a model error or skip peers."""
    case = module_runtime
    failure = ValueError("original model error")
    calls = []

    def empty():
        calls.append(True)
        if len(calls) == 1:
            raise ValueError("injected allocator cache failure")

    case.platform.empty_cache = empty
    with pytest.raises(ValueError) as caught:
        with case.runtime.execution(), case.runtime.grad_mode():
            case.model.text(torch.ones(1, 3))
            case.model.image(torch.ones(1, 3))
            raise failure
    assert caught.value is failure and len(calls) == 2
    assert case.model.text[0].weight.numel() == case.model.image.weight.numel() == 0
