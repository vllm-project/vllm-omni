# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload import test_fixed_transaction as fixed_cases
from tests.diffusion.weight_management.offload.conftest import topology
from tests.diffusion.weight_management.offload.test_module_transaction import Storage
from tests.diffusion.weight_management.offload.test_ring_rank_local import configure_case
from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
fixed_case = fixed_cases.fixed_case


def test_caught_prefetch_error_preserves_outer_use_depth_and_bytes(fixed_case, monkeypatch):
    case = fixed_case
    model = nn.Module()
    model.outer = nn.Linear(3, 2, bias=False)
    model.inner = nn.Module()
    model.inner.blocks = nn.ModuleList(nn.Linear(3, 3, bias=False) for _ in range(2))
    model.dit = nn.Linear(3, 3, bias=False)
    declare_components(
        model,
        (
            ComponentDecl("outer", "text_encoder", "outer"),
            ComponentDecl("inner", "image_encoder", "inner", repeated_blocks=("blocks",)),
            ComponentDecl("dit", "dit", "dit"),
        ),
    )
    case.model = model
    case.catalog = build_catalog(model)
    policy = parse_policy_choice(
        None,
        {"components": {"outer": {"mode": "module"}, "inner": {"mode": "layer"}}},
        host=HostPolicy(False, 0),
    )
    case.plan = case.planner.plan(case.catalog, topology(), policy)
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    case.plan.bind_groups({})
    case.storage = Storage(case.plan, model)
    case = configure_case(case, monkeypatch)
    transfer = case.runtime._transfer
    copy_into = transfer.copy_into
    failure = ValueError("inner prefetch failed")
    copies = []

    def fail_prefetch(unit_id, destination, *, stream=None):
        copies.append(unit_id)
        copy_into(unit_id, destination, stream=stream)
        if len(copies) == 3:
            raise failure

    monkeypatch.setattr(transfer, "copy_into", fail_prefetch)

    class OuterHook(ModelHook):
        def new_forward(self, module, *args, **kwargs):
            with pytest.raises(ValueError) as caught:
                model.inner.blocks[0](torch.ones(1, 3))
            assert caught.value is failure
            assert torch.equal(module.weight, case.values["outer.weight"])
            return self.fn_ref.original_forward(*args, **kwargs)

    HookRegistry.get_or_create(model.outer).register_hook("outer", OuterHook())
    try:
        with case.runtime.execution(), case.runtime.grad_mode():
            inputs = torch.ones(1, 3)
            actual = model.outer(inputs)
            assert torch.equal(actual, torch.nn.functional.linear(inputs, case.values["outer.weight"]))
            model.inner.blocks[1](torch.ones(1, 3))
    finally:
        case.runtime.close()
