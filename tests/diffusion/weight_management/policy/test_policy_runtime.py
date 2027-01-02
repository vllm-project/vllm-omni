# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest

from tests.diffusion.weight_management.offload import test_fixed_transaction as fixed_cases
from tests.diffusion.weight_management.offload.conftest import topology
from tests.diffusion.weight_management.offload.test_module_transaction import Storage
from tests.diffusion.weight_management.offload.test_ring_rank_local import configure_case, forward_block
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import startup_policy

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
fixed_case = fixed_cases.fixed_case


def test_public_preset_reaches_real_rank_local_ring(fixed_case, monkeypatch):
    config = OmniDiffusionConfig(
        weight_backend="unified",
        diffusion_offload="layerwise",
        pin_cpu_memory=False,
        model_class_name="MiniMaxH3Pipeline",
    )
    policy = startup_policy(config, log=False)
    case = fixed_case
    case.ctx = replace(case.ctx, od_config=config, policy=policy)
    case.planner = UnifiedOffloader(case.ctx)
    case.plan = case.planner.plan(case.catalog, topology(), policy)
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    case.plan.bind_groups({})
    case.storage = Storage(case.plan, case.model)
    case = configure_case(case, monkeypatch)
    try:
        with case.runtime.execution(), case.runtime.grad_mode():
            for index in (0, 2, 1, 0):
                forward_block(case, index)
    finally:
        case.runtime.close()
    assert case.storage.close_count == 1
