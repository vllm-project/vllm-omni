# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion import test_diffusion_model_runner as cases

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("mode", ["request", "stepwise"])
def test_hsdp_uses_no_grad_without_invoking_runtime_grad_mode(monkeypatch, mode):
    """HSDP requires version counters even when a runtime would choose inference mode."""
    runner = cases._make_runner(None, "none")
    runner.od_config.weight_backend = "unified"
    runner.od_config.parallel_config.use_hsdp = True
    calls = []

    def forbidden():
        pytest.fail("HSDP must select no_grad directly")

    runner.weight_runtime = SimpleNamespace(runtime=SimpleNamespace(execution=nullcontext, grad_mode=forbidden))
    monkeypatch.setattr("vllm_omni.diffusion.weight_management.startup.execution_offload_facts", forbidden)

    def observe(*args, **kwargs):
        assert not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        calls.append(True)
        return [], []

    if mode == "stepwise":
        monkeypatch.setattr(runner, "_update_states", observe)
        monkeypatch.setattr(runner, "_prepare_batch_inputs", lambda *args: ([], None, []))
        runner._execute_stepwise_core(SimpleNamespace(), record_output_peak_memory=False)
    else:
        request = cases._make_request()

        def prepare(req, **kwargs):
            observe()
            req.kv_recv_ms = 0.0

        monkeypatch.setattr(runner, "_prepare_request_for_forward", prepare)
        monkeypatch.setattr(runner, "_refresh_cache_for_requests", lambda *args, **kwargs: None)
        monkeypatch.setattr(cases.model_runner_module, "set_forward_context", lambda **kwargs: nullcontext())
        runner._execute_request_list(
            [request],
            od_config=runner.od_config,
            allow_single_output=True,
            require_request_batch_support=False,
            record_name="hsdp_scope",
            record_output_peak_memory=False,
        )
    assert calls == [True]
