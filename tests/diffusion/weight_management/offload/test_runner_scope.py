# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runner C17 scopes preparation, cache work and pipeline execution together."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion import test_diffusion_model_runner as runner_cases
from tests.diffusion.weight_management.offload import test_module_runtime as runtime_cases

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
module_runtime = runtime_cases.module_runtime


def test_request_preparation_cache_and_forward_share_real_runtime_scope(module_runtime, monkeypatch):
    """Managed modules run before pipeline.forward without escaping execution ownership."""
    case = module_runtime
    runner = runner_cases._make_runner(None, "none")
    runner.od_config.weight_backend = "unified"
    runner.weight_runtime = SimpleNamespace(runtime=case.runtime)
    observed = []

    def prepare(request, *args, **kwargs):
        assert torch.is_inference_mode_enabled()
        request.kv_recv_ms = 0.0
        case.model.text(torch.ones(1, 3))
        observed.append("prepare")

    def refresh(*args, **kwargs):
        case.model.image(torch.ones(1, 3))
        observed.append("cache")

    forward = runner.pipeline.forward

    def run(batch):
        case.model.dit(torch.ones(1, 2))
        observed.append("pipeline")
        return forward(batch)

    monkeypatch.setattr(runner, "_prepare_request_for_forward", prepare)
    monkeypatch.setattr(runner, "_refresh_cache_for_requests", refresh)
    monkeypatch.setattr(runner.pipeline, "forward", run)
    monkeypatch.setattr(runner_cases.model_runner_module, "set_forward_context", lambda **kwargs: nullcontext())
    result = runner._execute_request_list(
        [runner_cases._make_request()],
        od_config=runner.od_config,
        allow_single_output=True,
        require_request_batch_support=False,
        record_name="scope_test",
        record_output_peak_memory=False,
    )
    assert result.runner_outputs[0].result.output == "ok"
    assert observed == ["prepare", "cache", "pipeline"]
    assert case.model.text[0].weight.numel() == case.model.image.weight.numel() == 0


def test_stepwise_preparation_and_early_return_release_scope(module_runtime, monkeypatch):
    """Step preparation can invoke managed encoders even when no denoise batch remains."""
    case = module_runtime
    runner = runner_cases._make_runner(None, "none")
    runner.od_config.weight_backend = "unified"
    runner.weight_runtime = SimpleNamespace(runtime=case.runtime)
    observed = []

    def update(scheduler_output):
        assert torch.is_inference_mode_enabled()
        case.model.text(torch.ones(1, 3))
        observed.append("states")
        return [], []

    def prepare(*args):
        case.model.image(torch.ones(1, 3))
        observed.append("inputs")
        return [], None, []

    monkeypatch.setattr(runner, "_update_states", update)
    monkeypatch.setattr(runner, "_prepare_batch_inputs", prepare)
    result = runner._execute_stepwise_core(SimpleNamespace(), record_output_peak_memory=False)
    assert not result.runner_outputs and observed == ["states", "inputs"]
    with case.runtime.execution(), case.runtime.grad_mode():
        case.model.dit(torch.ones(1, 2))


def test_preparation_failure_preserves_error_and_releases_allocation_scope(module_runtime, monkeypatch):
    """A pre-forward error cannot leave an encoder resident or the execution lock held."""
    case = module_runtime
    runner = runner_cases._make_runner(None, "none")
    runner.od_config.weight_backend = "unified"
    runner.weight_runtime = SimpleNamespace(runtime=case.runtime)
    failure = ValueError("prepare failed")

    def prepare(*args, **kwargs):
        case.model.text(torch.ones(1, 3))
        raise failure

    monkeypatch.setattr(runner, "_prepare_request_for_forward", prepare)
    with pytest.raises(ValueError) as caught:
        runner._execute_request_list(
            [runner_cases._make_request()],
            od_config=runner.od_config,
            allow_single_output=True,
            require_request_batch_support=False,
            record_name="scope_error",
            record_output_peak_memory=False,
        )
    assert caught.value is failure and case.model.text[0].weight.numel() == 0
    with case.runtime.execution(), case.runtime.grad_mode():
        case.model.dit(torch.ones(1, 2))


@pytest.mark.parametrize("use_hsdp", [False, True])
@pytest.mark.parametrize("mode", ["request", "step"])
def test_dummy_load_preserves_public_execution_and_grad_mode(monkeypatch, mode, use_hsdp):
    """Dummy unified loads retain legacy outputs and grad modes without a runtime."""
    monkeypatch.setattr(runner_cases.model_runner_module, "set_forward_context", lambda **kwargs: nullcontext())
    platform = runner_cases.model_runner_module.current_omni_platform
    monkeypatch.setattr(platform, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(platform, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(platform, "max_memory_allocated", lambda: 0)
    results = []
    observations = []
    for backend in ("legacy", "unified"):
        runner = runner_cases._make_runner(None, "none")
        runner.od_config.weight_backend = backend
        runner.od_config.parallel_config.use_hsdp = use_hsdp
        runner.weight_runtime = None
        runner.load_model(load_format="dummy")
        assert runner.weight_runtime is None
        observed = []

        def prepare(request, **kwargs):
            """Record the public request preparation's gradient context."""
            request.kv_recv_ms = 0.0
            observed.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))

        monkeypatch.setattr(runner, "_prepare_request_for_forward", prepare)
        monkeypatch.setattr(runner, "_refresh_cache_for_requests", lambda *args, **kwargs: None)
        req = runner_cases._make_request()
        if mode == "request":
            results.append(runner.execute_model(req).output)
        else:
            runner.pipeline = runner_cases._FinalOnlyStepPipeline()
            runner.od_config.step_execution = True
            req.sampling_params.num_inference_steps = 1
            original_prepare = runner.pipeline.prepare_encode

            def prepare_encode(state):
                """Record the real step pipeline's preparation context."""
                observed.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
                return original_prepare(state)

            monkeypatch.setattr(runner.pipeline, "prepare_encode", prepare_encode)
            scheduler_output = runner_cases.DiffusionSchedulerOutput(
                step_id=0,
                finished_req_ids=set(),
                scheduled_new_reqs=[runner_cases.NewRequestData(request_id=req.request_id, req=req)],
                scheduled_cached_reqs=runner_cases.CachedRequestData.make_empty(),
                num_running_reqs=1,
                num_waiting_reqs=0,
            )
            output = runner.execute_stepwise(scheduler_output).get_request_output(req.request_id)
            assert output.finished and output.result is not None
            results.append(output.result.output)
        observations.append(observed)
    assert observations == [[(False, not use_hsdp)]] * 2
    if mode == "request":
        assert results == ["ok", "ok"]
    else:
        assert all(torch.equal(result, torch.ones(1, 1)) for result in results)
