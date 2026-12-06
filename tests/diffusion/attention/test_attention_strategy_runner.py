# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compilation budgets and warmup for scheduled attention layouts."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.strategy import AttentionStrategyRunner, ForwardStrategyPlan
from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def reset_compiler():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def make_runner(layouts):
    executions = []
    eager_calls = []
    graphs = []

    class Model(torch.nn.Module):
        def forward_with_attention_layout(self, x, *, attention_layout, tag="0"):
            if not torch.compiler.is_compiling():
                eager_calls.append("entry")
            x = x + attention_layout
            return x + int(tag)

    def backend(graph, inputs):
        graphs.append(graph)

        def execute(*args):
            executions.append(graph)
            return graph.forward(*args)

        return execute

    plan = ForwardStrategyPlan(
        tuple(str(i) for i in range(layouts)), "step_index", tuple((i + 1, i) for i in range(layouts))
    )
    runner = AttentionStrategyRunner(Model(), plan)
    return runner, backend, graphs, executions, eager_calls


@contextmanager
def layout(index, total):
    with override_forward_context(ForwardContext(denoise_step_idx=index, total_denoise_steps=total)):
        yield


@pytest.mark.parametrize("layouts,dtypes", [(9, [torch.float32]), (3, [torch.float32, torch.float64, torch.bfloat16])])
def test_layouts_have_independent_guard_budgets(layouts, dtypes, reset_compiler):
    runner, backend, graphs, executions, eager_calls = make_runner(layouts)
    runner.compile(backend=backend, dynamic=True)
    for replay in range(2):
        for dtype in dtypes:
            for index in range(layouts):
                for length in (4, 7):
                    x = torch.ones(length, dtype=dtype)
                    before = len(executions)
                    with layout(index, layouts):
                        torch.testing.assert_close(runner(x), x + index)
                    assert len(executions) > before
        if replay == 0:
            warmed = len(graphs)
        else:
            assert len(graphs) == warmed
    assert len(graphs) >= layouts * len(dtypes)
    assert eager_calls == []


def test_budget_exhaustion_uses_pytorch_fallback(reset_compiler):
    runner, backend, graphs, executions, eager_calls = make_runner(1)
    runner.compile(backend=backend, recompile_limit=2)
    with torch._dynamo.config.patch(fail_on_recompile_limit_hit=False):
        with layout(0, 1):
            for tag in ("0", "1", "2"):
                x = torch.ones(4)
                torch.testing.assert_close(runner(x, tag=tag), x + int(tag))
    assert eager_calls


def test_two_step_warmup_exercises_late_layout_and_reuses_all_graphs():
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    model = SimpleNamespace(forward_with_attention_layout=lambda x, *, attention_layout: x + attention_layout)
    plan = ForwardStrategyPlan(("dense", "mixed", "sparse"), "step_index", ((10, 0), (20, 1), (None, 2)))
    runner = AttentionStrategyRunner(model, plan)
    torch._dynamo.reset()
    try:
        runner.compile(backend=backend, dynamic=True)
        assert runner.warmup_status()["layouts_pending"] == plan.layout_names
        runner.set_warmup(True)
        for step in range(2):
            with override_forward_context(ForwardContext(denoise_step_idx=step, total_denoise_steps=2)):
                torch.testing.assert_close(runner(torch.zeros(5)), torch.zeros(5))
        runner.set_warmup(False)
        assert runner.warmup_status()["layouts_exercised"] == plan.layout_names
        assert not runner.warmup_status()["layouts_pending"]
        assert len(graphs) == 3
        for step, expected in ((0, 0), (10, 1), (20, 2)):
            with override_forward_context(ForwardContext(denoise_step_idx=step, total_denoise_steps=35)):
                torch.testing.assert_close(runner(torch.zeros(5)), torch.full((5,), float(expected)))
        assert len(graphs) == 3
    finally:
        torch._dynamo.reset()


def test_failed_layout_is_not_reported_as_exercised():
    def forward(x, *, attention_layout):
        if attention_layout == 1:
            raise RuntimeError("warmup failed")
        return x

    runner = AttentionStrategyRunner(
        SimpleNamespace(forward_with_attention_layout=forward), ForwardStrategyPlan(("dense", "sparse"), None, ())
    )
    runner.set_warmup(True)
    with pytest.raises(RuntimeError, match="warmup failed"):
        runner(torch.ones(1))
    runner.set_warmup(False)
    assert runner.warmup_status()["layouts_pending"] == ("sparse",)


def test_eager_warmup_does_not_claim_compiled_readiness():
    runner = AttentionStrategyRunner(
        SimpleNamespace(forward_with_attention_layout=lambda x, *, attention_layout: x + 1),
        ForwardStrategyPlan(("dense",), None, ()),
    )
    runner.set_warmup(True)
    runner(torch.ones(2))
    runner.set_warmup(False)
    assert not runner.warmup_status()["layouts_pending"]
    runner.compile(backend="eager")
    assert runner.warmup_status()["layouts_pending"] == ("dense",)


def test_worker_reports_unexercised_component():
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    def make_runner():
        return AttentionStrategyRunner(
            SimpleNamespace(forward_with_attention_layout=lambda x, *, attention_layout: x + attention_layout),
            ForwardStrategyPlan(("dense", "sparse"), None, ()),
        )

    first, second = make_runner(), make_runner()
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = SimpleNamespace(
        pipeline=SimpleNamespace(
            attention_strategy_components=("first", "second"),
            first=SimpleNamespace(_attention_strategy_runner=first),
            second=SimpleNamespace(_attention_strategy_runner=second),
        )
    )
    worker.attention_strategy_warmup(True)
    first(torch.zeros(2))
    status = worker.attention_strategy_status()
    assert first.warming and second.warming  # Query does not mutate warmup state.
    assert status["first"]["layouts_pending"] == ()
    assert status["second"]["layouts_pending"] == ("dense", "sparse")
    worker.attention_strategy_warmup(False)
    assert not first.warming and not second.warming
